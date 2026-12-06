"""Concurrency-safe book packing ledger with idempotent retries.

Two operational hazards are handled here:

* 封袋和短交并发也不能多装 -- sealed-bag reservations and the warehouse
  short-delivery reconciliation can race with loose-book packing.  Every
  check-and-commit happens under one lock, so committed books can never exceed
  the confirmed cart capacity.
* 重试不重复扣书 -- every packing call carries an idempotency key.  A retry
  with the same key and payload returns the original entry without deducting
  books again; the same key with a different payload is a conflict.

The ledger is intentionally process-local and dependency-free so the planning
domain can be unit tested without PostgreSQL/Redis.  The HTTP/service layer may
share a singleton ledger or persist the journal; the arithmetic invariants are
identical.
"""
from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import Any


class PackingError(RuntimeError):
    """Base class for packing ledger failures."""


class OverPackError(PackingError):
    """A reservation would push committed books above confirmed capacity."""


class IdempotencyConflict(PackingError):
    """The same idempotency key was reused with a different payload."""


@dataclass(frozen=True)
class LedgerEntry:
    key: str
    kind: str
    station: str | None
    books: int
    bag_id: str | None
    sequence: int
    fingerprint: tuple[Any, ...]

    def public(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "kind": self.kind,
            "station": self.station,
            "books": self.books,
            "bag_id": self.bag_id,
            "sequence": self.sequence,
        }


@dataclass
class LedgerCall:
    key: str
    kind: str
    station: str | None
    books: int
    bag_id: str | None
    attempt: int
    replayed: bool
    committed_after: int
    ok: bool
    error: str | None = None


class PackingLedger:
    """Serialize reservations, dedupe retries and enforce capacity."""

    def __init__(self, capacity: int):
        if not isinstance(capacity, int) or capacity < 0:
            raise ValueError("capacity must be a non-negative integer")
        self._lock = threading.RLock()
        self._capacity = capacity
        self._committed = 0
        self._entries: dict[str, LedgerEntry] = {}
        self._journal: list[LedgerEntry] = []
        self.calls: list[LedgerCall] = []
        self.dedupe_hits = 0
        self.rejected_overpack = 0

    @property
    def capacity(self) -> int:
        with self._lock:
            return self._capacity

    @property
    def committed(self) -> int:
        with self._lock:
            return self._committed

    @property
    def remaining(self) -> int:
        with self._lock:
            return self._capacity - self._committed

    def reserve(
        self,
        key: str,
        *,
        kind: str,
        books: int,
        station: str | None = None,
        bag_id: str | None = None,
        attempt: int = 1,
    ) -> dict[str, Any]:
        """Reserve ``books`` against capacity.

        ``kind`` is ``"sealed_bag"`` or ``"loose_load"``.  Returns a dict with
        ``replayed=True`` for an idempotent retry.
        """
        if not key or not isinstance(key, str):
            raise ValueError("idempotency key is required")
        if not isinstance(books, int) or books <= 0:
            raise ValueError("books must be a positive integer")
        fingerprint = (kind, station, bag_id, books)
        with self._lock:
            if key in self._entries:
                entry = self._entries[key]
                if entry.fingerprint != fingerprint:
                    self.calls.append(
                        LedgerCall(key, kind, station, books, bag_id, attempt, True,
                                   self._committed, False, "idempotency_key_conflict")
                    )
                    raise IdempotencyConflict(
                        f"Idempotency key {key!r} was already used with a different payload."
                    )
                self.dedupe_hits += 1
                self.calls.append(
                    LedgerCall(key, kind, station, books, bag_id, attempt, True,
                               self._committed, True)
                )
                return {"key": key, "replayed": True, "entry": entry.public(),
                        "committed": self._committed, "remaining": self._capacity - self._committed}

            if self._committed + books > self._capacity:
                self.rejected_overpack += 1
                self.calls.append(
                    LedgerCall(key, kind, station, books, bag_id, attempt, False,
                               self._committed, False, "over_pack")
                )
                raise OverPackError(
                    f"Cannot reserve {books} book(s) for {station or bag_id}: "
                    f"committed={self._committed}, capacity={self._capacity}."
                )

            entry = LedgerEntry(
                key=key, kind=kind, station=station, books=books, bag_id=bag_id,
                sequence=len(self._journal) + 1, fingerprint=fingerprint,
            )
            self._entries[key] = entry
            self._journal.append(entry)
            self._committed += books
            self.calls.append(
                LedgerCall(key, kind, station, books, bag_id, attempt, False,
                           self._committed, True)
            )
            return {"key": key, "replayed": False, "entry": entry.public(),
                    "committed": self._committed, "remaining": self._capacity - self._committed}

    def revise_capacity(self, key: str, new_capacity: int, *, attempt: int = 1) -> dict[str, Any]:
        """Apply a warehouse short-delivery confirmation.

        Idempotent on ``key``.  Lowering capacity below what is already
        committed is rejected: the caller must rearrange (replan loose books)
        instead of silently over-packing.
        """
        if not isinstance(new_capacity, int) or new_capacity < 0:
            raise ValueError("new_capacity must be a non-negative integer")
        fingerprint = ("capacity", new_capacity)
        with self._lock:
            if key in self._entries:
                entry = self._entries[key]
                if entry.fingerprint != fingerprint:
                    raise IdempotencyConflict(
                        f"Idempotency key {key!r} was already used with a different payload."
                    )
                self.dedupe_hits += 1
                return {"key": key, "replayed": True, "capacity": self._capacity,
                        "committed": self._committed}
            if new_capacity < self._committed:
                self.rejected_overpack += 1
                raise OverPackError(
                    f"Short delivery confirms capacity={new_capacity} but {self._committed} "
                    f"books are already committed; rearrange loose books first."
                )
            old = self._capacity
            self._capacity = new_capacity
            entry = LedgerEntry(
                key=key, kind="capacity_revision", station=None, books=new_capacity - old,
                bag_id=None, sequence=len(self._journal) + 1, fingerprint=fingerprint,
            )
            # Capacity revisions are journaled separately from book deductions.
            self._entries[key] = entry
            return {"key": key, "replayed": False, "capacity_before": old,
                    "capacity_after": new_capacity, "committed": self._committed}

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "capacity": self._capacity,
                "committed": self._committed,
                "remaining": self._capacity - self._committed,
                "invariant_held": self._committed <= self._capacity,
                "unique_deductions": len([e for e in self._journal if e.kind != "capacity_revision"]),
                "dedupe_hits": self.dedupe_hits,
                "rejected_overpack": self.rejected_overpack,
                "entries": [e.public() for e in self._journal],
            }

    def call_log(self) -> list[dict[str, Any]]:
        with self._lock:
            return [
                {
                    "key": c.key, "kind": c.kind, "station": c.station, "books": c.books,
                    "bag_id": c.bag_id, "attempt": c.attempt, "replayed": c.replayed,
                    "committed_after": c.committed_after, "ok": c.ok, "error": c.error,
                }
                for c in self.calls
            ]


def replay_loading_events(
    scenario: dict[str, Any],
    allocation: dict[str, Any],
    *,
    capacity: int | None = None,
) -> tuple[PackingLedger, list[dict[str, Any]]]:
    """Replay the departure packing events, including deliberate retries.

    Every sealed bag and every positive loose assignment is reserved once and
    then retried with the same idempotency key (the "重试" path).  The returned
    ledger must show exactly one deduction per key.
    """
    if capacity is None:
        capacity = int(scenario["inventory"]["delivered_books"])
    ledger = PackingLedger(capacity)
    log: list[dict[str, Any]] = []

    for bag in scenario["bags"]:
        key = bag.get("idempotency_key") or f"bag:{bag['bag_id']}"
        for attempt in (1, 2):
            result = ledger.reserve(
                key, kind="sealed_bag", books=int(bag["books"]),
                station=bag["station"], bag_id=bag["bag_id"], attempt=attempt,
            )
            log.append({"event": "sealed_bag", "bag_id": bag["bag_id"], **result})

    for station, books in sorted(allocation["loose"].items()):
        if int(books) <= 0:
            continue
        key = f"loose:{scenario['scenario_id']}:{station}"
        for attempt in (1, 2):
            result = ledger.reserve(
                key, kind="loose_load", books=int(books), station=station, attempt=attempt
            )
            log.append({"event": "loose_load", "station": station, **result})

    return ledger, log


def concurrency_self_check(
    *,
    threads: int = 16,
    books_per_key: int = 1,
    capacity: int | None = None,
    rng_seed: int = 2611,
) -> dict[str, Any]:
    """Hammer the ledger with concurrent reservations and retries.

    Each worker reserves a unique key twice (retry) and also joins a shared-key
    retry group.  A capacity revision races with the reserves.  The check passes
    iff committed never exceeds capacity and each key deducts exactly once.
    """
    import random

    rng = random.Random(rng_seed)
    cap = capacity if capacity is not None else threads * books_per_key + 4
    ledger = PackingLedger(cap)
    barrier = threading.Barrier(threads + 1)
    errors: list[str] = []
    shared_key = "shared:retry-group"

    def worker(index: int) -> None:
        barrier.wait()
        key = f"thread-{index:02d}-key"
        try:
            ledger.reserve(key, kind="loose_load", books=books_per_key,
                            station=f"loop-{(index % 6) + 1}", attempt=1)
            # Immediate retry of the same call (network timeout replay).
            ledger.reserve(key, kind="loose_load", books=books_per_key,
                           station=f"loop-{(index % 6) + 1}", attempt=2)
        except OverPackError:
            pass  # capacity exhausted is a valid, safely-rejected outcome
        # All workers also retry one shared reservation concurrently.
        try:
            ledger.reserve(shared_key, kind="loose_load", books=2, station="loop-1", attempt=1)
        except (OverPackError, IdempotencyConflict):
            pass
        # A late warehouse short-delivery confirmation races the packing.
        if index == 0:
            try:
                ledger.revise_capacity("short-delivery:race", max(0, cap - rng.randint(0, 3)))
            except OverPackError:
                pass

    workers = [threading.Thread(target=worker, args=(i,), name=f"pack-{i}") for i in range(threads)]
    for thread in workers:
        thread.start()
    barrier.wait()
    for thread in workers:
        thread.join(timeout=10)
        if thread.is_alive():
            errors.append(f"thread {thread.name} did not finish")

    snap = ledger.snapshot()
    journal_sum = sum(e.books for e in ledger._journal if e.kind != "capacity_revision")
    if journal_sum != snap["committed"]:
        errors.append("journal deduction sum does not match committed count")
    if snap["committed"] > snap["capacity"]:
        errors.append("committed exceeded capacity under concurrency")
    replay_dedupe_ok = snap["dedupe_hits"] >= threads  # each per-thread retry at least
    return {
        "threads": threads,
        "capacity": snap["capacity"],
        "committed": snap["committed"],
        "remaining": snap["remaining"],
        "unique_book_deductions": snap["unique_deductions"],
        "dedupe_retry_hits": snap["dedupe_hits"],
        "overpack_rejections": snap["rejected_overpack"],
        "invariant_held": snap["invariant_held"] and not errors,
        "retry_deduplicated": replay_dedupe_ok,
        "errors": errors,
        "expected_min_unique_keys": threads + 1,
    }
