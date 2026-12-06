"""Tests for the large-print loading planning domain.

Run from ``backend/`` with the project interpreter::

    /opt/solo2611/python/bin/python -m pytest tests -q
"""
from __future__ import annotations

import itertools
import json
import threading

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from scripts.plan_loading import main as cli_main
from src.domain.borrow_probability import assess_borrow_probabilities
from src.domain.fixture import sample_rows
from src.domain.loading import (
    allocate_loose,
    normalize_scenario,
    poisson_binomial_pmf,
    plan_departure,
    render_markdown,
    shortage_profile,
    ScenarioError,
)
from src.domain.packing import (
    IdempotencyConflict,
    OverPackError,
    PackingLedger,
    concurrency_self_check,
    replay_loading_events,
)
from src.domain.loading_fixture import departure_scenario
from src.services import loading as loading_service


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def compositions(total: int, parts: int):
    """All ordered non-negative compositions of ``total`` into ``parts``."""
    for cuts in itertools.combinations(range(total + parts - 1), parts - 1):
        boundaries = (-1, *cuts, total + parts - 1)
        yield tuple(boundaries[i + 1] - boundaries[i] - 1 for i in range(parts))


@pytest.fixture(scope="module")
def rows():
    return sample_rows()


@pytest.fixture(scope="module")
def assessment(rows):
    return assess_borrow_probabilities(rows)


@pytest.fixture(scope="module")
def norm():
    return normalize_scenario(departure_scenario())


@pytest.fixture(scope="module")
def report(assessment):
    return plan_departure(departure_scenario(), assessment)


# --------------------------------------------------------------------------- #
# Poisson-binomial / shortage distributions
# --------------------------------------------------------------------------- #
def _bruteforce_pmf(probs):
    expected = [0.0] * (len(probs) + 1)
    for choices in itertools.product([0, 1], repeat=len(probs)):
        mass = 1.0
        degree = 0
        for bit, p in zip(choices, probs):
            mass *= p if bit else 1.0 - p
            degree += bit
        expected[degree] += mass
    return expected


def test_pmf_matches_bruteforce_enumeration():
    probs = [0.1, 0.37, 0.9, 0.12, 0.55, 0.8]
    pmf = poisson_binomial_pmf(probs)
    assert len(pmf) == len(probs) + 1
    expected = _bruteforce_pmf(probs)
    for got, want in zip(pmf, expected):
        assert got == pytest.approx(want, abs=1e-12)
    assert sum(pmf) == pytest.approx(1.0)


def test_pmf_degenerate_probs_align_with_bruteforce():
    # Exact 0/1 cards compress/shift the support but stay degree-aligned.
    probs = [0.0, 0.37, 0.9, 0.12, 0.55, 1.0]
    pmf = poisson_binomial_pmf(probs)
    expected = _bruteforce_pmf(probs)
    assert len(pmf) == len(probs)  # the always-zero card adds no degree
    padded = pmf + [0.0] * (len(expected) - len(pmf))
    for got, want in zip(padded, expected):
        assert got == pytest.approx(want, abs=1e-12)


def test_pmf_edge_cases():
    assert poisson_binomial_pmf([0.0, 0.0, 0.0]) == [1.0]
    assert poisson_binomial_pmf([1.0, 1.0]) == [0.0, 0.0, 1.0]
    assert poisson_binomial_pmf([0.5, 0.5]) == pytest.approx([0.25, 0.5, 0.25])
    with pytest.raises(ValueError):
        poisson_binomial_pmf([1.2])
    with pytest.raises(ValueError):
        poisson_binomial_pmf(["nope"])


def test_shortage_profile_guaranteed_card():
    zero = shortage_profile([1.0], allocated=0)
    assert zero["p_shortage"] == 1.0
    assert zero["expected_shortage"] == 1.0
    assert zero["shortage_distribution"][1]["shortage"] == 1

    covered = shortage_profile([1.0], allocated=1)
    assert covered["p_shortage"] == 0.0
    assert covered["expected_shortage"] == 0.0
    assert covered["p_no_shortage"] == 1.0

    with pytest.raises(ValueError):
        shortage_profile([0.5], allocated=-1)


# --------------------------------------------------------------------------- #
# Approved classifier
# --------------------------------------------------------------------------- #
def test_classifier_is_approved_and_matches_workflow_gate(rows, assessment):
    from src.domain.algorithm import evaluate
    from src.domain.contract import Parameters

    reference = evaluate(rows, Parameters())
    assert assessment["approved"] is True
    assert assessment["holdout_macro_f1"] >= 0.78
    assert assessment["holdout_macro_f1"] == reference["metrics"]["holdout_macro_f1"]
    assert assessment["pending_cards"] == 36
    assert len(assessment["cards"]) == 36
    stops = {card["stop"] for card in assessment["cards"]}
    assert stops == {f"loop-{i}" for i in range(1, 7)}
    for card in assessment["cards"]:
        assert 0.0 <= card["p_borrow"] <= 1.0
        assert set(card["route_probabilities"]) == {
            "schedule-change", "return-handoff", "accessible-reading"
        }
    strong = next(c for c in assessment["cards"] if c["id"] == "van-171")
    assert strong["stop"] == "loop-3"
    assert strong["p_borrow"] > 0.99


# --------------------------------------------------------------------------- #
# W07 allocation invariants and optimality
# --------------------------------------------------------------------------- #
def test_w07_report_hard_invariants(report):
    assert report["invariants"]["feasible"] is True
    by_stop = {row["stop"]: row for row in report["stations"]}
    assert {s: by_stop[s]["sealed_books"] for s in by_stop} == {
        "loop-1": 2, "loop-2": 0, "loop-3": 1,
        "loop-4": 2, "loop-5": 0, "loop-6": 1,
    }
    loose_total = sum(row["loose_books_to_pack"] for row in report["stations"])
    assert loose_total == 5
    assert report["totals"]["total_books_loaded"] == 11
    assert report["totals"]["delivered_books"] == 11
    # Every bag stays at its printed station.
    for row in report["stations"]:
        for bag in row["bags"]:
            assert bag["station"] == row["stop"]
    # Both biweekly far stops end with at least one book.
    for far in report["totals"]["far_station_coverage"]:
        assert far["covered"] is True
        assert far["total_books_loaded"] >= 1
    # The no-bag far stop loop-5 must have a recorded floor step.
    loop5 = by_stop["loop-5"]
    assert any(step["phase"] == "far_floor" for step in loop5["allocation_steps"])
    assert loop5["total_books_loaded"] >= 2
    # Report is strict JSON (no NaN / numpy scalars).
    json.dumps(report, ensure_ascii=False, allow_nan=False)


def test_w07_greedy_matches_exhaustive_optimum(norm, assessment):
    grouped = {
        s["stop"]: [c for c in assessment["cards"] if c["stop"] == s["stop"]]
        for s in norm["stations"]
    }
    allocation = allocate_loose(norm, grouped)
    stops = [s["stop"] for s in norm["stations"]]
    sealed = norm["sealed_by_stop"]
    pmfs = {
        s: poisson_binomial_pmf([c["p_borrow"] for c in grouped[s]]) for s in stops
    }
    floor = norm["policy"]["floor_books_per_protected_stop"]
    protected = {s["stop"]: s["far_biweekly"] for s in norm["stations"]}

    def expected_shortage(vec):
        total = 0.0
        for stop, books in zip(stops, vec):
            allocated = sealed[stop] + books
            total += sum(
                max(0, demand - allocated) * mass
                for demand, mass in enumerate(pmfs[stop])
            )
        return total

    greedy_vec = tuple(allocation["loose"][s] for s in stops)
    assert sum(greedy_vec) == norm["loose_budget"]
    greedy_value = expected_shortage(greedy_vec)

    best = float("inf")
    for vec in compositions(norm["loose_budget"], len(stops)):
        if any(
            protected[stop] and sealed[stop] + books < floor
            for stop, books in zip(stops, vec)
        ):
            continue
        best = min(best, expected_shortage(vec))
    assert greedy_value == pytest.approx(best, abs=1e-9)


def test_randomized_greedy_is_optimal_under_floor():
    scenario = {
        "scenario_id": "random-small",
        "stations": [
            {"stop": "a", "name": "A", "visit_interval_days": 7, "order": 1},
            {"stop": "b", "name": "B", "visit_interval_days": 7, "order": 2},
            {"stop": "c", "name": "C远", "visit_interval_days": 14, "order": 3},
        ],
        "bags": [{"bag_id": "B1", "station": "a", "books": 2}],
        "inventory": {"planned_books": 6, "delivered_books": 6},
        "policy": {"floor_books": 1},
    }
    norm = normalize_scenario(scenario)
    grouped = {
        "a": [{"id": "a1", "stop": "a", "p_borrow": p} for p in (0.9, 0.2, 0.1)],
        "b": [{"id": "b1", "stop": "b", "p_borrow": p} for p in (0.7, 0.4)],
        "c": [{"id": "c1", "stop": "c", "p_borrow": p} for p in (0.6, 0.6, 0.2)],
    }
    budget = norm["loose_budget"]
    assert budget == 4
    allocation = allocate_loose(norm, grouped)
    stops = ["a", "b", "c"]
    sealed = {"a": 2, "b": 0, "c": 0}
    pmfs = {s: poisson_binomial_pmf([c["p_borrow"] for c in grouped[s]]) for s in stops}

    def value(vec):
        return sum(
            sum(max(0, d - (sealed[s] + x)) * m for d, m in enumerate(pmfs[s]))
            for s, x in zip(stops, vec)
        )

    greedy_vec = tuple(allocation["loose"][s] for s in stops)
    best = min(
        value(vec)
        for vec in compositions(budget, 3)
        if sealed["c"] + vec[2] >= 1  # far station floor
    )
    assert value(greedy_vec) == pytest.approx(best, abs=1e-12)
    # The far station c must not be zero.
    assert allocation["total"]["c"] >= 1


def test_short_delivery_replan_shrinks_loose_budget(report):
    replan = report["short_delivery_replan"]
    assert replan["short_units"] == 3
    assert replan["planned_loose_budget"] == 8
    assert replan["final_loose_budget"] == 5
    assert replan["sealed_books_untouched"] == 6
    # Every reported change is a reduction or reallocation consistent with the
    # smaller budget; final expected shortage cannot be lower than planned.
    assert replan["final_expected_shortage"] >= replan["planned_expected_shortage"] - 1e-9
    delta_sum = sum(change["loose_delta"] for change in replan["station_changes"])
    assert delta_sum == replan["final_loose_budget"] - replan["planned_loose_budget"]


def test_scenario_validation_rejects_bad_manifests():
    bad_bag_station = departure_scenario()
    bad_bag_station["bags"][0]["station"] = "loop-99"
    with pytest.raises(ScenarioError):
        normalize_scenario(bad_bag_station)

    too_few = departure_scenario()
    too_few["inventory"]["delivered_books"] = 3  # bags alone total 6
    with pytest.raises(ScenarioError):
        normalize_scenario(too_few)

    duplicate = departure_scenario()
    duplicate["stations"].append(dict(duplicate["stations"][0]))
    with pytest.raises(ScenarioError):
        normalize_scenario(duplicate)


def test_markdown_readback_contains_required_parts():
    service_report = loading_service.build_departure_report()
    md = render_markdown(service_report)
    for stop in ("loop-1", "loop-2", "loop-3", "loop-4", "loop-5", "loop-6"):
        assert stop in md
    for keyword in ("封袋册数", "待装散书册数", "缺书风险", "这样分的理由",
                    "BG-W07-02", "隔周", "重试去重", "并发自检"):
        assert keyword in md


# --------------------------------------------------------------------------- #
# Packing ledger: idempotency, capacity, concurrency
# --------------------------------------------------------------------------- #
def test_ledger_retry_does_not_deduct_twice():
    ledger = PackingLedger(10)
    first = ledger.reserve("k-1", kind="loose_load", books=3, station="loop-2")
    assert first["replayed"] is False
    assert ledger.committed == 3
    retry = ledger.reserve("k-1", kind="loose_load", books=3, station="loop-2", attempt=2)
    assert retry["replayed"] is True
    assert ledger.committed == 3
    assert ledger.dedupe_hits == 1
    with pytest.raises(IdempotencyConflict):
        ledger.reserve("k-1", kind="loose_load", books=4, station="loop-2")
    with pytest.raises(OverPackError):
        ledger.reserve("k-2", kind="loose_load", books=8, station="loop-2")
    assert ledger.committed == 3
    snapshot = ledger.snapshot()
    assert snapshot["invariant_held"] is True
    assert snapshot["unique_deductions"] == 1


def test_ledger_capacity_revision_guards_overcommit():
    ledger = PackingLedger(10)
    ledger.reserve("bag-1", kind="sealed_bag", books=6, station="loop-1", bag_id="B1")
    assert ledger.capacity == 10
    # Short delivery confirms only 5 books total while 6 are already sealed:
    # the revision must be rejected and a replan required.
    with pytest.raises(OverPackError):
        ledger.revise_capacity("short-1", 5)
    assert ledger.capacity == 10
    ok = ledger.revise_capacity("short-1", 11)
    assert ok["capacity_after"] == 11
    # Retrying the revision key is idempotent.
    again = ledger.revise_capacity("short-1", 11)
    assert again["replayed"] is True


def test_ledger_threaded_unique_keys_and_retries():
    ledger = PackingLedger(100)
    barrier = threading.Barrier(8)

    def worker(index: int) -> None:
        barrier.wait()
        for attempt in (1, 2, 3):
            ledger.reserve(
                f"thread-key-{index}", kind="loose_load", books=2,
                station=f"loop-{index % 6 + 1}", attempt=attempt,
            )

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    snap = ledger.snapshot()
    assert snap["invariant_held"] is True
    assert snap["committed"] == 16
    assert snap["unique_deductions"] == 8
    assert snap["dedupe_hits"] == 16  # two retries per key


def test_ledger_threaded_overpack_never_exceeds_capacity():
    ledger = PackingLedger(5)
    barrier = threading.Barrier(8)

    def worker(index: int) -> None:
        barrier.wait()
        try:
            ledger.reserve(f"race-{index}", kind="loose_load", books=1,
                           station="loop-1", attempt=1)
            ledger.reserve(f"race-{index}", kind="loose_load", books=1,
                           station="loop-1", attempt=2)
        except OverPackError:
            pass

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    snap = ledger.snapshot()
    assert snap["committed"] <= snap["capacity"] == 5
    journal_sum = sum(e.books for e in ledger._journal)
    assert journal_sum == snap["committed"]


def test_concurrency_self_check_passes_repeatedly():
    for _ in range(5):
        check = concurrency_self_check(threads=12)
        assert check["invariant_held"] is True, check["errors"]
        assert check["retry_deduplicated"] is True
        assert check["committed"] <= check["capacity"]
        assert check["errors"] == []


def test_replay_events_deduplicate_retries():
    report = loading_service.build_departure_report(run_concurrency_check=False)
    allocation_view = {
        "loose": {row["stop"]: row["loose_books_to_pack"] for row in report["stations"]}
    }
    ledger, log = replay_loading_events(departure_scenario(), allocation_view)
    snap = ledger.snapshot()
    assert snap["committed"] == 11
    assert snap["capacity"] == 11
    assert snap["unique_deductions"] == 7  # 4 bags + 3 non-zero loose stops
    assert snap["dedupe_hits"] == 7        # one retry per key
    assert len(log) == 14
    second_attempts = [call for call in ledger.call_log() if call["attempt"] == 2]
    assert all(call["replayed"] and call["ok"] for call in second_attempts)


# --------------------------------------------------------------------------- #
# Service / CLI / HTTP surface
# --------------------------------------------------------------------------- #
def test_service_report_is_json_safe_and_feasible():
    report = loading_service.build_departure_report()
    assert report["invariants"]["feasible"] is True
    assert report["packing_ledger"]["concurrency_self_check"]["invariant_held"] is True
    json.dumps(report, ensure_ascii=False, allow_nan=False)
    journal = loading_service.build_journal(report)
    json.dumps(journal, ensure_ascii=False, allow_nan=False)


def test_cli_main_writes_all_artifacts(tmp_path, capsys):
    rc = cli_main(["--out-dir", str(tmp_path)])
    captured = capsys.readouterr()
    assert rc == 0
    assert "按站回读" in captured.out
    for name in (
        "loading-scenario-W07.json",
        "departure-readback-W07.json",
        "departure-readback-W07.md",
        "packing-journal-W07.json",
    ):
        path = tmp_path / name
        assert path.exists(), name
    report = json.loads((tmp_path / "departure-readback-W07.json").read_text(encoding="utf-8"))
    assert report["invariants"]["feasible"] is True


def test_loading_router_serves_readback_without_database():
    from src.routes import loading as loading_routes

    app = FastAPI()
    app.include_router(loading_routes.router)
    client = TestClient(app)
    response = client.get("/loading/departure-readback")
    assert response.status_code == 200
    assert response.json()["invariants"]["feasible"] is True

    md_response = client.get("/loading/departure-readback.md")
    assert md_response.status_code == 200
    assert "按站回读" in md_response.text


def test_full_app_registers_loading_routes():
    # The full app imports the Postgres pool; the minimal harness venv may only
    # ship psycopg (the project image installs psycopg[binary,pool]).
    pytest.importorskip("psycopg_pool")
    import src.app as app_module

    paths = {getattr(route, "path", "") for route in app_module.app.routes}
    assert "/api/loading/departure-readback" in paths
    assert "/api/loading/departure-readback.md" in paths
