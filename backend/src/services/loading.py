"""Application service: build the departure readback and packing journal.

Used by both ``scripts.plan_loading`` (CLI artifact generation) and the HTTP
route ``/api/loading/departure-readback``.  No database or Redis access is
required: the planning inputs are the deterministic W07 observation batch and
the departure scenario manifest.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Sequence

from src.domain.borrow_probability import assess_borrow_probabilities
from src.domain.contract import Parameters
from src.domain.fixture import sample_rows
from src.domain.loading import plan_departure, render_markdown
from src.domain.loading_fixture import departure_scenario
from src.domain.packing import concurrency_self_check, replay_loading_events


def sha256_json(payload: Any) -> str:
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    ).hexdigest()


def load_rows_json(path: str | Path) -> list[dict[str, Any]]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(data, dict) and "rows" in data:
        data = data["rows"]
    if not isinstance(data, list):
        raise ValueError("rows JSON must be a list of observation objects")
    return data


def load_scenario_json(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def build_departure_report(
    scenario: dict[str, Any] | None = None,
    rows: Sequence[dict[str, Any]] | None = None,
    *,
    run_concurrency_check: bool = True,
) -> dict[str, Any]:
    """Run classifier -> probabilities -> allocation -> ledger -> readback."""
    rows = list(rows) if rows is not None else sample_rows()
    scenario = scenario if scenario is not None else departure_scenario()

    assessment = assess_borrow_probabilities(rows, Parameters(), require_approved=True)
    report = plan_departure(scenario, assessment)

    allocation_view = {
        "loose": {row["stop"]: row["loose_books_to_pack"] for row in report["stations"]}
    }
    ledger, replay_log = replay_loading_events(
        scenario, allocation_view, capacity=int(scenario["inventory"]["delivered_books"])
    )
    self_check = concurrency_self_check() if run_concurrency_check else None

    report["input_hashes"] = {
        "observations_sha256": sha256_json(rows),
        "scenario_sha256": sha256_json(scenario),
    }
    report["packing_ledger"] = {
        "snapshot": ledger.snapshot(),
        "call_log": ledger.call_log(),
        "replay_calls": replay_log,
        "concurrency_self_check": self_check,
    }
    return report


def readback_markdown(report: dict[str, Any]) -> str:
    return render_markdown(report)


def build_journal(report: dict[str, Any]) -> dict[str, Any]:
    packing = report["packing_ledger"]
    return {
        "report_schema": report["report_schema"],
        "scenario_id": report["scenario_id"],
        "run_date": report["run_date"],
        "input_hashes": report["input_hashes"],
        "ledger_snapshot": packing["snapshot"],
        "call_log": packing["call_log"],
        "replay_calls": packing["replay_calls"],
        "concurrency_self_check": packing["concurrency_self_check"],
        "final_allocation": {
            row["stop"]: {
                "sealed_books": row["sealed_books"],
                "loose_books_to_pack": row["loose_books_to_pack"],
                "total_books_loaded": row["total_books_loaded"],
            }
            for row in report["stations"]
        },
    }


def write_artifacts(
    report: dict[str, Any], out_dir: str | Path, scenario: dict[str, Any] | None = None
) -> dict[str, Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    scenario_path = out / "loading-scenario-W07.json"
    readback_json = out / "departure-readback-W07.json"
    readback_md = out / "departure-readback-W07.md"
    journal_path = out / "packing-journal-W07.json"

    scenario = scenario if scenario is not None else departure_scenario()
    scenario_path.write_text(
        json.dumps(scenario, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    readback_json.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    readback_md.write_text(readback_markdown(report), encoding="utf-8")
    journal_path.write_text(
        json.dumps(build_journal(report), ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return {
        "scenario": scenario_path,
        "readback_json": readback_json,
        "readback_md": readback_md,
        "journal": journal_path,
    }
