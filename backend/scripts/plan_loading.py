"""Generate the W07 large-print loading departure readback.

Usage (from ``backend/``)::

    /opt/solo2611/python/bin/python -m scripts.plan_loading
    python scripts/plan_loading.py --scenario data/loading-scenario-W07.json

The script:
  1. loads the deterministic W07 observation batch (or ``--rows-json``);
  2. fits and gates the approved Naive Bayes classifier (macro-F1 >= 0.78);
  3. estimates each todo card's large-print borrowing probability;
  4. computes exact per-station shortage distributions and the constrained
     allocation (sealed-bag locks + biweekly far-stop floor + marginal greedy);
  5. replays sealed-bag/loose packing with idempotent retries and runs the
     threaded concurrency self-check;
  6. writes the per-station readback JSON/Markdown and the packing journal to
     ``backend/data/`` and prints the Markdown readback to stdout.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Allow direct execution: `python scripts/plan_loading.py`.
_BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(_BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(_BACKEND_ROOT))

from src.domain.borrow_probability import ClassifierNotApproved  # noqa: E402
from src.domain.loading import ScenarioError  # noqa: E402
from src.services import loading as loading_service  # noqa: E402

DEFAULT_OUT_DIR = _BACKEND_ROOT / "data"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="W07 大字书装车出车前回读生成")
    parser.add_argument("--scenario", type=Path, default=None,
                        help="departure scenario JSON (default: built-in W07 manifest)")
    parser.add_argument("--rows-json", type=Path, default=None,
                        help="observation rows JSON (default: deterministic W07 fixture)")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR,
                        help="artifact output directory (default: backend/data)")
    parser.add_argument("--no-concurrency-check", action="store_true",
                        help="skip the threaded packing concurrency self-check")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        scenario = loading_service.load_scenario_json(args.scenario) if args.scenario else None
        rows = loading_service.load_rows_json(args.rows_json) if args.rows_json else None
        report = loading_service.build_departure_report(
            scenario, rows, run_concurrency_check=not args.no_concurrency_check
        )
    except ClassifierNotApproved as error:
        print(f"[拒绝出车] 分类器未通过获批门槛：{error}", file=sys.stderr)
        return 2
    except (ScenarioError, ValueError, json.JSONDecodeError) as error:
        print(f"[情景/输入错误] {error}", file=sys.stderr)
        return 3

    paths = loading_service.write_artifacts(report, args.out_dir, scenario=scenario)

    print(loading_service.readback_markdown(report))
    print("=" * 72)
    print("产物文件：")
    for label, path in paths.items():
        print(f"  - {label}: {path}")

    invariants = report["invariants"]
    check = report["packing_ledger"]["concurrency_self_check"]
    ok = invariants["feasible"] and (check is None or check["invariant_held"])
    if not ok:
        print("[核对失败] 硬约束或并发不变式未全部通过，详见报告。", file=sys.stderr)
        return 4
    print("[核对通过] 分类器获批、封袋站号锁定、远站底线、预算一致、不多装、重试不重复扣书。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
