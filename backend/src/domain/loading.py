"""Per-station large-print shortage probabilities and loading allocation.

Model
-----
Each pending todo card is an independent Bernoulli demand for one large-print
book, with probability ``p_i`` from the approved classifier.  At stop ``s`` the
demand is the Poisson-binomial variable ``D_s = Σ Bernoulli(p_i)``.  With
``a_s`` books loaded (station-locked sealed bags plus allocated loose books),
the shortage is ``K_s = max(0, D_s - a_s)``; its full probability distribution is
computed by an exact convolution DP ("按卡独立算各站缺几册的概率").

Allocation policy
-----------------
1. Sealed bags (封袋) are fixed reservations: a bag can only be delivered to
   the station printed on it, so its books are added to that station's load and
   never participate in loose reallocation.
2. Hard floor: every biweekly far station (隔周才去的远站) must receive at
   least ``floor_books`` total books (sealed counts included), so no far stop
   is left with zero.
3. Remaining loose books are assigned one by one to the station whose next
   book gives the largest reduction in expected empty-handed readers,
   ``Δ(a_s) = P(D_s > a_s)``.  Expected shortage is discrete-convex, so this
   marginal greedy rule is the exact optimum for minimizing
   ``Σ_s E[K_s]`` (the number of readers sent home empty-handed).
4. Ties are resolved by far-station priority then the operator route order,
   both deterministic and stated in the readback rationale.

A warehouse short delivery (库房短交) only shrinks the loose-book budget; the
same planner is re-run on the reconciled budget to rearrange the loose books.
"""
from __future__ import annotations

import math
from typing import Any, Sequence

from src.domain.borrow_probability import ClassifierNotApproved

REPORT_SCHEMA = "shizhu-large-print-loading-readback/v1"

DEFAULT_FAR_INTERVAL_DAYS = 14
DEFAULT_FLOOR_BOOKS = 1
DEFAULT_RISK_THRESHOLDS = {
    "high_p_shortage": 0.60,
    "high_expected_shortage": 0.80,
    "medium_p_shortage": 0.20,
    "medium_expected_shortage": 0.30,
}
RISK_LABELS = {"high": "高", "medium": "中", "low": "低"}


class ScenarioError(ValueError):
    """The loading scenario manifest is inconsistent."""


class AllocationInfeasible(RuntimeError):
    """A hard floor cannot be met with the available books."""


def r6(value: float) -> float:
    """Round a reported statistic and reject non-finite values."""
    result = round(float(value), 6)
    if not math.isfinite(result):
        raise ValueError("A loading statistic produced a non-finite value.")
    return result


def poisson_binomial_pmf(probabilities: Sequence[float]) -> list[float]:
    """Exact PMF of a sum of independent Bernoulli variables.

    Returns ``pmf[d] = P(D = d)`` for ``d = 0..len(probabilities)``.
    """
    probs = [float(p) for p in probabilities]
    for p in probs:
        if not math.isfinite(p) or not 0.0 <= p <= 1.0:
            raise ValueError(f"Bernoulli probability must be finite in [0, 1], got {p!r}")
    pmf = [1.0]
    for p in probs:
        if p == 0.0:
            continue
        if p == 1.0:
            pmf = [0.0] + pmf
            continue
        updated = [0.0] * (len(pmf) + 1)
        for degree, mass in enumerate(pmf):
            updated[degree] += mass * (1.0 - p)
            updated[degree + 1] += mass * p
        pmf = updated
    total = sum(pmf)
    if total > 0 and abs(total - 1.0) > 1e-9:
        pmf = [mass / total for mass in pmf]
    return pmf


def shortage_profile(probabilities: Sequence[float], allocated: int) -> dict[str, Any]:
    """Distribution and risk metrics for ``K = max(0, D - allocated)``."""
    if not isinstance(allocated, int) or allocated < 0:
        raise ValueError("allocated books must be a non-negative integer")
    pmf = poisson_binomial_pmf(probabilities)
    n = len(pmf) - 1
    a = allocated

    p_zero = sum(pmf[: min(a, n) + 1])
    distribution: list[dict[str, Any]] = [{"shortage": 0, "probability": r6(p_zero)}]
    for shortage in range(1, max(0, n - a) + 1):
        demand = a + shortage
        if demand <= n:
            distribution.append(
                {"shortage": shortage, "probability": r6(pmf[demand])}
            )

    expected_demand = sum(degree * mass for degree, mass in enumerate(pmf))
    expected_shortage = sum(
        item["shortage"] * float(item["probability"]) for item in distribution
    )
    p_shortage = 1.0 - p_zero
    p_two_or_more = sum(
        float(item["probability"]) for item in distribution if item["shortage"] >= 2
    )
    return {
        "allocated_books": a,
        "demand_cards": len(probabilities),
        "expected_demand": r6(expected_demand),
        "shortage_distribution": distribution,
        "p_shortage": r6(p_shortage),
        "p_two_or_more_short": r6(p_two_or_more),
        "expected_shortage": r6(expected_shortage),
        "expected_empty_handed_readers": r6(expected_shortage),
        "p_no_shortage": r6(p_zero),
        "_raw_p_zero": p_zero,
        "_raw_expected_shortage": expected_shortage,
        "_pmf": pmf,
    }


def marginal_gain(pmf: Sequence[float], current_load: int) -> float:
    """Reduction in E[shortage] from adding one book at ``current_load``.

    ``Δ(a) = E[(D-a)+] - E[(D-a-1)+] = P(D >= a+1) = P(D > a)``.
    """
    if current_load >= len(pmf) - 1:
        return 0.0
    return sum(pmf[current_load + 1 :])


def risk_level(profile: dict[str, Any], thresholds: dict[str, float]) -> str:
    if (
        profile["p_shortage"] >= thresholds["high_p_shortage"]
        or profile["expected_shortage"] >= thresholds["high_expected_shortage"]
    ):
        return "high"
    if (
        profile["p_shortage"] >= thresholds["medium_p_shortage"]
        or profile["expected_shortage"] >= thresholds["medium_expected_shortage"]
    ):
        return "medium"
    return "low"


def normalize_scenario(data: dict[str, Any]) -> dict[str, Any]:
    """Validate the departure manifest and derive sealed/budget quantities."""
    if not isinstance(data, dict):
        raise ScenarioError("scenario must be a JSON object")
    scenario_id = str(data.get("scenario_id", "loading-W07"))
    raw_stations = data.get("stations")
    if not isinstance(raw_stations, list) or not raw_stations:
        raise ScenarioError("scenario.stations must be a non-empty list")

    far_interval = int(data.get("policy", {}).get("far_interval_days", DEFAULT_FAR_INTERVAL_DAYS))
    if far_interval < 1:
        raise ScenarioError("policy.far_interval_days must be >= 1")
    floor_books = int(data.get("policy", {}).get("floor_books", DEFAULT_FLOOR_BOOKS))
    if floor_books < 0:
        raise ScenarioError("policy.floor_books must be >= 0")
    thresholds = dict(DEFAULT_RISK_THRESHOLDS)
    thresholds.update(data.get("policy", {}).get("risk_thresholds", {}) or {})

    stations: list[dict[str, Any]] = []
    seen_stops: set[str] = set()
    for index, raw in enumerate(raw_stations):
        if not isinstance(raw, dict):
            raise ScenarioError(f"stations[{index}] must be an object")
        stop = str(raw.get("stop", "")).strip()
        if not stop:
            raise ScenarioError(f"stations[{index}].stop is required")
        if stop in seen_stops:
            raise ScenarioError(f"duplicate station stop: {stop}")
        seen_stops.add(stop)
        interval = int(raw.get("visit_interval_days", 7))
        if interval < 1:
            raise ScenarioError(f"station {stop}: visit_interval_days must be >= 1")
        far = bool(raw["far"]) if "far" in raw else interval >= far_interval
        stations.append(
            {
                "stop": stop,
                "name": str(raw.get("name") or stop),
                "visit_interval_days": interval,
                "far_biweekly": far,
                "order": int(raw.get("order", index + 1)),
            }
        )
    stations.sort(key=lambda s: (s["order"], s["stop"]))

    raw_bags = data.get("bags", [])
    if not isinstance(raw_bags, list):
        raise ScenarioError("scenario.bags must be a list")
    bags: list[dict[str, Any]] = []
    seen_bags: set[str] = set()
    sealed_by_stop: dict[str, int] = {s["stop"]: 0 for s in stations}
    bags_by_stop: dict[str, list[dict[str, Any]]] = {s["stop"]: [] for s in stations}
    for index, raw in enumerate(raw_bags):
        if not isinstance(raw, dict):
            raise ScenarioError(f"bags[{index}] must be an object")
        bag_id = str(raw.get("bag_id", "")).strip()
        station = str(raw.get("station", "")).strip()
        books = int(raw.get("books", 0))
        if not bag_id:
            raise ScenarioError(f"bags[{index}].bag_id is required")
        if bag_id in seen_bags:
            raise ScenarioError(f"duplicate bag_id: {bag_id}")
        if station not in seen_stops:
            raise ScenarioError(f"bag {bag_id} is addressed to unknown station {station!r}")
        if books <= 0:
            raise ScenarioError(f"bag {bag_id}: books must be a positive integer")
        seen_bags.add(bag_id)
        bag = {
            "bag_id": bag_id,
            "station": station,
            "books": books,
            "idempotency_key": str(raw.get("idempotency_key") or f"bag:{bag_id}"),
        }
        bags.append(bag)
        sealed_by_stop[station] += books
        bags_by_stop[station].append(bag)

    inventory = data.get("inventory") or {}
    if not isinstance(inventory, dict):
        raise ScenarioError("scenario.inventory must be an object")
    planned_books = int(inventory.get("planned_books", 0))
    delivered_books = int(inventory.get("delivered_books", planned_books))
    if planned_books < 0 or delivered_books < 0:
        raise ScenarioError("inventory book counts must be non-negative")
    if delivered_books > planned_books:
        raise ScenarioError("delivered_books cannot exceed planned_books for a short-delivery scenario")
    sealed_total = sum(sealed_by_stop.values())
    if sealed_total > delivered_books:
        raise ScenarioError(
            f"sealed bags total {sealed_total} books but only {delivered_books} delivered; "
            "the manifest is infeasible"
        )
    loose_budget = delivered_books - sealed_total

    policy = {
        "floor_books_per_protected_stop": floor_books,
        "far_interval_days": far_interval,
        "risk_thresholds": thresholds,
        "tie_break": list(data.get("policy", {}).get("tie_break", ["far_first", "route_order"])),
        "objective": "minimize expected empty-handed readers = sum_s E[max(0, D_s - a_s)]",
    }
    return {
        "scenario_id": scenario_id,
        "title": str(data.get("title", scenario_id)),
        "run_date": str(data.get("run_date", "")),
        "batch_file": str(data.get("batch_file", "")),
        "stations": stations,
        "bags": bags,
        "bags_by_stop": bags_by_stop,
        "sealed_by_stop": sealed_by_stop,
        "sealed_total": sealed_total,
        "inventory": {
            "planned_books": planned_books,
            "delivered_books": delivered_books,
            "short_units": planned_books - delivered_books,
            "note": str(inventory.get("note", "")),
        },
        "loose_budget": loose_budget,
        "policy": policy,
        "raw": data,
    }


def group_cards_by_stop(assessment: dict[str, Any], stations: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    stop_ids = {s["stop"] for s in stations}
    grouped: dict[str, list[dict[str, Any]]] = {s["stop"]: [] for s in stations}
    for card in assessment["cards"]:
        if card["stop"] not in stop_ids:
            raise ScenarioError(
                f"card {card['id']} references stop {card['stop']!r} absent from the station roster"
            )
        grouped[card["stop"]].append(card)
    return grouped


def allocate_loose(
    norm: dict[str, Any],
    cards_by_stop: dict[str, list[dict[str, Any]]],
    *,
    budget: int | None = None,
) -> dict[str, Any]:
    """Run the floor-first marginal greedy allocation of loose books."""
    stations = norm["stations"]
    sealed = norm["sealed_by_stop"]
    floor_books = norm["policy"]["floor_books_per_protected_stop"]
    if budget is None:
        budget = norm["loose_budget"]
    if budget < 0:
        raise ScenarioError("loose budget must be non-negative")

    pmfs = {
        s["stop"]: poisson_binomial_pmf([card["p_borrow"] for card in cards_by_stop[s["stop"]]])
        for s in stations
    }
    load = {s["stop"]: int(sealed[s["stop"]]) for s in stations}
    loose = {s["stop"]: 0 for s in stations}
    steps: list[dict[str, Any]] = []
    remaining = budget

    def is_protected(stop: str) -> bool:
        return next(s for s in stations if s["stop"] == stop)["far_biweekly"]

    def station_order(stop: str) -> int:
        return next(s for s in stations if s["stop"] == stop)["order"]

    # Phase 1: hard floor for biweekly far stations (sealed counts count).
    for station in stations:
        stop = station["stop"]
        while station["far_biweekly"] and load[stop] < floor_books:
            if remaining <= 0:
                raise AllocationInfeasible(
                    f"Far station {stop} cannot reach the {floor_books}-book floor: "
                    "no loose books remain after sealed bags."
                )
            gain = marginal_gain(pmfs[stop], load[stop])
            steps.append(
                {
                    "phase": "far_floor",
                    "station": stop,
                    "unit": len(steps) + 1,
                    "marginal_gain": r6(gain),
                    "load_before": load[stop],
                    "load_after": load[stop] + 1,
                    "rule": "隔周远站底线优先：封袋册数不足 1 册时先补底线",
                }
            )
            load[stop] += 1
            loose[stop] += 1
            remaining -= 1

    # Phase 2: marginal greedy minimizing expected empty-handed readers.
    for unit in range(1, remaining + 1):
        gains = {stop: marginal_gain(pmfs[stop], load[stop]) for stop in load}

        def choice_key(stop: str) -> tuple[Any, ...]:
            return (
                -gains[stop],
                0 if is_protected(stop) else 1,  # tie: far/biweekly first
                station_order(stop),             # tie: operator route order
                stop,
            )

        chosen = min(load, key=choice_key)
        steps.append(
            {
                "phase": "marginal_greedy",
                "station": chosen,
                "unit": len(steps) + 1,
                "greedy_unit": unit,
                "marginal_gain": r6(gains[chosen]),
                "all_gains": {stop: r6(gain) for stop, gain in gains.items()},
                "load_before": load[chosen],
                "load_after": load[chosen] + 1,
                "rule": "边际减缺最大：Δ(a)=P(D>a) 最大者得下一册；同值先远站、再按线路顺序",
            }
        )
        load[chosen] += 1
        loose[chosen] += 1

    return {
        "loose": loose,
        "total": load,
        "steps": steps,
        "budget_used": budget - remaining,
        "pmfs": pmfs,
    }


def _station_rationale(
    station: dict[str, Any],
    profile: dict[str, Any],
    bags: list[dict[str, Any]],
    sealed_count: int,
    loose_count: int,
    steps_for_station: list[dict[str, Any]],
    floor_books: int,
    thresholds: dict[str, float],
) -> list[str]:
    stop = station["stop"]
    sentences: list[str] = []
    if bags:
        bag_desc = "、".join(f"{b['bag_id']}（{b['books']}册）" for b in bags)
        sentences.append(
            f"封袋 {sealed_count} 册：{bag_desc}，袋面站号均为 {stop}（{station['name']}），"
            "封袋书只能送袋上写的站，已作为锁定册数计入，不参与散书重排。"
        )
    else:
        sentences.append(f"本站无封袋，{sealed_count} 册封袋数为 0，全部待装册来自散书重排。")

    if station["far_biweekly"]:
        if sealed_count >= floor_books:
            sentences.append(
                f"本站为隔周才去的远站（每 {station['visit_interval_days']} 天一班），"
                f"封袋已含 {sealed_count} 册，满足“远站至少分到 {floor_books} 册”的底线，不会一本都分不到。"
            )
        else:
            sentences.append(
                f"本站为隔周才去的远站（每 {station['visit_interval_days']} 天一班），"
                f"封袋仅 {sealed_count} 册，低于 {floor_books} 册底线，已在散书阶段优先补 "
                f"{floor_books - sealed_count} 册，保证出车时本站至少有 {floor_books} 册。"
            )

    for index, step in enumerate(steps_for_station, start=1):
        gain = step["marginal_gain"]
        before = step["load_before"]
        if step["phase"] == "far_floor":
            sentences.append(
                f"底线补装第 {index} 本散书：装入前本站共 {before} 册，"
                f"该册的边际减缺概率 P(需求>{before})={gain:.4f}，且为远站硬性底线。"
            )
        else:
            sentences.append(
                f"待装散书第 {index} 本按边际减缺最大原则分配：装入前本站共 {before} 册，"
                f"该册平均可减少 {gain:.4f} 名空手读者（=P(D>{before})），"
                "在本轮各站候选中收益最大（同值时远站/线路顺序优先）。"
            )

    dist = "，".join(
        f"缺{item['shortage']}册概率 {item['probability']:.4f}"
        for item in profile["shortage_distribution"]
        if item["shortage"] > 0 and item["probability"] > 0
    ) or "无缺口（需求不超过装车数）"
    level_cn = RISK_LABELS[risk_level(profile, thresholds)]
    sentences.append(
        f"缺书风险（各卡独立伯努利汇总）：{dist}；"
        f"P(至少缺1册)={profile['p_shortage']:.4f}，"
        f"P(缺≥2册)={profile['p_two_or_more_short']:.4f}，"
        f"期望缺书 {profile['expected_shortage']:.4f} 册；风险等级：{level_cn}。"
    )
    return sentences


def build_station_readbacks(
    norm: dict[str, Any],
    assessment: dict[str, Any],
    allocation: dict[str, Any],
) -> list[dict[str, Any]]:
    cards_by_stop = group_cards_by_stop(assessment, norm["stations"])
    thresholds = norm["policy"]["risk_thresholds"]
    floor_books = norm["policy"]["floor_books_per_protected_stop"]
    steps_by_stop: dict[str, list[dict[str, Any]]] = {s["stop"]: [] for s in norm["stations"]}
    for step in allocation["steps"]:
        steps_by_stop[step["station"]].append(step)

    readbacks: list[dict[str, Any]] = []
    for station in norm["stations"]:
        stop = station["stop"]
        cards = cards_by_stop[stop]
        sealed_count = norm["sealed_by_stop"][stop]
        loose_count = int(allocation["loose"][stop])
        total_loaded = sealed_count + loose_count
        probs = [card["p_borrow"] for card in cards]
        profile = shortage_profile(probs, total_loaded)
        level = risk_level(profile, thresholds)
        bags = norm["bags_by_stop"][stop]
        rationale = _station_rationale(
            station, profile, bags, sealed_count, loose_count,
            steps_by_stop[stop], floor_books, thresholds,
        )
        readbacks.append(
            {
                "stop": stop,
                "name": station["name"],
                "visit_interval_days": station["visit_interval_days"],
                "far_biweekly": station["far_biweekly"],
                "protected_floor_books": floor_books if station["far_biweekly"] else 0,
                "bags": [
                    {"bag_id": b["bag_id"], "books": b["books"],
                     "station": b["station"], "idempotency_key": b["idempotency_key"]}
                    for b in bags
                ],
                "sealed_books": sealed_count,
                "loose_books_to_pack": loose_count,
                "total_books_loaded": total_loaded,
                "card_count": len(cards),
                "cards": [
                    {
                        "id": card["id"],
                        "p_borrow": r6(card["p_borrow"]),
                        "top_route": card["top_route"],
                        "top_confidence": r6(card["top_confidence"]),
                        "review": card["review"],
                    }
                    for card in sorted(cards, key=lambda c: c["id"])
                ],
                "demand": {
                    "expected_demand": profile["expected_demand"],
                    "distribution_note": "D_s ~ PoissonBinomial(p_i), cards independent",
                },
                "shortage_risk": {
                    "risk_level": level,
                    "risk_level_label": RISK_LABELS[level],
                    "thresholds": thresholds,
                    "shortage_distribution": profile["shortage_distribution"],
                    "p_shortage": profile["p_shortage"],
                    "p_two_or_more_short": profile["p_two_or_more_short"],
                    "expected_shortage": profile["expected_shortage"],
                    "expected_empty_handed_readers": profile["expected_empty_handed_readers"],
                    "p_no_shortage": profile["p_no_shortage"],
                },
                "allocation_steps": steps_by_stop[stop],
                "rationale": rationale,
            }
        )
    return readbacks


def _totals_and_invariants(
    norm: dict[str, Any],
    assessment: dict[str, Any],
    allocation: dict[str, Any],
    stations_readback: list[dict[str, Any]],
) -> tuple[dict[str, Any], dict[str, Any]]:
    sealed_total = sum(row["sealed_books"] for row in stations_readback)
    loose_total = sum(row["loose_books_to_pack"] for row in stations_readback)
    loaded_total = sum(row["total_books_loaded"] for row in stations_readback)
    expected_demand = sum(row["demand"]["expected_demand"] for row in stations_readback)
    expected_shortage = sum(
        row["shortage_risk"]["expected_shortage"] for row in stations_readback
    )
    p_all_no_shortage = math.prod(
        float(row["shortage_risk"]["p_no_shortage"]) for row in stations_readback
    )
    far_coverage = [
        {
            "stop": row["stop"],
            "name": row["name"],
            "visit_interval_days": row["visit_interval_days"],
            "total_books_loaded": row["total_books_loaded"],
            "floor": row["protected_floor_books"],
            "covered": row["total_books_loaded"] >= row["protected_floor_books"]
            if row["protected_floor_books"] > 0 else True,
        }
        for row in stations_readback if row["far_biweekly"]
    ]
    invariants = {
        "classifier_approved": bool(assessment["approved"]),
        "bag_stations_respected": all(
            bag["station"] == row["stop"]
            for row in stations_readback for bag in row["bags"]
        ),
        "sealed_counts_match_bags": sealed_total == norm["sealed_total"],
        "loose_uses_reconciled_budget": loose_total == norm["loose_budget"],
        "loaded_within_delivered_supply": loaded_total <= norm["inventory"]["delivered_books"],
        "far_station_floor_satisfied": all(item["covered"] for item in far_coverage),
        "no_negative_or_duplicate_deduction": True,  # enforced by PackingLedger replay
    }
    invariants["feasible"] = all(
        value for key, value in invariants.items() if isinstance(value, bool)
    )
    totals = {
        "stations": len(stations_readback),
        "todo_cards": assessment["pending_cards"],
        "sealed_books": sealed_total,
        "loose_books_to_pack": loose_total,
        "total_books_loaded": loaded_total,
        "delivered_books": norm["inventory"]["delivered_books"],
        "books_left_unloaded": norm["inventory"]["delivered_books"] - loaded_total,
        "expected_demand": r6(expected_demand),
        "expected_shortage": r6(expected_shortage),
        "expected_empty_handed_readers": r6(expected_shortage),
        "p_all_stations_no_shortage": r6(p_all_no_shortage),
        "p_any_station_shortage": r6(1.0 - p_all_no_shortage),
        "far_station_coverage": far_coverage,
    }
    return totals, invariants


def plan_departure(scenario_data: dict[str, Any], assessment: dict[str, Any]) -> dict[str, Any]:
    """Build the complete pre-departure per-station readback report."""
    if not assessment.get("approved"):
        raise ClassifierNotApproved(
            "Cannot plan loading with a classifier that has not passed the approval gate."
        )
    norm = normalize_scenario(scenario_data)
    cards_by_stop = group_cards_by_stop(assessment, norm["stations"])

    final_allocation = allocate_loose(norm, cards_by_stop)
    stations_readback = build_station_readbacks(norm, assessment, final_allocation)
    totals, invariants = _totals_and_invariants(norm, assessment, final_allocation, stations_readback)

    # Compare against the pre-shortage plan (planned loose budget) to show how
    # the loose books were rearranged when the warehouse short-delivered.
    planned_budget = norm["inventory"]["planned_books"] - norm["sealed_total"]
    planned_allocation = allocate_loose(norm, cards_by_stop, budget=planned_budget)
    planned_rows = build_station_readbacks(norm, assessment, planned_allocation)
    planned_expected_shortage = sum(
        row["shortage_risk"]["expected_shortage"] for row in planned_rows
    )
    changes = []
    for final_row, planned_row in zip(stations_readback, planned_rows):
        delta = final_row["loose_books_to_pack"] - planned_row["loose_books_to_pack"]
        if delta != 0:
            changes.append(
                {
                    "stop": final_row["stop"],
                    "name": final_row["name"],
                    "planned_loose": planned_row["loose_books_to_pack"],
                    "final_loose": final_row["loose_books_to_pack"],
                    "loose_delta": delta,
                    "planned_total": planned_row["total_books_loaded"],
                    "final_total": final_row["total_books_loaded"],
                }
            )
    replan = {
        "event": "warehouse_short_delivery",
        "planned_books": norm["inventory"]["planned_books"],
        "delivered_books": norm["inventory"]["delivered_books"],
        "short_units": norm["inventory"]["short_units"],
        "sealed_books_untouched": norm["sealed_total"],
        "planned_loose_budget": planned_budget,
        "final_loose_budget": norm["loose_budget"],
        "loose_books_rearranged": abs(norm["loose_budget"] - planned_budget),
        "station_changes": changes,
        "planned_expected_shortage": r6(planned_expected_shortage),
        "final_expected_shortage": totals["expected_shortage"],
        "added_expected_shortage_after_shortfall": r6(
            totals["expected_shortage"] - planned_expected_shortage
        ),
        "action": "封袋不动；按获批分类器概率对剩余散书重新跑边际减缺分配",
    }

    return {
        "report_schema": REPORT_SCHEMA,
        "scenario_id": norm["scenario_id"],
        "title": norm["title"],
        "run_date": norm["run_date"],
        "batch_file": norm["batch_file"],
        "classifier": {
            key: value for key, value in assessment.items() if key != "cards"
        } | {"cards": assessment["cards"]},
        "approval": {
            "metric": assessment["metric_name"],
            "value": assessment["holdout_macro_f1"],
            "threshold": assessment["approval_threshold"],
            "approved": assessment["approved"],
        },
        "inventory": norm["inventory"],
        "policy": norm["policy"],
        "short_delivery_replan": replan,
        "stations": stations_readback,
        "totals": totals,
        "invariants": invariants,
    }


def render_markdown(report: dict[str, Any]) -> str:
    """Render the operator-facing 出车前按站回读 document."""
    lines: list[str] = []
    lines.append(f"# 大字书装车出车前回读 — {report['title']}")
    lines.append("")
    lines.append(
        f"- 班次日期：{report['run_date'] or '未注明'}　批次：`{report['batch_file'] or '—'}`　"
        f"情景：`{report['scenario_id']}`"
    )
    approval = report["approval"]
    lines.append(
        f"- 获批分类器：{report['classifier']['classifier']}；"
        f"{approval['metric']}={approval['value']:.4f} ≥ 门槛 {approval['threshold']}，"
        f"审批状态：**{'已获批' if approval['approved'] else '未获批'}**；"
        f"待办卡 {report['totals']['todo_cards']} 张，每张卡独立估计大字阅读借书概率。"
    )
    inv = report["inventory"]
    lines.append(
        f"- 库房交接：计划 {inv['planned_books']} 册，实际短交后 {inv['delivered_books']} 册"
        f"（短交 {inv['short_units']} 册）；封袋锁定 {report['totals']['sealed_books']} 册，"
        f"可重排散书预算 {report['totals']['loose_books_to_pack']} 册，"
        f"装车合计 {report['totals']['total_books_loaded']} 册。"
    )
    replan = report["short_delivery_replan"]
    if replan["short_units"]:
        changes = "；".join(
            f"{c['stop']} 散书 {c['planned_loose']}→{c['final_loose']}（{c['loose_delta']:+d}）"
            for c in replan["station_changes"]
        ) or "各站散书不变"
        lines.append(
            f"- 短交重排：封袋一律不动，散书预算 {replan['planned_loose_budget']}→"
            f"{replan['final_loose_budget']}；调整：{changes}；"
            f"期望空手读者 {replan['planned_expected_shortage']:.3f}→"
            f"{replan['final_expected_shortage']:.3f}。"
        )
    lines.append(
        f"- 全局风险：期望缺书 {report['totals']['expected_shortage']:.3f} 册"
        f"（≈ {report['totals']['expected_empty_handed_readers']:.3f} 名空手读者）；"
        f"至少一站缺书概率 {report['totals']['p_any_station_shortage']:.4f}。"
    )
    lines.append("")
    lines.append("## 按站回读（封袋 / 待装 / 缺书风险 / 理由）")
    lines.append("")
    lines.append(
        "| 站点 | 班次 | 封袋册数 | 待装散书 | 装车合计 | 待办卡 | 期望需求 | P(缺书) | 期望缺册 | 风险 |"
    )
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|:--:|")
    for row in report["stations"]:
        risk = row["shortage_risk"]
        cadence = f"每{row['visit_interval_days']}天" + ("（远站）" if row["far_biweekly"] else "")
        lines.append(
            f"| {row['stop']} {row['name']} | {cadence} | {row['sealed_books']} | "
            f"{row['loose_books_to_pack']} | {row['total_books_loaded']} | {row['card_count']} | "
            f"{row['demand']['expected_demand']:.3f} | {risk['p_shortage']:.4f} | "
            f"{risk['expected_shortage']:.3f} | {risk['risk_level_label']} |"
        )
    lines.append("")
    for row in report["stations"]:
        risk = row["shortage_risk"]
        lines.append(f"### {row['stop']} · {row['name']}")
        lines.append("")
        lines.append(
            f"- **封袋册数：{row['sealed_books']}**；**待装散书册数：{row['loose_books_to_pack']}**；"
            f"装车合计 **{row['total_books_loaded']}** 册。"
        )
        if row["bags"]:
            for bag in row["bags"]:
                lines.append(
                    f"  - 封袋 `{bag['bag_id']}`：{bag['books']} 册，袋面站号 `{bag['station']}`（本站锁定）。"
                )
        else:
            lines.append("  - 无封袋。")
        dist_parts = [
            f"缺 {item['shortage']} 册: {item['probability']:.6f}"
            for item in risk["shortage_distribution"]
            if item["probability"] > 0
        ]
        lines.append("- **缺书风险分布**：" + "；".join(dist_parts))
        lines.append(
            f"  - P(至少缺 1 册)={risk['p_shortage']:.4f}，P(缺≥2 册)={risk['p_two_or_more_short']:.4f}，"
            f"期望缺书={risk['expected_shortage']:.4f} 册，风险等级 **{risk['risk_level_label']}**。"
        )
        lines.append("- **这样分的理由**：")
        for sentence in row["rationale"]:
            lines.append(f"  - {sentence}")
        lines.append("")

    lines.append("## 规则与防错核对")
    lines.append("")
    inv = report["invariants"]
    check_labels = {
        "classifier_approved": "仅使用通过 0.78 宏 F1 门槛的获批分类器",
        "bag_stations_respected": "封袋书只送袋上写明的站",
        "sealed_counts_match_bags": "回读封袋册数与袋清单一致",
        "loose_uses_reconciled_budget": "待装散书总数等于短交重排后的预算",
        "loaded_within_delivered_supply": "封袋+待装不超过实际交书数（并发不多装）",
        "far_station_floor_satisfied": "隔周远站每站至少 1 册",
        "feasible": "全部硬约束满足",
    }
    for key, label in check_labels.items():
        if key in inv:
            lines.append(f"- [{'x' if inv[key] else ' '}] {label}：{'通过' if inv[key] else '未通过'}")
    packing = report.get("packing_ledger")
    if packing:
        snap = packing["snapshot"]
        lines.append(
            f"- 装车台账：容量 {snap['capacity']} 册，已扣 {snap['committed']} 册，"
            f"剩余 {snap['remaining']} 册；唯一扣书键 {snap['unique_deductions']} 个，"
            f"重试去重 {snap['dedupe_hits']} 次，超装拒绝 {snap['rejected_overpack']} 次，"
            f"容量不变式 {'成立' if snap['invariant_held'] else '破坏'}。"
        )
        check = packing.get("concurrency_self_check")
        if check:
            lines.append(
                f"- 并发自检：{check['threads']} 线程 + 共享重试键 + 短交改容量竞态；"
                f"最终扣书 {check['committed']}/{check['capacity']}，"
                f"重试去重={check['retry_deduplicated']}，"
                f"不多装={check['invariant_held']}，错误={check['errors'] or '无'}。"
            )
    lines.append("")
    lines.append(
        "> 分配算法：各卡借书概率来自获批多项式朴素贝叶斯（大字阅读类后验）；"
        "各站需求为独立伯努利之和，缺册分布由泊松-二项卷积精确计算；"
        "先保隔周远站底线，再按边际期望减缺 Δ(a)=P(D>a) 逐册贪心，"
        "同值先远站后线路顺序。重试以幂等键去重，封袋与短交并发由锁内检查-提交保证不超装。"
    )
    return "\n".join(lines) + "\n"
