"""Use review capacity across stops before assigning a stop a second callback."""
from collections import Counter, defaultdict


def plan(records, capacity):
    inbox_totals = Counter()
    by_stop = defaultdict(list)
    for row in records:
        if row["review"]:
            by_stop[row["stop"]].append(row)
        else:
            inbox_totals[row["suggested_inbox"]] += 1
    priority = lambda row: (row["minutes_to_service"], row["confidence"], row["id"])
    for group in by_stop.values():
        group.sort(key=priority)
    # Sort by one's position in the stop queue first, then by the approach of the next service.
    pending = sorted((index, priority(row), row) for group in by_stop.values()
                     for index, row in enumerate(group))
    items = [row for _, _, row in pending[:capacity]]
    assigned_by_stop = Counter(row["stop"] for row in items)
    return {
        "capacity_unit": "callback",
        "items": items,
        "direct_inbox_counts": dict(sorted(inbox_totals.items())),
        "waiting_callbacks": len(pending) - len(items),
        "assigned_by_stop": dict(sorted(assigned_by_stop.items())),
    }
