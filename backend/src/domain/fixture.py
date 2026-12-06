"""Synthetic count sheets for six stops and three service inboxes."""
import numpy as np


CUES = ("schedule_tally", "venue_tally", "return_tally", "barcode_tally", "large_print_tally", "audio_tally")
INBOXES = ("schedule-change", "return-handoff", "accessible-reading")


def sample_rows():
    rng = np.random.default_rng(4682)
    rows = []
    for index in range(180):
        source = index % 3
        pending = index >= 144
        mixed_inbox = (source + 1) % len(INBOXES)
        if pending and index % 4 < 2:
            counts = [int(feature // 2 in {source, mixed_inbox}) * 4 for feature in range(len(CUES))]
        else:
            counts = [int(rng.integers(3, 9) if feature // 2 == source else rng.integers(0, 3))
                      for feature in range(len(CUES))]
        rows.append({
            "id": f"van-{index + 1:03d}", "stop": f"loop-{1 + (index // 3) % 6}",
            "service_minutes": int(rng.integers(15, 1200)),
            "labeled_route": "pending" if pending else INBOXES[source],
            **dict(zip(CUES, counts, strict=True)),
        })
    return rows
