"""Handoff criterion for 流动图书车站点便笺分流."""


RULE = {"metric": 'holdout_macro_f1', "operator": '>=', "threshold": 0.78,
        "success_action": 'release_mobile_library_slip_inbox', "fallback_action": 'review_mobile_library_label_examples'}


def handoff(result):
    value = result["metrics"][RULE["metric"]]
    eligible = value >= RULE["threshold"]
    return {
        **RULE, "observed": value, "eligible": eligible,
        "action": RULE["success_action"] if eligible else RULE["fallback_action"],
        "review_ids": [row["id"] for row in result["records"] if row["review"]],
    }
