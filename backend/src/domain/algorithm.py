"""Learn inbox assignments from pre-counted categories of route-slip words."""
import numpy as np
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB

from src.domain.numeric import matrix, number


FEATURES = ("schedule_tally", "venue_tally", "return_tally", "barcode_tally",
            "large_print_tally", "audio_tally")
INBOXES = ("schedule-change", "return-handoff", "accessible-reading")
UNLABELED = "pending"
HOLDOUT_SEED = 1947


def evaluate(rows, params):
    ordered = sorted(rows, key=lambda row: row["id"])
    features = matrix(ordered, FEATURES)
    if np.any(features.sum(axis=1) == 0):
        raise ValueError("Each slip needs at least one of the six recognized cue counts.")
    labels = np.array([row["labeled_route"] for row in ordered])
    if set(labels) - set((*INBOXES, UNLABELED)):
        raise ValueError("Use schedule-change, return-handoff, accessible-reading or pending.")
    labeled = np.flatnonzero(labels != UNLABELED)
    if any(np.sum(labels[labeled] == inbox) < 8 for inbox in INBOXES):
        raise ValueError("Supply at least 8 verified slips per inbox for holdout validation.")
    pending = np.flatnonzero(labels == UNLABELED)
    if len(pending) == 0:
        raise ValueError("Supply at least one pending slip for the dispatch inbox.")
    train, holdout = train_test_split(labeled, test_size=0.25, stratify=labels[labeled],
                                     random_state=HOLDOUT_SEED)
    validation = MultinomialNB(alpha=1.0).fit(features[train], labels[train])
    score = f1_score(labels[holdout], validation.predict(features[holdout]), labels=INBOXES, average="macro")
    model = MultinomialNB(alpha=1.0).fit(features[labeled], labels[labeled])
    probabilities = model.predict_proba(features[pending])
    records = []
    for index, posterior in zip(pending, probabilities):
        row = ordered[index]
        top = int(np.argmax(posterior))
        ranked = np.argsort(-posterior, kind="stable")
        confidence = number(posterior[top])
        dominant = int(np.argmax(features[index] * (model.feature_log_prob_[top] - model.feature_log_prob_[ranked[1]])))
        records.append({
            "id": row["id"], "stop": row["stop"], "minutes_to_service": row["service_minutes"],
            "suggested_inbox": str(model.classes_[top]), "confidence": confidence,
            "alternate_inbox": str(model.classes_[ranked[1]]), "routing_cue": FEATURES[dominant],
            "review": bool(posterior[top] < params.review_confidence),
        })
    return {
        "metrics": {"holdout_macro_f1": number(score), "pending_slips": len(records)},
        "diagnostics": {"holdout_seed": HOLDOUT_SEED, "verified_slips": len(labeled),
                        "holdout_slips": len(holdout), "smoothing": 1.0,
                        "review_confidence": params.review_confidence},
        "records": records,
    }
