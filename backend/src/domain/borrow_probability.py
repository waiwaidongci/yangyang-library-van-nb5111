"""Approved classifier -> per-card large-print borrowing probabilities.

The W07 workflow approves the polynomial Naive Bayes classifier only when its
stratified holdout macro-F1 reaches the handoff threshold (``decision.RULE``,
0.78).  The approved model is then refit on every verified note, exactly as in
``src.domain.algorithm.evaluate``.

For every pending todo card we read the posterior probability of the
``accessible-reading`` inbox (大字阅读服务).  Under the operational rule
"一张大字阅读便笺兑一册" (one large-print reading slip redeems one
large-print book), this posterior is the card's independent probability of
creating one book demand at its stop.
"""
from __future__ import annotations

from typing import Any, Sequence

import numpy as np
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB

from src.domain.algorithm import FEATURES, HOLDOUT_SEED, INBOXES, UNLABELED
from src.domain.contract import Parameters
from src.domain.decision import RULE

LARGE_PRINT_INBOX = "accessible-reading"
CLASSIFIER_METHOD = "多项式朴素贝叶斯（加一平滑）"


class ClassifierNotApproved(RuntimeError):
    """The classifier did not pass the approval gate."""


def _as_parameters(parameters: Parameters | None) -> Parameters:
    return parameters if parameters is not None else Parameters()


def assess_borrow_probabilities(
    rows: Sequence[dict[str, Any]],
    parameters: Parameters | None = None,
    *,
    require_approved: bool = True,
) -> dict[str, Any]:
    """Fit the approved NB and return one borrowing probability per todo card.

    The training/validation sequence is kept identical to
    :func:`src.domain.algorithm.evaluate` so the loading plan consumes the same
    classifier the review gate approved.
    """
    params = _as_parameters(parameters)
    ordered = sorted(rows, key=lambda row: row["id"])
    features = np.asarray([[row[field] for field in FEATURES] for row in ordered], dtype=float)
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

    train, holdout = train_test_split(
        labeled, test_size=0.25, stratify=labels[labeled], random_state=HOLDOUT_SEED
    )
    validation = MultinomialNB(alpha=1.0).fit(features[train], labels[train])
    holdout_f1 = float(
        f1_score(labels[holdout], validation.predict(features[holdout]), labels=INBOXES, average="macro")
    )
    approved = holdout_f1 >= RULE["threshold"]

    model = MultinomialNB(alpha=1.0).fit(features[labeled], labels[labeled])
    probabilities = model.predict_proba(features[pending])
    classes = [str(cls) for cls in model.classes_]
    large_index = classes.index(LARGE_PRINT_INBOX)

    cards: list[dict[str, Any]] = []
    for position, row_index in enumerate(pending):
        row = ordered[int(row_index)]
        posterior = {
            inbox: float(probabilities[position, classes.index(inbox)]) for inbox in INBOXES
        }
        ranked = sorted(INBOXES, key=lambda inbox: posterior[inbox], reverse=True)
        top_route = ranked[0]
        top_confidence = posterior[top_route]
        cards.append(
            {
                "id": row["id"],
                "stop": row["stop"],
                "minutes_to_service": int(row["service_minutes"]),
                # Independent Bernoulli probability that this card redeems a
                # large-print book.  Full precision is used by the planner.
                "p_borrow": float(probabilities[position, large_index]),
                "route_probabilities": posterior,
                "top_route": top_route,
                "top_confidence": top_confidence,
                "review": bool(top_confidence < params.review_confidence),
            }
        )

    assessment = {
        "classifier": CLASSIFIER_METHOD,
        "metric_name": RULE["metric"],
        "holdout_macro_f1": round(holdout_f1, 6),
        "approval_threshold": RULE["threshold"],
        "approved": bool(approved),
        "holdout_seed": HOLDOUT_SEED,
        "smoothing": 1.0,
        "review_confidence": params.review_confidence,
        "verified_slips": int(len(labeled)),
        "holdout_slips": int(len(holdout)),
        "pending_cards": int(len(cards)),
        "large_print_inbox": LARGE_PRINT_INBOX,
        "cards": cards,
    }
    if require_approved and not approved:
        raise ClassifierNotApproved(
            f"Classifier {RULE['metric']}={holdout_f1:.4f} below approval threshold "
            f"{RULE['threshold']}; refuse to load books on an unapproved classifier."
        )
    return assessment
