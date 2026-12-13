import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from ml_training.calibration.temperature_scaling import compute_brier_score, compute_ece


def compute_closed_set_metrics(
    y_true: np.ndarray,
    probs: np.ndarray,
    class_names: list[str] | None = None,
) -> dict:
    y_pred = np.argmax(probs, axis=1)
    present_labels = sorted(set(np.asarray(y_true, dtype=int).tolist()))
    label_indices = list(range(len(class_names))) if class_names is not None else None
    report = classification_report(
        y_true,
        y_pred,
        labels=label_indices,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_precision": float(
            precision_score(y_true, y_pred, labels=present_labels, average="macro", zero_division=0)
        ),
        "macro_recall": float(
            recall_score(y_true, y_pred, labels=present_labels, average="macro", zero_division=0)
        ),
        "macro_f1": float(
            f1_score(y_true, y_pred, labels=present_labels, average="macro", zero_division=0)
        ),
        "ece": compute_ece(probs, y_true),
        "brier_score": compute_brier_score(probs, y_true),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=label_indices).tolist(),
        "per_class": report,
    }


def compute_ood_metrics(
    known_scores: np.ndarray,
    unknown_scores: np.ndarray,
) -> dict:
    """
    Evaluate OOD separation where HIGHER score indicates KNOWN (in-distribution).
    """
    y_ood = np.concatenate(
        [np.ones(len(known_scores), dtype=np.int32), np.zeros(len(unknown_scores), dtype=np.int32)]
    )
    scores = np.concatenate([known_scores, unknown_scores])

    auroc = float(roc_auc_score(y_ood, scores))
    aupr = float(average_precision_score(y_ood, scores))

    # FPR on unknowns at 95% TPR on known samples
    fpr, tpr, _ = roc_curve(y_ood, scores)
    idx = np.searchsorted(tpr, 0.95, side="left")
    idx = min(idx, len(fpr) - 1)
    fpr_at_95 = float(fpr[idx])

    return {
        "auroc": auroc,
        "aupr": aupr,
        "fpr_at_95_tpr": fpr_at_95,
    }


def compute_selective_and_safety_metrics(
    y_true_known: np.ndarray,
    probs_known: np.ndarray,
    accepted_known_mask: np.ndarray,
    accepted_unknown_mask: np.ndarray | None = None,
    class_to_group_idx: np.ndarray | None = None,
    cost_matrix: np.ndarray | None = None,
) -> dict:
    y_pred = np.argmax(probs_known, axis=1)
    n_known = len(y_true_known)
    n_accepted = int(np.sum(accepted_known_mask))
    coverage = float(n_accepted / max(n_known, 1))

    if n_accepted > 0:
        selective_acc = float(
            np.mean(y_pred[accepted_known_mask] == y_true_known[accepted_known_mask])
        )
    else:
        selective_acc = 0.0

    far_unknown = None
    if accepted_unknown_mask is not None and len(accepted_unknown_mask) > 0:
        far_unknown = float(np.mean(accepted_unknown_mask))

    hwac = None
    if (
        class_to_group_idx is not None
        and cost_matrix is not None
        and n_known > 0
    ):
        total_cost = 0.0
        for idx in np.where(accepted_known_mask)[0]:
            true_g = class_to_group_idx[y_true_known[idx]]
            pred_g = class_to_group_idx[y_pred[idx]]
            total_cost += float(cost_matrix[true_g, pred_g])
        hwac = float(total_cost / n_known)

    return {
        "prediction_coverage": coverage,
        "selective_accuracy": selective_acc,
        "false_acceptance_rate_unknown": far_unknown,
        "hazard_weighted_accepted_cost": hwac,
    }


def compute_risk_coverage_curve(
    y_true_known: np.ndarray,
    probs_known: np.ndarray,
    confidence_or_reliability: np.ndarray,
    steps: int = 20,
) -> list[dict]:
    order = np.argsort(-confidence_or_reliability)
    y_pred = np.argmax(probs_known, axis=1)
    correct = (y_pred == y_true_known).astype(np.float64)[order]
    n = len(correct)

    points = []
    for k in np.linspace(max(1, int(0.1 * n)), n, steps, dtype=int):
        cov = float(k / n)
        risk = float(1.0 - np.mean(correct[:k]))
        points.append({"coverage": cov, "selective_risk": risk, "selective_accuracy": 1.0 - risk})
    return points
