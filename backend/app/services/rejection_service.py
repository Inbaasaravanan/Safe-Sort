import numpy as np

from app.ml.decision_engine import make_decision


def evaluate_rejection_policy(
    calibrated_probs: np.ndarray,
    predicted_class_idx: int,
    class_names: list[str],
    class_to_waste_group: dict[str, str],
    energy_score: float,
    s_e_score: float,
    predictive_entropy: float,
    mutual_information: float,
    ood_params: dict | None,
    feature_similarity: float | None = None,
    mahalanobis_distance: float | None = None,
    image_quality: dict | None = None,
    use_calibrated_thresholds: bool = False,
    calibrated_overrides: dict | None = None,
    localization_uncertain: bool = False,
    allow_low_quality_decision: bool = False,
    c_rej: float | None = 2.0,
    cost_matrix: list[list[float]] | np.ndarray | None = None,
) -> dict:
    """Apply SAFE-SORT multi-signal intelligent rejection policy."""
    return make_decision(
        calibrated_probs=calibrated_probs,
        predicted_class_idx=predicted_class_idx,
        class_names=class_names,
        class_to_waste_group=class_to_waste_group,
        energy_score=energy_score,
        s_e_score=s_e_score,
        predictive_entropy=predictive_entropy,
        mutual_information=mutual_information,
        ood_params=ood_params or {},
        c_rej=c_rej,
        feature_similarity=feature_similarity,
        mahalanobis_distance=mahalanobis_distance,
        image_quality=image_quality,
        use_calibrated_thresholds=use_calibrated_thresholds,
        calibrated_overrides=calibrated_overrides,
        localization_uncertain=localization_uncertain,
        allow_low_quality_decision=allow_low_quality_decision,
        cost_matrix=cost_matrix,
    )
