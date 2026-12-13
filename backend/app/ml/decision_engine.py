import numpy as np

# Project-defined biomedical waste stream order and illustrative misrouting cost matrix.
# Note: This risk matrix is a configurable project safety policy, NOT an official WHO mandate.
WASTE_GROUPS = [
    "Infectious",
    "Sharps",
    "Pharmaceutical",
    "Radioactive",
    "General",
]

CALIBRATED_V2_DEFAULTS = {
    "accept_confidence_min": 0.68,
    "min_top2_margin": 0.14,
    "max_acceptable_mi": 0.125,
    "c_rej": 2.0,
    "tau_knn": 0.519313,
    "tau_knn_hard": 0.425,
    "tau_ood_familiarity": -1.695244,
    "tau_ood_familiarity_hard": -2.15,
    "tau_reliability_v2": -1.794287,
    "s_e_threshold": 1.237407,
}

DEFAULT_COST_MATRIX = np.array(
    [
        [0.0, 3.0, 4.0, 5.0, 8.0],   # True: Infectious
        [8.0, 0.0, 8.0, 8.0, 10.0],  # True: Sharps
        [3.0, 3.0, 0.0, 4.0, 6.0],   # True: Pharmaceutical
        [10.0, 10.0, 10.0, 0.0, 10.0],  # True: Radioactive
        [1.0, 1.0, 1.0, 1.0, 0.0],   # True: General
    ],
    dtype=np.float64,
)


def _extract_top_k(
    calibrated_probs: np.ndarray,
    class_names: list[str],
    class_to_waste_group: dict[str, str],
    k: int = 3,
) -> tuple[list[dict], float]:
    n_classes = len(calibrated_probs)
    top_k = min(k, n_classes)
    order = np.argsort(-calibrated_probs)[:top_k]
    top_list = []
    for idx in order:
        cls_name = class_names[int(idx)]
        top_list.append(
            {
                "class_name": cls_name,
                "waste_group": class_to_waste_group.get(cls_name, "General"),
                "probability": float(calibrated_probs[int(idx)]),
            }
        )
    margin = (
        float(calibrated_probs[int(order[0])] - calibrated_probs[int(order[1])])
        if n_classes >= 2
        else 1.0
    )
    return top_list, margin


def resolve_cost_matrix(
    cost_matrix: np.ndarray | list[list[float]] | None = None,
    calibrated_overrides: dict | None = None,
) -> tuple[np.ndarray, str]:
    """
    Resolve configurable 5x5 misrouting cost matrix for the 5 waste groups.
    Falls back to DEFAULT_COST_MATRIX (project safety policy, not an official WHO mandate).
    """
    candidate = cost_matrix
    source = "explicit_override"
    if candidate is None and isinstance(calibrated_overrides, dict) and calibrated_overrides.get("cost_matrix") is not None:
        candidate = calibrated_overrides.get("cost_matrix")
        source = "calibrated_config"
    if candidate is None:
        return DEFAULT_COST_MATRIX.copy(), "default_project_policy"

    arr = np.asarray(candidate, dtype=np.float64)
    expected_shape = (len(WASTE_GROUPS), len(WASTE_GROUPS))
    if arr.shape != expected_shape:
        raise ValueError(f"cost_matrix must have shape {expected_shape}, got {arr.shape}.")
    if np.any(arr < 0):
        raise ValueError("cost_matrix entries must be non-negative.")
    return arr, source


def _sigmoid(x: float) -> float:
    return float(1.0 / (1.0 + np.exp(-np.clip(x, -20.0, 20.0))))


def make_decision(
    calibrated_probs: np.ndarray,
    predicted_class_idx: int,
    class_names: list[str],
    class_to_waste_group: dict[str, str],
    energy_score: float,
    s_e_score: float,
    predictive_entropy: float,
    mutual_information: float,
    ood_params: dict,
    accept_confidence_min: float = 0.70,
    reject_confidence_min: float = 0.45,
    max_acceptable_mi: float = 0.25,
    max_reject_mi: float = 0.50,
    c_rej: float | None = 2.0,
    feature_similarity: float | None = None,
    mahalanobis_distance: float | None = None,
    image_quality: dict | None = None,
    min_top2_margin: float = 0.15,
    use_calibrated_thresholds: bool = False,
    calibrated_overrides: dict | None = None,
    localization_uncertain: bool = False,
    allow_low_quality_decision: bool = False,
    cost_matrix: np.ndarray | list[list[float]] | None = None,
) -> dict:
    """
    Combine Energy OOD, Penultimate Feature-Space k-NN Similarity, optional
    Mahalanobis distance, MC Dropout epistemic uncertainty, calibrated confidence,
    top-2 margin, image suitability, and WHO hazard-weighted misrouting cost.
    Preserves backward compatibility with v1 bundles while activating v2
    multi-signal open-set rejection when stats_v2 parameters are present.
    """
    n_classes = max(len(class_names), 2)
    cal_conf = float(calibrated_probs[predicted_class_idx])
    pred_class = class_names[predicted_class_idx]
    pred_group = class_to_waste_group.get(pred_class, "General")
    norm_ent = float(predictive_entropy / max(np.log(n_classes), 1e-6))
    top_3, top2_margin = _extract_top_k(
        calibrated_probs, class_names, class_to_waste_group, k=3
    )

    quality_info = image_quality or {"image_quality_status": "SUITABLE", "suitable_for_accept": True, "issues": []}
    quality_status = quality_info.get("image_quality_status", "SUITABLE")
    quality_issues = quality_info.get("issues", [])

    # Compute expected hazard misrouting risk R(y_hat | x) = sum_k q_k(x) * C[h(k), h(y_hat)]
    effective_cost_matrix, cost_matrix_source = resolve_cost_matrix(
        cost_matrix=cost_matrix,
        calibrated_overrides=calibrated_overrides if use_calibrated_thresholds else None,
    )
    eff_c_rej = 2.0 if c_rej is None else float(c_rej)
    if use_calibrated_thresholds and calibrated_overrides and calibrated_overrides.get("c_rej") is not None:
        override_c_rej = float(calibrated_overrides["c_rej"])
        eff_c_rej = override_c_rej if c_rej is None else min(eff_c_rej, override_c_rej)
    c_rej = eff_c_rej

    hazard_policy_meta = {
        "c_rej": float(c_rej),
        "cost_matrix_source": cost_matrix_source,
        "policy_origin": "Project-defined configurable safety policy (not an official WHO mandate)",
    }

    group_to_idx = {g: i for i, g in enumerate(WASTE_GROUPS)}
    pred_group_idx = group_to_idx.get(pred_group, 4)
    expected_cost = 0.0
    for k_idx, cls_name in enumerate(class_names):
        g_name = class_to_waste_group.get(cls_name, "General")
        true_group_idx = group_to_idx.get(g_name, 4)
        expected_cost += float(calibrated_probs[k_idx]) * float(
            effective_cost_matrix[true_group_idx, pred_group_idx]
        )

    is_v2 = bool(ood_params and ood_params.get("version") == "safesort_v2_multisignal" and "stats_v2" in ood_params)
    if not is_v2:
        # Preserved v1 decision branch (keeps full compatibility with legacy checkpoints and unit tests)
        stats = ood_params.get("stats", {})
        mu_e = float(stats.get("mu_e", 0.0))
        sigma_e = max(float(stats.get("sigma_e", 1.0)), 1e-6)
        mu_mi = float(stats.get("mu_mi", 0.0))
        sigma_mi = max(float(stats.get("sigma_mi", 1.0)), 1e-6)
        lambda_w = float(ood_params.get("lambda_weight", 0.5))
        tau_open = float(ood_params.get("tau_open", -1.645))
        s_e_threshold = float(ood_params.get("s_e_threshold", mu_e - 1.645 * sigma_e))

        reliability = ((s_e_score - mu_e) / sigma_e) - lambda_w * (
            (mutual_information - mu_mi) / sigma_mi
        )
        is_ood = s_e_score < s_e_threshold
        ood_status = "OUT_OF_DISTRIBUTION" if is_ood else "IN_DISTRIBUTION"
        ood_score = _sigmoid(tau_open - reliability)

        base_meta = {
            "calibrated_confidence": float(cal_conf),
            "max_softmax_prob": float(cal_conf),
            "ood_status": ood_status,
            "reliability_score": float(reliability),
            "ood_score": float(ood_score),
            "feature_similarity": feature_similarity,
            "mahalanobis_distance": mahalanobis_distance,
            "normalized_entropy": norm_ent,
            "top2_margin": top2_margin,
            "top_3_predictions": top_3,
            "expected_misrouting_cost": float(expected_cost),
            "image_quality_status": quality_status,
            "signal_disagreement": False,
        }

        if is_ood and reliability < tau_open:
            return {
                **base_meta,
                "final_decision": "REJECT-UNKNOWN",
                "decision_category": "REJECT-UNKNOWN",
                "reason": (
                    f"Familiarity energy s_E={s_e_score:.3f} falls below validation OOD cutoff "
                    f"({s_e_threshold:.3f}); input appears outside known MedBin distribution."
                ),
            }

        if cal_conf < reject_confidence_min or mutual_information > max_reject_mi:
            return {
                **base_meta,
                "final_decision": "REJECT-UNCERTAIN",
                "decision_category": "MANUAL REVIEW",
                "reason": (
                    f"Prediction is unreliable (calibrated confidence {cal_conf:.1%}, "
                    f"mutual information {mutual_information:.4f})."
                ),
            }

        severe_or_unsuitable_v1 = bool(
            quality_status == "UNSUITABLE"
            or quality_info.get("severe_unreadable", False)
            or not quality_info.get("suitable_for_accept", True)
        )
        if allow_low_quality_decision and quality_status != "SUITABLE" and severe_or_unsuitable_v1:
            return {
                **base_meta,
                "final_decision": "LOW QUALITY",
                "decision_category": "LOW QUALITY",
                "case_type": "CASE_E_LOW_QUALITY",
                "withhold_prediction": True,
                "recommended_action": (
                    "Recapture specimen photo under brighter lighting, sharp focus, and clearer centering."
                ),
                "reason": (
                    f"Low image quality ({'; '.join(quality_issues[:2]) or quality_status}); "
                    "classification withheld—retake photo before sorting."
                ),
            }

        if (
            not quality_info.get("suitable_for_accept", True)
            or reliability < tau_open
            or cal_conf < accept_confidence_min
            or mutual_information > max_acceptable_mi
            or expected_cost > c_rej
        ):
            return {
                **base_meta,
                "final_decision": "HUMAN REVIEW",
                "decision_category": "MANUAL REVIEW",
                "reason": (
                    f"Borderline confidence ({cal_conf:.1%}), uncertainty (MI={mutual_information:.4f}), "
                    f"or project hazard cost ({expected_cost:.2f} vs cutoff {c_rej:.2f}) requires manual supervisor review."
                ),
            }

        return {
            **base_meta,
            "final_decision": "ACCEPT",
            "decision_category": "ACCEPT",
            "reason": (
                f"In-distribution input with calibrated confidence {cal_conf:.1%}, "
                f"low uncertainty (MI={mutual_information:.4f}), and acceptable hazard cost ({expected_cost:.2f})."
            ),
        }

    # =========================================================================
    # SAFE-SORT v2: Validated Multi-Signal Open-Set + Uncertainty Decision Engine
    # =========================================================================
    stats_v2 = ood_params["stats_v2"]
    weights = ood_params["weights"]
    fam_weights = ood_params["ood_familiarity_weights"]

    raw_signals = {
        "knn_sim": float(feature_similarity if feature_similarity is not None else stats_v2["knn_sim"]["mu"]),
        "s_e": float(s_e_score),
        "msp": cal_conf,
        "neg_mi": -float(mutual_information),
        "neg_norm_ent": -norm_ent,
    }
    if mahalanobis_distance is not None and "neg_maha" in stats_v2:
        raw_signals["neg_maha"] = -float(mahalanobis_distance)

    z_map = {}
    for key, val in raw_signals.items():
        if key in stats_v2:
            mu = float(stats_v2[key]["mu"])
            sig = max(float(stats_v2[key]["sigma"]), 1e-6)
            z_map[key] = (val - mu) / sig

    reliability_v2 = float(sum(float(w) * z_map[k] for k, w in weights.items() if k in z_map))
    ood_familiarity = float(sum(float(w) * z_map[k] for k, w in fam_weights.items() if k in z_map))

    tau_knn = float(ood_params["tau_knn"])
    tau_knn_hard = float(ood_params["tau_knn_hard"])
    tau_ood_fam = float(ood_params["tau_ood_familiarity"])
    tau_ood_fam_hard = float(
        ood_params.get("tau_ood_familiarity_hard", min(tau_ood_fam - 0.65, -2.05))
    )
    tau_rel = float(ood_params["tau_reliability_v2"])
    s_e_threshold = float(ood_params["s_e_threshold"])
    tau_norm_ent = float(ood_params.get("tau_norm_ent_p95", 0.45))

    if use_calibrated_thresholds:
        cal_cfg = {**CALIBRATED_V2_DEFAULTS, **(calibrated_overrides or {})}
        accept_confidence_min = float(cal_cfg.get("accept_confidence_min", accept_confidence_min))
        min_top2_margin = float(cal_cfg.get("min_top2_margin", min_top2_margin))
        max_acceptable_mi = float(cal_cfg.get("max_acceptable_mi", max_acceptable_mi))
        # Preserve safety-critical hazard policy: never raise c_rej above caller limit blindly
        tau_knn = float(cal_cfg.get("tau_knn", tau_knn))
        tau_knn_hard = float(cal_cfg.get("tau_knn_hard", tau_knn_hard))
        tau_ood_fam = float(cal_cfg.get("tau_ood_familiarity", tau_ood_fam))
        tau_ood_fam_hard = float(cal_cfg.get("tau_ood_familiarity_hard", tau_ood_fam_hard))
        tau_rel = float(cal_cfg.get("tau_reliability_v2", tau_rel))
        s_e_threshold = float(cal_cfg.get("s_e_threshold", s_e_threshold))

    ood_score = _sigmoid(tau_ood_fam - ood_familiarity)

    # Individual OOD evidence indicators (calibrated strictly on validation)
    knn_sim_val = raw_signals["knn_sim"]
    ev_knn_low = feature_similarity is not None and knn_sim_val < tau_knn
    ev_knn_hard = feature_similarity is not None and knn_sim_val < tau_knn_hard
    ev_fam_breach = ood_familiarity < tau_ood_fam
    ev_fam_deep = ood_familiarity < tau_ood_fam_hard
    ev_energy_low = s_e_score < s_e_threshold
    ev_high_ent_low_msp = norm_ent > tau_norm_ent and cal_conf < 0.55

    # Disagreement check: confident classifier on unfamiliar features, OR known features with split softmax
    high_conf_unfamiliar = cal_conf >= accept_confidence_min and (ev_knn_low or ev_fam_breach)
    familiar_yet_ambiguous = (feature_similarity is not None and knn_sim_val >= tau_knn) and (
        cal_conf < accept_confidence_min
        or top2_margin < min_top2_margin
        or mutual_information > max_acceptable_mi
    )
    signal_disagreement = bool(high_conf_unfamiliar or familiar_yet_ambiguous)

    if use_calibrated_thresholds:
        # Prevent double-counting s_e + ood_familiarity into non-medical REJECT-UNKNOWN
        # when feature-bank k-NN still indicates biomedical proximity; escalate borderline
        # biomedical cases to HUMAN REVIEW while holding strong k-NN-backed OOD at REJECT-UNKNOWN.
        is_strong_ood = bool(
            ev_knn_hard
            or (ev_fam_deep and (ev_knn_low or feature_similarity is None) and cal_conf < 0.85)
            or (ev_energy_low and ev_knn_low and ev_fam_breach and cal_conf < 0.82)
        )
    else:
        is_strong_ood = bool(
            ev_knn_hard
            or (ev_fam_deep and cal_conf < 0.85)
            or (ev_energy_low and (ev_knn_low or ev_fam_breach) and cal_conf < 0.85)
        )
    is_mild_ood = bool(ev_knn_low or ev_fam_breach or (False if use_calibrated_thresholds else ev_energy_low))

    severe_unreadable_quality = bool(
        quality_status == "UNSUITABLE"
        or quality_info.get("severe_unreadable", False)
    )

    if quality_status != "SUITABLE":
        ood_status = (
            "QUALITY_UNRELIABLE"
            if is_strong_ood
            else ("BORDERLINE_OOD" if is_mild_ood else "IN_DISTRIBUTION")
        )
    elif is_strong_ood:
        ood_status = "OUT_OF_DISTRIBUTION"
    elif is_mild_ood:
        ood_status = "BORDERLINE_OOD"
    else:
        ood_status = "IN_DISTRIBUTION"

    meta_v2 = {
        "calibrated_confidence": float(cal_conf),
        "max_softmax_prob": float(cal_conf),
        "ood_status": ood_status,
        "reliability_score": reliability_v2,
        "ood_score": ood_score,
        "ood_familiarity": ood_familiarity,
        "feature_similarity": feature_similarity,
        "mahalanobis_distance": mahalanobis_distance,
        "normalized_entropy": norm_ent,
        "top2_margin": top2_margin,
        "top_3_predictions": top_3,
        "expected_misrouting_cost": float(expected_cost),
        "hazard_cost_policy": hazard_policy_meta,
        "image_quality_status": quality_status,
        "signal_disagreement": signal_disagreement,
    }

    # CASE D (Quality-First Guard): Blurry, blank, tiny, or unreadable images must not be
    # auto-accepted or falsely branded non-biomedical OOD before a supervisor inspects them.
    if quality_status != "SUITABLE" and (severe_unreadable_quality or cal_conf < accept_confidence_min or is_mild_ood):
        withhold_q = bool(
            severe_unreadable_quality or cal_conf < accept_confidence_min or is_mild_ood
        )
        issue_text = "; ".join(quality_issues[:2]) or f"quality status {quality_status}"
        low_quality_active = bool(allow_low_quality_decision)
        return {
            **meta_v2,
            "final_decision": "LOW QUALITY" if low_quality_active else "HUMAN REVIEW",
            "decision_category": "LOW QUALITY" if low_quality_active else "MANUAL REVIEW",
            "case_type": "CASE_E_LOW_QUALITY" if low_quality_active else "CASE_D_UNCERTAIN_QUALITY",
            "withhold_prediction": withhold_q,
            "recommended_action": (
                "Recapture specimen photo under brighter lighting, sharp focus, and clearer centering."
                if low_quality_active
                else "Withhold automated sorting; re-capture a clear photograph or verify manually."
            ),
            "reason": (
                f"Low image quality ({issue_text}); classification withheld—retake photo before sorting."
                if low_quality_active
                else (
                    f"Uncertain or degraded image suitability ({issue_text}); automatic decision withheld "
                    "and escalated for manual supervisor review."
                )
            ),
        }

    # CASE B (Wrong / Unrelated Non-Biomedical OOD): strong multi-signal OOD outside MedBin feature bank
    if is_strong_ood:
        reasons = []
        if feature_similarity is not None and (ev_knn_low or ev_knn_hard):
            reasons.append(f"feature k-NN similarity {knn_sim_val:.3f} < {tau_knn:.3f}")
        if ev_fam_breach:
            reasons.append(f"fused OOD familiarity {ood_familiarity:.2f} < {tau_ood_fam:.2f}")
        if ev_energy_low:
            reasons.append(f"energy familiarity s_E={s_e_score:.2f} < {s_e_threshold:.2f}")
        if ev_high_ent_low_msp:
            reasons.append(f"norm. entropy {norm_ent:.2f} & confidence {cal_conf:.1%}")
        return {
            **meta_v2,
            "final_decision": "REJECT-UNKNOWN",
            "decision_category": "REJECT-UNKNOWN",
            "case_type": "CASE_B_OOD_UNKNOWN",
            "withhold_prediction": True,
            "recommended_action": "Reject from automated biomedical bins; isolate and inspect as unrecognized / non-MedBin item.",
            "reason": (
                "Strong multi-signal out-of-distribution evidence detected ("
                + "; ".join(reasons)
                + "). Input does not match known MedBin biomedical waste categories."
            ),
        }

    # CASE C / CASE D (Unsupported biomedical waste, cross-domain ambiguity, or high uncertainty)
    review_reasons = []
    if quality_status != "SUITABLE":
        review_reasons.append("image suitability notice (" + "; ".join(quality_issues[:2]) + ")")
    if high_conf_unfamiliar:
        review_reasons.append(
            f"signal disagreement (confidence {cal_conf:.1%} vs feature similarity {knn_sim_val:.3f})"
        )
    if cal_conf < accept_confidence_min:
        review_reasons.append(f"low calibrated confidence ({cal_conf:.1%} < {accept_confidence_min:.0%})")
    if top2_margin < min_top2_margin:
        review_reasons.append(
            f"close top-2 class margin ({top_3[0]['class_name']} {top_3[0]['probability']:.1%} vs "
            f"{top_3[1]['class_name']} {top_3[1]['probability']:.1%})"
        )
    if mutual_information > max_acceptable_mi:
        review_reasons.append(f"elevated epistemic uncertainty (MI={mutual_information:.4f})")
    if reliability_v2 < tau_rel:
        review_reasons.append(f"reliability score {reliability_v2:.2f} < threshold {tau_rel:.2f}")
    if expected_cost > c_rej:
        review_reasons.append(f"hazard-weighted misrouting cost {expected_cost:.2f} > {c_rej:.2f}")
    if is_mild_ood:
        review_reasons.append(f"borderline OOD anomaly score ({ood_score:.2f})")
    if use_calibrated_thresholds and localization_uncertain and feature_similarity is not None and knn_sim_val < (tau_knn + 0.04):
        review_reasons.append(
            f"uncertain foreground localization fallback with modest feature support (k-NN={knn_sim_val:.3f})"
        )

    if review_reasons:
        is_unsupported_or_weak = bool(
            ev_fam_breach or (ev_knn_low and cal_conf < 0.55)
        )
        case_type = (
            "CASE_C_UNSUPPORTED_OR_CROSS_DOMAIN"
            if is_unsupported_or_weak
            else "CASE_D_UNCERTAIN_REVIEW"
        )
        return {
            **meta_v2,
            "final_decision": "HUMAN REVIEW",
            "decision_category": "MANUAL REVIEW",
            "case_type": case_type,
            "withhold_prediction": is_unsupported_or_weak,
            "recommended_action": (
                "Automatic classification rejected; inspect specimen visually and assign verified MedBin disposal stream."
                if is_unsupported_or_weak
                else "Verify candidate biomedical waste category and confirm safe disposal bin before routing."
            ),
            "reason": (
                (
                    "Unsupported or cross-domain biomedical waste signals detected — automatic class withheld: "
                    if is_unsupported_or_weak
                    else "Manual supervisor verification required: "
                )
                + "; ".join(review_reasons)
                + "."
            ),
        }

    # CASE A (Supported & Reliable): suitable image + known feature support + calibrated agreement
    sim_txt = f"{knn_sim_val:.3f}" if feature_similarity is not None else "N/A"
    return {
        **meta_v2,
        "final_decision": "ACCEPT",
        "decision_category": "ACCEPT",
        "case_type": "CASE_A_ACCEPTED",
        "withhold_prediction": False,
        "recommended_action": f"Route safely to {pred_group} stream ({pred_class}) and retain audit log.",
        "reason": (
            f"Suitable image matching known MedBin distribution (feature similarity {sim_txt}, "
            f"calibrated confidence {cal_conf:.1%}, MI={mutual_information:.4f}, "
            f"hazard cost {expected_cost:.2f} <= {c_rej:.2f})."
        ),
    }
