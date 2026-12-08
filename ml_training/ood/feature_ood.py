"""
Feature-space OOD, similarity checking, optional Mahalanobis verification,
and validation-tuned multi-signal fusion for SAFE-SORT.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.covariance import LedoitWolf


def extract_penultimate_features(model: nn.Module, inputs: torch.Tensor) -> torch.Tensor:
    """
    Extract pre-classifier pooled embedding vectors for EfficientNet-B0 or ResNet-50
    without modifying model weights or BatchNorm statistics.
    """
    model.eval()
    with torch.no_grad():
        if hasattr(model, "features") and hasattr(model, "avgpool"):
            return torch.flatten(model.avgpool(model.features(inputs)), 1)
        if hasattr(model, "conv1") and hasattr(model, "fc"):
            x = model.conv1(inputs)
            x = model.bn1(x)
            x = model.relu(x)
            x = model.maxpool(x)
            x = model.layer1(x)
            x = model.layer2(x)
            x = model.layer3(x)
            x = model.layer4(x)
            x = model.avgpool(x)
            return torch.flatten(x, 1)
    raise ValueError("Unsupported backbone architecture for penultimate feature extraction.")


def l2_normalize_np(arr: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    return arr / np.maximum(norms, eps)


def build_training_feature_bank(
    train_features: np.ndarray,
    train_labels: np.ndarray,
    num_classes: int,
    k_neighbors: int = 5,
    fit_mahalanobis: bool = True,
) -> dict:
    """
    Build training-only L2-normalized reference gallery and optional tied-covariance
    Mahalanobis parameters. Computes matrix conditioning checks cleanly.
    """
    normed = l2_normalize_np(train_features.astype(np.float32))
    gallery_f16 = normed.astype(np.float16)

    class_means = []
    residuals = []
    min_class_count = len(train_labels)
    for c in range(num_classes):
        idx = train_labels == c
        cnt = int(np.sum(idx))
        if cnt == 0:
            class_means.append(np.zeros(train_features.shape[1], dtype=np.float32))
            continue
        min_class_count = min(min_class_count, cnt)
        mu = np.mean(train_features[idx], axis=0).astype(np.float32)
        class_means.append(mu)
        residuals.append(train_features[idx] - mu)

    maha_payload = {
        "enabled": False,
        "reason": "Disabled by configuration.",
    }
    if fit_mahalanobis and residuals:
        resid_mat = np.concatenate(residuals, axis=0).astype(np.float64)
        n_samples, n_dims = resid_mat.shape
        if n_samples <= n_dims:
            maha_payload = {
                "enabled": False,
                "reason": (
                    f"Insufficient samples ({n_samples}) relative to embedding dim ({n_dims}) "
                    "for full-rank covariance."
                ),
            }
        else:
            lw = LedoitWolf(assume_centered=True).fit(resid_mat)
            cov = lw.covariance_
            eigvals = np.linalg.eigvalsh(cov)
            min_eig = float(np.min(eigvals))
            max_eig = float(np.max(eigvals))
            cond_num = float(max_eig / max(min_eig, 1e-12))
            if not np.isfinite(cond_num) or min_eig <= 1e-9 or cond_num > 1e6:
                maha_payload = {
                    "enabled": False,
                    "reason": (
                        f"Covariance numerically ill-conditioned (cond={cond_num:.2e}, min_eig={min_eig:.2e})."
                    ),
                    "condition_number": cond_num,
                }
            else:
                # Store float32 centroids and precision matrix for fast CPU evaluation
                means_f32 = np.stack(class_means, axis=0).astype(np.float32)
                prec_f32 = lw.precision_.astype(np.float32)
                maha_payload = {
                    "enabled": True,
                    "shrinkage": float(lw.shrinkage_),
                    "condition_number": cond_num,
                    "min_class_samples": int(min_class_count),
                    "class_means": means_f32,
                    "precision_matrix": prec_f32,
                }

    return {
        "k_neighbors": int(k_neighbors),
        "embedding_dim": int(train_features.shape[1]),
        "num_reference_samples": int(len(train_features)),
        "gallery_embeddings_f16": gallery_f16,
        "gallery_labels": train_labels.astype(np.int16),
        "mahalanobis": maha_payload,
    }


def compute_cosine_knn_scores(
    query_features: np.ndarray,
    feature_bank: dict,
    batch_size: int = 256,
) -> dict:
    """
    Compute k-NN cosine similarity against training gallery embeddings.
    Higher similarity (closer to 1.0) indicates proximity to known MedBin representations.
    """
    gallery = feature_bank["gallery_embeddings_f16"].astype(np.float32)
    labels = feature_bank.get("gallery_labels")
    k = min(int(feature_bank.get("k_neighbors", 5)), len(gallery))
    q_norm = l2_normalize_np(query_features.astype(np.float32))

    knn_sims = np.empty(len(q_norm), dtype=np.float32)
    top1_sims = np.empty(len(q_norm), dtype=np.float32)
    nn_class_agree = np.empty(len(q_norm), dtype=np.float32)

    for start in range(0, len(q_norm), batch_size):
        end = min(start + batch_size, len(q_norm))
        sims = q_norm[start:end] @ gallery.T  # [B, N_ref]
        # Efficient partial top-k selection
        idx = np.argpartition(sims, -k, axis=1)[:, -k:]
        row_idx = np.arange(end - start)[:, None]
        topk_vals = np.sort(sims[row_idx, idx], axis=1)
        knn_sims[start:end] = np.mean(topk_vals, axis=1)
        top1_sims[start:end] = topk_vals[:, -1]
        if labels is not None:
            # Fraction of k neighbors sharing top-1 neighbor class (neighborhood coherence)
            best_pos = idx[np.arange(end - start), np.argmax(sims[row_idx, idx], axis=1)]
            best_cls = labels[best_pos][:, None]
            nn_class_agree[start:end] = np.mean(labels[idx] == best_cls, axis=1)
        else:
            nn_class_agree[start:end] = 1.0

    return {
        "feature_knn_sim": knn_sims,
        "feature_top1_sim": top1_sims,
        "feature_distance": 1.0 - knn_sims,
        "nn_class_agreement": nn_class_agree,
    }


def compute_mahalanobis_scores(query_features: np.ndarray, maha_payload: dict) -> np.ndarray | None:
    """Return negative minimum Mahalanobis distance (higher = closer to ID class centroid)."""
    if not maha_payload or not maha_payload.get("enabled"):
        return None
    means = maha_payload["class_means"].astype(np.float32)
    prec = maha_payload["precision_matrix"].astype(np.float32)
    f = query_features.astype(np.float32)
    # ||f - mu||^2_prec = (f P f) - 2 f (P mu)^T + (mu P mu)
    fp = f @ prec
    f_quad = np.sum(fp * f, axis=1, keepdims=True)  # [N, 1]
    m_proj = means @ prec  # [C, D]
    m_quad = np.sum(m_proj * means, axis=1, keepdims=True).T  # [1, C]
    sq_dists = np.maximum(f_quad - 2.0 * (f @ m_proj.T) + m_quad, 0.0)
    min_dist = np.sqrt(np.min(sq_dists, axis=1))
    return -min_dist


def fit_multisignal_ood_calibration(
    val_signals: dict[str, np.ndarray],
    rho_knn: float = 0.95,
    rho_joint: float = 0.92,
    use_mahalanobis: bool = False,
) -> dict:
    """
    Fit standardization stats and rejection cutoffs STRICTLY on known validation samples.
    All familiarity signals are oriented so HIGHER = MORE IN-DISTRIBUTION:
      - knn_sim
      - s_e
      - msp
      - neg_mi (-mutual_information)
      - neg_norm_ent (-normalized_entropy)
      - neg_maha (-mahalanobis_distance) [if enabled & included]
    """
    keys = ["knn_sim", "s_e", "msp", "neg_mi", "neg_norm_ent"]
    if use_mahalanobis and val_signals.get("neg_maha") is not None:
        keys.append("neg_maha")

    stats = {}
    z_map = {}
    for k in keys:
        arr = np.asarray(val_signals[k], dtype=np.float64)
        mu = float(np.mean(arr))
        sigma = float(max(np.std(arr), 1e-6))
        stats[k] = {"mu": mu, "sigma": sigma}
        z_map[k] = (arr - mu) / sigma

    # Weighted reliability fusion prioritizing representation proximity & uncertainty stability:
    # Weights sum cleanly; feature similarity carries strongest domain-separation weight.
    weights = {
        "knn_sim": 0.45,
        "s_e": 0.15,
        "msp": 0.15,
        "neg_mi": 0.15,
        "neg_norm_ent": 0.10,
    }
    if "neg_maha" in keys:
        weights = {
            "knn_sim": 0.40,
            "neg_maha": 0.15,
            "s_e": 0.12,
            "msp": 0.13,
            "neg_mi": 0.12,
            "neg_norm_ent": 0.08,
        }

    # Fused ID reliability index r_v2 (higher = more reliable / in-distribution)
    r_val = np.zeros(len(val_signals["knn_sim"]), dtype=np.float64)
    for k, w in weights.items():
        r_val += w * z_map[k]

    # Separate pure distributional OOD familiarity score (feature geometry + logit energy)
    ood_fam_weights = {"knn_sim": 0.65, "s_e": 0.20, "neg_norm_ent": 0.15}
    if "neg_maha" in keys:
        ood_fam_weights = {"knn_sim": 0.55, "neg_maha": 0.20, "s_e": 0.15, "neg_norm_ent": 0.10}
    ood_fam_val = np.zeros(len(val_signals["knn_sim"]), dtype=np.float64)
    for k, w in ood_fam_weights.items():
        ood_fam_val += w * z_map[k]

    tau_knn = float(np.quantile(val_signals["knn_sim"], 1.0 - rho_knn))
    # Hard tail boundary below lowest 1% of validation known similarity for clear far-OOD
    val_knn_p01 = float(np.quantile(val_signals["knn_sim"], 0.01))
    tau_knn_hard = min(tau_knn - 0.06, val_knn_p01 - 0.03)
    tau_knn_hard = max(tau_knn_hard, 0.35)

    tau_ood_fam = float(np.quantile(ood_fam_val, 1.0 - rho_joint))
    tau_reliability = float(np.quantile(r_val, 1.0 - rho_joint))
    tau_s_e = float(np.quantile(val_signals["s_e"], 0.05))
    tau_mi_p95 = float(np.quantile(-val_signals["neg_mi"], 0.95))
    tau_norm_ent_p95 = float(np.quantile(-val_signals["neg_norm_ent"], 0.95))

    return {
        "version": "safesort_v2_multisignal",
        "weights": weights,
        "ood_familiarity_weights": ood_fam_weights,
        "stats_v2": stats,
        "rho_knn": float(rho_knn),
        "rho_joint": float(rho_joint),
        "tau_knn": tau_knn,
        "tau_knn_hard": float(tau_knn_hard),
        "tau_ood_familiarity": tau_ood_fam,
        "tau_reliability_v2": tau_reliability,
        "s_e_threshold": tau_s_e,
        "tau_mi_p95": tau_mi_p95,
        "tau_norm_ent_p95": tau_norm_ent_p95,
        # Preserve v1 legacy keys for backward compatibility with existing tests/metadata
        "rho": float(rho_joint),
        "lambda_weight": 1.0,
        "tau_open": tau_reliability,
        "stats": {
            "mu_e": stats["s_e"]["mu"],
            "sigma_e": stats["s_e"]["sigma"],
            "mu_mi": -stats["neg_mi"]["mu"],
            "sigma_mi": stats["neg_mi"]["sigma"],
        },
        "score_direction": (
            "Higher feature_knn_sim, s_E, ood_familiarity, and reliability_v2 indicate "
            "known in-distribution MedBin samples; ood_anomaly_score = -ood_familiarity (higher = stronger OOD)."
        ),
    }


def score_multisignal_ood(
    knn_sim: float | np.ndarray,
    s_e: float | np.ndarray,
    msp: float | np.ndarray,
    mi: float | np.ndarray,
    norm_ent: float | np.ndarray,
    ood_params: dict,
    neg_maha: float | np.ndarray | None = None,
) -> dict:
    """Compute standardized v2 reliability, OOD familiarity/anomaly score, and OOD vote count."""
    stats_v2 = ood_params.get("stats_v2") or {}
    weights = ood_params.get("weights") or {}
    fam_weights = ood_params.get("ood_familiarity_weights") or {}

    raw_signals = {
        "knn_sim": np.asarray(knn_sim, dtype=np.float64),
        "s_e": np.asarray(s_e, dtype=np.float64),
        "msp": np.asarray(msp, dtype=np.float64),
        "neg_mi": -np.asarray(mi, dtype=np.float64),
        "neg_norm_ent": -np.asarray(norm_ent, dtype=np.float64),
    }
    if neg_maha is not None and "neg_maha" in stats_v2:
        raw_signals["neg_maha"] = np.asarray(neg_maha, dtype=np.float64)

    z_map = {}
    for k, val in raw_signals.items():
        if k in stats_v2:
            mu = float(stats_v2[k]["mu"])
            sigma = max(float(stats_v2[k]["sigma"]), 1e-6)
            z_map[k] = (val - mu) / sigma

    rel_v2 = np.zeros_like(raw_signals["s_e"], dtype=np.float64)
    for k, w in weights.items():
        if k in z_map:
            rel_v2 = rel_v2 + float(w) * z_map[k]

    ood_fam = np.zeros_like(raw_signals["s_e"], dtype=np.float64)
    for k, w in fam_weights.items():
        if k in z_map:
            ood_fam = ood_fam + float(w) * z_map[k]

    # Normalized anomaly score (higher = stronger OOD signal; sigmoid maps z-divergence to [0, 1])
    tau_fam = float(ood_params.get("tau_ood_familiarity", -1.5))
    anomaly_margin = tau_fam - ood_fam
    ood_score = 1.0 / (1.0 + np.exp(-np.clip(anomaly_margin, -20.0, 20.0)))

    return {
        "reliability_v2": rel_v2,
        "ood_familiarity": ood_fam,
        "ood_score": ood_score,
        "z_scores": z_map,
    }
