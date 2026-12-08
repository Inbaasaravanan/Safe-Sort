import numpy as np
import torch


def compute_energy_scores(
    logits: torch.Tensor, temperature_e: float = 1.0
) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute Liu et al. Energy score E(x) and familiarity score s_E(x) = -E(x).

    Score direction:
        E(x) = -T_E * log(sum_k exp(z_k / T_E)) -> MORE NEGATIVE means known/in-distribution.
        s_E(x) = -E(x)                           -> HIGHER means more familiar/known.
    """
    with torch.no_grad():
        scaled = logits / temperature_e
        neg_energy = temperature_e * torch.logsumexp(scaled, dim=1)
        energy = -neg_energy
    return energy.cpu().numpy(), neg_energy.cpu().numpy()


def compute_reliability_score(
    s_e: np.ndarray,
    mi: np.ndarray,
    stats: dict,
    lambda_weight: float = 0.5,
) -> np.ndarray:
    """
    Combine standardized familiarity score s_E and epistemic mutual information MI:
        r(x) = (s_E(x) - mu_E) / sigma_E - lambda * (MI(x) - mu_MI) / sigma_MI
    Higher r(x) indicates higher reliability / in-distribution confidence.
    """
    z_e = (s_e - stats["mu_e"]) / max(stats["sigma_e"], 1e-8)
    z_mi = (mi - stats["mu_mi"]) / max(stats["sigma_mi"], 1e-8)
    return z_e - lambda_weight * z_mi


def fit_validation_ood_parameters(
    val_s_e: np.ndarray,
    val_mi: np.ndarray,
    rho: float = 0.95,
    lambda_weight: float = 0.5,
) -> dict:
    """
    Fit standardization statistics and open-set threshold strictly on known
    validation samples (never on the test split).
    """
    stats = {
        "mu_e": float(np.mean(val_s_e)),
        "sigma_e": float(max(np.std(val_s_e), 1e-6)),
        "mu_mi": float(np.mean(val_mi)),
        "sigma_mi": float(max(np.std(val_mi), 1e-6)),
    }
    r_val = compute_reliability_score(val_s_e, val_mi, stats, lambda_weight)
    tau_open = float(np.quantile(r_val, 1.0 - rho))
    s_e_threshold = float(np.quantile(val_s_e, 1.0 - rho))

    return {
        "rho": rho,
        "lambda_weight": lambda_weight,
        "tau_open": tau_open,
        "s_e_threshold": s_e_threshold,
        "stats": stats,
    }
