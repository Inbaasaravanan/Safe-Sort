import torch


def compute_energy_ood(logits: torch.Tensor, ood_params: dict | None = None) -> dict:
    """
    Compute Liu et al. Energy score E(x) and familiarity score s_E(x) = -E(x).
    Score direction: lower E(x) / higher s_E(x) means more familiar/known.
    """
    with torch.no_grad():
        s_e = float(torch.logsumexp(logits, dim=1)[0].item())
        energy_score = -s_e

    params = ood_params or {}
    s_e_threshold = params.get("s_e_threshold")
    is_ood = bool(s_e_threshold is not None and s_e < float(s_e_threshold))

    return {
        "energy_score": energy_score,
        "s_e_score": s_e,
        "s_e_threshold": s_e_threshold,
        "ood_status": "OUT_OF_DISTRIBUTION" if is_ood else "IN_DISTRIBUTION",
    }
