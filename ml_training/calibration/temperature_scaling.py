import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def compute_ece(
    probs: np.ndarray, labels: np.ndarray, n_bins: int = 15
) -> float:
    """Expected Calibration Error (ECE) over M equal-width confidence bins."""
    confidences = np.max(probs, axis=1)
    predictions = np.argmax(probs, axis=1)
    accuracies = (predictions == labels).astype(np.float64)

    bin_boundaries = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n_samples = len(labels)
    if n_samples == 0:
        return 0.0

    for i in range(n_bins):
        low, high = bin_boundaries[i], bin_boundaries[i + 1]
        if i == 0:
            in_bin = (confidences >= low) & (confidences <= high)
        else:
            in_bin = (confidences > low) & (confidences <= high)
        prop_in_bin = np.mean(in_bin)
        if prop_in_bin > 0:
            acc_in_bin = np.mean(accuracies[in_bin])
            avg_conf_in_bin = np.mean(confidences[in_bin])
            ece += np.abs(avg_conf_in_bin - acc_in_bin) * prop_in_bin
    return float(ece)


def compute_brier_score(probs: np.ndarray, labels: np.ndarray) -> float:
    """Multiclass Brier score (mean squared error between one-hot labels and probabilities)."""
    n_samples, n_classes = probs.shape
    if n_samples == 0:
        return 0.0
    one_hot = np.zeros((n_samples, n_classes), dtype=np.float64)
    one_hot[np.arange(n_samples), labels] = 1.0
    return float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))


def fit_temperature(
    val_logits: torch.Tensor, val_labels: torch.Tensor
) -> dict:
    """
    Fit scalar temperature T* > 0 strictly on validation logits by minimizing NLL.
    Note: Temperature scaling preserves argmax accuracy while calibrating probabilities.
    """
    log_temp = nn.Parameter(torch.zeros(1, device=val_logits.device))
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.LBFGS([log_temp], lr=0.01, max_iter=100)

    def _eval():
        optimizer.zero_grad()
        temp = torch.exp(log_temp).clamp(min=0.05, max=20.0)
        loss = criterion(val_logits / temp, val_labels)
        loss.backward()
        return loss

    optimizer.step(_eval)

    fitted_temp = float(torch.exp(log_temp).clamp(min=0.05, max=20.0).item())

    with torch.no_grad():
        raw_probs = F.softmax(val_logits, dim=1).cpu().numpy()
        cal_probs = F.softmax(val_logits / fitted_temp, dim=1).cpu().numpy()
        labels_np = val_labels.cpu().numpy()

        raw_nll = float(criterion(val_logits, val_labels).item())
        cal_nll = float(criterion(val_logits / fitted_temp, val_labels).item())

    return {
        "temperature": fitted_temp,
        "before": {
            "nll": raw_nll,
            "ece": compute_ece(raw_probs, labels_np),
            "brier": compute_brier_score(raw_probs, labels_np),
        },
        "after": {
            "nll": cal_nll,
            "ece": compute_ece(cal_probs, labels_np),
            "brier": compute_brier_score(cal_probs, labels_np),
        },
    }
