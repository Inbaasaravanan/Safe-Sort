import numpy as np
import torch
import torch.nn.functional as F


def apply_temperature_scaling(logits: torch.Tensor, temperature: float = 1.0) -> np.ndarray:
    """Scale logits by validation-fitted temperature T* and return calibrated probabilities."""
    safe_temp = max(float(temperature), 0.05)
    with torch.no_grad():
        probs = F.softmax(logits / safe_temp, dim=1)[0].cpu().numpy()
    return probs
