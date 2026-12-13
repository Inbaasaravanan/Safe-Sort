import torch
import torch.nn as nn
import torch.nn.functional as F

from ml_training.model import set_mc_dropout_mode


def _entropy(probs: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    clamped = probs.clamp(min=eps, max=1.0)
    return -torch.sum(clamped * torch.log(clamped), dim=-1)


def _features_have_dropout(features_module: nn.Module) -> bool:
    return any(
        isinstance(m, (nn.Dropout, nn.Dropout2d, nn.Dropout3d))
        for m in features_module.modules()
    )


def mc_dropout_predict(
    model: nn.Module,
    inputs: torch.Tensor,
    temperature: float = 1.0,
    n_passes: int = 20,
) -> dict:
    """
    Execute N stochastic forward passes with Dropout enabled and BatchNorm in eval mode.

    When all Dropout layers reside in model.classifier (as in EfficientNet-B0),
    model.features + model.avgpool runs once deterministically in eval() mode and
    the stochastic Dropout head runs N times — yielding exact mathematical
    equivalence at ~20x lower CPU cost.
    """
    set_mc_dropout_mode(model)

    can_split_head = (
        hasattr(model, "features")
        and hasattr(model, "avgpool")
        and hasattr(model, "classifier")
        and not _features_have_dropout(model.features)
    )

    pass_probs = []
    with torch.no_grad():
        if can_split_head:
            pooled = torch.flatten(model.avgpool(model.features(inputs)), 1)
            for _ in range(n_passes):
                logits = model.classifier(pooled)
                probs = F.softmax(logits / temperature, dim=1)
                pass_probs.append(probs.unsqueeze(0))
        else:
            for _ in range(n_passes):
                logits = model(inputs)
                probs = F.softmax(logits / temperature, dim=1)
                pass_probs.append(probs.unsqueeze(0))

    stacked = torch.cat(pass_probs, dim=0)  # [N, B, C]
    mean_probs = torch.mean(stacked, dim=0)  # [B, C]
    predictive_entropy = _entropy(mean_probs)  # H[q(x)]
    per_pass_entropy = _entropy(stacked)  # [N, B]
    expected_entropy = torch.mean(per_pass_entropy, dim=0)  # E[H[p_n]]
    mutual_info = (predictive_entropy - expected_entropy).clamp(min=0.0)
    per_class_var = torch.var(stacked, dim=0, unbiased=False)  # [B, C]
    predictive_variance = torch.sum(per_class_var, dim=-1)  # tr(Cov) in [0, 1]
    top_idx = torch.argmax(mean_probs, dim=-1, keepdim=True)
    top_class_variance = torch.gather(per_class_var, 1, top_idx).squeeze(-1)

    model.eval()
    return {
        "mean_probs": mean_probs.cpu().numpy(),
        "predictive_entropy": predictive_entropy.cpu().numpy(),
        "expected_entropy": expected_entropy.cpu().numpy(),
        "mutual_information": mutual_info.cpu().numpy(),
        "predictive_variance": predictive_variance.cpu().numpy(),
        "top_class_variance": top_class_variance.cpu().numpy(),
    }
