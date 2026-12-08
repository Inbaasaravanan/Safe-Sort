import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def _set_mc_dropout_mode(model: nn.Module) -> None:
    """Keep BatchNorm in evaluation mode while enabling Dropout modules."""
    model.eval()
    for module in model.modules():
        if isinstance(module, (nn.Dropout, nn.Dropout2d, nn.Dropout3d)):
            module.train()


def _features_have_dropout(features_module: nn.Module) -> bool:
    return any(
        isinstance(m, (nn.Dropout, nn.Dropout2d, nn.Dropout3d))
        for m in features_module.modules()
    )


def estimate_mc_uncertainty_from_pooled(
    model: nn.Module,
    pooled_features: torch.Tensor,
    temperature: float = 1.0,
    n_passes: int = 20,
    batched: bool = True,
) -> dict:
    """
    Execute N stochastic MC Dropout classifier passes over pre-extracted backbone
    features on the target device (BatchNorm locked in eval mode, Dropout active).
    When batched=True, evaluates all N passes in a single vectorized GPU kernel call.
    """
    safe_temp = max(float(temperature), 0.05)
    _set_mc_dropout_mode(model)

    with torch.inference_mode():
        if batched:
            expanded = pooled_features.expand(n_passes, -1)  # [N, D]
            logits_all = model.classifier(expanded).unsqueeze(1)  # [N, 1, C]
            stacked = F.softmax(logits_all / safe_temp, dim=-1)
        else:
            pass_probs = []
            for _ in range(n_passes):
                logits_n = model.classifier(pooled_features)
                pass_probs.append(F.softmax(logits_n / safe_temp, dim=1).unsqueeze(0))
            stacked = torch.cat(pass_probs, dim=0)

    model.eval()
    mean_probs = torch.mean(stacked, dim=0)[0]  # [C]
    eps = 1e-12
    clamped_mean = mean_probs.clamp(min=eps, max=1.0)
    predictive_entropy = float(-torch.sum(clamped_mean * torch.log(clamped_mean)).item())

    clamped_passes = stacked.clamp(min=eps, max=1.0)
    per_pass_ent = -torch.sum(clamped_passes * torch.log(clamped_passes), dim=-1)
    expected_entropy = float(torch.mean(per_pass_ent, dim=0)[0].item())
    mutual_information = max(0.0, predictive_entropy - expected_entropy)
    num_classes = max(int(mean_probs.numel()), 2)
    normalized_entropy = float(predictive_entropy / max(float(np.log(num_classes)), 1e-6))

    return {
        "mean_probs": mean_probs.cpu().numpy(),
        "predictive_entropy": predictive_entropy,
        "normalized_entropy": normalized_entropy,
        "expected_entropy": expected_entropy,
        "mutual_information": mutual_information,
    }


def estimate_mc_uncertainty(
    model: nn.Module,
    input_tensor: torch.Tensor,
    temperature: float = 1.0,
    n_passes: int = 20,
    batched: bool = True,
) -> dict:
    """
    Execute N stochastic MC Dropout forward passes (BatchNorm in eval mode) and
    return mean calibrated probabilities, predictive entropy, expected entropy,
    and mutual information.
    """
    can_split_head = (
        hasattr(model, "features")
        and hasattr(model, "avgpool")
        and hasattr(model, "classifier")
        and not _features_have_dropout(model.features)
    )
    if can_split_head:
        model.eval()
        with torch.inference_mode():
            pooled = torch.flatten(model.avgpool(model.features(input_tensor)), 1)
        return estimate_mc_uncertainty_from_pooled(
            model=model,
            pooled_features=pooled,
            temperature=temperature,
            n_passes=n_passes,
            batched=batched,
        )

    safe_temp = max(float(temperature), 0.05)
    _set_mc_dropout_mode(model)
    pass_probs = []
    with torch.inference_mode():
        for _ in range(n_passes):
            logits_n = model(input_tensor)
            probs_n = F.softmax(logits_n / safe_temp, dim=1)
            pass_probs.append(probs_n.unsqueeze(0))

    model.eval()
    stacked = torch.cat(pass_probs, dim=0)  # [N, 1, C]
    mean_probs = torch.mean(stacked, dim=0)[0]  # [C]

    eps = 1e-12
    clamped_mean = mean_probs.clamp(min=eps, max=1.0)
    predictive_entropy = float(-torch.sum(clamped_mean * torch.log(clamped_mean)).item())

    clamped_passes = stacked.clamp(min=eps, max=1.0)
    per_pass_ent = -torch.sum(clamped_passes * torch.log(clamped_passes), dim=-1)
    expected_entropy = float(torch.mean(per_pass_ent, dim=0)[0].item())
    mutual_information = max(0.0, predictive_entropy - expected_entropy)
    num_classes = max(int(mean_probs.numel()), 2)
    normalized_entropy = float(predictive_entropy / max(float(np.log(num_classes)), 1e-6))

    return {
        "mean_probs": mean_probs.cpu().numpy(),
        "predictive_entropy": predictive_entropy,
        "normalized_entropy": normalized_entropy,
        "expected_entropy": expected_entropy,
        "mutual_information": mutual_information,
    }
