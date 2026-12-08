"""
EfficientNet-B0 classifier architecture with MC Dropout support for SAFE-SORT.
"""

import torch.nn as nn
from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0


def build_efficientnet_b0(
    num_classes: int,
    dropout_p: float = 0.3,
    pretrained: bool = True,
) -> nn.Module:
    """
    Build pretrained EfficientNet-B0 with custom Dropout + Linear head
    for the verified MedBin biomedical waste classes.
    """
    weights = EfficientNet_B0_Weights.DEFAULT if pretrained else None
    model = efficientnet_b0(weights=weights)
    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=dropout_p, inplace=False),
        nn.Linear(in_features, num_classes),
    )
    return model


def set_mc_dropout_mode(model: nn.Module) -> None:
    """
    Keep all BatchNorm and feature-extraction layers in evaluation mode while
    activating Dropout modules for stochastic Monte Carlo forward passes.
    """
    model.eval()
    for module in model.modules():
        if isinstance(module, (nn.Dropout, nn.Dropout2d, nn.Dropout3d)):
            module.train()
