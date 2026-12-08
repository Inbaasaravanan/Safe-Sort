from pathlib import Path
import torch
from PIL import Image

from app.ml.gradcam import generate_gradcam_overlay


def create_gradcam_visualization(
    model: torch.nn.Module,
    input_tensor: torch.Tensor,
    original_rgb_image: Image.Image,
    target_class_idx: int,
    output_path: str | Path,
    fg_meta: dict | None = None,
) -> Path:
    """Generate and save Grad-CAM saliency overlay PNG for EfficientNet-B0."""
    return generate_gradcam_overlay(
        model=model,
        input_tensor=input_tensor,
        original_rgb_image=original_rgb_image,
        target_class_idx=target_class_idx,
        output_path=output_path,
        fg_meta=fg_meta,
    )
