import torch
from PIL import Image

from app.ml.preprocessing import (
    detect_uniform_background_foreground,
    normalize_clinical_foreground,
    preprocess_for_inference,
)


def preprocess_image(rgb_image: Image.Image, input_size: int = 224) -> torch.Tensor:
    """Convert validated RGB image into normalized EfficientNet-B0 input tensor."""
    return preprocess_for_inference(rgb_image, input_size=input_size)


def prepare_inference_input(
    rgb_image: Image.Image, input_size: int = 224
) -> tuple[torch.Tensor, dict, dict]:
    """
    Detect exterior uniform studio backgrounds, align foreground to MedBin neutral
    surround when applicable, and return (tensor, bg_info, fg_meta).
    """
    bg_info = detect_uniform_background_foreground(rgb_image)
    norm_rgb, fg_meta = normalize_clinical_foreground(rgb_image, bg_info=bg_info)
    tensor = preprocess_for_inference(norm_rgb, input_size=input_size)
    return tensor, bg_info, fg_meta
