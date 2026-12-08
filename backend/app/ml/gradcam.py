from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image


def generate_gradcam_overlay(
    model: torch.nn.Module,
    input_tensor: torch.Tensor,
    original_rgb_image: Image.Image,
    target_class_idx: int,
    output_path: str | Path,
    fg_meta: dict | None = None,
) -> Path:
    """
    Generate a Grad-CAM heatmap overlay for EfficientNet-B0's final feature block.
    When foreground normalization cropped/padded the image, maps the spatial CAM
    back onto the original image coordinates accurately.
    """
    activations = []
    gradients = []

    target_layer = model.features[-1]

    def forward_hook(_module, _inp, output):
        activations.append(output.detach())

    def backward_hook(_module, _grad_in, grad_out):
        gradients.append(grad_out[0].detach())

    handle_fwd = target_layer.register_forward_hook(forward_hook)
    handle_bwd = target_layer.register_full_backward_hook(backward_hook)

    try:
        model.eval()
        model.zero_grad(set_to_none=True)
        tensor_in = input_tensor.clone().detach().requires_grad_(True)
        logits = model(tensor_in)
        score = logits[0, target_class_idx]
        score.backward()
    finally:
        handle_fwd.remove()
        handle_bwd.remove()

    act = activations[0][0]  # [C, H, W]
    grad = gradients[0][0]  # [C, H, W]

    weights = torch.mean(grad, dim=(1, 2))  # [C]
    cam = torch.sum(weights.view(-1, 1, 1) * act, dim=0)
    cam = torch.relu(cam).cpu().numpy()

    if np.max(cam) > 0:
        cam = cam / np.max(cam)

    orig_np = np.array(original_rgb_image)  # RGB [H, W, 3]
    h, w = orig_np.shape[:2]

    if fg_meta and fg_meta.get("applied") and "fg_bbox" in fg_meta and "crop_box" in fg_meta:
        cx1, cy1, cx2, cy2 = fg_meta["fg_bbox"]
        xo, yo, ph, pw, side = fg_meta["crop_box"]
        cam_sq = cv2.resize(cam, (side, side))
        cam_patch = cam_sq[yo : yo + ph, xo : xo + pw]
        cam_resized = np.zeros((h, w), dtype=np.float32)
        cam_resized[cy1:cy2, cx1:cx2] = cv2.resize(cam_patch, (cx2 - cx1, cy2 - cy1))
        if np.max(cam_resized) > 0:
            cam_resized = cam_resized / np.max(cam_resized)
    else:
        cam_resized = cv2.resize(cam, (w, h))

    heatmap_uint8 = np.uint8(255 * cam_resized)
    heatmap_bgr = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)

    overlay_rgb = np.uint8(0.6 * orig_np + 0.4 * heatmap_rgb)
    overlay_pil = Image.fromarray(overlay_rgb)

    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    overlay_pil.save(out_file, format="PNG")
    return out_file
