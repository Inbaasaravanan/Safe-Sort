"""Anchor-free EfficientNet-B0 spatial ROI localizer for real-world scenes.

Predicts class-agnostic biomedical waste object centers, normalized box extents,
and sub-cell offsets at stride-16 (20x20 grid over 320x320 input) trained on
MedBin's COCO bounding boxes without external weight downloads.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


class MedBinSpatialLocalizer(nn.Module):
    """Lightweight FPN-lite anchor-free ROI proposer on EfficientNet-B0."""

    def __init__(self, pretrained: bool = False):
        super().__init__()
        weights = EfficientNet_B0_Weights.DEFAULT if pretrained else None
        backbone = efficientnet_b0(weights=weights)
        self.stem_s16 = backbone.features[:6]  # stride 16 -> [B, 112, 20, 20]
        self.stem_s32 = backbone.features[6:8]  # stride 32 -> [B, 320, 10, 10]

        self.lat16 = nn.Conv2d(112, 128, kernel_size=1)
        self.lat32 = nn.Conv2d(320, 128, kernel_size=1)
        self.fuse = nn.Sequential(
            nn.Conv2d(128, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.SiLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.SiLU(inplace=True),
        )
        self.hm_head = nn.Conv2d(128, 1, kernel_size=1)
        self.wh_head = nn.Conv2d(128, 2, kernel_size=1)
        self.off_head = nn.Conv2d(128, 2, kernel_size=1)

        nn.init.constant_(self.hm_head.bias, -2.19)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        f16 = self.stem_s16(x)
        f32 = self.stem_s32(f16)
        up32 = F.interpolate(self.lat32(f32), size=f16.shape[-2:], mode="bilinear", align_corners=False)
        feat = self.fuse(self.lat16(f16) + up32)
        hm_logits = self.hm_head(feat)
        wh_norm = torch.sigmoid(self.wh_head(feat))
        off_norm = torch.sigmoid(self.off_head(feat))
        return hm_logits, wh_norm, off_norm


class MedBinDenseLocalizer(nn.Module):
    """High-resolution stride-8 FPN anchor-free ROI proposer on EfficientNet-B0 (48x48 at 384px)."""

    def __init__(self, pretrained: bool = False):
        super().__init__()
        weights = EfficientNet_B0_Weights.DEFAULT if pretrained else None
        backbone = efficientnet_b0(weights=weights)
        self.stem_s8 = backbone.features[:4]    # stride 8  -> [B, 40, H/8, W/8]
        self.stem_s16 = backbone.features[4:6]  # stride 16 -> [B, 112, H/16, W/16]
        self.stem_s32 = backbone.features[6:8]  # stride 32 -> [B, 320, H/32, W/32]

        self.lat8 = nn.Conv2d(40, 128, kernel_size=1)
        self.lat16 = nn.Conv2d(112, 128, kernel_size=1)
        self.lat32 = nn.Conv2d(320, 128, kernel_size=1)
        self.fuse = nn.Sequential(
            nn.Conv2d(128, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.SiLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.SiLU(inplace=True),
        )
        self.hm_head = nn.Conv2d(128, 1, kernel_size=1)
        self.wh_head = nn.Conv2d(128, 2, kernel_size=1)
        self.off_head = nn.Conv2d(128, 2, kernel_size=1)
        nn.init.constant_(self.hm_head.bias, -2.19)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        f8 = self.stem_s8(x)
        f16 = self.stem_s16(f8)
        f32 = self.stem_s32(f16)
        p32 = self.lat32(f32)
        p16 = self.lat16(f16) + F.interpolate(p32, size=f16.shape[-2:], mode="bilinear", align_corners=False)
        p8 = self.lat8(f8) + F.interpolate(p16, size=f8.shape[-2:], mode="bilinear", align_corners=False)
        feat = self.fuse(p8)
        hm_logits = self.hm_head(feat)
        wh_norm = torch.sigmoid(self.wh_head(feat))
        off_norm = torch.sigmoid(self.off_head(feat))
        return hm_logits, wh_norm, off_norm


def _compute_iou(box_a: list[float], box_b: list[float]) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(1e-6, (ax2 - ax1) * (ay2 - ay1))
    area_b = max(1e-6, (bx2 - bx1) * (by2 - by1))
    return float(inter / (area_a + area_b - inter))


def _compute_iom(box_a: list[float], box_b: list[float]) -> float:
    """Intersection over Minimum area (detects sub-part fragments nested inside an object)."""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    iw = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    ih = max(0.0, min(ay2, by2) - max(ay1, by1))
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(1e-6, (ax2 - ax1) * (ay2 - ay1))
    area_b = max(1e-6, (bx2 - bx1) * (by2 - by1))
    return float(inter / min(area_a, area_b))


def deduplicate_proposals(
    proposals: list[dict[str, Any]],
    nms_iou: float = 0.42,
    containment_iom: float = 0.55,
    max_part_area_ratio: float = 0.45,
) -> list[dict[str, Any]]:
    """
    Remove overlapping duplicate boxes (IoU > nms_iou) and suppress small nested
    part fragments inside larger object boxes without discarding distinct overlapping objects.
    """
    if not proposals:
        return []

    # Sort larger primary object candidates carefully alongside confidence so parent objects absorb tiny parts
    ordered = sorted(
        proposals,
        key=lambda item: float(item["score"]) * (max(float(item.get("area_ratio", 0.01)), 0.01) ** 0.25),
        reverse=True,
    )
    kept: list[dict[str, Any]] = []
    for cand in ordered:
        cb = cand["bbox"]
        ca = max(1, (cb[2] - cb[0]) * (cb[3] - cb[1]))
        duplicate = False
        for prev in kept:
            pb = prev["bbox"]
            pa = max(1, (pb[2] - pb[0]) * (pb[3] - pb[1]))
            if _compute_iou(cb, pb) > nms_iou:
                duplicate = True
                break
            if (
                _compute_iom(cb, pb) >= containment_iom
                and (min(ca, pa) / max(ca, pa)) < max_part_area_ratio
            ):
                duplicate = True
                break
        if not duplicate:
            kept.append(cand)

    kept.sort(key=lambda item: float(item["score"]), reverse=True)
    return kept


def extract_object_crop(
    rgb_image,
    bbox: list[int],
    pad_frac: float = 0.06,
):
    """Safely extract a slightly padded PIL RGB crop for a single detected bounding box."""
    orig_w, orig_h = rgb_image.size
    x1, y1, x2, y2 = [int(v) for v in bbox]
    bw = max(1, x2 - x1)
    bh = max(1, y2 - y1)
    pad_x = max(4, int(round(bw * pad_frac)))
    pad_y = max(4, int(round(bh * pad_frac)))
    cx1 = max(0, x1 - pad_x)
    cy1 = max(0, y1 - pad_y)
    cx2 = min(orig_w, x2 + pad_x)
    cy2 = min(orig_h, y2 + pad_y)
    return rgb_image.crop((cx1, cy1, cx2, cy2)), [cx1, cy1, cx2, cy2]


def load_localizer_checkpoint(
    checkpoint_path: str | Path, device: torch.device
) -> tuple[nn.Module, int]:
    bundle = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    input_size = int(bundle.get("input_size", 320))
    arch = bundle.get("architecture", "MedBinSpatialLocalizer_EfficientNetB0_FPN")
    if "Dense" in arch:
        model: nn.Module = MedBinDenseLocalizer(pretrained=False)
    else:
        model = MedBinSpatialLocalizer(pretrained=False)
    model.load_state_dict(bundle["state_dict"])
    model.to(device)
    model.eval()
    return model, input_size


def propose_object_rois(
    model: MedBinSpatialLocalizer,
    rgb_np: np.ndarray,
    device: torch.device,
    input_size: int = 320,
    score_thresh: float = 0.35,
    max_boxes: int = 5,
    nms_iou: float = 0.45,
    deduplicate_parts: bool = False,
    return_stats: bool = False,
) -> list[dict[str, Any]] | tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run anchor-free ROI localization on an RGB numpy image."""
    orig_h, orig_w = rgb_np.shape[:2]
    resized = cv2.resize(rgb_np, (input_size, input_size), interpolation=cv2.INTER_LINEAR)
    x = (resized.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
    tensor_in = torch.from_numpy(np.transpose(x, (2, 0, 1))).unsqueeze(0).to(device)

    with torch.inference_mode():
        hm_logits, wh_norm, off_norm = model(tensor_in)
        hm = torch.sigmoid(hm_logits)
        max_hm_score = float(hm.max().item())
        # 3x3 local-maximum peak pooling
        hmax = F.max_pool2d(hm, kernel_size=3, stride=1, padding=1)
        peaks = (hm == hmax).float() * hm
        peaks_np = peaks[0, 0].cpu().numpy()
        wh_np = wh_norm[0].cpu().numpy()
        off_np = off_norm[0].cpu().numpy()

    gh, gw = peaks_np.shape
    raw_proposals = []
    for gy in range(gh):
        for gx in range(gw):
            sc = float(peaks_np[gy, gx])
            if sc < score_thresh:
                continue
            cx = (gx + float(off_np[0, gy, gx])) / gw
            cy = (gy + float(off_np[1, gy, gx])) / gh
            bw = max(0.05, float(wh_np[0, gy, gx]))
            bh = max(0.05, float(wh_np[1, gy, gx]))

            x1 = max(0, int(round((cx - bw / 2.0) * orig_w)))
            y1 = max(0, int(round((cy - bh / 2.0) * orig_h)))
            x2 = min(orig_w, int(round((cx + bw / 2.0) * orig_w)))
            y2 = min(orig_h, int(round((cy + bh / 2.0) * orig_h)))
            if x2 - x1 < 12 or y2 - y1 < 12:
                continue
            raw_proposals.append(
                {
                    "bbox": [x1, y1, x2, y2],
                    "score": round(sc, 4),
                    "area_ratio": round(((x2 - x1) * (y2 - y1)) / max(1, orig_w * orig_h), 4),
                }
            )

    if deduplicate_parts:
        kept = deduplicate_proposals(raw_proposals, nms_iou=nms_iou)[:max_boxes]
    else:
        raw_proposals.sort(key=lambda item: item["score"], reverse=True)
        kept = []
        for cand in raw_proposals:
            if any(_compute_iou(cand["bbox"], prev["bbox"]) > nms_iou for prev in kept):
                continue
            kept.append(cand)
            if len(kept) >= max_boxes:
                break
    if return_stats:
        return kept, {"max_heatmap_score": round(max_hm_score, 4), "raw_candidates": len(raw_proposals)}
    return kept
