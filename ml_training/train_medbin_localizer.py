"""Train Anchor-Free EfficientNet-B0 Spatial ROI Localizer on MedBin COCO Scenes.

Trains on full 640x640 scenes (ml_training/dataset/{train,valid,test}/_annotations.coco.json)
to detect 1..N biomedical waste object bounding boxes cleanly on RTX 2050 CUDA.

Outputs:
  - backend/models/v3/medbin_localizer_v3.pth
  - ml_training/reports/v3/localizer_evaluation_report.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "backend") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "backend"))

from app.ml.localizer_service import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    MedBinSpatialLocalizer,
    _compute_iou,
    propose_object_rois,
)


def _draw_gaussian(heatmap: np.ndarray, cx: int, cy: int, sigma: float = 1.5) -> None:
    gh, gw = heatmap.shape
    radius = max(1, int(round(2.5 * sigma)))
    for dy in range(-radius, radius + 1):
        yy = cy + dy
        if yy < 0 or yy >= gh:
            continue
        for dx in range(-radius, radius + 1):
            xx = cx + dx
            if xx < 0 or xx >= gw:
                continue
            val = float(np.exp(-(dx * dx + dy * dy) / (2.0 * sigma * sigma)))
            if val > heatmap[yy, xx]:
                heatmap[yy, xx] = val


class MedBinSceneDetectionDataset(Dataset):
    def __init__(self, split_dir: Path, input_size: int = 320, grid_size: int = 20, augment: bool = False):
        self.split_dir = Path(split_dir)
        self.input_size = input_size
        self.grid_size = grid_size
        self.augment = augment

        coco = json.loads((self.split_dir / "_annotations.coco.json").read_text(encoding="utf-8"))
        self.images = coco["images"]
        anns_by_img: dict[int, list[list[float]]] = {}
        for ann in coco["annotations"]:
            bbox = ann.get("bbox", [])
            if len(bbox) == 4 and bbox[2] >= 8.0 and bbox[3] >= 8.0:
                anns_by_img.setdefault(ann["image_id"], []).append([float(v) for v in bbox])
        self.anns_by_img = anns_by_img

        # Preload resized 320x320 RGB arrays in RAM once (~640 MB total) so I/O never stalls GPU
        self.cached_samples = []
        for info in self.images:
            img_path = self.split_dir / info["file_name"]
            with Image.open(img_path) as im:
                rgb = np.array(im.convert("RGB"), dtype=np.uint8)
            orig_h, orig_w = rgb.shape[:2]
            resized = cv2.resize(rgb, (self.input_size, self.input_size), interpolation=cv2.INTER_LINEAR)
            norm_boxes = []
            for bx, by, bw, bh in anns_by_img.get(info["id"], []):
                norm_boxes.append([bx / orig_w, by / orig_h, bw / orig_w, bh / orig_h])
            self.cached_samples.append((resized, norm_boxes))

    def __len__(self) -> int:
        return len(self.cached_samples)

    def __getitem__(self, idx: int):
        resized, norm_boxes = self.cached_samples[idx]
        resized = resized.copy()
        boxes = [list(b) for b in norm_boxes]

        if self.augment and np.random.rand() < 0.5:
            resized = np.ascontiguousarray(resized[:, ::-1, :])
            for b in boxes:
                b[0] = max(0.0, 1.0 - (b[0] + b[2]))

        if self.augment and np.random.rand() < 0.4:
            alpha = np.random.uniform(0.85, 1.15)
            resized = np.clip(resized.astype(np.float32) * alpha, 0, 255).astype(np.uint8)

        x = (resized.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
        x_tensor = torch.from_numpy(np.transpose(x, (2, 0, 1)))

        hm = np.zeros((1, self.grid_size, self.grid_size), dtype=np.float32)
        wh = np.zeros((2, self.grid_size, self.grid_size), dtype=np.float32)
        off = np.zeros((2, self.grid_size, self.grid_size), dtype=np.float32)
        reg_mask = np.zeros((1, self.grid_size, self.grid_size), dtype=np.float32)

        for bx_n, by_n, bw_n, bh_n in boxes:
            cx_norm = np.clip(bx_n + bw_n / 2.0, 0.0, 0.999)
            cy_norm = np.clip(by_n + bh_n / 2.0, 0.0, 0.999)
            gx_f = cx_norm * self.grid_size
            gy_f = cy_norm * self.grid_size
            gx = min(self.grid_size - 1, int(gx_f))
            gy = min(self.grid_size - 1, int(gy_f))
            _draw_gaussian(hm[0], gx, gy, sigma=1.35)
            wh[0, gy, gx] = np.clip(bw_n, 0.02, 1.0)
            wh[1, gy, gx] = np.clip(bh_n, 0.02, 1.0)
            off[0, gy, gx] = float(gx_f - gx)
            off[1, gy, gx] = float(gy_f - gy)
            reg_mask[0, gy, gx] = 1.0

        return (
            x_tensor,
            torch.from_numpy(hm),
            torch.from_numpy(wh),
            torch.from_numpy(off),
            torch.from_numpy(reg_mask),
        )


def _centernet_focal_loss(hm_logits: torch.Tensor, hm_targets: torch.Tensor) -> torch.Tensor:
    probs = torch.clamp(torch.sigmoid(hm_logits), min=1e-4, max=1.0 - 1e-4)
    pos_mask = (hm_targets >= 0.99).float()
    neg_mask = (hm_targets < 0.99).float()
    pos_loss = -torch.log(probs) * torch.pow(1.0 - probs, 2.0) * pos_mask
    neg_weight = torch.pow(1.0 - hm_targets, 4.0)
    neg_loss = -torch.log(1.0 - probs) * torch.pow(probs, 2.0) * neg_weight * neg_mask
    num_pos = torch.clamp(pos_mask.sum(), min=1.0)
    return (pos_loss.sum() + neg_loss.sum()) / num_pos


def evaluate_localizer_split(
    model: MedBinSpatialLocalizer,
    split_dir: Path,
    device: torch.device,
    input_size: int = 320,
    score_thresh: float = 0.30,
) -> dict:
    coco = json.loads((split_dir / "_annotations.coco.json").read_text(encoding="utf-8"))
    anns_by_img: dict[int, list[list[float]]] = {}
    for ann in coco["annotations"]:
        b = ann.get("bbox", [])
        if len(b) == 4 and b[2] >= 8.0 and b[3] >= 8.0:
            anns_by_img.setdefault(ann["image_id"], []).append(
                [b[0], b[1], b[0] + b[2], b[1] + b[3]]
            )

    total_gt = 0
    matched_iou50 = 0
    matched_iou30 = 0
    best_ious = []
    latencies_ms = []

    model.eval()
    for info in coco["images"]:
        gt_boxes = anns_by_img.get(info["id"], [])
        if not gt_boxes:
            continue
        with Image.open(split_dir / info["file_name"]) as im:
            rgb = np.array(im.convert("RGB"), dtype=np.uint8)

        t0 = time.perf_counter()
        props = propose_object_rois(
            model, rgb, device, input_size=input_size, score_thresh=score_thresh, max_boxes=12
        )
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        pred_boxes = [p["bbox"] for p in props]

        for gt in gt_boxes:
            total_gt += 1
            best_iou = max((_compute_iou(gt, pb) for pb in pred_boxes), default=0.0)
            best_ious.append(best_iou)
            if best_iou >= 0.50:
                matched_iou50 += 1
            if best_iou >= 0.30:
                matched_iou30 += 1

    return {
        "scene_images": len(coco["images"]),
        "total_gt_boxes": total_gt,
        "recall_at_iou50": round(matched_iou50 / max(1, total_gt), 4),
        "recall_at_iou30": round(matched_iou30 / max(1, total_gt), 4),
        "mean_best_iou": round(float(np.mean(best_ious)) if best_ious else 0.0, 4),
        "mean_latency_ms": round(float(np.mean(latencies_ms)) if latencies_ms else 0.0, 2),
    }


def main():
    parser = argparse.ArgumentParser(description="Train EfficientNet-B0 anchor-free MedBin localizer.")
    parser.add_argument("--dataset-dir", default="ml_training/dataset")
    parser.add_argument("--out-ckpt", default="backend/models/v3/medbin_localizer_v3.pth")
    parser.add_argument("--out-report", default="ml_training/reports/v3/localizer_evaluation_report.json")
    parser.add_argument("--epochs", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--input-size", type=int, default=320)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds_root = Path(args.dataset_dir).resolve()
    train_ds = MedBinSceneDetectionDataset(ds_root / "train", input_size=args.input_size, augment=True)
    valid_ds = MedBinSceneDetectionDataset(ds_root / "valid", input_size=args.input_size, augment=False)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0, pin_memory=torch.cuda.is_available())
    valid_loader = DataLoader(valid_ds, batch_size=args.batch_size, shuffle=False, num_workers=0, pin_memory=torch.cuda.is_available())

    model = MedBinSpatialLocalizer(pretrained=True).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=4e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    best_val_loss = float("inf")
    best_state = None
    history = []

    print(
        f"Training MedBin Spatial Localizer on {device} | train_scenes={len(train_ds)} | valid_scenes={len(valid_ds)}",
        flush=True,
    )
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        tr_loss = 0.0
        for x, hm_t, wh_t, off_t, mask in train_loader:
            x = x.to(device, non_blocking=True)
            hm_t, wh_t, off_t, mask = (
                hm_t.to(device, non_blocking=True),
                wh_t.to(device, non_blocking=True),
                off_t.to(device, non_blocking=True),
                mask.to(device, non_blocking=True),
            )
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                hm_p, wh_p, off_p = model(x)
                l_hm = _centernet_focal_loss(hm_p, hm_t)
                denom = torch.clamp(mask.sum(), min=1.0)
                l_wh = F.smooth_l1_loss(wh_p * mask, wh_t * mask, reduction="sum") / denom
                l_off = F.smooth_l1_loss(off_p * mask, off_t * mask, reduction="sum") / denom
                loss = l_hm + 5.0 * l_wh + 1.0 * l_off
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            tr_loss += float(loss.item()) * x.size(0)
        sched.step()
        tr_loss /= max(1, len(train_ds))

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for x, hm_t, wh_t, off_t, mask in valid_loader:
                x = x.to(device)
                hm_t, wh_t, off_t, mask = hm_t.to(device), wh_t.to(device), off_t.to(device), mask.to(device)
                hm_p, wh_p, off_p = model(x)
                l_hm = _centernet_focal_loss(hm_p, hm_t)
                denom = torch.clamp(mask.sum(), min=1.0)
                l_wh = F.smooth_l1_loss(wh_p * mask, wh_t * mask, reduction="sum") / denom
                l_off = F.smooth_l1_loss(off_p * mask, off_t * mask, reduction="sum") / denom
                val_loss += float((l_hm + 5.0 * l_wh + 1.0 * l_off).item()) * x.size(0)
        val_loss /= max(1, len(valid_ds))

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.cpu() for k, v in model.state_dict().items()}
        history.append({"epoch": epoch, "train_loss": round(tr_loss, 4), "val_loss": round(val_loss, 4)})
        print(f"  Epoch {epoch:02d}/{args.epochs} | train_loss={tr_loss:.4f} | val_loss={val_loss:.4f} ({time.time()-t0:.1f}s)", flush=True)

    model.load_state_dict(best_state)
    model.to(device)
    valid_eval = evaluate_localizer_split(model, ds_root / "valid", device, input_size=args.input_size)
    test_eval = evaluate_localizer_split(model, ds_root / "test", device, input_size=args.input_size)

    out_ckpt = Path(args.out_ckpt).resolve()
    out_ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "architecture": "MedBinSpatialLocalizer_EfficientNetB0_FPN",
            "input_size": args.input_size,
            "grid_size": 20,
            "best_val_loss": round(best_val_loss, 4),
            "valid_metrics": valid_eval,
            "test_metrics": test_eval,
            "state_dict": best_state,
        },
        out_ckpt,
    )

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "device": str(device),
        "checkpoint_path": str(out_ckpt),
        "best_val_loss": round(best_val_loss, 4),
        "valid_evaluation": valid_eval,
        "test_evaluation": test_eval,
        "history": history,
    }
    out_report = Path(args.out_report).resolve()
    out_report.parent.mkdir(parents=True, exist_ok=True)
    out_report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("Localizer evaluation:", json.dumps({"valid": valid_eval, "test": test_eval}, indent=2), flush=True)


if __name__ == "__main__":
    main()
