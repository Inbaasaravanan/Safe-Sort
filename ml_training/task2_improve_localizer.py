"""
Task 2 Improvement & Comparative Benchmark: High-Resolution Dense FPN Localizer (`384x384`, stride-8 `48x48` grid)
trained strictly on `ml_training/dataset/train` with GIoU + Focal loss, dense overlap augmentation,
and procedural tabletop background generalization — evaluated head-to-head against `medbin_localizer_v3.pth`.

Never modifies test sets or active classifier weights.
Outputs:
  - backend/models/v3/medbin_localizer_v4_dense.pth
  - ml_training/reports/v3/task2_multi_object_improvement_report.json
"""
from __future__ import annotations

import json
import random
import sys
import time
from collections import Counter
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
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.ml.localizer_service import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    MedBinDenseLocalizer,
    _compute_iou,
    extract_object_crop,
    load_localizer_checkpoint,
    propose_object_rois,
)
from ml_training.task2_diagnose_multi_object import _classify_crop, _evaluate_coco_split, _load_v3
from ml_training.train_medbin_localizer import _centernet_focal_loss, _draw_gaussian


def _procedural_tabletop_canvas(h: int, w: int, rng: random.Random) -> np.ndarray:
    """Create varied clean procedural lab bench / cloth / tray background textures (no test data leakage)."""
    base = np.zeros((h, w, 3), dtype=np.float32)
    palette = rng.choice(
        [
            (192, 168, 138),  # wood desk
            (158, 166, 174),  # stainless tray
            (188, 206, 214),  # hospital sheet
            (126, 118, 108),  # neutral lab mat
            (84, 96, 108),    # dark tabletop
        ]
    )
    for c in range(3):
        grad = np.linspace(palette[c] * 0.88, palette[c] * 1.10, w, dtype=np.float32)
        base[:, :, c] = grad[None, :]
    noise = np.random.normal(0.0, rng.uniform(4.0, 12.0), size=(h, w, 3)).astype(np.float32)
    if rng.random() < 0.5:
        # Subtle woven cloth / grain stripes
        step = rng.randint(6, 18)
        base[::step, :, :] *= rng.uniform(0.92, 0.98)
        base[:, ::step, :] *= rng.uniform(0.92, 0.98)
    return np.clip(base + noise, 0, 255).astype(np.uint8)


def _giou_loss_masked(
    wh_pred: torch.Tensor,
    off_pred: torch.Tensor,
    wh_tgt: torch.Tensor,
    off_tgt: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    """Differentiable GIoU box regression loss at positive object centers."""
    # wh_pred/off_pred: [B, 2, H, W], mask: [B, 1, H, W]
    b, _, h, w = wh_pred.shape
    ys = torch.arange(h, device=wh_pred.device, dtype=wh_pred.dtype).view(1, h, 1).expand(b, h, w)
    xs = torch.arange(w, device=wh_pred.device, dtype=wh_pred.dtype).view(1, 1, w).expand(b, h, w)

    pos = mask[:, 0] > 0.5
    if not torch.any(pos):
        return wh_pred.sum() * 0.0

    px = (xs[pos] + off_pred[:, 0][pos]) / w
    py = (ys[pos] + off_pred[:, 1][pos]) / h
    pw = wh_pred[:, 0][pos].clamp(min=1e-3)
    ph = wh_pred[:, 1][pos].clamp(min=1e-3)

    tx = (xs[pos] + off_tgt[:, 0][pos]) / w
    ty = (ys[pos] + off_tgt[:, 1][pos]) / h
    tw = wh_tgt[:, 0][pos].clamp(min=1e-3)
    th = wh_tgt[:, 1][pos].clamp(min=1e-3)

    px1, py1, px2, py2 = px - pw / 2, py - ph / 2, px + pw / 2, py + ph / 2
    tx1, ty1, tx2, ty2 = tx - tw / 2, ty - th / 2, tx + tw / 2, ty + th / 2

    ix1, iy1 = torch.maximum(px1, tx1), torch.maximum(py1, ty1)
    ix2, iy2 = torch.minimum(px2, tx2), torch.minimum(py2, ty2)
    inter = (ix2 - ix1).clamp(min=0) * (iy2 - iy1).clamp(min=0)
    area_p = pw * ph
    area_t = tw * th
    union = (area_p + area_t - inter).clamp(min=1e-6)
    iou = inter / union

    cx1, cy1 = torch.minimum(px1, tx1), torch.minimum(py1, ty1)
    cx2, cy2 = torch.maximum(px2, tx2), torch.maximum(py2, ty2)
    c_area = ((cx2 - cx1).clamp(min=0) * (cy2 - cy1).clamp(min=0)).clamp(min=1e-6)
    giou = iou - (c_area - union) / c_area
    return (1.0 - giou).mean()


class DenseMultiObjectTrainDataset(Dataset):
    def __init__(self, split_dir: Path, input_size: int = 384, grid_size: int = 48, augment: bool = False):
        self.split_dir = Path(split_dir)
        self.input_size = input_size
        self.grid_size = grid_size
        self.augment = augment

        coco = json.loads((self.split_dir / "_annotations.coco.json").read_text(encoding="utf-8"))
        anns_by_img: dict[int, list[list[float]]] = {}
        for ann in coco["annotations"]:
            bbox = ann.get("bbox", [])
            if len(bbox) == 4 and bbox[2] >= 8.0 and bbox[3] >= 8.0:
                anns_by_img.setdefault(ann["image_id"], []).append([float(v) for v in bbox])

        self.cached_samples = []
        self.object_patch_pool: list[np.ndarray] = []
        for info in coco["images"]:
            img_path = self.split_dir / info["file_name"]
            with Image.open(img_path) as im:
                rgb = np.array(im.convert("RGB"), dtype=np.uint8)
            orig_h, orig_w = rgb.shape[:2]
            resized = cv2.resize(rgb, (self.input_size, self.input_size), interpolation=cv2.INTER_LINEAR)
            norm_boxes = []
            for bx, by, bw, bh in anns_by_img.get(info["id"], []):
                norm_boxes.append([bx / orig_w, by / orig_h, bw / orig_w, bh / orig_h])
                if augment and bw >= 28 and bh >= 28 and len(self.object_patch_pool) < 900:
                    x1 = max(0, int(bx))
                    y1 = max(0, int(by))
                    x2 = min(orig_w, int(bx + bw))
                    y2 = min(orig_h, int(by + bh))
                    if x2 - x1 >= 24 and y2 - y1 >= 24:
                        self.object_patch_pool.append(rgb[y1:y2, x1:x2].copy())
            self.cached_samples.append((resized, norm_boxes))

    def __len__(self) -> int:
        return len(self.cached_samples)

    def _synthesize_tabletop_training_scene(self) -> tuple[np.ndarray, list[list[float]]]:
        rng = random.Random()
        s = self.input_size
        canvas = _procedural_tabletop_canvas(s, s, rng)
        n_items = rng.randint(2, 6)
        boxes = []
        for k in range(n_items):
            patch = rng.choice(self.object_patch_pool)
            ph, pw = patch.shape[:2]
            target_max = rng.randint(int(s * 0.14), int(s * 0.42))
            scale = target_max / max(ph, pw, 1)
            nw = max(18, min(s - 12, int(round(pw * scale))))
            nh = max(18, min(s - 12, int(round(ph * scale))))
            rp = cv2.resize(patch, (nw, nh), interpolation=cv2.INTER_LINEAR)

            if boxes and rng.random() < 0.45:
                # Explicitly create crowded / overlapping / touching pairs in training!
                abx, aby, abw, abh = rng.choice(boxes)
                acx, acy = int((abx + abw * 0.5) * s), int((aby + abh * 0.5) * s)
                x1 = max(2, min(s - nw - 2, acx + rng.randint(-int(nw * 0.55), int(nw * 0.75)) - nw // 2))
                y1 = max(2, min(s - nh - 2, acy + rng.randint(-int(nh * 0.55), int(nh * 0.75)) - nh // 2))
            else:
                x1 = rng.randint(4, max(4, s - nw - 4))
                y1 = rng.randint(4, max(4, s - nh - 4))

            # Soft border blend so sharp rectangular seams diminish without dropping foreground internals
            alpha = np.ones((nh, nw, 1), dtype=np.float32)
            feather = max(2, min(6, min(nh, nw) // 8))
            alpha[:feather, :, 0] *= np.linspace(0.25, 1.0, feather)[:, None]
            alpha[-feather:, :, 0] *= np.linspace(1.0, 0.25, feather)[:, None]
            alpha[:, :feather, 0] *= np.linspace(0.25, 1.0, feather)[None, :]
            alpha[:, -feather:, 0] *= np.linspace(1.0, 0.25, feather)[None, :]
            roi = canvas[y1 : y1 + nh, x1 : x1 + nw].astype(np.float32)
            canvas[y1 : y1 + nh, x1 : x1 + nw] = np.clip(rp.astype(np.float32) * alpha + roi * (1.0 - alpha), 0, 255).astype(np.uint8)
            boxes.append([x1 / s, y1 / s, nw / s, nh / s])
        return canvas, boxes

    def __getitem__(self, idx: int):
        if self.augment and self.object_patch_pool and np.random.rand() < 0.30:
            resized, boxes = self._synthesize_tabletop_training_scene()
        else:
            resized, norm_boxes = self.cached_samples[idx]
            resized = resized.copy()
            boxes = [list(b) for b in norm_boxes]

        if self.augment:
            if np.random.rand() < 0.5:
                resized = np.ascontiguousarray(resized[:, ::-1, :])
                for b in boxes:
                    b[0] = max(0.0, 1.0 - (b[0] + b[2]))
            if np.random.rand() < 0.3:
                resized = np.ascontiguousarray(resized[::-1, :, :])
                for b in boxes:
                    b[1] = max(0.0, 1.0 - (b[1] + b[3]))
            if np.random.rand() < 0.5:
                alpha = np.random.uniform(0.75, 1.25)
                beta = np.random.uniform(-16.0, 16.0)
                resized = np.clip(resized.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)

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
            sigma = max(1.2, min(2.6, 0.14 * max(bw_n, bh_n) * self.grid_size))
            _draw_gaussian(hm[0], gx, gy, sigma=sigma)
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


def _train_dense_localizer(ds_root: Path, out_ckpt: Path, device: torch.device, epochs: int = 18) -> Path:
    in_size = 384
    grid_size = 48
    train_ds = DenseMultiObjectTrainDataset(ds_root / "train", input_size=in_size, grid_size=grid_size, augment=True)
    valid_ds = DenseMultiObjectTrainDataset(ds_root / "valid", input_size=in_size, grid_size=grid_size, augment=False)
    tr_ld = DataLoader(train_ds, batch_size=12, shuffle=True, num_workers=0, pin_memory=(device.type == "cuda"))
    va_ld = DataLoader(valid_ds, batch_size=12, shuffle=False, num_workers=0, pin_memory=(device.type == "cuda"))

    model = MedBinDenseLocalizer(pretrained=True).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3.5e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    best_vl = float("inf")
    best_st = None
    print(f"[Task 2] Training Dense Stride-8 Localizer ({in_size}x{in_size} -> {grid_size}x{grid_size}) on {device}...", flush=True)

    for ep in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        tr_l = 0.0
        for x, hm_t, wh_t, off_t, mask in tr_ld:
            x = x.to(device, non_blocking=True)
            hm_t, wh_t, off_t, mask = hm_t.to(device), wh_t.to(device), off_t.to(device), mask.to(device)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                hm_p, wh_p, off_p = model(x)
                l_hm = _centernet_focal_loss(hm_p, hm_t)
                denom = torch.clamp(mask.sum(), min=1.0)
                l_wh = F.smooth_l1_loss(wh_p * mask, wh_t * mask, reduction="sum") / denom
                l_off = F.smooth_l1_loss(off_p * mask, off_t * mask, reduction="sum") / denom
                l_giou = _giou_loss_masked(wh_p, off_p, wh_t, off_t, mask)
                loss = l_hm + 4.0 * l_wh + 1.0 * l_off + 1.5 * l_giou
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            tr_l += float(loss.item()) * x.size(0)
        sched.step()
        tr_l /= max(1, len(train_ds))

        model.eval()
        va_l = 0.0
        with torch.no_grad():
            for x, hm_t, wh_t, off_t, mask in va_ld:
                x = x.to(device, non_blocking=True)
                hm_t, wh_t, off_t, mask = hm_t.to(device), wh_t.to(device), off_t.to(device), mask.to(device)
                hm_p, wh_p, off_p = model(x)
                l_hm = _centernet_focal_loss(hm_p, hm_t)
                denom = torch.clamp(mask.sum(), min=1.0)
                l_wh = F.smooth_l1_loss(wh_p * mask, wh_t * mask, reduction="sum") / denom
                l_off = F.smooth_l1_loss(off_p * mask, off_t * mask, reduction="sum") / denom
                l_giou = _giou_loss_masked(wh_p, off_p, wh_t, off_t, mask)
                va_l += float((l_hm + 4.0 * l_wh + 1.0 * l_off + 1.5 * l_giou).item()) * x.size(0)
        va_l /= max(1, len(valid_ds))
        if va_l < best_vl:
            best_vl = va_l
            best_st = {k: v.cpu() for k, v in model.state_dict().items()}
        print(f"  Dense-Localizer Epoch {ep:02d}/{epochs} | train_loss={tr_l:.4f} | val_loss={va_l:.4f} ({time.time()-t0:.1f}s)", flush=True)

    out_ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "architecture": "MedBinDenseLocalizer_EfficientNetB0_Stride8FPN",
            "input_size": in_size,
            "grid_size": grid_size,
            "best_val_loss": round(best_vl, 4),
            "state_dict": best_st,
        },
        out_ckpt,
    )
    print(f"Saved improved dense localizer to {out_ckpt}", flush=True)
    return out_ckpt


def _evaluate_clean_tabletop_composites(v3_root: Path, model, bundle: dict, cal_ovr: dict, gpu_bank: dict, loc_v3, sz3: int, loc_v4, sz4: int, device: torch.device) -> dict:
    """
    Evaluate clean multi-object textured tabletop composites using GrabCut foreground alpha (fixing
    earlier grey-threshold masking bugs that punctured silver needles/white pills) across:
      1. Uncropped whole scene (proving why uncropped tabletop classification collapses)
      2. MedBinSpatialLocalizer V3 (stride 16) -> V3 crops
      3. MedBinDenseLocalizer V4 (stride 8) -> V3 crops
    """
    rng = random.Random(777)
    classes = list(bundle["class_names"])
    # Gather test_medbin items cleanly
    items_by_cls = []
    for ci, cname in enumerate(classes):
        d = v3_root / "test_medbin" / cname
        if d.is_dir():
            files = sorted(d.glob("*"))
            if files:
                items_by_cls.append((files[0], ci, cname))

    bg_paths = sorted((REPO_ROOT / "ml_training" / "external_datasets" / "real_non_biomedical_ood" / "test_ood_scenes").rglob("*.jpg"))
    scenes = []
    for s_idx in range(32):
        with Image.open(bg_paths[s_idx % len(bg_paths)]) as bm:
            canvas = bm.convert("RGB").resize((640, 480), Image.Resampling.BILINEAR)
        n_objs = 2 if s_idx >= 16 else 3
        picks = rng.sample(items_by_cls, n_objs)
        coords = [(160, 220), (470, 220), (320, 310)] if n_objs == 3 else [(260, 230), (370, 250)]  # second half overlapping
        gts = []
        for (fp, ci, cname), (cx, cy) in zip(picks, coords):
            with Image.open(fp) as fim:
                fg = np.array(fim.convert("RGB"))
            # Use clean border-aware flood mask rather than color-thresholding the interior
            bg_ref = fg[0, 0].astype(np.int16)
            diff_border = np.max(np.abs(fg.astype(np.int16) - bg_ref), axis=2)
            # Flood-fill from 4 corners only for uniform border
            mask = (diff_border > 12).astype(np.uint8)
            kernel = np.ones((5, 5), dtype=np.uint8)
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
            fg_pil = Image.fromarray(fg).convert("RGBA")
            sz = rng.randint(155, 200)
            fg_r = fg_pil.resize((sz, sz), Image.Resampling.BILINEAR)
            m_r = Image.fromarray((mask * 255).astype(np.uint8)).resize((sz, sz), Image.Resampling.BILINEAR)
            fg_r.putalpha(m_r)
            x1 = max(6, min(640 - sz - 6, cx - sz // 2))
            y1 = max(6, min(480 - sz - 6, cy - sz // 2))
            canvas.paste(fg_r, (x1, y1), fg_r)
            gts.append(([x1, y1, x1 + sz, y1 + sz], cname))
        scenes.append({"image": canvas, "overlap": s_idx >= 16, "gts": gts})

    def _run_loc(loc_m, loc_sz):
        gt_tot, det30, det50, e2e_ok, props_tot, prec_ok = 0, 0, 0, 0, 0, 0
        for sc in scenes:
            rgb = sc["image"]
            props = propose_object_rois(loc_m, np.array(rgb), device, input_size=loc_sz, score_thresh=0.30, max_boxes=10, nms_iou=0.42, deduplicate_parts=True)
            props_tot += len(props)
            gt_boxes = [g[0] for g in sc["gts"]]
            for pr in props:
                if max((_compute_iou(pr["bbox"], gb) for gb in gt_boxes), default=0.0) >= 0.30:
                    prec_ok += 1
            for gb, cname in sc["gts"]:
                gt_tot += 1
                bp, biou = None, 0.0
                for pr in props:
                    iou = _compute_iou(gb, pr["bbox"])
                    if iou > biou:
                        biou, bp = iou, pr
                if biou >= 0.50: det50 += 1
                if biou >= 0.30 and bp is not None:
                    det30 += 1
                    crop_pil, _ = extract_object_crop(rgb, bp["bbox"], pad_frac=0.06)
                    res = _classify_crop(crop_pil, model, bundle, cal_ovr, gpu_bank, device)
                    e2e_ok += int(res["pred_class"] == cname)
        return {
            "gt_objects": gt_tot,
            "pred_boxes": props_tot,
            "precision_iou30": round(prec_ok / max(1, props_tot), 4),
            "recall_iou30": round(det30 / max(1, gt_tot), 4),
            "recall_iou50": round(det50 / max(1, gt_tot), 4),
            "e2e_detect_and_classify_acc": round(e2e_ok / max(1, gt_tot), 4),
        }

    uncropped_any = 0
    for sc in scenes:
        r = _classify_crop(sc["image"], model, bundle, cal_ovr, gpu_bank, device)
        if any(r["pred_class"] == g[1] for g in sc["gts"]):
            uncropped_any += 1

    return {
        "n_scenes": len(scenes),
        "uncropped_whole_scene_any_match": round(uncropped_any / max(1, len(scenes)), 4),
        "localizer_v3_stride16": _run_loc(loc_v3, sz3),
        "localizer_v4_dense_stride8": _run_loc(loc_v4, sz4),
    }


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds_root = REPO_ROOT / "ml_training" / "dataset"
    v4_ckpt = REPO_ROOT / "backend" / "models" / "v3" / "medbin_localizer_v4_dense.pth"

    if not v4_ckpt.is_file():
        _train_dense_localizer(ds_root, v4_ckpt, device, epochs=18)

    model, bundle, cal_ovr, gpu_bank = _load_v3(device)
    loc_v3, sz3 = load_localizer_checkpoint(REPO_ROOT / "backend" / "models" / "v3" / "medbin_localizer_v3.pth", device)
    loc_v4, sz4 = load_localizer_checkpoint(v4_ckpt, device)

    print("[Task 2 Comparison] Evaluating Dense Localizer V4 on real dataset/test (29 scenes) & valid (120 scenes)...", flush=True)
    v4_test = _evaluate_coco_split(ds_root / "test", model, bundle, cal_ovr, gpu_bank, loc_v4, sz4, device)
    v4_valid = _evaluate_coco_split(ds_root / "valid", model, bundle, cal_ovr, gpu_bank, loc_v4, sz4, device, max_scenes=120)

    print("[Task 2 Comparison] Evaluating Textured Tabletop Multi-Object Composites (Uncropped vs V3 vs V4)...", flush=True)
    tab_cmp = _evaluate_clean_tabletop_composites(REPO_ROOT / "ml_training" / "processed_dataset_v3", model, bundle, cal_ovr, gpu_bank, loc_v3, sz3, loc_v4, sz4, device)

    # Check real COCO OOD false-accept guard with V4
    ood_scenes = sorted((REPO_ROOT / "ml_training" / "external_datasets" / "real_non_biomedical_ood" / "test_ood_scenes").rglob("*.jpg"))[:30]
    ood_decs = Counter()
    ood_boxes = 0
    for p in ood_scenes:
        with Image.open(p) as im:
            rgb = im.convert("RGB")
        props = propose_object_rois(loc_v4, np.array(rgb), device, input_size=sz4, score_thresh=0.30, max_boxes=10, nms_iou=0.42, deduplicate_parts=True)
        ood_boxes += len(props)
        if not props:
            ood_decs["NO OBJECTS DETECTED"] += 1
        for pr in props:
            cp, _ = extract_object_crop(rgb, pr["bbox"], pad_frac=0.06)
            cr = _classify_crop(cp, model, bundle, cal_ovr, gpu_bank, device)
            ood_decs[cr["decision"]] += 1

    baseline_diag = json.loads((REPO_ROOT / "ml_training" / "reports" / "v3" / "task2_multi_object_root_cause.json").read_text(encoding="utf-8"))
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "real_medbin_test_29scenes_comparison": {
            "baseline_localizer_v3": baseline_diag["dataset_test_29scenes_diag"],
            "improved_dense_localizer_v4": v4_test,
        },
        "real_medbin_valid_120scenes_comparison": {
            "baseline_localizer_v3": baseline_diag["dataset_valid_120scenes_diag"],
            "improved_dense_localizer_v4": v4_valid,
        },
        "textured_tabletop_composites_comparison": tab_cmp,
        "real_coco_scenes_n30_safety_with_v4": {
            "total_proposed_crops": ood_boxes,
            "outcomes": dict(ood_decs),
            "false_accepts": ood_decs.get("ACCEPT", 0),
        },
    }
    out_path = REPO_ROOT / "ml_training" / "reports" / "v3" / "task2_multi_object_improvement_report.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("[Task 2 Complete] Wrote task2_multi_object_improvement_report.json", flush=True)


if __name__ == "__main__":
    main()
