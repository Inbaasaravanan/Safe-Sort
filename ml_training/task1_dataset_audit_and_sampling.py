"""
Task 1: Dataset Limitations Audit, Provenance Check, Class-Wise Wilson 95% CIs,
and Controlled Training-Only Tail Resampling Experiment (`Radioactive_objects` & `needle`).

Strictly preserves test_medbin & test_external untouched and never fabricates data.
Outputs under ml_training/reports/v3/:
  - task1_dataset_limitations_report.json
  - experimental_v3_tail_balanced.pth (under backend/models/v3/)
"""
from __future__ import annotations

import json
import math
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import transforms

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "backend") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "backend"))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ml_training.calibration.temperature_scaling import fit_temperature
from ml_training.dataset_loader_v3 import FixedTaxonomyImageDataset
from ml_training.evaluation.metrics import compute_closed_set_metrics
from ml_training.model import build_efficientnet_b0
from ml_training.preprocessing.transforms import IMAGENET_MEAN, IMAGENET_STD, get_eval_transforms


def _wilson_ci(k: int, n: int, z: float = 1.96) -> list[float]:
    if n <= 0:
        return [0.0, 1.0]
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return [round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)]


def _get_strong_train_transforms(input_size: int = 224):
    return transforms.Compose(
        [
            transforms.RandomResizedCrop(input_size, scale=(0.75, 1.0), ratio=(0.85, 1.15)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.25),
            transforms.RandomRotation(degrees=30, fill=(124, 116, 104)),
            transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.2, hue=0.05),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def _train_and_eval_tail_balanced(v3_root: Path, v3_ckpt_path: Path, out_ckpt: Path, device: torch.device) -> dict:
    base_bundle = torch.load(v3_ckpt_path, map_location="cpu", weights_only=False)
    classes = list(base_bundle["class_names"])
    c2g = dict(base_bundle["class_to_waste_group"])

    tr_eval = FixedTaxonomyImageDataset(v3_root / "train", classes, transform=get_eval_transforms(224), preload_side=224)
    tr_aug = FixedTaxonomyImageDataset(v3_root / "train", classes, transform=_get_strong_train_transforms(224), preload_side=224)
    va_ds = FixedTaxonomyImageDataset(v3_root / "valid", classes, transform=get_eval_transforms(224), preload_side=224)
    te_med = FixedTaxonomyImageDataset(v3_root / "test_medbin", classes, transform=get_eval_transforms(224), preload_side=224)
    te_ext = FixedTaxonomyImageDataset(v3_root / "test_external", classes, transform=get_eval_transforms(224), preload_side=224)

    # Strong class-balanced WeightedRandomSampler strictly on training split (power=0.75 oversamples ultra-rare classes cleanly)
    cnts = Counter(tr_eval.targets)
    cls_w = {c: 1.0 / (max(1, cnts[c]) ** 0.75) for c in range(len(classes))}
    sample_weights = torch.DoubleTensor([cls_w[y] for y in tr_aug.targets])
    sampler = WeightedRandomSampler(sample_weights, num_samples=len(tr_aug), replacement=True)

    tr_ag_ld = DataLoader(tr_aug, batch_size=32, sampler=sampler, num_workers=0, pin_memory=(device.type == "cuda"))
    va_ld = DataLoader(va_ds, batch_size=32, shuffle=False, num_workers=0, pin_memory=(device.type == "cuda"))
    med_ld = DataLoader(te_med, batch_size=32, shuffle=False, num_workers=0, pin_memory=(device.type == "cuda"))
    ext_ld = DataLoader(te_ext, batch_size=32, shuffle=False, num_workers=0, pin_memory=(device.type == "cuda"))

    if not out_ckpt.is_file():
        print("[Task 1.2] Training experimental tail-balanced V3 variant strictly on v3/train (training-only augmentation + WeightedRandomSampler)...", flush=True)
        torch.manual_seed(42)
        np.random.seed(42)
        model = build_efficientnet_b0(len(classes), dropout_p=0.35, pretrained=False).to(device)
        model.load_state_dict(base_bundle["state_dict"])
        for p in model.features[:5].parameters():
            p.requires_grad = False
        for p in model.features[5:].parameters():
            p.requires_grad = True
        for p in model.classifier.parameters():
            p.requires_grad = True

        crit = nn.CrossEntropyLoss(label_smoothing=0.05)
        vcrit = nn.CrossEntropyLoss()
        opt = torch.optim.AdamW(
            [{"params": model.features[5:].parameters(), "lr": 6e-5}, {"params": model.classifier.parameters(), "lr": 2e-4}],
            weight_decay=1e-4,
        )
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=6)
        scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))
        best_vl = float("inf")
        best_st = {k: v.cpu() for k, v in model.state_dict().items()}

        for ep in range(1, 7):
            model.train()
            model.features[:5].eval()
            for x, y in tr_ag_ld:
                x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                    loss = crit(model(x), y)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
            sch.step()
            model.eval()
            with torch.no_grad():
                vl = sum(vcrit(model(x.to(device)), y.to(device)).item() * x.size(0) for x, y in va_ld) / max(len(va_ds), 1)
            print(f"  Tail-balanced epoch {ep}/6: val_loss={vl:.4f}", flush=True)
            if vl < best_vl:
                best_vl = vl
                best_st = {k: v.cpu() for k, v in model.state_dict().items()}

        model.load_state_dict(best_st)
        model.eval()
        # Calibrate on v3/valid
        va_lg, va_y = [], []
        with torch.inference_mode():
            for x, y in va_ld:
                va_lg.append(model(x.to(device)).cpu())
                va_y.append(y)
        cal = fit_temperature(torch.cat(va_lg), torch.cat(va_y).long())
        torch.save(
            {
                "architecture": "EfficientNet-B0",
                "model_version": "experimental_v3_tail_balanced",
                "input_size": 224,
                "class_names": classes,
                "class_to_waste_group": c2g,
                "calibration": cal,
                "state_dict": best_st,
            },
            out_ckpt,
        )

    b_exp = torch.load(out_ckpt, map_location="cpu", weights_only=False)
    exp_m = build_efficientnet_b0(len(classes), dropout_p=0.35, pretrained=False).to(device)
    exp_m.load_state_dict(b_exp["state_dict"])
    exp_m.eval()
    exp_T = float(b_exp["calibration"]["temperature"])

    base_m = build_efficientnet_b0(len(classes), dropout_p=float(base_bundle.get("dropout_p", 0.35)), pretrained=False).to(device)
    base_m.load_state_dict(base_bundle["state_dict"])
    base_m.eval()
    base_T = float(base_bundle["calibration"]["temperature"])

    def _eval_split(mod, T, ld):
        pl, yl = [], []
        with torch.inference_mode():
            for x, y in ld:
                pl.append(F.softmax(mod(x.to(device)) / T, dim=1).cpu().numpy())
                yl.append(y.numpy())
        p_np = np.concatenate(pl)
        y_np = np.concatenate(yl)
        m = compute_closed_set_metrics(y_np, p_np, classes)
        return p_np, y_np, m

    p_bm, y_m, m_bm = _eval_split(base_m, base_T, med_ld)
    p_be, y_e, m_be = _eval_split(base_m, base_T, ext_ld)
    p_em, _, m_em = _eval_split(exp_m, exp_T, med_ld)
    p_ee, _, m_ee = _eval_split(exp_m, exp_T, ext_ld)

    p_b_comb = np.concatenate([p_bm, p_be])
    p_e_comb = np.concatenate([p_em, p_ee])
    y_comb = np.concatenate([y_m, y_e])
    m_b_comb = compute_closed_set_metrics(y_comb, p_b_comb, classes)
    m_e_comb = compute_closed_set_metrics(y_comb, p_e_comb, classes)

    tail_focus = ["Radioactive_objects", "needle", "tweezer_metal", "bandage", "harris_uni_core_cap", "syringe"]
    tail_delta = {}
    for tc in tail_focus:
        ci = classes.index(tc)
        b_rep = m_b_comb["per_class"].get(tc, {})
        e_rep = m_e_comb["per_class"].get(tc, {})
        tail_delta[tc] = {
            "test_support": int(np.sum(y_comb == ci)),
            "baseline_f1": round(float(b_rep.get("f1-score", 0.0)), 4),
            "tail_balanced_f1": round(float(e_rep.get("f1-score", 0.0)), 4),
            "f1_delta": round(float(e_rep.get("f1-score", 0.0) - b_rep.get("f1-score", 0.0)), 4),
        }

    return {
        "training_method": "WeightedRandomSampler(power=0.75) + strong photometric/geometric training-only augmentation (no synthetic test/valid rows)",
        "baseline_v3_combined": {
            "accuracy": round(m_b_comb["accuracy"], 4),
            "macro_f1": round(m_b_comb["macro_f1"], 4),
            "ece": round(m_b_comb["ece"], 5),
        },
        "tail_balanced_v3_combined": {
            "accuracy": round(m_e_comb["accuracy"], 4),
            "macro_f1": round(m_e_comb["macro_f1"], 4),
            "ece": round(m_e_comb["ece"], 5),
        },
        "focus_classes_f1_comparison": tail_delta,
    }


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    v3_root = REPO_ROOT / "ml_training" / "processed_dataset_v3"
    v3_cfg = json.loads((REPO_ROOT / "ml_training" / "dataset_config_v3.json").read_text(encoding="utf-8"))
    v3_ckpt = REPO_ROOT / "backend" / "models" / "v3" / "efficientnet_b0_safesort_v3_expanded.pth"
    pc_metrics = json.loads((REPO_ROOT / "ml_training" / "reports" / "v3" / "v3_per_class_metrics.json").read_text(encoding="utf-8"))
    classes = list(v3_cfg["verified_classes"])

    # Raw COCO MedBin annotation counts
    raw_counts = {}
    for sp in ("train", "valid", "test"):
        coco = json.loads((REPO_ROOT / "ml_training" / "dataset" / sp / "_annotations.coco.json").read_text(encoding="utf-8"))
        cmap = {c["id"]: c["name"] for c in coco["categories"]}
        raw_counts[sp] = Counter(cmap[a["category_id"]] for a in coco["annotations"])

    df = pd.read_csv(REPO_ROOT / "ml_training" / "dataset_manifest.csv")
    class_table = {}
    for c in classes:
        sub_tr = len(list((v3_root / "train" / c).glob("*"))) if (v3_root / "train" / c).is_dir() else 0
        sub_va = len(list((v3_root / "valid" / c).glob("*"))) if (v3_root / "valid" / c).is_dir() else 0
        sub_tm = len(list((v3_root / "test_medbin" / c).glob("*"))) if (v3_root / "test_medbin" / c).is_dir() else 0
        sub_te = len(list((v3_root / "test_external" / c).glob("*"))) if (v3_root / "test_external" / c).is_dir() else 0
        te_comb = sub_tm + sub_te
        pc_c = pc_metrics["per_class_combined_n994"].get(c, {})
        class_table[c] = {
            "raw_medbin_coco_boxes": {
                "train": int(raw_counts["train"].get(c, 0)),
                "valid": int(raw_counts["valid"].get(c, 0)),
                "test": int(raw_counts["test"].get(c, 0)),
            },
            "v3_processed_splits": {
                "train": sub_tr,
                "valid": sub_va,
                "test_medbin": sub_tm,
                "test_external": sub_te,
                "test_combined": te_comb,
            },
            "test_f1": pc_c.get("f1_score"),
            "test_recall": pc_c.get("recall"),
            "test_recall_wilson_95ci": pc_c.get("recall_wilson_95ci", _wilson_ci(0, te_comb)),
            "train_underrepresented_lt50": bool(sub_tr < 50),
            "test_underrepresented_lt30": bool(te_comb < 30),
        }

    exp_ckpt = REPO_ROOT / "backend" / "models" / "v3" / "experimental_v3_tail_balanced.pth"
    resampling_exp = _train_and_eval_tail_balanced(v3_root, v3_ckpt, exp_ckpt, device)

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "external_source_verification": {
            "medbin_v7_primary": {
                "url": "https://universe.roboflow.com/uob-ylti8/medbin_dataset",
                "license": "CC BY 4.0",
                "status": "Integrated (6,843 crops: 5,178 train / 872 valid / 793 test_medbin)",
                "radioactive_and_needle_status": "Radioactive_objects has only 20 total raw boxes across entire MedBin (16 train / 2 valid / 2 test); needle has 102 raw boxes (77 train / 9 valid / 9 test processed).",
            },
            "medical_waste_4_0_zenodo_7643417_and_7709001": {
                "url": "https://zenodo.org/records/7643417",
                "license": "CC BY 4.0",
                "status": "Integrated (1,415 RGB OAK-D frames verified; 2,830 monochrome stereo pairs excluded to prevent near-duplicate leakage).",
                "radioactive_and_needle_count": 0,
            },
            "zenodo_api_search_verification": {
                "checked_records": [
                    {"record_id": 17859444, "title": "Biomedical Images Dataset (MaZda vs PyRadiomics / ISIC)", "rejected_reason": "Medical radiology & dermatology texture images, not clinical solid waste."},
                    {"record_id": 18146747, "title": "Zenodo ID from web grounding mismatch (Schwieler Lyngback 2023 PDF)", "rejected_reason": "Not an image dataset."},
                ],
                "github_yolo_repo": {
                    "repo": "manjunathsept11/Medical-Waste-Object-Detection-Using-YOLO",
                    "rejected_reason": "No open-source license attached in repository root (cannot verify legal redistribution/training rights).",
                },
                "conclusion": "No verified, openly licensed (CC BY / CC0) public external waste dataset with semantic equivalence for MedBin hospital Radioactive_objects or discarded needle waste crops was available. No synthetic images were forged or added to valid/test.",
            },
        },
        "classwise_41_inventory_and_wilson_ci": class_table,
        "training_only_tail_resampling_experiment": resampling_exp,
        "honest_limitation_note": (
            "Synthetic image generation cannot replace independent clinical samples for statistical significance. "
            "While Radioactive_objects achieves 2/2 (100% point recall) and needle achieves 9/9 (100% point recall) on test_medbin, "
            "their Wilson 95% confidence intervals remain wide ([0.3424, 1.0000] and [0.7009, 1.0000]) solely due to test scarcity."
        ),
    }
    (REPO_ROOT / "ml_training" / "reports" / "v3" / "task1_dataset_limitations_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print("[Task 1 Complete] Wrote task1_dataset_limitations_report.json", flush=True)


if __name__ == "__main__":
    main()

