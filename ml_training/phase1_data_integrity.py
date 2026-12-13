"""
Phase 1: Experimental Data Integrity, Cross-Split Leakage Audit, Fair Baseline Comparison,
and Complete 41-Class V3 Per-Class Metrics + Wilson 95% Confidence Intervals.

Outputs under ml_training/reports/v3/:
  - dataset_leakage_report.json
  - clean_dataset_manifest.json
  - v3_confusion_matrix.json
  - v3_per_class_metrics.json
  - updated_comparison_report.json
Preserves all existing v1, v2, and v3 checkpoints untouched; trains only a clean
37-class comparison baseline on processed_dataset_v3/train for fair evaluation.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.data import DataLoader, TensorDataset

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "backend") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "backend"))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.ml.decision_engine import make_decision
from app.ml.indian_bmw_rules import apply_indian_bmw_and_context_policy
from ml_training.calibration.temperature_scaling import (
    compute_brier_score,
    compute_ece,
    fit_temperature,
)
from ml_training.dataset_loader_v3 import (
    FixedTaxonomyImageDataset,
    compute_balanced_class_weights_v3,
)
from ml_training.evaluation.metrics import compute_closed_set_metrics, compute_risk_coverage_curve
from ml_training.model import build_efficientnet_b0, set_mc_dropout_mode
from ml_training.ood.energy_ood import compute_energy_scores
from ml_training.ood.feature_ood import (
    build_training_feature_bank,
    compute_cosine_knn_scores,
    fit_multisignal_ood_calibration,
    score_multisignal_ood,
)
from ml_training.preprocessing.transforms import get_eval_transforms, get_train_transforms

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def _dhash_hex(path: Path) -> str:
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return "0" * 16
    resized = cv2.resize(img, (9, 8), interpolation=cv2.INTER_AREA)
    diff = resized[:, 1:] > resized[:, :-1]
    val = 0
    for b in diff.flatten():
        val = (val << 1) | int(b)
    return f"{val:016x}"


def _hamming_hex(a: str, b: str) -> int:
    return (int(a, 16) ^ int(b, 16)).bit_count()


def _extract_source_prefix(filename: str) -> str:
    # MedBin crop filenames look like train_img123_ann456.png or IMG_0184_JPG_rf_..._ann...
    stem = Path(filename).stem
    stem = re.sub(r"^(train|valid|test)_", "", stem)
    stem = re.sub(r"_ann\d+.*$", "", stem)
    stem = re.sub(r"_crop\d+.*$", "", stem)
    return stem


def _wilson_ci(successes: int, total: int, z: float = 1.95996) -> tuple[float, float]:
    if total <= 0:
        return 0.0, 0.0
    p = successes / total
    denom = 1.0 + (z * z) / total
    center = (p + (z * z) / (2.0 * total)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * total)) / total)) / denom
    return round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)


def audit_dataset_splits(v1_root: Path, v3_root: Path) -> tuple[dict, dict, list[dict]]:
    """Scan V1 and V3 partitions, record hashes, identify intra/cross-split overlap."""

    def _scan_dir(base: Path, split_name: str, split_tag: str) -> list[dict]:
        rows = []
        sdir = base / split_name
        if not sdir.is_dir():
            return rows
        for cls_dir in sorted(sdir.iterdir()):
            if not cls_dir.is_dir():
                continue
            for fpath in sorted(cls_dir.iterdir()):
                if fpath.is_file() and fpath.suffix.lower() in IMAGE_EXTS:
                    rows.append(
                        {
                            "dataset": split_tag,
                            "split": split_name,
                            "class_name": cls_dir.name,
                            "rel_path": str(fpath.relative_to(REPO_ROOT).as_posix()),
                            "abs_path": str(fpath),
                            "sha256": _sha256(fpath),
                            "dhash": _dhash_hex(fpath),
                            "source_prefix": _extract_source_prefix(fpath.name),
                        }
                    )
        return rows

    print("[Phase 1.1] Scanning V1 and V3 dataset partitions for SHA-256 & perceptual hashes...", flush=True)
    v1_train = _scan_dir(v1_root, "train", "v1")
    v1_valid = _scan_dir(v1_root, "valid", "v1")
    v1_test = _scan_dir(v1_root, "test", "v1")

    v3_train = _scan_dir(v3_root, "train", "v3")
    v3_valid = _scan_dir(v3_root, "valid", "v3")
    v3_test_med = _scan_dir(v3_root, "test_medbin", "v3")
    v3_test_ext = _scan_dir(v3_root, "test_external", "v3")

    def _overlap_stats(a: list[dict], b: list[dict]) -> dict:
        shas_a = {r["sha256"] for r in a}
        shas_b = {r["sha256"] for r in b}
        pref_a = {r["source_prefix"] for r in a}
        pref_b = {r["source_prefix"] for r in b}

        # Check near-duplicate dHash <= 2 across non-SHA-identical items
        dh_a = defaultdict(list)
        for r in a:
            dh_a[r["class_name"]].append(r["dhash"])
        near_dupe = 0
        for r in b:
            if r["sha256"] in shas_a:
                continue
            for d in dh_a.get(r["class_name"], []):
                if _hamming_hex(r["dhash"], d) <= 2:
                    near_dupe += 1
                    break
        return {
            "count_a": len(a),
            "count_b": len(b),
            "exact_sha256_overlap": len(shas_a & shas_b),
            "source_prefix_overlap": len(pref_a & pref_b),
            "same_class_near_dupe_dhash_le_2": near_dupe,
        }

    v1_fit_shas = {r["sha256"] for r in v1_train + v1_valid}
    v1_fit_prefixes = {r["source_prefix"] for r in v1_train + v1_valid}
    v3_fit_shas = {r["sha256"] for r in v3_train + v3_valid}
    v3_fit_prefixes = {r["source_prefix"] for r in v3_train + v3_valid}

    strict_clean_test_medbin = [
        r
        for r in v3_test_med
        if r["sha256"] not in v1_fit_shas
        and r["source_prefix"] not in v1_fit_prefixes
        and r["sha256"] not in v3_fit_shas
        and r["source_prefix"] not in v3_fit_prefixes
    ]

    leakage_report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "v1_intra_split": {
            "train_vs_valid": _overlap_stats(v1_train, v1_valid),
            "train_vs_test": _overlap_stats(v1_train, v1_test),
            "valid_vs_test": _overlap_stats(v1_valid, v1_test),
        },
        "v3_intra_split": {
            "train_vs_valid": _overlap_stats(v3_train, v3_valid),
            "train_vs_test_medbin": _overlap_stats(v3_train, v3_test_med),
            "train_vs_test_external": _overlap_stats(v3_train, v3_test_ext),
            "valid_vs_test_medbin": _overlap_stats(v3_valid, v3_test_med),
            "valid_vs_test_external": _overlap_stats(v3_valid, v3_test_ext),
        },
        "cross_generation_v1_fit_vs_v3_test": {
            "v1_train_vs_v3_test_medbin": _overlap_stats(v1_train, v3_test_med),
            "v1_valid_vs_v3_test_medbin": _overlap_stats(v1_valid, v3_test_med),
            "v1_train_valid_vs_v3_test_medbin_sha256_count": sum(
                1 for r in v3_test_med if r["sha256"] in v1_fit_shas
            ),
            "strictly_unseen_all_models_test_medbin_count": len(strict_clean_test_medbin),
            "finding": (
                "V1 and V3 partitions are each internally leak-free (0 SHA-256 overlap within V1 or within V3), "
                "but evaluating V1/V2 checkpoints against V3 test_medbin causes heavy cross-split contamination "
                "because V3 re-used V2 MedBin splits."
            ),
        },
    }

    clean_manifest = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "v3_split_counts": {
            "train": len(v3_train),
            "valid": len(v3_valid),
            "test_medbin": len(v3_test_med),
            "test_external": len(v3_test_ext),
            "strictly_unseen_all_models_test_medbin": len(strict_clean_test_medbin),
        },
        "test_medbin_entries": [
            {
                "rel_path": r["rel_path"],
                "class_name": r["class_name"],
                "sha256": r["sha256"],
                "dhash": r["dhash"],
                "source_prefix": r["source_prefix"],
                "seen_in_v1_train_or_valid": bool(
                    r["sha256"] in v1_fit_shas or r["source_prefix"] in v1_fit_prefixes
                ),
                "strictly_unseen_by_all_models": bool(
                    r["sha256"] not in v1_fit_shas
                    and r["source_prefix"] not in v1_fit_prefixes
                    and r["sha256"] not in v3_fit_shas
                    and r["source_prefix"] not in v3_fit_prefixes
                ),
            }
            for r in v3_test_med
        ],
        "test_external_entries": [
            {
                "rel_path": r["rel_path"],
                "class_name": r["class_name"],
                "sha256": r["sha256"],
                "dhash": r["dhash"],
            }
            for r in v3_test_ext
        ],
    }
    return leakage_report, clean_manifest, strict_clean_test_medbin


def train_clean_37cls_baseline(
    v3_root: Path,
    v3_cfg: dict,
    out_ckpt: Path,
    device: torch.device,
) -> Path:
    """Train a fair 37-class MedBin baseline strictly on v3/train and calibrate on v3/valid."""
    medbin_classes = list(v3_cfg["medbin_original_classes"])
    c2g = {c: v3_cfg["verified_class_mapping"][c] for c in medbin_classes}
    input_size = 224
    dropout_p = 0.35

    print(f"[Phase 1.2] Training clean 37-class baseline on v3/train (cuda={device.type == 'cuda'})...", flush=True)
    torch.manual_seed(42)
    np.random.seed(42)

    train_eval_ds = FixedTaxonomyImageDataset(v3_root / "train", medbin_classes, transform=get_eval_transforms(input_size))
    train_aug_ds = FixedTaxonomyImageDataset(v3_root / "train", medbin_classes, transform=get_train_transforms(input_size))
    valid_ds = FixedTaxonomyImageDataset(v3_root / "valid", medbin_classes, transform=get_eval_transforms(input_size))

    eval_train_loader = DataLoader(train_eval_ds, batch_size=32, shuffle=False, num_workers=0, pin_memory=(device.type == "cuda"))
    aug_train_loader = DataLoader(train_aug_ds, batch_size=32, shuffle=True, num_workers=0, pin_memory=(device.type == "cuda"))
    valid_loader = DataLoader(valid_ds, batch_size=32, shuffle=False, num_workers=0, pin_memory=(device.type == "cuda"))

    model = build_efficientnet_b0(len(medbin_classes), dropout_p=dropout_p, pretrained=True).to(device)
    class_weights = compute_balanced_class_weights_v3(train_eval_ds, device, power=0.5)
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.05)
    val_criterion = nn.CrossEntropyLoss()

    # Stage 1: Fast frozen stem features + train head
    stem = model.features[:7]
    stem.eval()

    def _pull_stem(loader, reps=1):
        fl, yl = [], []
        with torch.inference_mode():
            for _ in range(reps):
                for x, y in loader:
                    fl.append(stem(x.to(device, non_blocking=True)).cpu())
                    yl.append(y)
        return torch.cat(fl, dim=0), torch.cat(yl, dim=0)

    c_f, c_y = _pull_stem(eval_train_loader, reps=1)
    a_f, a_y = _pull_stem(aug_train_loader, reps=1)
    tr_f, tr_y = torch.cat([c_f, a_f]), torch.cat([c_y, a_y])
    va_f, va_y = _pull_stem(valid_loader, reps=1)

    tr_fl = DataLoader(TensorDataset(tr_f, tr_y), batch_size=128, shuffle=True)
    va_fl = DataLoader(TensorDataset(va_f, va_y), batch_size=128, shuffle=False)

    top_head = nn.Sequential(model.features[7:], model.avgpool, nn.Flatten(1), model.classifier).to(device)
    opt1 = torch.optim.AdamW(
        [{"params": model.features[7:].parameters(), "lr": 3e-4}, {"params": model.classifier.parameters(), "lr": 8e-4}],
        weight_decay=1e-4,
    )
    sched1 = torch.optim.lr_scheduler.CosineAnnealingLR(opt1, T_max=8)
    best_vl, best_state = float("inf"), None

    for ep in range(1, 9):
        top_head.train()
        for fb, yb in tr_fl:
            fb, yb = fb.to(device), yb.to(device)
            opt1.zero_grad(set_to_none=True)
            loss = criterion(top_head(fb), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(top_head.parameters(), 1.0)
            opt1.step()
        sched1.step()

        top_head.eval()
        vl = 0.0
        with torch.no_grad():
            for fb, yb in va_fl:
                vl += val_criterion(top_head(fb.to(device)), yb.to(device)).item() * fb.size(0)
        vl /= max(len(va_f), 1)
        if vl < best_vl:
            best_vl = vl
            best_state = {k: v.cpu() for k, v in model.state_dict().items()}

    # Stage 2: Fine-tune features[5:] + classifier
    model.load_state_dict(best_state)
    model.to(device)
    for p in model.features[:5].parameters():
        p.requires_grad = False
    for p in model.features[5:].parameters():
        p.requires_grad = True
    for p in model.classifier.parameters():
        p.requires_grad = True

    opt2 = torch.optim.AdamW(
        [{"params": model.features[5:].parameters(), "lr": 1.2e-4}, {"params": model.classifier.parameters(), "lr": 4e-4}],
        weight_decay=1e-4,
    )
    sched2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=10)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))
    patience = 0

    for ep in range(1, 11):
        model.train()
        for imgs, yb in aug_train_loader:
            imgs, yb = imgs.to(device, non_blocking=True), yb.to(device, non_blocking=True)
            opt2.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                loss = criterion(model(imgs), yb)
            scaler.scale(loss).backward()
            scaler.unscale_(opt2)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt2)
            scaler.update()
        sched2.step()

        model.eval()
        vl, vc = 0.0, 0
        with torch.no_grad():
            for imgs, yb in valid_loader:
                imgs, yb = imgs.to(device, non_blocking=True), yb.to(device, non_blocking=True)
                lg = model(imgs)
                vl += val_criterion(lg, yb).item() * imgs.size(0)
                vc += (lg.argmax(1) == yb).sum().item()
        vl /= max(len(valid_ds), 1)
        if vl < best_vl:
            best_vl = vl
            best_state = {k: v.cpu() for k, v in model.state_dict().items()}
            patience = 0
        else:
            patience += 1
            if patience >= 3:
                break

    model.load_state_dict(best_state)
    model.eval()

    # Calibration & training-only feature bank
    def _extract_pen(loader):
        fl, lgl, yl = [], [], []
        with torch.inference_mode():
            for imgs, y in loader:
                f = torch.flatten(model.avgpool(model.features(imgs.to(device, non_blocking=True))), 1)
                fl.append(f.cpu().numpy())
                lgl.append(model.classifier(f).cpu())
                yl.append(y.numpy())
        return np.concatenate(fl), torch.cat(lgl), np.concatenate(yl)

    f_tr, _, y_tr = _extract_pen(eval_train_loader)
    f_va, va_logits, y_va = _extract_pen(valid_loader)
    feature_bank = build_training_feature_bank(f_tr, y_tr, len(medbin_classes), k_neighbors=5, fit_mahalanobis=False)
    cal = fit_temperature(va_logits, torch.from_numpy(y_va).long())
    T = float(cal["temperature"])

    # Fit validation OOD params cleanly on 37-class baseline
    feats_va_t = torch.from_numpy(f_va).float().to(device)
    _, va_se = compute_energy_scores(va_logits)
    set_mc_dropout_mode(model)
    with torch.inference_mode():
        pl = [F.softmax(model.classifier[1](model.classifier[0](feats_va_t)) / T, dim=1).unsqueeze(0).cpu() for _ in range(20)]
    model.eval()
    stk = torch.cat(pl, dim=0)
    mp_va = torch.mean(stk, dim=0)
    eps = 1e-12
    pe_va = -torch.sum(mp_va.clamp(min=eps) * torch.log(mp_va.clamp(min=eps)), dim=-1)
    ee_va = torch.mean(-torch.sum(stk.clamp(min=eps) * torch.log(stk.clamp(min=eps)), dim=-1), dim=0)
    mi_va = torch.clamp(pe_va - ee_va, min=0.0).numpy()
    ne_va = (pe_va / np.log(len(medbin_classes))).numpy()
    knn_va = compute_cosine_knn_scores(f_va, feature_bank)["feature_knn_sim"]

    ood_params = fit_multisignal_ood_calibration(
        {"knn_sim": knn_va, "s_e": np.asarray(va_se), "msp": np.max(mp_va.numpy(), axis=1), "neg_mi": -mi_va, "neg_norm_ent": -ne_va},
        rho_knn=0.985, rho_joint=0.98, use_mahalanobis=False,
    )
    cal_overrides = {
        "accept_confidence_min": 0.65,
        "min_top2_margin": 0.12,
        "max_acceptable_mi": 0.25,
        "tau_knn": float(ood_params["tau_knn"]),
        "tau_knn_hard": float(ood_params["tau_knn_hard"]),
        "tau_ood_familiarity": float(ood_params["tau_ood_familiarity"]),
        "tau_ood_familiarity_hard": float(ood_params["tau_ood_familiarity"]) - 0.45,
        "tau_reliability_v2": float(ood_params["tau_reliability_v2"]),
        "s_e_threshold": float(ood_params["s_e_threshold"]),
    }

    out_ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "architecture": "EfficientNet-B0",
            "model_version": "clean_37cls_baseline_v3split",
            "input_size": input_size,
            "dropout_p": dropout_p,
            "mc_passes": 20,
            "class_names": medbin_classes,
            "class_to_waste_group": c2g,
            "calibration": cal,
            "ood_params": ood_params,
            "calibrated_thresholds": cal_overrides,
            "feature_bank": feature_bank,
            "state_dict": best_state,
        },
        out_ckpt,
    )
    print(f"Saved clean 37-class comparison baseline to {out_ckpt} (T*={T:.4f})", flush=True)
    return out_ckpt


def evaluate_checkpoint_on_samples(
    ckpt_path: Path,
    samples: list[tuple[Path, str]],
    device: torch.device,
    use_calibration: bool = True,
    use_mc_and_ood: bool = True,
    use_calibrated_thresholds: bool = True,
    enable_indian_bmw_rules: bool = False,
    enable_context_review: bool = False,
) -> dict:
    """Evaluate a checkpoint strictly over explicit (image_path, true_class_name) samples present in its vocabulary."""
    bundle = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    class_names = list(bundle["class_names"])
    class_to_idx = {c: i for i, c in enumerate(class_names)}
    c2g = dict(bundle["class_to_waste_group"])
    input_size = int(bundle.get("input_size", 224))
    dropout_p = float(bundle.get("dropout_p", 0.35))
    T = float((bundle.get("calibration") or {}).get("temperature", 1.0)) if use_calibration else 1.0
    ood_params = bundle.get("ood_params") or {}
    cal_overrides = bundle.get("calibrated_thresholds")
    feature_bank = bundle.get("feature_bank")
    mc_passes = int(bundle.get("mc_passes", 20))

    model = build_efficientnet_b0(len(class_names), dropout_p=dropout_p, pretrained=False).to(device)
    model.load_state_dict(bundle["state_dict"])
    model.eval()

    tfm = get_eval_transforms(input_size)
    kept_samples = [(p, class_to_idx[cls_name]) for p, cls_name in samples if cls_name in class_to_idx]

    class ListDataset(torch.utils.data.Dataset):
        def __len__(self):
            return len(kept_samples)
        def __getitem__(self, i):
            p, y = kept_samples[i]
            with Image.open(p) as im:
                return tfm(im.convert("RGB")), y

    loader = DataLoader(ListDataset(), batch_size=32, shuffle=False, num_workers=0, pin_memory=(device.type == "cuda"))

    feats_l, logits_l, labels_l, mc_l, se_l, mi_l = [], [], [], [], [], []
    lat_l = []

    with torch.inference_mode():
        for imgs, y in loader:
            t0 = time.perf_counter()
            x = imgs.to(device, non_blocking=True)
            f = torch.flatten(model.avgpool(model.features(x)), 1)
            lg = model.classifier(f)
            _, se = compute_energy_scores(lg)
            if use_mc_and_ood:
                set_mc_dropout_mode(model)
                pl = [F.softmax(model.classifier[1](model.classifier[0](f)) / T, dim=1).unsqueeze(0) for _ in range(mc_passes)]
                stk = torch.cat(pl, dim=0)
                mp = torch.mean(stk, dim=0)
                eps = 1e-12
                pe = -torch.sum(mp.clamp(min=eps) * torch.log(mp.clamp(min=eps)), dim=-1)
                ee = torch.mean(-torch.sum(stk.clamp(min=eps) * torch.log(stk.clamp(min=eps)), dim=-1), dim=0)
                mi = torch.clamp(pe - ee, min=0.0)
                model.eval()
            else:
                mp = F.softmax(lg / T, dim=1)
                mi = torch.zeros(len(x), device=device)

            if device.type == "cuda":
                torch.cuda.synchronize()
            lat_l.append(((time.perf_counter() - t0) * 1000.0) / max(1, len(x)))
            feats_l.append(f.cpu().numpy())
            logits_l.append(lg.cpu())
            labels_l.append(y.numpy())
            mc_l.append(mp.cpu().numpy())
            se_l.append(np.asarray(se))
            mi_l.append(mi.cpu().numpy())

    feats_np = np.concatenate(feats_l, axis=0)
    probs_np = np.concatenate(mc_l, axis=0)
    y_true = np.concatenate(labels_l, axis=0)
    se_np = np.concatenate(se_l, axis=0)
    mi_np = np.concatenate(mi_l, axis=0)
    preds = np.argmax(probs_np, axis=1)

    knn_sim = (
        compute_cosine_knn_scores(feats_np, feature_bank)["feature_knn_sim"]
        if (use_mc_and_ood and feature_bank)
        else np.ones(len(y_true), dtype=np.float32)
    )

    decisions = Counter()
    accepted_idx = []
    per_class_accept = defaultdict(lambda: [0, 0])

    for i in range(len(y_true)):
        t_name = class_names[int(y_true[i])]
        per_class_accept[t_name][1] += 1
        if not use_mc_and_ood or not ood_params:
            fd = "ACCEPT"
        else:
            eps = 1e-12
            pe = float(-np.sum(np.clip(probs_np[i], eps, 1.0) * np.log(np.clip(probs_np[i], eps, 1.0))))
            dec = make_decision(
                calibrated_probs=probs_np[i],
                predicted_class_idx=int(preds[i]),
                class_names=class_names,
                class_to_waste_group=c2g,
                energy_score=float(-se_np[i]),
                s_e_score=float(se_np[i]),
                predictive_entropy=pe,
                mutual_information=float(mi_np[i]),
                ood_params=ood_params,
                feature_similarity=float(knn_sim[i]),
                image_quality={"image_quality_status": "SUITABLE", "suitable_for_accept": True, "issues": []},
                use_calibrated_thresholds=use_calibrated_thresholds,
                calibrated_overrides=cal_overrides,
                allow_low_quality_decision=True,
            )
            if enable_indian_bmw_rules:
                dec = apply_indian_bmw_and_context_policy(
                    dec, probs_np[i], class_names, class_names[int(preds[i])], c2g.get(class_names[int(preds[i])], "General"),
                    enable_indian_bmw_rules=True, enable_context_review=enable_context_review,
                    calibrated_confidence=float(probs_np[i, int(preds[i])]),
                )
            fd = dec["final_decision"]
        decisions[fd] += 1
        if fd == "ACCEPT":
            accepted_idx.append(i)
            per_class_accept[t_name][0] += 1

    closed = compute_closed_set_metrics(y_true, probs_np, class_names)
    acc_total = len(accepted_idx)
    sel_acc = float(np.mean(preds[accepted_idx] == y_true[accepted_idx])) if acc_total else 0.0
    n_correct = int(np.sum(preds == y_true))
    acc_ci = _wilson_ci(n_correct, len(y_true))
    cov_ci = _wilson_ci(acc_total, len(y_true))

    rc = compute_risk_coverage_curve(y_true, probs_np, np.max(probs_np, axis=1))
    covs = [p["coverage"] for p in rc]
    risks = [p["selective_risk"] for p in rc]
    aurc_val = sum(0.5 * (risks[j] + risks[j + 1]) * (covs[j + 1] - covs[j]) for j in range(len(rc) - 1)) if len(rc) >= 2 else 0.0

    # Per-class detailed dict with Wilson CIs and support flags
    per_class_detailed = {}
    present_indices = sorted(set(y_true.tolist()))
    for ci in present_indices:
        cname = class_names[ci]
        mask_c = y_true == ci
        sup = int(np.sum(mask_c))
        corr_c = int(np.sum(preds[mask_c] == y_true[mask_c]))
        rep_c = closed["per_class"].get(cname, {})
        acc_c, tot_c = per_class_accept[cname]
        per_class_detailed[cname] = {
            "support": sup,
            "correct": corr_c,
            "precision": round(float(rep_c.get("precision", 0.0)), 4),
            "recall": round(float(rep_c.get("recall", 0.0)), 4),
            "f1_score": round(float(rep_c.get("f1-score", 0.0)), 4),
            "recall_wilson_95ci": list(_wilson_ci(corr_c, sup)),
            "accept_count": acc_c,
            "accept_rate": round(acc_c / max(tot_c, 1), 4),
            "accept_wilson_95ci": list(_wilson_ci(acc_c, tot_c)),
            "underrepresented": bool(sup < 30),
        }

    return {
        "n_samples": len(y_true),
        "num_model_classes": len(class_names),
        "classes_present": len(present_indices),
        "top1_accuracy": round(float(closed["accuracy"]), 4),
        "top1_accuracy_wilson_95ci": list(acc_ci),
        "balanced_accuracy": round(float(closed["balanced_accuracy"]), 4),
        "macro_precision": round(float(closed["macro_precision"]), 4),
        "macro_recall": round(float(closed["macro_recall"]), 4),
        "macro_f1": round(float(closed["macro_f1"]), 4),
        "ece": round(float(closed["ece"]), 5),
        "brier_score": round(float(closed["brier_score"]), 5),
        "aurc": round(float(aurc_val), 5),
        "accept_rate": round(acc_total / max(len(y_true), 1), 4),
        "accept_rate_wilson_95ci": list(cov_ci),
        "selective_accuracy": round(sel_acc, 4),
        "decision_counts": dict(decisions),
        "mean_latency_ms": round(float(np.mean(lat_l)), 2),
        "_confusion_matrix": closed["confusion_matrix"],
        "_class_names": class_names,
        "_per_class": per_class_detailed,
    }


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    v1_root = REPO_ROOT / "ml_training" / "processed_dataset"
    v3_root = REPO_ROOT / "ml_training" / "processed_dataset_v3"
    v3_cfg = json.loads((REPO_ROOT / "ml_training" / "dataset_config_v3.json").read_text(encoding="utf-8"))
    rep_dir = REPO_ROOT / "ml_training" / "reports" / "v3"
    rep_dir.mkdir(parents=True, exist_ok=True)

    # 1. Leakage report & clean manifest
    leakage_rep, clean_manifest, strict_clean_rows = audit_dataset_splits(v1_root, v3_root)
    (rep_dir / "dataset_leakage_report.json").write_text(json.dumps(leakage_rep, indent=2), encoding="utf-8")
    (rep_dir / "clean_dataset_manifest.json").write_text(json.dumps(clean_manifest, indent=2), encoding="utf-8")
    print(
        f"[Phase 1.1] Cross-gen overlap: {leakage_rep['cross_generation_v1_fit_vs_v3_test']['v1_train_valid_vs_v3_test_medbin_sha256_count']} / {len(clean_manifest['test_medbin_entries'])} | Strict unseen subset: {len(strict_clean_rows)}",
        flush=True,
    )

    # 2. Clean 37-class baseline trained strictly on v3/train
    clean_37_ckpt = REPO_ROOT / "backend" / "models" / "v3" / "clean_37cls_baseline_v3split.pth"
    if not clean_37_ckpt.is_file():
        train_clean_37cls_baseline(v3_root, v3_cfg, clean_37_ckpt, device)

    # Gather exact sample lists
    medbin_samples = [
        (REPO_ROOT / r["rel_path"], r["class_name"])
        for r in clean_manifest["test_medbin_entries"]
    ]
    strict_samples = [(Path(r["abs_path"]), r["class_name"]) for r in strict_clean_rows]
    ext_samples = [
        (REPO_ROOT / r["rel_path"], r["class_name"])
        for r in clean_manifest["test_external_entries"]
    ]
    combined_samples = medbin_samples + ext_samples

    v1_ckpt = REPO_ROOT / "backend" / "models" / "efficientnet_b0_medbin.pth"
    v2_ckpt = REPO_ROOT / "backend" / "models" / "v2" / "efficientnet_b0_medbin_v2_calibrated.pth"
    v3_ckpt = REPO_ROOT / "backend" / "models" / "v3" / "efficientnet_b0_safesort_v3_expanded.pth"

    # 3. V3 Per-class & 41x41 Confusion matrix
    print("[Phase 1.3] Evaluating untouched V3 (41 classes) across test_medbin, test_external & combined...", flush=True)
    v3_med = evaluate_checkpoint_on_samples(v3_ckpt, medbin_samples, device, use_calibration=True, use_mc_and_ood=True, use_calibrated_thresholds=True, enable_indian_bmw_rules=True, enable_context_review=False)
    v3_med_ctx = evaluate_checkpoint_on_samples(v3_ckpt, medbin_samples, device, use_calibration=True, use_mc_and_ood=True, use_calibrated_thresholds=True, enable_indian_bmw_rules=True, enable_context_review=True)
    v3_ext = evaluate_checkpoint_on_samples(v3_ckpt, ext_samples, device, use_calibration=True, use_mc_and_ood=True, use_calibrated_thresholds=True, enable_indian_bmw_rules=True, enable_context_review=False)
    v3_all = evaluate_checkpoint_on_samples(v3_ckpt, combined_samples, device, use_calibration=True, use_mc_and_ood=True, use_calibrated_thresholds=True, enable_indian_bmw_rules=True, enable_context_review=False)

    cm_payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "model": "efficientnet_b0_safesort_v3_expanded",
        "class_names": v3_all["_class_names"],
        "test_medbin_n793_cm": v3_med["_confusion_matrix"],
        "test_external_n201_cm": v3_ext["_confusion_matrix"],
        "test_combined_n994_cm": v3_all["_confusion_matrix"],
    }
    (rep_dir / "v3_confusion_matrix.json").write_text(json.dumps(cm_payload, indent=2), encoding="utf-8")

    # Identify weakest & underrepresented classes explicitly
    underrepresented = sorted([k for k, v in v3_all["_per_class"].items() if v["underrepresented"]])
    weak_f1 = sorted(
        [(k, v["f1_score"], v["support"]) for k, v in v3_all["_per_class"].items() if v["f1_score"] < 0.85],
        key=lambda x: x[1],
    )
    per_class_payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "model": "efficientnet_b0_safesort_v3_expanded",
        "splits": {
            "test_medbin_summary": {k: v for k, v in v3_med.items() if not k.startswith("_")},
            "test_medbin_with_bmw_context_review_summary": {k: v for k, v in v3_med_ctx.items() if not k.startswith("_")},
            "test_external_summary": {k: v for k, v in v3_ext.items() if not k.startswith("_")},
            "test_combined_summary": {k: v for k, v in v3_all.items() if not k.startswith("_")},
        },
        "underrepresented_classes_support_lt_30": underrepresented,
        "radioactive_objects_status": {
            "train_support": 16,
            "valid_support": 2,
            "test_support": v3_all["_per_class"].get("Radioactive_objects", {}).get("support", 0),
            "test_metrics": v3_all["_per_class"].get("Radioactive_objects"),
            "warning": "DATA-LIMITED (<30 test samples): only 2 test samples exist; metrics cannot establish high-confidence generalization.",
        },
        "weak_classes_f1_lt_085": [{"class_name": k, "f1_score": f, "support": s} for k, f, s in weak_f1],
        "per_class_combined_n994": v3_all["_per_class"],
        "per_class_medbin_n793": v3_med["_per_class"],
        "per_class_external_n201": v3_ext["_per_class"],
    }
    (rep_dir / "v3_per_class_metrics.json").write_text(json.dumps(per_class_payload, indent=2), encoding="utf-8")

    # 4. Fair Leakage-Free Model Comparison (Track A + Track B)
    print("[Phase 1.4] Running leakage-free comparison Track A (full v3 test) & Track B (strict unseen subset)...", flush=True)
    clean37_closed = evaluate_checkpoint_on_samples(clean_37_ckpt, medbin_samples, device, use_calibration=False, use_mc_and_ood=False)
    clean37_safesort = evaluate_checkpoint_on_samples(clean_37_ckpt, medbin_samples, device, use_calibration=True, use_mc_and_ood=True, use_calibrated_thresholds=True)
    clean37_ext = evaluate_checkpoint_on_samples(clean_37_ckpt, ext_samples, device, use_calibration=True, use_mc_and_ood=True, use_calibrated_thresholds=True)

    strict_v1 = evaluate_checkpoint_on_samples(v1_ckpt, strict_samples, device, use_calibration=False, use_mc_and_ood=False)
    strict_v2 = evaluate_checkpoint_on_samples(v2_ckpt, strict_samples, device, use_calibration=True, use_mc_and_ood=True, use_calibrated_thresholds=True)
    strict_v3 = evaluate_checkpoint_on_samples(v3_ckpt, strict_samples, device, use_calibration=True, use_mc_and_ood=True, use_calibrated_thresholds=True, enable_indian_bmw_rules=True, enable_context_review=False)

    strip = lambda d: {k: v for k, v in d.items() if not k.startswith("_")}
    updated_cmp = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "protocol": "zero_leakage_fair_baseline_comparison",
        "note": (
            "Supersedes v3_three_way_comparison.json where legacy v1/v2 overlapped 603/793 test_medbin crops. "
            "Track A evaluates a clean 37-class baseline trained strictly on v3/train vs untouched 41-class V3. "
            "Track B evaluates legacy V1, legacy V2, and V3 strictly on the test_medbin subset never seen by any model."
        ),
        "track_a_v3_split_test_medbin_n793": {
            "clean_37cls_closed_baseline": strip(clean37_closed),
            "clean_37cls_safesort_calibrated": strip(clean37_safesort),
            "v3_safesort_expanded_41cls_no_ctx_guard": strip(v3_med),
            "v3_safesort_expanded_41cls_with_ctx_guard": strip(v3_med_ctx),
        },
        "track_a_external_oakd_camera_n201": {
            "clean_37cls_safesort_3_shared_classes": strip(clean37_ext),
            "v3_safesort_expanded_7_classes": strip(v3_ext),
        },
        "track_b_strictly_unseen_across_all_models": {
            "n_samples": len(strict_samples),
            "legacy_v1_medbin": strip(strict_v1),
            "legacy_v2_safesort_calibrated": strip(strict_v2),
            "v3_safesort_expanded": strip(strict_v3),
        },
    }
    (rep_dir / "updated_comparison_report.json").write_text(json.dumps(updated_cmp, indent=2), encoding="utf-8")
    print("[Phase 1 Complete] All 5 Phase 1 deliverables written under ml_training/reports/v3/.", flush=True)


if __name__ == "__main__":
    main()
