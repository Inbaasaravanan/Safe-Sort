"""
Phase 2: Complete Real Open-Set Recognition for SAFE-SORT V3 (41 Classes).

Executes two real Open-Set protocols on RTX 2050 CUDA:
  1. Unseen Biomedical Waste Holdout Protocol (V3 P1):
     Trains an isolated 36-class model (32 MedBin + 4 Medical Waste 4.0) strictly
     excluding 5 held-out MedBin biomedical classes, calibrates strictly on 36-class
     validation, and evaluates open-set interception on unseen biomedical categories.
     Output: ml_training/reports/v3/v3_unseen_class_report.json
  2. Real Non-Biomedical Object OOD Evaluation on Untouched Active V3 (41 classes):
     Evaluates efficientnet_b0_safesort_v3_expanded.pth against genuine COCO val2017
     non-biomedical photographs (phones, keyboards, cutlery, bottles, stationery, cups)
     split strictly by source image_id into valid_ood (threshold audit) & test_ood (frozen test).
     Outputs:
       - ml_training/reports/v3/v3_real_ood_report.json
       - ml_training/reports/v3/v3_ood_ablation_report.json
       - ml_training/reports/v3/v3_real_ood_ablation.png
       - ml_training/reports/v3/v3_real_ood_risk_coverage.png
"""
from __future__ import annotations

import json
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score, roc_curve
from torch.utils.data import DataLoader, Dataset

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
from ml_training.evaluation.metrics import (
    compute_closed_set_metrics,
    compute_risk_coverage_curve,
)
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
UNSEEN_BIO_CLASSES = [
    "Electronic_thermometer",
    "capsule",
    "covid_test_case",
    "medical_infusion_bag",
    "mercury_thermometer",
]


class PathListDataset(Dataset):
    def __init__(self, items: list[tuple[Path, int, str]], input_size: int = 224):
        self.items = items
        self.tfm = get_eval_transforms(input_size)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        p, y, _ = self.items[idx]
        with Image.open(p) as im:
            return self.tfm(im.convert("RGB")), y


def _collect_dir_items(split_dir: Path, class_filter: list[str] | None = None) -> list[tuple[Path, int, str]]:
    items = []
    if not split_dir.is_dir():
        return items
    allowed = set(class_filter) if class_filter is not None else None
    cls_dirs = sorted([d for d in split_dir.iterdir() if d.is_dir() and (allowed is None or d.name in allowed)], key=lambda d: d.name)
    for c_idx, d in enumerate(cls_dirs):
        for f in sorted(d.iterdir()):
            if f.is_file() and f.suffix.lower() in IMAGE_EXTS:
                items.append((f, c_idx, d.name))
    return items


def _extract_bundle_signals(
    model: nn.Module,
    items: list[tuple[Path, int, str]],
    device: torch.device,
    temperature: float,
    mc_passes: int,
    feature_bank: dict,
    num_classes: int,
    input_size: int = 224,
) -> dict:
    ds = PathListDataset(items, input_size=input_size)
    loader = DataLoader(ds, batch_size=32, shuffle=False, num_workers=0, pin_memory=(device.type == "cuda"))

    feats_l, probs_l, se_l, mi_l, ne_l, pe_l, labels_l = [], [], [], [], [], [], []
    with torch.inference_mode():
        for imgs, y in loader:
            x = imgs.to(device, non_blocking=True)
            model.eval()
            f = torch.flatten(model.avgpool(model.features(x)), 1)
            lg = model.classifier(f)
            _, se = compute_energy_scores(lg)

            set_mc_dropout_mode(model)
            pl = [
                F.softmax(model.classifier[1](model.classifier[0](f)) / temperature, dim=1).unsqueeze(0)
                for _ in range(mc_passes)
            ]
            stk = torch.cat(pl, dim=0)
            mp = torch.mean(stk, dim=0)
            eps = 1e-12
            pe = -torch.sum(mp.clamp(min=eps) * torch.log(mp.clamp(min=eps)), dim=-1)
            ee = torch.mean(-torch.sum(stk.clamp(min=eps) * torch.log(stk.clamp(min=eps)), dim=-1), dim=0)
            mi = torch.clamp(pe - ee, min=0.0)
            ne = pe / max(np.log(max(num_classes, 2)), 1e-6)
            model.eval()

            feats_l.append(f.cpu().numpy())
            probs_l.append(mp.cpu().numpy())
            se_l.append(np.asarray(se))
            mi_l.append(mi.cpu().numpy())
            ne_l.append(ne.cpu().numpy())
            pe_l.append(pe.cpu().numpy())
            labels_l.append(y.numpy())

    feats_np = np.concatenate(feats_l, axis=0)
    probs_np = np.concatenate(probs_l, axis=0)
    knn = compute_cosine_knn_scores(feats_np, feature_bank)
    return {
        "feats": feats_np,
        "mc_probs": probs_np,
        "msp": np.max(probs_np, axis=1),
        "s_e": np.concatenate(se_l, axis=0),
        "mi": np.concatenate(mi_l, axis=0),
        "norm_entropy": np.concatenate(ne_l, axis=0),
        "entropy": np.concatenate(pe_l, axis=0),
        "knn_sim": knn["feature_knn_sim"],
        "labels": np.concatenate(labels_l, axis=0),
        "cats": [it[2] for it in items],
    }


def _binary_ood_metrics(id_s: np.ndarray, unk_s: np.ndarray, val_s: np.ndarray | None = None) -> dict:
    y = np.concatenate([np.ones(len(id_s)), np.zeros(len(unk_s))])
    s = np.concatenate([id_s, unk_s])
    auroc = float(roc_auc_score(y, s))
    aupr_id = float(average_precision_score(y, s))
    aupr_ood = float(average_precision_score(1.0 - y, -s))
    fpr, tpr, thrs = roc_curve(y, s)
    idx = min(int(np.searchsorted(tpr, 0.95, side="left")), len(fpr) - 1)
    fpr95 = float(fpr[idx])

    out = {
        "auroc": round(auroc, 4),
        "aupr_id_positive": round(aupr_id, 4),
        "aupr_ood_positive": round(aupr_ood, 4),
        "fpr_at_95_tpr": round(fpr95, 4),
    }
    if val_s is not None:
        tau_val_95 = float(np.quantile(val_s, 0.05))
        known_accept_cov = float(np.mean(id_s >= tau_val_95))
        known_frr = 1.0 - known_accept_cov
        unk_far = float(np.mean(unk_s >= tau_val_95))
        unk_rej = 1.0 - unk_far
        out.update(
            {
                "val_95tpr_threshold": round(tau_val_95, 5),
                "known_acceptance_coverage": round(known_accept_cov, 4),
                "known_false_rejection_rate": round(known_frr, 4),
                "unknown_false_acceptance_rate": round(unk_far, 4),
                "unknown_rejection_rate": round(unk_rej, 4),
            }
        )
    return out


def _evaluate_engine_on_signals(
    sig: dict,
    class_names: list[str],
    c2g: dict[str, str],
    ood_params: dict,
    cal_overrides: dict | None,
    use_cal: bool = True,
    enable_bmw: bool = True,
    enable_ctx: bool = False,
) -> tuple[list[dict], Counter]:
    rows = []
    counts = Counter()
    for i in range(len(sig["mc_probs"])):
        probs = sig["mc_probs"][i]
        pred_i = int(np.argmax(probs))
        dec = make_decision(
            calibrated_probs=probs,
            predicted_class_idx=pred_i,
            class_names=class_names,
            class_to_waste_group=c2g,
            energy_score=float(-sig["s_e"][i]),
            s_e_score=float(sig["s_e"][i]),
            predictive_entropy=float(sig["entropy"][i]),
            mutual_information=float(sig["mi"][i]),
            ood_params=ood_params,
            feature_similarity=float(sig["knn_sim"][i]),
            image_quality={"image_quality_status": "SUITABLE", "suitable_for_accept": True, "issues": []},
            use_calibrated_thresholds=use_cal,
            calibrated_overrides=cal_overrides,
            allow_low_quality_decision=True,
        )
        if enable_bmw:
            dec = apply_indian_bmw_and_context_policy(
                dec, probs, class_names, class_names[pred_i], c2g.get(class_names[pred_i], "General"),
                enable_indian_bmw_rules=True, enable_context_review=enable_ctx,
                calibrated_confidence=float(probs[pred_i]),
            )
        counts[dec["final_decision"]] += 1
        rows.append(
            {
                "true_cat": sig["cats"][i],
                "pred_class": class_names[pred_i],
                "correct": bool(pred_i == int(sig["labels"][i])),
                "final_decision": dec["final_decision"],
                "decision_category": dec["decision_category"],
            }
        )
    return rows, counts


def run_v3_unseen_biomedical_protocol(
    v3_root: Path, v3_cfg: dict, out_ckpt: Path, device: torch.device
) -> dict:
    """Train & evaluate isolated 36-class V3 open-set holdout model (5 unseen MedBin classes)."""
    all_classes = list(v3_cfg["verified_classes"])
    known_classes = [c for c in all_classes if c not in UNSEEN_BIO_CLASSES]
    c2g = {c: v3_cfg["verified_class_mapping"][c] for c in known_classes}

    if not out_ckpt.is_file():
        print(f"[Phase 2.1] Training isolated V3 36-class open-set holdout model (excluding 5 classes)...", flush=True)
        torch.manual_seed(42)
        np.random.seed(42)
        tr_eval_ds = FixedTaxonomyImageDataset(v3_root / "train", known_classes, transform=get_eval_transforms(224), preload_side=224)
        tr_aug_ds = FixedTaxonomyImageDataset(v3_root / "train", known_classes, transform=get_train_transforms(224), preload_side=224)
        va_ds = FixedTaxonomyImageDataset(v3_root / "valid", known_classes, transform=get_eval_transforms(224), preload_side=224)

        tr_ev_ld = DataLoader(tr_eval_ds, batch_size=32, shuffle=False, num_workers=0, pin_memory=(device.type == "cuda"))
        tr_ag_ld = DataLoader(tr_aug_ds, batch_size=32, shuffle=True, num_workers=0, pin_memory=(device.type == "cuda"))
        va_ld = DataLoader(va_ds, batch_size=32, shuffle=False, num_workers=0, pin_memory=(device.type == "cuda"))

        model = build_efficientnet_b0(len(known_classes), dropout_p=0.35, pretrained=True).to(device)
        cw = compute_balanced_class_weights_v3(tr_eval_ds, device, power=0.5)
        crit = nn.CrossEntropyLoss(weight=cw, label_smoothing=0.05)
        vcrit = nn.CrossEntropyLoss()

        # Stage 1 fast
        stem = model.features[:7]
        stem.eval()
        def _stem(ld):
            fl, yl = [], []
            with torch.inference_mode():
                for x, y in ld:
                    fl.append(stem(x.to(device, non_blocking=True)).cpu())
                    yl.append(y)
            return torch.cat(fl), torch.cat(yl)
        cf, cy = _stem(tr_ev_ld)
        af, ay = _stem(tr_ag_ld)
        vf, vy = _stem(va_ld)
        tr_fl = DataLoader(torch.utils.data.TensorDataset(torch.cat([cf, af]), torch.cat([cy, ay])), batch_size=128, shuffle=True)
        va_fl = DataLoader(torch.utils.data.TensorDataset(vf, vy), batch_size=128, shuffle=False)

        top = nn.Sequential(model.features[7:], model.avgpool, nn.Flatten(1), model.classifier).to(device)
        opt1 = torch.optim.AdamW([{"params": model.features[7:].parameters(), "lr": 3e-4}, {"params": model.classifier.parameters(), "lr": 8e-4}], weight_decay=1e-4)
        sch1 = torch.optim.lr_scheduler.CosineAnnealingLR(opt1, T_max=8)
        best_vl, best_st = float("inf"), None
        for _ in range(8):
            top.train()
            for fb, yb in tr_fl:
                opt1.zero_grad(set_to_none=True)
                loss = crit(top(fb.to(device)), yb.to(device))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(top.parameters(), 1.0)
                opt1.step()
            sch1.step()
            top.eval()
            vl = sum(vcrit(top(fb.to(device)), yb.to(device)).item() * fb.size(0) for fb, yb in va_fl) / max(len(vf), 1)
            if vl < best_vl:
                best_vl, best_st = vl, {k: v.cpu() for k, v in model.state_dict().items()}

        # Stage 2 live
        model.load_state_dict(best_st)
        model.to(device)
        for p in model.features[:5].parameters(): p.requires_grad = False
        for p in model.features[5:].parameters(): p.requires_grad = True
        for p in model.classifier.parameters(): p.requires_grad = True
        opt2 = torch.optim.AdamW([{"params": model.features[5:].parameters(), "lr": 1.2e-4}, {"params": model.classifier.parameters(), "lr": 4e-4}], weight_decay=1e-4)
        sch2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=10)
        scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))
        pat = 0
        for ep_idx in range(10):
            model.train()
            model.features[:5].eval()
            for x, y in tr_ag_ld:
                x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
                opt2.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                    loss = crit(model(x), y)
                scaler.scale(loss).backward()
                scaler.unscale_(opt2)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt2)
                scaler.update()
            sch2.step()
            model.eval()
            with torch.no_grad():
                vl = sum(vcrit(model(x.to(device)), y.to(device)).item() * x.size(0) for x, y in va_ld) / max(len(va_ds), 1)
            if vl < best_vl:
                best_vl, best_st, pat = vl, {k: v.cpu() for k, v in model.state_dict().items()}, 0
            else:
                pat += 1
                if pat >= 3: break

        model.load_state_dict(best_st)
        model.eval()
        def _pen(ld):
            fl, lgl, yl = [], [], []
            with torch.inference_mode():
                for x, y in ld:
                    f = torch.flatten(model.avgpool(model.features(x.to(device, non_blocking=True))), 1)
                    fl.append(f.cpu().numpy()); lgl.append(model.classifier(f).cpu()); yl.append(y.numpy())
            return np.concatenate(fl), torch.cat(lgl), np.concatenate(yl)
        ftr, _, ytr = _pen(tr_ev_ld)
        fva, val_lg, yva = _pen(va_ld)
        fb = build_training_feature_bank(ftr, ytr, len(known_classes), k_neighbors=5, fit_mahalanobis=False)
        cal = fit_temperature(val_lg, torch.from_numpy(yva).long())
        T = float(cal["temperature"])

        va_items = [(Path(p), lbl, known_classes[lbl]) for p, lbl in va_ds.samples]
        va_sig = _extract_bundle_signals(model, va_items, device, T, 20, fb, len(known_classes))
        ood_params = fit_multisignal_ood_calibration(
            {"knn_sim": va_sig["knn_sim"], "s_e": va_sig["s_e"], "msp": va_sig["msp"], "neg_mi": -va_sig["mi"], "neg_norm_ent": -va_sig["norm_entropy"]},
            rho_knn=0.98, rho_joint=0.96, use_mahalanobis=False,
        )
        cal_overrides = {
            "accept_confidence_min": 0.65,
            "min_top2_margin": 0.12,
            "max_acceptable_mi": 0.20,
            "tau_knn": float(ood_params["tau_knn"]),
            "tau_knn_hard": float(ood_params["tau_knn_hard"]),
            "tau_ood_familiarity": float(ood_params["tau_ood_familiarity"]),
            "tau_ood_familiarity_hard": float(ood_params["tau_ood_familiarity"]) - 0.45,
            "tau_reliability_v2": float(ood_params["tau_reliability_v2"]),
            "s_e_threshold": float(ood_params["s_e_threshold"]),
        }
        torch.save(
            {
                "architecture": "EfficientNet-B0",
                "model_version": "experimental_v3_p1_36cls",
                "input_size": 224, "dropout_p": 0.35, "mc_passes": 20,
                "class_names": known_classes, "class_to_waste_group": c2g,
                "calibration": cal, "ood_params": ood_params, "calibrated_thresholds": cal_overrides,
                "feature_bank": fb, "state_dict": best_st,
            },
            out_ckpt,
        )

    bundle = torch.load(out_ckpt, map_location="cpu", weights_only=False)
    model = build_efficientnet_b0(len(known_classes), 0.35, pretrained=False).to(device)
    model.load_state_dict(bundle["state_dict"])
    model.eval()
    T = float(bundle["calibration"]["temperature"])
    fb = bundle["feature_bank"]
    ood_params = bundle["ood_params"]
    cal_overrides = bundle["calibrated_thresholds"]

    va_items = _collect_dir_items(v3_root / "valid", known_classes)
    kn_items = _collect_dir_items(v3_root / "test_medbin", known_classes) + _collect_dir_items(v3_root / "test_external", known_classes)
    # Re-index known class ids consistently against known_classes
    kc_map = {c: i for i, c in enumerate(known_classes)}
    va_items = [(p, kc_map[c], c) for p, _, c in va_items]
    kn_items = [(p, kc_map[c], c) for p, _, c in kn_items]

    # Unseen biomedical items from test_medbin (held-out completely from train/valid)
    unk_items = _collect_dir_items(v3_root / "test_medbin", UNSEEN_BIO_CLASSES)
    # Also include held-out validation crops of those 5 unseen classes as extra independent unseen bio samples (never seen in 36-class train or valid!)
    unk_items += _collect_dir_items(v3_root / "valid", UNSEEN_BIO_CLASSES)

    va_sig = _extract_bundle_signals(model, va_items, device, T, 20, fb, len(known_classes))
    kn_sig = _extract_bundle_signals(model, kn_items, device, T, 20, fb, len(known_classes))
    unk_sig = _extract_bundle_signals(model, unk_items, device, T, 20, fb, len(known_classes))

    va_sc = score_multisignal_ood(va_sig["knn_sim"], va_sig["s_e"], va_sig["msp"], va_sig["mi"], va_sig["norm_entropy"], ood_params)
    kn_sc = score_multisignal_ood(kn_sig["knn_sim"], kn_sig["s_e"], kn_sig["msp"], kn_sig["mi"], kn_sig["norm_entropy"], ood_params)
    unk_sc = score_multisignal_ood(unk_sig["knn_sim"], unk_sig["s_e"], unk_sig["msp"], unk_sig["mi"], unk_sig["norm_entropy"], ood_params)

    ablation = {
        "max_softmax_probability": _binary_ood_metrics(kn_sig["msp"], unk_sig["msp"], va_sig["msp"]),
        "energy_based_ood": _binary_ood_metrics(kn_sig["s_e"], unk_sig["s_e"], va_sig["s_e"]),
        "cosine_knn": _binary_ood_metrics(kn_sig["knn_sim"], unk_sig["knn_sim"], va_sig["knn_sim"]),
        "mc_mutual_information": _binary_ood_metrics(-kn_sig["mi"], -unk_sig["mi"], -va_sig["mi"]),
        "reliability_r_x": _binary_ood_metrics(kn_sc["reliability_v2"], unk_sc["reliability_v2"], va_sc["reliability_v2"]),
        "fused_ood_familiarity": _binary_ood_metrics(kn_sc["ood_familiarity"], unk_sc["ood_familiarity"], va_sc["ood_familiarity"]),
    }

    kn_rows, kn_cnt = _evaluate_engine_on_signals(kn_sig, known_classes, c2g, ood_params, cal_overrides, use_cal=True, enable_bmw=False)
    unk_rows, unk_cnt = _evaluate_engine_on_signals(unk_sig, known_classes, c2g, ood_params, cal_overrides, use_cal=True, enable_bmw=False)

    per_unk = {}
    for uc in UNSEEN_BIO_CLASSES:
        sub = [r for r in unk_rows if r["true_cat"] == uc]
        c_u = Counter(r["final_decision"] for r in sub)
        per_unk[uc] = {
            "support": len(sub),
            "decisions": dict(c_u),
            "false_acceptance_rate": round(c_u.get("ACCEPT", 0) / max(len(sub), 1), 4),
            "non_accept_interception_rate": round(1.0 - c_u.get("ACCEPT", 0) / max(len(sub), 1), 4),
        }

    kn_acc_cov = kn_cnt.get("ACCEPT", 0) / max(len(kn_rows), 1)
    unk_far = unk_cnt.get("ACCEPT", 0) / max(len(unk_rows), 1)
    kn_sel_acc = sum(1 for r in kn_rows if r["final_decision"] == "ACCEPT" and r["correct"]) / max(kn_cnt.get("ACCEPT", 0), 1)

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "protocol": "V3_Unseen_Biomedical_Holdout_36_vs_5",
        "model_checkpoint": str(out_ckpt),
        "known_classes_count": len(known_classes),
        "unseen_classes": UNSEEN_BIO_CLASSES,
        "known_test_samples": len(kn_rows),
        "unseen_biomedical_samples": len(unk_rows),
        "closed_set_known_accuracy": round(float(np.mean(np.argmax(kn_sig["mc_probs"], axis=1) == kn_sig["labels"])), 4),
        "decision_engine_summary": {
            "known_decisions": dict(kn_cnt),
            "known_acceptance_coverage": round(kn_acc_cov, 4),
            "known_false_rejection_rate": round(1.0 - kn_acc_cov, 4),
            "known_selective_accuracy": round(kn_sel_acc, 4),
            "unseen_decisions": dict(unk_cnt),
            "unseen_false_acceptance_rate": round(unk_far, 4),
            "unseen_non_accept_rejection_rate": round(1.0 - unk_far, 4),
            "unseen_direct_reject_unknown_rate": round(unk_cnt.get("REJECT-UNKNOWN", 0) / max(len(unk_rows), 1), 4),
        },
        "ood_confusion_2x2": {
            "rows": ["Known_Biomedical", "Unseen_Biomedical"],
            "cols": ["Accepted", "Rejected_or_HumanReview"],
            "matrix": [
                [kn_cnt.get("ACCEPT", 0), len(kn_rows) - kn_cnt.get("ACCEPT", 0)],
                [unk_cnt.get("ACCEPT", 0), len(unk_rows) - unk_cnt.get("ACCEPT", 0)],
            ],
        },
        "per_unseen_biomedical_class": per_unk,
        "signal_ablation": ablation,
    }


def run_active_v3_real_non_biomedical_ood(
    v3_root: Path, coco_ood_root: Path, device: torch.device, rep_dir: Path
) -> tuple[dict, dict]:
    """Evaluate untouched active 41-class V3 model on COCO val2017 real non-biomedical objects."""
    v3_ckpt = REPO_ROOT / "backend" / "models" / "v3" / "efficientnet_b0_safesort_v3_expanded.pth"
    cal_path = REPO_ROOT / "backend" / "models" / "v3" / "calibrated_thresholds_v3.json"
    bundle = torch.load(v3_ckpt, map_location="cpu", weights_only=False)
    cal_overrides = json.loads(cal_path.read_text(encoding="utf-8"))

    class_names = list(bundle["class_names"])
    c2g = dict(bundle["class_to_waste_group"])
    T = float(bundle["calibration"]["temperature"])
    fb = bundle["feature_bank"]
    ood_params = bundle["ood_params"]

    model = build_efficientnet_b0(len(class_names), float(bundle.get("dropout_p", 0.35)), pretrained=False).to(device)
    model.load_state_dict(bundle["state_dict"])
    model.eval()

    cmap = {c: i for i, c in enumerate(class_names)}
    va_id = [(p, cmap[c], c) for p, _, c in _collect_dir_items(v3_root / "valid", class_names)]
    te_id = [(p, cmap[c], c) for p, _, c in _collect_dir_items(v3_root / "test_medbin", class_names)] + [
        (p, cmap[c], c) for p, _, c in _collect_dir_items(v3_root / "test_external", class_names)
    ]

    va_ood_crops = _collect_dir_items(coco_ood_root / "valid_ood")
    te_ood_crops = _collect_dir_items(coco_ood_root / "test_ood")
    te_ood_scenes = _collect_dir_items(coco_ood_root / "test_ood_scenes")

    print(
        f"[Phase 2.2] Scoring active 41-class V3: valid_id={len(va_id)}, test_id={len(te_id)}, "
        f"val_ood={len(va_ood_crops)}, test_ood_crops={len(te_ood_crops)}, test_ood_scenes={len(te_ood_scenes)}...",
        flush=True,
    )

    s_va_id = _extract_bundle_signals(model, va_id, device, T, 20, fb, len(class_names))
    s_te_id = _extract_bundle_signals(model, te_id, device, T, 20, fb, len(class_names))
    s_va_ood = _extract_bundle_signals(model, va_ood_crops, device, T, 20, fb, len(class_names))
    s_te_ood = _extract_bundle_signals(model, te_ood_crops, device, T, 20, fb, len(class_names))
    s_te_scn = _extract_bundle_signals(model, te_ood_scenes, device, T, 20, fb, len(class_names))

    sc_va_id = score_multisignal_ood(s_va_id["knn_sim"], s_va_id["s_e"], s_va_id["msp"], s_va_id["mi"], s_va_id["norm_entropy"], ood_params)
    sc_te_id = score_multisignal_ood(s_te_id["knn_sim"], s_te_id["s_e"], s_te_id["msp"], s_te_id["mi"], s_te_id["norm_entropy"], ood_params)
    sc_va_ood = score_multisignal_ood(s_va_ood["knn_sim"], s_va_ood["s_e"], s_va_ood["msp"], s_va_ood["mi"], s_va_ood["norm_entropy"], ood_params)
    sc_te_ood = score_multisignal_ood(s_te_ood["knn_sim"], s_te_ood["s_e"], s_te_ood["msp"], s_te_ood["mi"], s_te_ood["norm_entropy"], ood_params)
    sc_te_scn = score_multisignal_ood(s_te_scn["knn_sim"], s_te_scn["s_e"], s_te_scn["msp"], s_te_scn["mi"], s_te_scn["norm_entropy"], ood_params)

    # Verify threshold calibration strictly on valid_id + valid_ood (before touching test!)
    val_audit = {
        "max_softmax_probability": _binary_ood_metrics(s_va_id["msp"], s_va_ood["msp"], s_va_id["msp"]),
        "energy_based_ood": _binary_ood_metrics(s_va_id["s_e"], s_va_ood["s_e"], s_va_id["s_e"]),
        "cosine_knn": _binary_ood_metrics(s_va_id["knn_sim"], s_va_ood["knn_sim"], s_va_id["knn_sim"]),
        "mc_mutual_information": _binary_ood_metrics(-s_va_id["mi"], -s_va_ood["mi"], -s_va_id["mi"]),
        "fused_reliability_v2": _binary_ood_metrics(sc_va_id["reliability_v2"], sc_va_ood["reliability_v2"], sc_va_id["reliability_v2"]),
        "fused_ood_familiarity": _binary_ood_metrics(sc_va_id["ood_familiarity"], sc_va_ood["ood_familiarity"], sc_va_id["ood_familiarity"]),
    }

    # Independent Test Evaluation on test_id (n=994) vs test_ood_crops & test_ood_scenes
    test_ablation_crops = {
        "max_softmax_probability": _binary_ood_metrics(s_te_id["msp"], s_te_ood["msp"], s_va_id["msp"]),
        "energy_based_ood": _binary_ood_metrics(s_te_id["s_e"], s_te_ood["s_e"], s_va_id["s_e"]),
        "cosine_knn": _binary_ood_metrics(s_te_id["knn_sim"], s_te_ood["knn_sim"], s_va_id["knn_sim"]),
        "mc_mutual_information": _binary_ood_metrics(-s_te_id["mi"], -s_te_ood["mi"], -s_va_id["mi"]),
        "fused_reliability_v2": _binary_ood_metrics(sc_te_id["reliability_v2"], sc_te_ood["reliability_v2"], sc_va_id["reliability_v2"]),
        "fused_ood_familiarity": _binary_ood_metrics(sc_te_id["ood_familiarity"], sc_te_ood["ood_familiarity"], sc_va_id["ood_familiarity"]),
    }
    test_ablation_scenes = {
        "max_softmax_probability": _binary_ood_metrics(s_te_id["msp"], s_te_scn["msp"], s_va_id["msp"]),
        "energy_based_ood": _binary_ood_metrics(s_te_id["s_e"], s_te_scn["s_e"], s_va_id["s_e"]),
        "cosine_knn": _binary_ood_metrics(s_te_id["knn_sim"], s_te_scn["knn_sim"], s_va_id["knn_sim"]),
        "mc_mutual_information": _binary_ood_metrics(-s_te_id["mi"], -s_te_scn["mi"], -s_va_id["mi"]),
        "fused_reliability_v2": _binary_ood_metrics(sc_te_id["reliability_v2"], sc_te_scn["reliability_v2"], sc_va_id["reliability_v2"]),
        "fused_ood_familiarity": _binary_ood_metrics(sc_te_id["ood_familiarity"], sc_te_scn["ood_familiarity"], sc_va_id["ood_familiarity"]),
    }

    # Evaluate Frozen Production Decision Engine (calibrated_thresholds_v3.json) on test_id vs test_ood
    id_rows, id_cnt = _evaluate_engine_on_signals(s_te_id, class_names, c2g, ood_params, cal_overrides, use_cal=True, enable_bmw=True, enable_ctx=False)
    ood_rows, ood_cnt = _evaluate_engine_on_signals(s_te_ood, class_names, c2g, ood_params, cal_overrides, use_cal=True, enable_bmw=True, enable_ctx=False)
    scn_rows, scn_cnt = _evaluate_engine_on_signals(s_te_scn, class_names, c2g, ood_params, cal_overrides, use_cal=True, enable_bmw=True, enable_ctx=False)

    per_ood_cat = {}
    for cat_name in sorted({r["true_cat"] for r in ood_rows}):
        sub = [r for r in ood_rows if r["true_cat"] == cat_name]
        c_cat = Counter(r["final_decision"] for r in sub)
        per_ood_cat[cat_name] = {
            "support": len(sub),
            "decisions": dict(c_cat),
            "false_acceptance_rate": round(c_cat.get("ACCEPT", 0) / max(len(sub), 1), 4),
            "reject_unknown_rate": round(c_cat.get("REJECT-UNKNOWN", 0) / max(len(sub), 1), 4),
            "non_accept_interception_rate": round(1.0 - c_cat.get("ACCEPT", 0) / max(len(sub), 1), 4),
        }

    # Risk-Coverage Curve on ID Test sorted by F_ood & MSP
    rc_msp = compute_risk_coverage_curve(s_te_id["labels"], s_te_id["mc_probs"], s_te_id["msp"], steps=15)
    rc_rel = compute_risk_coverage_curve(s_te_id["labels"], s_te_id["mc_probs"], sc_te_id["reliability_v2"], steps=15)

    # Save visual plots
    fig, ax = plt.subplots(figsize=(8, 5))
    for lbl, sig_id, sig_unk, col in [
        ("MSP", s_te_id["msp"], s_te_ood["msp"], "#64748B"),
        ("Energy s_E", s_te_id["s_e"], s_te_ood["s_e"], "#D97706"),
        ("MC Dropout -MI", -s_te_id["mi"], -s_te_ood["mi"], "#9333EA"),
        ("Cosine k-NN", s_te_id["knn_sim"], s_te_ood["knn_sim"], "#0284C7"),
        ("SAFE-SORT Fused F_ood", sc_te_id["ood_familiarity"], sc_te_ood["ood_familiarity"], "#0F766E"),
    ]:
        y = np.concatenate([np.ones(len(sig_id)), np.zeros(len(sig_unk))])
        s = np.concatenate([sig_id, sig_unk])
        fpr, tpr, _ = roc_curve(y, s)
        auc_v = roc_auc_score(y, s)
        ax.plot(fpr, tpr, label=f"{lbl} (AUROC={auc_v:.4f})", linewidth=2, color=col)
    ax.plot([0, 1], [0, 1], "k--", alpha=0.35)
    ax.set_xlabel("False Positive Rate (Non-Biomedical Objects Accepted)")
    ax.set_ylabel("True Positive Rate (Known Biomedical Retained)")
    ax.set_title("SAFE-SORT V3 Real Non-Biomedical OOD ROC Curve (COCO Objects)")
    ax.legend(loc="lower right")
    ax.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()
    fig.savefig(rep_dir / "v3_real_ood_ablation.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    ax.plot([p["coverage"] for p in rc_msp], [p["selective_risk"] for p in rc_msp], "o--", label="MSP Ranking", color="#64748B")
    ax.plot([p["coverage"] for p in rc_rel], [p["selective_risk"] for p in rc_rel], "s-", label="SAFE-SORT Reliability R(x)", color="#0F766E")
    ax.set_xlabel("Coverage (Fraction of Test Set Accepted)")
    ax.set_ylabel("Selective Risk (1 - Selective Accuracy)")
    ax.set_title("SAFE-SORT V3 Risk-Coverage Curve (Held-Out Test n=994)")
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()
    fig.savefig(rep_dir / "v3_real_ood_risk_coverage.png", dpi=150)
    plt.close(fig)

    provenance = json.loads((coco_ood_root / "provenance_manifest.json").read_text(encoding="utf-8"))
    kn_acc = id_cnt.get("ACCEPT", 0) / max(len(id_rows), 1)
    ood_far = ood_cnt.get("ACCEPT", 0) / max(len(ood_rows), 1)
    scn_far = scn_cnt.get("ACCEPT", 0) / max(len(scn_rows), 1)
    kn_sel_acc = sum(1 for r in id_rows if r["final_decision"] == "ACCEPT" and r["correct"]) / max(id_cnt.get("ACCEPT", 0), 1)

    real_ood_report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "model": "efficientnet_b0_safesort_v3_expanded",
        "ood_dataset_provenance": {
            "source_dataset": provenance["source_dataset"],
            "categories": provenance["categories"],
            "valid_ood_count": len(va_ood_crops),
            "test_ood_crops_count": len(te_ood_crops),
            "test_ood_scenes_count": len(te_ood_scenes),
            "manifest_path": str((coco_ood_root / "provenance_manifest.json").relative_to(REPO_ROOT).as_posix()),
        },
        "known_test_samples": len(id_rows),
        "decision_engine_known_vs_real_ood_crops": {
            "known_decisions": dict(id_cnt),
            "known_acceptance_coverage": round(kn_acc, 4),
            "known_false_rejection_rate": round(1.0 - kn_acc, 4),
            "known_selective_accuracy": round(kn_sel_acc, 4),
            "ood_crops_decisions": dict(ood_cnt),
            "ood_crops_false_acceptance_rate": round(ood_far, 4),
            "ood_crops_non_accept_rejection_rate": round(1.0 - ood_far, 4),
            "ood_crops_direct_reject_unknown_rate": round(ood_cnt.get("REJECT-UNKNOWN", 0) / max(len(ood_rows), 1), 4),
        },
        "decision_engine_full_ood_scenes": {
            "ood_scenes_decisions": dict(scn_cnt),
            "ood_scenes_false_acceptance_rate": round(scn_far, 4),
            "ood_scenes_non_accept_rejection_rate": round(1.0 - scn_far, 4),
            "ood_scenes_direct_reject_unknown_rate": round(scn_cnt.get("REJECT-UNKNOWN", 0) / max(len(scn_rows), 1), 4),
        },
        "ood_confusion_matrix_crops_2x2": {
            "rows": ["Known_Biomedical_994", "Real_NonBiomedical_Crops"],
            "cols": ["Accepted", "Rejected_or_HumanReview"],
            "matrix": [
                [id_cnt.get("ACCEPT", 0), len(id_rows) - id_cnt.get("ACCEPT", 0)],
                [ood_cnt.get("ACCEPT", 0), len(ood_rows) - ood_cnt.get("ACCEPT", 0)],
            ],
        },
        "per_non_biomedical_category": per_ood_cat,
        "risk_coverage_msp": rc_msp,
        "risk_coverage_reliability": rc_rel,
    }
    ablation_report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "validation_threshold_audit_only": val_audit,
        "independent_test_id_vs_coco_crops": test_ablation_crops,
        "independent_test_id_vs_coco_full_scenes": test_ablation_scenes,
    }
    return real_ood_report, ablation_report


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    v3_root = REPO_ROOT / "ml_training" / "processed_dataset_v3"
    v3_cfg = json.loads((REPO_ROOT / "ml_training" / "dataset_config_v3.json").read_text(encoding="utf-8"))
    coco_ood_root = REPO_ROOT / "ml_training" / "external_datasets" / "real_non_biomedical_ood"
    rep_dir = REPO_ROOT / "ml_training" / "reports" / "v3"
    rep_dir.mkdir(parents=True, exist_ok=True)

    p1_ckpt = REPO_ROOT / "backend" / "models" / "v3" / "experimental_v3_p1_36cls.pth"
    unseen_rep = run_v3_unseen_biomedical_protocol(v3_root, v3_cfg, p1_ckpt, device)
    (rep_dir / "v3_unseen_class_report.json").write_text(json.dumps(unseen_rep, indent=2), encoding="utf-8")
    print("[Phase 2.1] Saved v3_unseen_class_report.json", flush=True)

    if not (coco_ood_root / "provenance_manifest.json").is_file():
        raise FileNotFoundError("Missing COCO OOD dataset; run ml_training.fetch_real_ood_dataset first.")

    real_rep, ablation_rep = run_active_v3_real_non_biomedical_ood(v3_root, coco_ood_root, device, rep_dir)
    (rep_dir / "v3_real_ood_report.json").write_text(json.dumps(real_rep, indent=2), encoding="utf-8")
    (rep_dir / "v3_ood_ablation_report.json").write_text(json.dumps(ablation_rep, indent=2), encoding="utf-8")
    print("[Phase 2 Complete] Saved v3_real_ood_report.json & v3_ood_ablation_report.json", flush=True)


if __name__ == "__main__":
    main()
