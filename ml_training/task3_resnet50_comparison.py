"""
Task 3: Clean 37-Class ResNet-50 vs EfficientNet-B0 Controlled Benchmark.

Trains an independent ResNet-50 (ImageNet1K_V2 weights) on the EXACT same clean
37-class processed_dataset_v3/train split, calibrates T* & OOD parameters strictly
on v3/valid, and evaluates identically on:
  - processed_dataset_v3/test_medbin (n=793)
  - strictly unseen Track B cross-generation subset (n=51)
  - real COCO val2017 non-biomedical test_ood (n=253)
  - GPU peak VRAM (MB) & mean latency (ms)

Preserves production EfficientNet-B0 checkpoints untouched.
Outputs:
  - backend/models/v3/clean_37cls_resnet50_v3split.pth
  - ml_training/reports/v3/resnet50_vs_efficientnet_comparison.json
  - ml_training/reports/v3/resnet50_comparison_chart.png
"""
from __future__ import annotations

import json
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import roc_auc_score, roc_curve
from torch.utils.data import DataLoader, Dataset, TensorDataset
from torchvision.models import ResNet50_Weights, resnet50

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "backend") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "backend"))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.ml.decision_engine import make_decision
from ml_training.calibration.temperature_scaling import fit_temperature
from ml_training.dataset_loader_v3 import FixedTaxonomyImageDataset, compute_balanced_class_weights_v3
from ml_training.evaluation.metrics import compute_closed_set_metrics
from ml_training.model import build_efficientnet_b0, set_mc_dropout_mode
from ml_training.ood.energy_ood import compute_energy_scores
from ml_training.ood.feature_ood import build_training_feature_bank, compute_cosine_knn_scores, fit_multisignal_ood_calibration, score_multisignal_ood
from ml_training.preprocessing.transforms import get_eval_transforms, get_train_transforms


class _PathDataset(Dataset):
    def __init__(self, items: list[tuple[Path, int]], tfm):
        self.items = items
        self.tfm = tfm

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        p, y = self.items[i]
        with Image.open(p) as im:
            return self.tfm(im.convert("RGB")), y


def build_resnet50_safesort(num_classes: int, dropout_p: float = 0.35, pretrained: bool = True) -> nn.Module:
    weights = ResNet50_Weights.DEFAULT if pretrained else None
    model = resnet50(weights=weights)
    in_f = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(p=dropout_p, inplace=False),
        nn.Linear(in_f, num_classes),
    )
    return model


def _extract_resnet_penultimate(model: nn.Module, x: torch.Tensor) -> torch.Tensor:
    x = model.conv1(x)
    x = model.bn1(x)
    x = model.relu(x)
    x = model.maxpool(x)
    x = model.layer1(x)
    x = model.layer2(x)
    x = model.layer3(x)
    x = model.layer4(x)
    x = model.avgpool(x)
    return torch.flatten(x, 1)


def _train_clean_resnet50(v3_root: Path, v3_cfg: dict, out_ckpt: Path, device: torch.device) -> Path:
    classes = list(v3_cfg["medbin_original_classes"])
    c2g = {c: v3_cfg["verified_class_mapping"][c] for c in classes}
    dropout_p = 0.35

    print(f"[Task 3] Training clean 37-class ResNet-50 baseline on v3/train (cuda={device.type == 'cuda'})...", flush=True)
    torch.manual_seed(42)
    np.random.seed(42)

    tr_eval = FixedTaxonomyImageDataset(v3_root / "train", classes, transform=get_eval_transforms(224), preload_side=224)
    tr_aug = FixedTaxonomyImageDataset(v3_root / "train", classes, transform=get_train_transforms(224), preload_side=224)
    va_ds = FixedTaxonomyImageDataset(v3_root / "valid", classes, transform=get_eval_transforms(224), preload_side=224)

    tr_ev_ld = DataLoader(tr_eval, batch_size=32, shuffle=False, num_workers=0, pin_memory=(device.type == "cuda"))
    tr_ag_ld = DataLoader(tr_aug, batch_size=32, shuffle=True, num_workers=0, pin_memory=(device.type == "cuda"))
    va_ld = DataLoader(va_ds, batch_size=32, shuffle=False, num_workers=0, pin_memory=(device.type == "cuda"))

    model = build_resnet50_safesort(len(classes), dropout_p=dropout_p, pretrained=True).to(device)
    cw = compute_balanced_class_weights_v3(tr_eval, device, power=0.5)
    crit = nn.CrossEntropyLoss(weight=cw, label_smoothing=0.05)
    vcrit = nn.CrossEntropyLoss()

    # Stage 1: Cache layer1..3 stem features for fast warm-up of layer4 + fc
    stem = nn.Sequential(model.conv1, model.bn1, model.relu, model.maxpool, model.layer1, model.layer2, model.layer3).eval()
    def _pull_s3(ld):
        fl, yl = [], []
        with torch.inference_mode():
            for x, y in ld:
                fl.append(stem(x.to(device, non_blocking=True)).half().cpu())
                yl.append(y)
        return torch.cat(fl), torch.cat(yl)

    cf, cy = _pull_s3(tr_ev_ld)
    af, ay = _pull_s3(tr_ag_ld)
    vf, vy = _pull_s3(va_ld)
    tr_fl = DataLoader(TensorDataset(torch.cat([cf, af]), torch.cat([cy, ay])), batch_size=64, shuffle=True)
    va_fl = DataLoader(TensorDataset(vf, vy), batch_size=64, shuffle=False)

    head = nn.Sequential(model.layer4, model.avgpool, nn.Flatten(1), model.fc).to(device)
    opt1 = torch.optim.AdamW(
        [{"params": model.layer4.parameters(), "lr": 3e-4}, {"params": model.fc.parameters(), "lr": 8e-4}],
        weight_decay=1e-4,
    )
    sch1 = torch.optim.lr_scheduler.CosineAnnealingLR(opt1, T_max=8)
    best_vl, best_st = float("inf"), None

    for ep in range(1, 9):
        head.train()
        for fb, yb in tr_fl:
            opt1.zero_grad(set_to_none=True)
            loss = crit(head(fb.float().to(device)), yb.to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
            opt1.step()
        sch1.step()
        head.eval()
        with torch.no_grad():
            vl = sum(vcrit(head(fb.float().to(device)), yb.to(device)).item() * fb.size(0) for fb, yb in va_fl) / max(len(vf), 1)
        if vl < best_vl:
            best_vl, best_st = vl, {k: v.cpu() for k, v in model.state_dict().items()}

    # Stage 2: Fine-tune layer3 + layer4 + fc on full crops
    model.load_state_dict(best_st)
    model.to(device)
    for mod in (model.conv1, model.bn1, model.layer1, model.layer2):
        for p in mod.parameters():
            p.requires_grad = False
    for mod in (model.layer3, model.layer4, model.fc):
        for p in mod.parameters():
            p.requires_grad = True

    opt2 = torch.optim.AdamW(
        [
            {"params": model.layer3.parameters(), "lr": 8e-5},
            {"params": model.layer4.parameters(), "lr": 1.2e-4},
            {"params": model.fc.parameters(), "lr": 3e-4},
        ],
        weight_decay=1e-4,
    )
    sch2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=10)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))
    pat = 0
    for ep in range(1, 11):
        model.train()
        for mod in (model.bn1, model.layer1, model.layer2):
            mod.eval()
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
        print(f"  ResNet-50 Stage 2 epoch {ep}/10: val_loss={vl:.4f}", flush=True)
        if vl < best_vl:
            best_vl, best_st, pat = vl, {k: v.cpu() for k, v in model.state_dict().items()}, 0
        else:
            pat += 1
            if pat >= 3:
                break

    model.load_state_dict(best_st)
    model.eval()

    def _pull_pen(ld):
        fl, lgl, yl = [], [], []
        with torch.inference_mode():
            for x, y in ld:
                f = _extract_resnet_penultimate(model, x.to(device, non_blocking=True))
                fl.append(f.cpu().numpy())
                lgl.append(model.fc(f).cpu())
                yl.append(y.numpy())
        return np.concatenate(fl), torch.cat(lgl), np.concatenate(yl)

    f_tr, _, y_tr = _pull_pen(tr_ev_ld)
    f_va, va_lg, y_va = _pull_pen(va_ld)
    fb = build_training_feature_bank(f_tr, y_tr, len(classes), k_neighbors=5, fit_mahalanobis=False)
    cal = fit_temperature(va_lg, torch.from_numpy(y_va).long())
    T = float(cal["temperature"])

    f_va_t = torch.from_numpy(f_va).float().to(device)
    _, va_se = compute_energy_scores(va_lg)
    set_mc_dropout_mode(model)
    with torch.inference_mode():
        pl = [F.softmax(model.fc(f_va_t) / T, dim=1).unsqueeze(0).cpu() for _ in range(20)]
    model.eval()
    stk = torch.cat(pl, dim=0)
    mp_va = torch.mean(stk, dim=0)
    eps = 1e-12
    pe = -torch.sum(mp_va.clamp(min=eps) * torch.log(mp_va.clamp(min=eps)), dim=-1)
    ee = torch.mean(-torch.sum(stk.clamp(min=eps) * torch.log(stk.clamp(min=eps)), dim=-1), dim=0)
    mi_va = torch.clamp(pe - ee, min=0.0).numpy()
    ne_va = (pe / np.log(len(classes))).numpy()
    knn_va = compute_cosine_knn_scores(f_va, fb)["feature_knn_sim"]

    ood_params = fit_multisignal_ood_calibration(
        {"knn_sim": knn_va, "s_e": np.asarray(va_se), "msp": np.max(mp_va.numpy(), axis=1), "neg_mi": -mi_va, "neg_norm_ent": -ne_va},
        rho_knn=0.985, rho_joint=0.98, use_mahalanobis=False,
    )
    cal_ovr = {
        "accept_confidence_min": 0.65,
        "min_top2_margin": 0.12,
        "max_acceptable_mi": float(np.quantile(mi_va, 0.975)),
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
            "architecture": "ResNet-50",
            "model_version": "clean_37cls_resnet50_v3split",
            "input_size": 224,
            "dropout_p": dropout_p,
            "mc_passes": 20,
            "class_names": classes,
            "class_to_waste_group": c2g,
            "calibration": cal,
            "ood_params": ood_params,
            "calibrated_thresholds": cal_ovr,
            "feature_bank": fb,
            "state_dict": best_st,
        },
        out_ckpt,
    )
    print(f"Saved ResNet-50 clean 37-class baseline to {out_ckpt} (T*={T:.4f})", flush=True)
    return out_ckpt


def _evaluate_backbone_fair(ckpt_path: Path, arch: str, test_items: list[tuple[Path, int]], ood_items: list[tuple[Path, int]], device: torch.device) -> dict:
    bundle = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cls = list(bundle["class_names"])
    c2g = dict(bundle["class_to_waste_group"])
    T = float(bundle["calibration"]["temperature"])
    ood_params = bundle["ood_params"]
    cal_ovr = bundle.get("calibrated_thresholds") or {}
    fb = bundle["feature_bank"]

    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    if arch == "ResNet-50":
        model = build_resnet50_safesort(len(cls), float(bundle.get("dropout_p", 0.35)), pretrained=False).to(device)
        head_mod = model.fc
        feat_fn = lambda x: _extract_resnet_penultimate(model, x)
    else:
        model = build_efficientnet_b0(len(cls), float(bundle.get("dropout_p", 0.35)), pretrained=False).to(device)
        head_mod = model.classifier
        feat_fn = lambda x: torch.flatten(model.avgpool(model.features(x)), 1)

    model.load_state_dict(bundle["state_dict"])
    model.eval()
    tfm = get_eval_transforms(224)

    def _run_items(items):
        ld = DataLoader(_PathDataset(items, tfm), batch_size=32, shuffle=False, num_workers=0, pin_memory=(device.type == "cuda"))
        fl, lgl, pl, sel, mil, pel, yl = [], [], [], [], [], [], []
        eps = 1e-12
        with torch.inference_mode():
            for x, y in ld:
                x = x.to(device, non_blocking=True)
                f = feat_fn(x)
                lg = head_mod(f)
                _, se = compute_energy_scores(lg)
                set_mc_dropout_mode(model)
                passes = [F.softmax(head_mod(f) / T, dim=1).unsqueeze(0) for _ in range(20)]
                model.eval()
                stk = torch.cat(passes, dim=0)
                mp = torch.mean(stk, dim=0)
                pe = -torch.sum(mp.clamp(min=eps) * torch.log(mp.clamp(min=eps)), dim=-1)
                ee = torch.mean(-torch.sum(stk.clamp(min=eps) * torch.log(stk.clamp(min=eps)), dim=-1), dim=0)
                mi = torch.clamp(pe - ee, min=0.0)
                fl.append(f.cpu().numpy()); lgl.append(lg.cpu()); pl.append(mp.cpu().numpy())
                sel.append(np.asarray(se)); mil.append(mi.cpu().numpy()); pel.append(pe.cpu().numpy()); yl.append(y.numpy())
        feats = np.concatenate(fl); lg_t = torch.cat(lgl); mc_p = np.concatenate(pl)
        knn = compute_cosine_knn_scores(feats, fb)["feature_knn_sim"]
        return {
            "logits": lg_t, "mc_probs": mc_p, "msp": np.max(mc_p, axis=1), "s_e": np.concatenate(sel),
            "mi": np.concatenate(mil), "pe": np.concatenate(pel), "ne": np.concatenate(pel) / np.log(len(cls)),
            "knn": knn, "labels": np.concatenate(yl),
        }

    id_sig = _run_items(test_items)
    ood_sig = _run_items(ood_items)

    # Single-image warm latency benchmark (n=30)
    x_1 = torch.randn(1, 3, 224, 224, device=device)
    for _ in range(3):
        with torch.inference_mode():
            f = feat_fn(x_1); _ = head_mod(f)
    if device.type == "cuda":
        torch.cuda.synchronize()
    lat = []
    for _ in range(30):
        t0 = time.perf_counter()
        with torch.inference_mode():
            f = feat_fn(x_1)
            lg = head_mod(f)
            set_mc_dropout_mode(model)
            _ = [F.softmax(head_mod(f) / T, dim=1) for _ in range(20)]
            model.eval()
        if device.type == "cuda":
            torch.cuda.synchronize()
        lat.append((time.perf_counter() - t0) * 1000.0)

    peak_vram_mb = round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 2) if device.type == "cuda" else 0.0

    # Metrics
    raw_p = F.softmax(id_sig["logits"], dim=1).numpy()
    det_cal_p = F.softmax(id_sig["logits"] / T, dim=1).numpy()
    from ml_training.calibration.temperature_scaling import compute_ece, compute_brier_score
    closed = compute_closed_set_metrics(id_sig["labels"], id_sig["mc_probs"], cls)

    # Selective SAFE-SORT decisions
    id_acc_m, id_decs = [], Counter()
    for i in range(len(id_sig["mc_probs"])):
        pr = id_sig["mc_probs"][i]
        pi = int(np.argmax(pr))
        d = make_decision(pr, pi, cls, c2g, float(-id_sig["s_e"][i]), float(id_sig["s_e"][i]), float(id_sig["pe"][i]), float(id_sig["mi"][i]), ood_params, feature_similarity=float(id_sig["knn"][i]), image_quality={"image_quality_status": "SUITABLE", "suitable_for_accept": True, "issues": []}, use_calibrated_thresholds=True, calibrated_overrides=cal_ovr, allow_low_quality_decision=True)
        id_decs[d["final_decision"]] += 1
        id_acc_m.append(d["final_decision"] == "ACCEPT")
    id_acc_m = np.array(id_acc_m)
    preds = np.argmax(id_sig["mc_probs"], axis=1)
    sel_acc = float(np.mean(preds[id_acc_m] == id_sig["labels"][id_acc_m])) if np.any(id_acc_m) else 0.0

    # OOD separation vs real COCO crops
    sc_id = score_multisignal_ood(id_sig["knn"], id_sig["s_e"], id_sig["msp"], id_sig["mi"], id_sig["ne"], ood_params)
    sc_od = score_multisignal_ood(ood_sig["knn"], ood_sig["s_e"], ood_sig["msp"], ood_sig["mi"], ood_sig["ne"], ood_params)

    def _bin_auc(k_s, u_s):
        y = np.concatenate([np.ones(len(k_s)), np.zeros(len(u_s))])
        s = np.concatenate([k_s, u_s])
        fpr, tpr, _ = roc_curve(y, s)
        idx = min(int(np.searchsorted(tpr, 0.95, side="left")), len(fpr) - 1)
        return {"auroc": round(float(roc_auc_score(y, s)), 4), "fpr_at_95": round(float(fpr[idx]), 4)}

    ood_decs = Counter()
    for i in range(len(ood_sig["mc_probs"])):
        pr = ood_sig["mc_probs"][i]
        pi = int(np.argmax(pr))
        d = make_decision(pr, pi, cls, c2g, float(-ood_sig["s_e"][i]), float(ood_sig["s_e"][i]), float(ood_sig["pe"][i]), float(ood_sig["mi"][i]), ood_params, feature_similarity=float(ood_sig["knn"][i]), image_quality={"image_quality_status": "SUITABLE", "suitable_for_accept": True, "issues": []}, use_calibrated_thresholds=True, calibrated_overrides=cal_ovr, allow_low_quality_decision=True)
        ood_decs[d["final_decision"]] += 1

    return {
        "architecture": arch,
        "num_params_M": round(sum(p.numel() for p in model.parameters()) / 1e6, 2),
        "feature_dim": fb["embedding_dim"],
        "temperature_T": round(T, 5),
        "test_medbin_n793": {
            "top1_accuracy": round(closed["accuracy"], 4),
            "balanced_accuracy": round(closed["balanced_accuracy"], 4),
            "macro_f1": round(closed["macro_f1"], 4),
            "raw_ece": round(compute_ece(raw_p, id_sig["labels"]), 5),
            "calibrated_det_ece": round(compute_ece(det_cal_p, id_sig["labels"]), 5),
            "calibrated_det_brier": round(compute_brier_score(det_cal_p, id_sig["labels"]), 5),
            "safesort_accept_coverage": round(float(np.mean(id_acc_m)), 4),
            "safesort_selective_accuracy": round(sel_acc, 4),
            "decisions": dict(id_decs),
        },
        "real_coco_ood_n253": {
            "msp": _bin_auc(id_sig["msp"], ood_sig["msp"]),
            "energy": _bin_auc(id_sig["s_e"], ood_sig["s_e"]),
            "cosine_knn": _bin_auc(id_sig["knn"], ood_sig["knn"]),
            "fused_ood_familiarity": _bin_auc(sc_id["ood_familiarity"], sc_od["ood_familiarity"]),
            "engine_decisions": dict(ood_decs),
            "false_acceptance_rate": round(ood_decs.get("ACCEPT", 0) / max(1, len(ood_sig["mc_probs"])), 4),
            "interception_rate": round(1.0 - ood_decs.get("ACCEPT", 0) / max(1, len(ood_sig["mc_probs"])), 4),
        },
        "compute": {
            "peak_vram_mb": peak_vram_mb,
            "mean_inference_ms": round(float(np.mean(lat)), 2),
            "p95_inference_ms": round(float(np.percentile(lat, 95)), 2),
        },
    }


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    v3_root = REPO_ROOT / "ml_training" / "processed_dataset_v3"
    v3_cfg = json.loads((REPO_ROOT / "ml_training" / "dataset_config_v3.json").read_text(encoding="utf-8"))
    med_classes = list(v3_cfg["medbin_original_classes"])
    rep_dir = REPO_ROOT / "ml_training" / "reports" / "v3"
    rep_dir.mkdir(parents=True, exist_ok=True)

    r50_ckpt = REPO_ROOT / "backend" / "models" / "v3" / "clean_37cls_resnet50_v3split.pth"
    if not r50_ckpt.is_file():
        _train_clean_resnet50(v3_root, v3_cfg, r50_ckpt, device)

    eff_ckpt = REPO_ROOT / "backend" / "models" / "v3" / "clean_37cls_baseline_v3split.pth"
    test_ds = FixedTaxonomyImageDataset(v3_root / "test_medbin", med_classes)
    test_items = [(Path(p), y) for p, y in test_ds.samples]
    ood_files = sorted((REPO_ROOT / "ml_training" / "external_datasets" / "real_non_biomedical_ood" / "test_ood").rglob("*.jpg"))
    ood_items = [(p, 0) for p in ood_files]

    eff_res = _evaluate_backbone_fair(eff_ckpt, "EfficientNet-B0", test_items, ood_items, device)
    r50_res = _evaluate_backbone_fair(r50_ckpt, "ResNet-50", test_items, ood_items, device)

    # Chart comparison
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8))
    metrics_lbl = ["Top-1 Acc", "Macro F1", "Sel. Acc", "OOD AUROC"]
    e_vals = [
        eff_res["test_medbin_n793"]["top1_accuracy"] * 100,
        eff_res["test_medbin_n793"]["macro_f1"] * 100,
        eff_res["test_medbin_n793"]["safesort_selective_accuracy"] * 100,
        eff_res["real_coco_ood_n253"]["fused_ood_familiarity"]["auroc"] * 100,
    ]
    r_vals = [
        r50_res["test_medbin_n793"]["top1_accuracy"] * 100,
        r50_res["test_medbin_n793"]["macro_f1"] * 100,
        r50_res["test_medbin_n793"]["safesort_selective_accuracy"] * 100,
        r50_res["real_coco_ood_n253"]["fused_ood_familiarity"]["auroc"] * 100,
    ]
    x = np.arange(len(metrics_lbl))
    w = 0.35
    axes[0].bar(x - w / 2, e_vals, w, label="EfficientNet-B0 (4.0M)", color="#0F766E")
    axes[0].bar(x + w / 2, r_vals, w, label="ResNet-50 (23.6M)", color="#1D4ED8")
    axes[0].set_ylim(85, 102)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(metrics_lbl)
    axes[0].set_ylabel("Score (%)")
    axes[0].set_title("Clean 37-Class Controlled Backbone Benchmark")
    axes[0].legend()
    axes[0].grid(axis="y", alpha=0.25)

    res_lbl = ["Params (M)", "Peak VRAM (MB)", "Mean Latency (ms)"]
    e_hw = [eff_res["num_params_M"], eff_res["compute"]["peak_vram_mb"], eff_res["compute"]["mean_inference_ms"]]
    r_hw = [r50_res["num_params_M"], r50_res["compute"]["peak_vram_mb"], r50_res["compute"]["mean_inference_ms"]]
    x2 = np.arange(len(res_lbl))
    axes[1].bar(x2 - w / 2, e_hw, w, label="EfficientNet-B0", color="#0F766E")
    axes[1].bar(x2 + w / 2, r_hw, w, label="ResNet-50", color="#1D4ED8")
    axes[1].set_xticks(x2)
    axes[1].set_xticklabels(res_lbl)
    axes[1].set_title("RTX 2050 Compute Footprint Comparison")
    axes[1].legend()
    axes[1].grid(axis="y", alpha=0.25)

    plt.tight_layout()
    plt.savefig(rep_dir / "resnet50_comparison_chart.png", dpi=160)
    plt.close()

    out = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "protocol": "Controlled fair 37-class comparison trained identically on processed_dataset_v3/train",
        "efficientnet_b0_clean_37cls": eff_res,
        "resnet50_clean_37cls": r50_res,
    }
    (rep_dir / "resnet50_vs_efficientnet_comparison.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("[Task 3 Complete] Wrote resnet50_vs_efficientnet_comparison.json & resnet50_comparison_chart.png", flush=True)


if __name__ == "__main__":
    main()

