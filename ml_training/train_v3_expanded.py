"""Train & Calibrate SAFE-SORT v3 Expanded Classifier on RTX 2050 CUDA.

Trains EfficientNet-B0 on leakage-free ml_training/dataset_config_v3.json (41 classes:
37 MedBin + 4 Medical Waste 4.0 classes), fits Temperature Scaling + Training-Only Feature
Bank + Multi-Signal OOD Thresholds STRICTLY on validation split, and saves cleanly under
backend/models/v3/ without modifying v1 or v2 checkpoints.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "backend") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "backend"))

from app.ml.decision_engine import make_decision
from ml_training.calibration.temperature_scaling import (
    compute_brier_score,
    compute_ece,
    fit_temperature,
)
from ml_training.dataset_loader_v3 import (
    compute_balanced_class_weights_v3,
    create_v3_dataloaders,
)
from ml_training.evaluation.metrics import (
    compute_closed_set_metrics,
    compute_ood_metrics,
    compute_risk_coverage_curve,
)
from ml_training.model import build_efficientnet_b0, set_mc_dropout_mode
from ml_training.ood.energy_ood import compute_energy_scores
from ml_training.ood.feature_ood import (
    build_training_feature_bank,
    compute_cosine_knn_scores,
    compute_mahalanobis_scores,
    extract_penultimate_features,
    fit_multisignal_ood_calibration,
    score_multisignal_ood,
)
from ml_training.probe_ood import _generate_synthetic_far_ood_tensors


def _extract_stem_features(stem: nn.Module, loader: DataLoader, device: torch.device, num_views: int = 1):
    stem.eval()
    feats_l, labels_l = [], []
    with torch.inference_mode():
        for _ in range(num_views):
            v_f, v_y = [], []
            for images, labels in loader:
                out = stem(images.to(device, non_blocking=True)).cpu()
                v_f.append(out)
                v_y.append(labels)
            feats_l.append(torch.cat(v_f, dim=0))
            labels_l.append(torch.cat(v_y, dim=0))
    return torch.cat(feats_l, dim=0), torch.cat(labels_l, dim=0)


def _extract_features_and_logits(model: nn.Module, loader: DataLoader, device: torch.device):
    model.eval()
    feats_l, logits_l, labels_l = [], [], []
    with torch.inference_mode():
        for images, labels in loader:
            f = extract_penultimate_features(model, images.to(device, non_blocking=True))
            lg = model.classifier(f)
            feats_l.append(f.cpu().numpy())
            logits_l.append(lg.cpu())
            labels_l.append(labels.numpy())
    return np.concatenate(feats_l, axis=0), torch.cat(logits_l, dim=0), np.concatenate(labels_l, axis=0)


def _extract_signals_batched(
    model: nn.Module,
    loader_or_tensor,
    device: torch.device,
    temperature: float,
    mc_passes: int,
    feature_bank: dict,
    num_classes: int,
    reuse_features: tuple[np.ndarray, np.ndarray] | None = None,
) -> dict:
    if reuse_features is not None:
        feats, labels_np = reuse_features
    else:
        is_tensor = isinstance(loader_or_tensor, torch.Tensor)
        batches = (
            [(loader_or_tensor, torch.zeros(len(loader_or_tensor), dtype=torch.long))]
            if is_tensor
            else loader_or_tensor
        )
        feats_l, labels_l = [], []
        model.eval()
        with torch.inference_mode():
            for imgs, lbls in batches:
                f = extract_penultimate_features(model, imgs.to(device, non_blocking=True))
                feats_l.append(f.cpu().numpy())
                labels_l.append(lbls.numpy())
        feats = np.concatenate(feats_l, axis=0)
        labels_np = np.concatenate(labels_l, axis=0)

    n_samples = len(feats)
    feats_t = torch.from_numpy(feats).float().to(device)
    model.eval()
    with torch.inference_mode():
        det_logits = model.classifier(feats_t).cpu()
    det_cal_probs = F.softmax(det_logits / temperature, dim=1).numpy()
    _, s_e = compute_energy_scores(det_logits)

    # Fast batched MC Dropout directly through classifier Dropout+Linear head
    set_mc_dropout_mode(model)
    dropout_layer = model.classifier[0]
    linear_layer = model.classifier[1]
    pass_probs_list = []
    with torch.no_grad():
        for _ in range(mc_passes):
            lg = linear_layer(dropout_layer(feats_t))
            pass_probs_list.append(F.softmax(lg / temperature, dim=1).unsqueeze(0).cpu())
    stacked = torch.cat(pass_probs_list, dim=0)  # [P, N, C]
    mean_probs = torch.mean(stacked, dim=0)
    eps = 1e-12
    pred_ent = -torch.sum(mean_probs.clamp(min=eps) * torch.log(mean_probs.clamp(min=eps)), dim=-1)
    pass_ent = -torch.sum(stacked.clamp(min=eps) * torch.log(stacked.clamp(min=eps)), dim=-1)
    mi = torch.clamp(pred_ent - torch.mean(pass_ent, dim=0), min=0.0).numpy()
    norm_ent = (pred_ent / np.log(max(num_classes, 2))).numpy()
    mc_probs = mean_probs.numpy()
    msp = np.max(mc_probs, axis=1)

    knn_info = compute_cosine_knn_scores(feats, feature_bank)
    maha_neg = compute_mahalanobis_scores(feats, feature_bank.get("mahalanobis"))

    return {
        "labels": labels_np,
        "feats": feats,
        "det_logits": det_logits,
        "det_cal_probs": det_cal_probs,
        "mc_probs": mc_probs,
        "msp": msp,
        "s_e": np.asarray(s_e),
        "mi": mi,
        "norm_entropy": norm_ent,
        "knn_sim": knn_info["feature_knn_sim"],
        "neg_maha": maha_neg if maha_neg is not None else np.zeros(n_samples),
    }


def _save_curves(history: list[dict], out_path: Path) -> None:
    epochs = list(range(1, len(history) + 1))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(epochs, [h["train_loss"] for h in history], label="Train Loss", marker="o")
    axes[0].plot(epochs, [h["val_loss"] for h in history], label="Valid Loss", marker="s")
    axes[0].set_title("SAFE-SORT v3 Expanded Training Loss")
    axes[0].set_xlabel("Step / Epoch")
    axes[0].legend()
    axes[0].grid(True, linestyle="--", alpha=0.4)

    axes[1].plot(epochs, [h["train_acc"] for h in history], label="Train Acc", marker="o")
    axes[1].plot(epochs, [h["val_acc"] for h in history], label="Valid Acc", marker="s")
    axes[1].set_title("SAFE-SORT v3 Expanded Validation Accuracy")
    axes[1].set_xlabel("Step / Epoch")
    axes[1].legend()
    axes[1].grid(True, linestyle="--", alpha=0.4)

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Train and calibrate SAFE-SORT v3 expanded model.")
    parser.add_argument("--config", default="ml_training/dataset_config_v3.json")
    parser.add_argument("--out-dir", default="backend/models/v3")
    parser.add_argument("--report-dir", default="ml_training/reports/v3")
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--input-size", type=int, default=224)
    parser.add_argument("--dropout-p", type=float, default=0.35)
    parser.add_argument("--aug-views", type=int, default=2)
    parser.add_argument("--stage1-epochs", type=int, default=8)
    parser.add_argument("--stage2-epochs", type=int, default=12)
    parser.add_argument("--head-lr", type=float, default=8e-4)
    parser.add_argument("--backbone-lr", type=float, default=1.2e-4)
    parser.add_argument("--mc-passes", type=int, default=20)
    parser.add_argument("--knn-k", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--calibrate-only", action="store_true")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"

    data = create_v3_dataloaders(
        args.config,
        batch_size=args.batch_size,
        input_size=args.input_size,
        preload_side=None if args.calibrate_only else 256,
    )
    class_names = data["class_names"]
    c2g = data["class_to_waste_group"]
    train_ds = data["datasets"]["train"]
    valid_ds = data["datasets"]["valid"]
    loaders = data["loaders"]

    print(
        f"SAFE-SORT v3 Training on {device} | classes={len(class_names)} | "
        f"train={len(train_ds)} | valid={len(valid_ds)} | test_medbin={len(data['datasets']['test_medbin'])} | "
        f"test_external={len(data['datasets']['test_external'])} | calibrate_only={args.calibrate_only}",
        flush=True,
    )

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    report_dir = Path(args.report_dir).resolve()
    report_dir.mkdir(parents=True, exist_ok=True)
    raw_ckpt_path = out_dir / "efficientnet_b0_retrained_v3.pth"

    if args.calibrate_only:
        if not raw_ckpt_path.is_file():
            raise FileNotFoundError(f"Missing raw v3 checkpoint for --calibrate-only: {raw_ckpt_path}")
        raw_bundle = torch.load(raw_ckpt_path, map_location="cpu", weights_only=False)
        best_state = raw_bundle["state_dict"]
        val_m = raw_bundle.get("validation_metrics", {})
        best_val_loss = float(val_m.get("best_val_loss", 0.0))
        best_val_acc = float(val_m.get("val_accuracy", 0.0))
        history = []
        model = build_efficientnet_b0(num_classes=len(class_names), dropout_p=args.dropout_p, pretrained=False).to(device)
        model.load_state_dict(best_state)
        model.eval()
    else:
        model = build_efficientnet_b0(num_classes=len(class_names), dropout_p=args.dropout_p, pretrained=True).to(device)
        class_weights = compute_balanced_class_weights_v3(train_ds, device, power=0.5)
        criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.05)
        val_criterion = nn.CrossEntropyLoss()

        # Stage 1: Stem feature cache + train features[7:] + classifier
        print("[Stage 1/2] Extracting frozen features[:7] stem views...", flush=True)
        stem = model.features[:7]
        clean_f, clean_y = _extract_stem_features(stem, loaders["train_eval"], device, num_views=1)
        aug_f, aug_y = _extract_stem_features(stem, loaders["train"], device, num_views=args.aug_views)
        tr_feats = torch.cat([clean_f, aug_f], dim=0)
        tr_targets = torch.cat([clean_y, aug_y], dim=0)
        val_feats, val_targets = _extract_stem_features(stem, loaders["valid"], device, num_views=1)

        feat_tr_loader = DataLoader(TensorDataset(tr_feats, tr_targets), batch_size=128, shuffle=True)
        feat_val_loader = DataLoader(TensorDataset(val_feats, val_targets), batch_size=128, shuffle=False)

        top_head = nn.Sequential(model.features[7:], model.avgpool, nn.Flatten(1), model.classifier).to(device)
        opt_s1 = torch.optim.AdamW(
            [{"params": model.features[7:].parameters(), "lr": 3e-4}, {"params": model.classifier.parameters(), "lr": args.head_lr}],
            weight_decay=1e-4,
        )
        sched_s1 = torch.optim.lr_scheduler.CosineAnnealingLR(opt_s1, T_max=args.stage1_epochs)

        best_val_loss = float("inf")
        best_val_acc = 0.0
        best_state = None
        history = []

        for ep in range(1, args.stage1_epochs + 1):
            top_head.train()
            tl, tc = 0.0, 0
            for fb, yb in feat_tr_loader:
                fb, yb = fb.to(device), yb.to(device)
                opt_s1.zero_grad(set_to_none=True)
                lg = top_head(fb)
                loss = criterion(lg, yb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(top_head.parameters(), 1.0)
                opt_s1.step()
                tl += loss.item() * fb.size(0)
                tc += (lg.argmax(1) == yb).sum().item()
            sched_s1.step()

            top_head.eval()
            vl, vc = 0.0, 0
            with torch.no_grad():
                for fb, yb in feat_val_loader:
                    fb, yb = fb.to(device), yb.to(device)
                    lg = top_head(fb)
                    vl += val_criterion(lg, yb).item() * fb.size(0)
                    vc += (lg.argmax(1) == yb).sum().item()
            tl /= len(tr_feats)
            tr_acc = tc / len(tr_feats)
            vl /= len(val_feats)
            va = vc / len(val_feats)
            history.append({"stage": 1, "epoch": ep, "train_loss": round(tl, 5), "train_acc": round(tr_acc, 5), "val_loss": round(vl, 5), "val_acc": round(va, 5)})
            print(f"  S1 Ep {ep:02d}/{args.stage1_epochs} | train_acc={tr_acc:.4f} | val_loss={vl:.4f} | val_acc={va:.4f}", flush=True)
            if vl < best_val_loss:
                best_val_loss, best_val_acc = vl, va
                best_state = {k: v.cpu() for k, v in model.state_dict().items()}

        # Stage 2: Unfreeze features[5:] + classifier live pixel-level fine-tuning
        print("[Stage 2/2] Live fine-tuning features[5:] + classifier with AMP...", flush=True)
        model.load_state_dict(best_state)
        model.to(device)
        for p in model.features[:5].parameters():
            p.requires_grad = False
        for p in model.features[5:].parameters():
            p.requires_grad = True
        for p in model.classifier.parameters():
            p.requires_grad = True

        opt_s2 = torch.optim.AdamW(
            [
                {"params": model.features[5:].parameters(), "lr": args.backbone_lr},
                {"params": model.classifier.parameters(), "lr": args.head_lr * 0.5},
            ],
            weight_decay=1e-4,
        )
        sched_s2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt_s2, T_max=args.stage2_epochs)
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
        patience = 0

        for ep in range(1, args.stage2_epochs + 1):
            t0 = time.time()
            model.train()
            tl, tc = 0.0, 0
            for imgs, yb in loaders["train"]:
                imgs, yb = imgs.to(device, non_blocking=True), yb.to(device, non_blocking=True)
                opt_s2.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=use_amp):
                    lg = model(imgs)
                    loss = criterion(lg, yb)
                scaler.scale(loss).backward()
                scaler.unscale_(opt_s2)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt_s2)
                scaler.update()
                tl += loss.item() * imgs.size(0)
                tc += (lg.argmax(1) == yb).sum().item()
            sched_s2.step()

            model.eval()
            vl, vc = 0.0, 0
            with torch.no_grad():
                for imgs, yb in loaders["valid"]:
                    imgs, yb = imgs.to(device, non_blocking=True), yb.to(device, non_blocking=True)
                    lg = model(imgs)
                    vl += val_criterion(lg, yb).item() * imgs.size(0)
                    vc += (lg.argmax(1) == yb).sum().item()
            tl /= len(train_ds)
            tr_acc = tc / len(train_ds)
            vl /= len(valid_ds)
            va = vc / len(valid_ds)
            history.append({"stage": 2, "epoch": ep, "train_loss": round(tl, 5), "train_acc": round(tr_acc, 5), "val_loss": round(vl, 5), "val_acc": round(va, 5)})
            print(f"  S2 Ep {ep:02d}/{args.stage2_epochs} | train_acc={tr_acc:.4f} | val_loss={vl:.4f} | val_acc={va:.4f} ({time.time()-t0:.1f}s)", flush=True)

            if vl < best_val_loss:
                best_val_loss, best_val_acc = vl, va
                best_state = {k: v.cpu() for k, v in model.state_dict().items()}
                patience = 0
            else:
                patience += 1
                if patience >= 4:
                    print(f"  Early stopping Stage 2 at epoch {ep}.", flush=True)
                    break

        _save_curves(history, report_dir / "training_curves_v3.png")

        model.load_state_dict(best_state)
        model.to(device)
        model.eval()
        torch.save(
            {
                "architecture": "EfficientNet-B0",
                "model_version": "efficientnet_b0_retrained_v3",
                "mode": "expanded_trusted_v3",
                "input_size": args.input_size,
                "dropout_p": args.dropout_p,
                "class_names": class_names,
                "class_to_waste_group": c2g,
                "validation_metrics": {"best_val_loss": round(best_val_loss, 5), "val_accuracy": round(best_val_acc, 5)},
                "state_dict": best_state,
            },
            raw_ckpt_path,
        )

    # =========================================================================
    # VALIDATION-ONLY CALIBRATION + TRAINING FEATURE BANK + OOD FIT
    # =========================================================================
    print("[Calibrating v3] Extracting training-only feature bank & fitting validation T*/OOD...", flush=True)
    f_train, _, y_train = _extract_features_and_logits(model, loaders["train_eval"], device)
    feature_bank = build_training_feature_bank(
        f_train, y_train, num_classes=len(class_names), k_neighbors=args.knn_k, fit_mahalanobis=True
    )

    f_val, val_logits, val_labels_np = _extract_features_and_logits(model, loaders["valid"], device)
    cal_report = fit_temperature(val_logits, torch.from_numpy(val_labels_np).long())
    temperature = float(cal_report["temperature"])

    val_sig = _extract_signals_batched(
        model, None, device, temperature, args.mc_passes, feature_bank, len(class_names), reuse_features=(f_val, val_labels_np)
    )
    med_sig = _extract_signals_batched(
        model, loaders["test_medbin"], device, temperature, args.mc_passes, feature_bank, len(class_names)
    )
    ext_sig = _extract_signals_batched(
        model, loaders["test_external"], device, temperature, args.mc_passes, feature_bank, len(class_names)
    )
    synth_t = _generate_synthetic_far_ood_tensors(150, args.input_size, seed=args.seed)
    synth_sig = _extract_signals_batched(
        model, synth_t, device, temperature, args.mc_passes, feature_bank, len(class_names)
    )

    ood_params_v3 = fit_multisignal_ood_calibration(
        {
            "knn_sim": val_sig["knn_sim"],
            "s_e": val_sig["s_e"],
            "msp": val_sig["msp"],
            "neg_mi": -val_sig["mi"],
            "neg_norm_ent": -val_sig["norm_entropy"],
            "neg_maha": val_sig["neg_maha"],
        },
        rho_knn=0.985,
        rho_joint=0.98,
        use_mahalanobis=False,
    )

    calibrated_thresholds_v3 = {
        "source": "validation_quantile_calibration_v3",
        "accept_confidence_min": 0.65,
        "min_top2_margin": 0.12,
        "max_acceptable_mi": 0.25,
        "tau_knn": float(ood_params_v3["tau_knn"]),
        "tau_knn_hard": float(ood_params_v3["tau_knn_hard"]),
        "tau_ood_familiarity": float(ood_params_v3["tau_ood_familiarity"]),
        "tau_ood_familiarity_hard": float(
            ood_params_v3.get("tau_ood_familiarity_hard", float(ood_params_v3["tau_ood_familiarity"]) - 0.45)
        ),
        "tau_reliability_v2": float(ood_params_v3["tau_reliability_v2"]),
        "s_e_threshold": float(ood_params_v3["s_e_threshold"]),
    }
    (out_dir / "calibrated_thresholds_v3.json").write_text(
        json.dumps(calibrated_thresholds_v3, indent=2), encoding="utf-8"
    )

    med_metrics = compute_closed_set_metrics(med_sig["labels"], med_sig["mc_probs"], class_names)
    ext_metrics = compute_closed_set_metrics(ext_sig["labels"], ext_sig["mc_probs"], class_names)

    med_scored = score_multisignal_ood(
        med_sig["knn_sim"], med_sig["s_e"], med_sig["msp"], med_sig["mi"], med_sig["norm_entropy"], ood_params_v3
    )
    synth_scored = score_multisignal_ood(
        synth_sig["knn_sim"], synth_sig["s_e"], synth_sig["msp"], synth_sig["mi"], synth_sig["norm_entropy"], ood_params_v3
    )
    ood_auroc_med = compute_ood_metrics(med_scored["ood_familiarity"], synth_scored["ood_familiarity"])

    cal_bundle_path = out_dir / "efficientnet_b0_safesort_v3_expanded.pth"
    cal_payload = {
        "architecture": "EfficientNet-B0",
        "model_version": "efficientnet_b0_safesort_v3_expanded",
        "mode": "safesort_v3_expanded",
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "input_size": args.input_size,
        "dropout_p": args.dropout_p,
        "mc_passes": args.mc_passes,
        "class_names": class_names,
        "class_to_waste_group": c2g,
        "calibration": cal_report,
        "ood_params": ood_params_v3,
        "calibrated_thresholds": calibrated_thresholds_v3,
        "feature_bank": feature_bank,
        "validation_metrics": {
            "best_val_loss": round(best_val_loss, 5),
            "val_accuracy": round(best_val_acc, 5),
            "test_medbin_accuracy": med_metrics["accuracy"],
            "test_medbin_macro_f1": med_metrics["macro_f1"],
            "test_external_accuracy": ext_metrics["accuracy"],
            "test_external_macro_f1": ext_metrics["macro_f1"],
            "synth_ood_auroc": ood_auroc_med["auroc"],
        },
        "state_dict": best_state,
    }
    torch.save(cal_payload, cal_bundle_path)

    cfg_out = {k: v for k, v in cal_payload.items() if k not in {"state_dict", "feature_bank"}}
    cfg_out["feature_bank_samples"] = int(feature_bank["num_reference_samples"])
    cfg_out["feature_bank_dim"] = int(feature_bank["embedding_dim"])
    cfg_out["feature_bank_summary"] = {
        "num_reference_samples": int(feature_bank["num_reference_samples"]),
        "feature_dim": int(feature_bank["embedding_dim"]),
        "k_neighbors": int(feature_bank.get("k_neighbors", args.knn_k)),
    }
    (out_dir / "model_config_v3.json").write_text(json.dumps(cfg_out, indent=2), encoding="utf-8")

    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "device": str(device),
        "num_classes": len(class_names),
        "temperature_T": temperature,
        "calibration_before_after": cal_report,
        "test_medbin_closed_set": {k: v for k, v in med_metrics.items() if k not in {"per_class", "confusion_matrix"}},
        "test_external_closed_set": {k: v for k, v in ext_metrics.items() if k not in {"per_class", "confusion_matrix"}},
        "synth_ood_auroc_vs_medbin": ood_auroc_med,
        "history": history,
    }
    (report_dir / "v3_training_and_calibration_report.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print("SAFE-SORT v3 Training & Calibration COMPLETE:", json.dumps(cal_payload["validation_metrics"], indent=2), flush=True)


if __name__ == "__main__":
    main()
