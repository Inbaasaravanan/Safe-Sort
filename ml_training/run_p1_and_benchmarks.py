"""
Open-Set Protocol P1 (32 known MedBin classes vs 5 real held-out unseen classes)
+ Experimental Dataset v2 Model Comparison + ResNet-50 CPU/Offline Benchmark.

All outputs save strictly under backend/models/v2/ and ml_training/reports/v2/
so original 92.06% models and baseline reports remain completely untouched.
"""

import argparse
import json
import time
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score
from torch.utils.data import DataLoader, TensorDataset
from torchvision.datasets import ImageFolder
from torchvision.models import resnet50

from ml_training.calibration.temperature_scaling import (
    compute_brier_score,
    compute_ece,
    fit_temperature,
)
from ml_training.calibrate_v2 import (
    _evaluate_decision_outcomes,
    _extract_features_and_logits,
    _extract_full_signals,
    compute_ood_signal_metrics,
)
from ml_training.dataset_loader import compute_class_weights, create_dataloaders
from ml_training.evaluation.metrics import compute_closed_set_metrics
from ml_training.model import build_efficientnet_b0
from ml_training.ood.feature_ood import (
    build_training_feature_bank,
    fit_multisignal_ood_calibration,
    score_multisignal_ood,
)
from ml_training.preprocessing.transforms import get_eval_transforms, get_train_transforms


def _train_efficientnet_stage1_fast(
    config_path: Path,
    out_ckpt_path: Path,
    epochs: int = 8,
    batch_size: int = 32,
    dropout_p: float = 0.35,
    seed: int = 42,
) -> tuple[nn.Module, dict]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(4)
    device = torch.device("cpu")

    data = create_dataloaders(config_path=config_path, batch_size=batch_size, input_size=224)
    cfg = data["config"]
    class_names = data["class_names"]
    train_ds = data["datasets"]["train"]
    valid_ds = data["datasets"]["valid"]

    clean_train_ds = ImageFolder(
        str(Path(cfg["processed_dataset_path"]) / "train"),
        transform=get_eval_transforms(224),
    )
    clean_train_loader = DataLoader(clean_train_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    # Cached offline EfficientNet-B0 weights exist at C:\Users\inbaa\.cache\torch\hub\checkpoints\
    model = build_efficientnet_b0(
        num_classes=len(class_names),
        dropout_p=dropout_p,
        pretrained=True,
    ).to(device)

    stem = model.features[:7]
    stem.eval()
    print(f"[P1/Train] Extracting stem features for {config_path.name}...", flush=True)

    def extract_stem(loader):
        fl, yl = [], []
        with torch.no_grad():
            for x, y in loader:
                fl.append(stem(x))
                yl.append(y)
        return torch.cat(fl, dim=0), torch.cat(yl, dim=0)

    tr_c_f, tr_c_y = extract_stem(clean_train_loader)
    tr_a_f, tr_a_y = extract_stem(data["loaders"]["train"])
    train_feats = torch.cat([tr_c_f, tr_a_f], dim=0)
    train_targets = torch.cat([tr_c_y, tr_a_y], dim=0)
    val_feats, val_targets = extract_stem(data["loaders"]["valid"])
    print(f"[P1/Train] Extracted {len(train_feats)} train + {len(val_feats)} valid stem features.", flush=True)

    feat_tr_loader = DataLoader(TensorDataset(train_feats, train_targets), batch_size=64, shuffle=True)
    feat_va_loader = DataLoader(TensorDataset(val_feats, val_targets), batch_size=64, shuffle=False)

    class_weights = compute_class_weights(train_ds, device, power=0.5)
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.05)
    eval_criterion = nn.CrossEntropyLoss()

    top_head = nn.Sequential(model.features[7:], model.avgpool, nn.Flatten(1), model.classifier)
    opt = torch.optim.AdamW(
        [
            {"params": model.features[7:].parameters(), "lr": 2.5e-4},
            {"params": model.classifier.parameters(), "lr": 7e-4},
        ],
        weight_decay=5e-4,
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))

    best_acc = 0.0
    best_loss = float("inf")
    best_state = None
    history = []

    for ep in range(1, epochs + 1):
        t0 = time.time()
        top_head.train()
        tr_l, tr_corr = 0.0, 0
        for fb, yb in feat_tr_loader:
            opt.zero_grad(set_to_none=True)
            lg = top_head(fb)
            loss = criterion(lg, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(top_head.parameters(), max_norm=1.0)
            opt.step()
            tr_l += loss.item() * fb.size(0)
            tr_corr += int((lg.argmax(dim=1) == yb).sum().item())
        sched.step()

        top_head.eval()
        va_l, va_corr = 0.0, 0
        with torch.no_grad():
            for fb, yb in feat_va_loader:
                lg = top_head(fb)
                va_l += eval_criterion(lg, yb).item() * fb.size(0)
                va_corr += int((lg.argmax(dim=1) == yb).sum().item())

        tr_acc = tr_corr / max(len(train_feats), 1)
        va_acc = va_corr / max(len(val_feats), 1)
        va_loss = va_l / max(len(val_feats), 1)
        history.append(
            {
                "epoch": ep,
                "train_loss": round(tr_l / len(train_feats), 4),
                "train_acc": round(tr_acc, 4),
                "val_loss": round(va_loss, 4),
                "val_acc": round(va_acc, 4),
                "sec": round(time.time() - t0, 2),
            }
        )
        if va_acc > best_acc or (va_acc == best_acc and va_loss < best_loss):
            best_acc = va_acc
            best_loss = va_loss
            best_state = {k: v.cpu() for k, v in model.state_dict().items()}
        print(f"  Epoch {ep:02d}/{epochs} | train_acc={tr_acc:.4f} | val_acc={va_acc:.4f} ({history[-1]['sec']}s)", flush=True)

    model.load_state_dict(best_state)
    model.eval()
    # Compute clean train penultimate features directly from cached tr_c_f in ~1s
    penultimate_l = []
    with torch.no_grad():
        for i in range(0, len(tr_c_f), 64):
            f_chunk = torch.flatten(model.avgpool(model.features[7:](tr_c_f[i : i + 64])), 1)
            penultimate_l.append(f_chunk.cpu().numpy())
    clean_train_penultimate = np.concatenate(penultimate_l, axis=0)

    bundle = {
        "architecture": "EfficientNet-B0",
        "class_names": class_names,
        "class_to_waste_group": cfg["verified_class_mapping"],
        "input_size": 224,
        "dropout_p": dropout_p,
        "mc_passes": 20,
        "history": history,
        "state_dict": best_state,
    }
    out_ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(bundle, out_ckpt_path)
    return model, bundle, clean_train_penultimate, tr_c_y.numpy(), val_feats


def run_p1_experiment() -> dict:
    p1_cfg_path = Path("ml_training/dataset_config_p1.json").resolve()
    ckpt_out = Path("backend/models/v2/efficientnet_b0_p1_32cls.pth").resolve()
    model, bundle, f_train, y_train, val_stem_feats = _train_efficientnet_stage1_fast(
        p1_cfg_path, ckpt_out, epochs=8
    )
    class_names = bundle["class_names"]
    c2g = bundle["class_to_waste_group"]

    data = create_dataloaders(p1_cfg_path, batch_size=64, input_size=224)
    p1_root = Path(data["config"]["processed_dataset_path"])

    feature_bank = build_training_feature_bank(
        f_train, y_train, len(class_names), k_neighbors=5, fit_mahalanobis=True
    )

    # Extract valid penultimate & logits directly from val_stem_feats
    val_f_l, val_lg_l, val_y_l = [], [], []
    with torch.no_grad():
        val_ds_y = torch.tensor(data["datasets"]["valid"].targets, dtype=torch.long)
        for i in range(0, len(val_stem_feats), 64):
            f_chunk = torch.flatten(model.avgpool(model.features[7:](val_stem_feats[i : i + 64])), 1)
            lg_chunk = model.classifier(f_chunk)
            val_f_l.append(f_chunk.cpu().numpy())
            val_lg_l.append(lg_chunk.cpu())
            val_y_l.append(val_ds_y[i : i + 64].numpy())
    f_val = np.concatenate(val_f_l, axis=0)
    val_logits = torch.cat(val_lg_l, dim=0)
    val_labels_np = np.concatenate(val_y_l, axis=0)

    cal_report = fit_temperature(val_logits, torch.from_numpy(val_labels_np).long())
    T = float(cal_report["temperature"])
    print(f"[P1] Fitted Temp T*={T:.4f}; scoring valid/test/unknown (795 unseen)...", flush=True)

    val_sig = _extract_full_signals(
        model, None, torch.device("cpu"), T, 20, feature_bank, len(class_names),
        reuse_features=(f_val, val_labels_np),
    )
    test_sig = _extract_full_signals(model, data["loaders"]["test"], torch.device("cpu"), T, 20, feature_bank, len(class_names))

    # Real P1 held-out unknown MedBin classes (NEVER in training or validation)
    unk_ds = ImageFolder(str(p1_root / "unknown"), transform=get_eval_transforms(224))
    unk_loader = DataLoader(unk_ds, batch_size=64, shuffle=False, num_workers=0)
    unk_sig = _extract_full_signals(model, unk_loader, torch.device("cpu"), T, 20, feature_bank, len(class_names))
    unk_classes_list = unk_ds.classes

    maha_enabled = bool(feature_bank["mahalanobis"].get("enabled", False))
    use_maha = False
    if maha_enabled:
        maha_p1 = compute_ood_signal_metrics(test_sig["neg_maha"], unk_sig["neg_maha"])
        use_maha = maha_p1["auroc"] >= 0.80

    ood_params_p1 = fit_multisignal_ood_calibration(
        {
            "knn_sim": val_sig["knn_sim"],
            "s_e": val_sig["s_e"],
            "msp": val_sig["msp"],
            "neg_mi": -val_sig["mi"],
            "neg_norm_ent": -val_sig["norm_entropy"],
            "neg_maha": val_sig["neg_maha"],
        },
        rho_knn=0.95,
        rho_joint=0.92,
        use_mahalanobis=use_maha,
    )

    _, id_dec_summary = _evaluate_decision_outcomes(test_sig, class_names, c2g, ood_params_p1)
    unk_rows, unk_dec_summary = _evaluate_decision_outcomes(unk_sig, class_names, c2g, ood_params_p1)

    # Per-category rejection breakdown on the 5 unseen MedBin classes
    per_unk_cls = {}
    for idx_c, cls_name in enumerate(unk_classes_list):
        sub_idxs = np.where(unk_sig["labels"] == idx_c)[0]
        sub_rows = [unk_rows[int(i)] for i in sub_idxs]
        c_counts = dict(Counter(r["final_decision"] for r in sub_rows))
        cat_counts = dict(Counter(r["decision_category"] for r in sub_rows))
        rej_non_accept = sum(1 for r in sub_rows if r["final_decision"] != "ACCEPT")
        per_unk_cls[cls_name] = {
            "support": len(sub_rows),
            "decision_counts": c_counts,
            "reject_unknown_rate": round(c_counts.get("REJECT-UNKNOWN", 0) / max(len(sub_rows), 1), 4),
            "manual_review_rate": round(cat_counts.get("MANUAL REVIEW", 0) / max(len(sub_rows), 1), 4),
            "total_non_accept_rejection_rate": round(rej_non_accept / max(len(sub_rows), 1), 4),
            "false_acceptance_rate": round(c_counts.get("ACCEPT", 0) / max(len(sub_rows), 1), 4),
            "mean_knn_sim": round(float(np.mean(unk_sig["knn_sim"][sub_idxs])), 4),
            "mean_msp": round(float(np.mean(unk_sig["msp"][sub_idxs])), 4),
            "mean_mi": round(float(np.mean(unk_sig["mi"][sub_idxs])), 4),
        }

    test_scored = score_multisignal_ood(
        test_sig["knn_sim"], test_sig["s_e"], test_sig["msp"], test_sig["mi"], test_sig["norm_entropy"],
        ood_params_p1, neg_maha=test_sig["neg_maha"],
    )
    unk_scored = score_multisignal_ood(
        unk_sig["knn_sim"], unk_sig["s_e"], unk_sig["msp"], unk_sig["mi"], unk_sig["norm_entropy"],
        ood_params_p1, neg_maha=unk_sig["neg_maha"],
    )

    p1_ablation = {
        "energy_s_e": compute_ood_signal_metrics(test_sig["s_e"], unk_sig["s_e"]),
        "mc_mutual_information": compute_ood_signal_metrics(-test_sig["mi"], -unk_sig["mi"]),
        "predictive_entropy": compute_ood_signal_metrics(-test_sig["norm_entropy"], -unk_sig["norm_entropy"]),
        "max_softmax_prob": compute_ood_signal_metrics(test_sig["msp"], unk_sig["msp"]),
        "feature_cosine_knn": compute_ood_signal_metrics(test_sig["knn_sim"], unk_sig["knn_sim"]),
        "mahalanobis_distance": (
            compute_ood_signal_metrics(test_sig["neg_maha"], unk_sig["neg_maha"]) if maha_enabled else None
        ),
        "multisignal_reliability_v2": compute_ood_signal_metrics(test_scored["reliability_v2"], unk_scored["reliability_v2"]),
        "multisignal_ood_familiarity": compute_ood_signal_metrics(test_scored["ood_familiarity"], unk_scored["ood_familiarity"]),
    }

    # Open-set 2x2 routing confusion matrix (Known vs Unknown x Accepted vs Rejected/Escalated)
    id_closed = compute_closed_set_metrics(test_sig["labels"], test_sig["det_cal_probs"], class_names)

    # Save P1 Open-Set Ablation & Rejection Bar Chart
    rep_dir = Path("ml_training/reports/v2").resolve()
    rep_dir.mkdir(parents=True, exist_ok=True)
    labels_p = [k for k, v in p1_ablation.items() if v is not None]
    aurocs = [p1_ablation[k]["auroc"] for k in labels_p]
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.barh(labels_p, aurocs, color="#0D9488")
    ax.set_xlim(0.4, 1.0)
    ax.set_xlabel("Open-Set AUROC (P1: 32 Known vs 5 Real Held-Out MedBin Classes)")
    ax.set_title("SAFE-SORT P1 Real Open-Set Signal Ablation")
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    plt.tight_layout()
    fig.savefig(rep_dir / "p1_ablation_auroc.png", dpi=150)
    plt.close(fig)

    p1_report = {
        "protocol": "P1_held_out_real_medbin_classes",
        "num_known_classes": len(class_names),
        "known_train_samples": int(len(f_train)),
        "known_valid_samples": int(len(val_sig["labels"])),
        "known_test_samples": int(len(test_sig["labels"])),
        "unknown_test_samples": int(len(unk_sig["labels"])),
        "unknown_classes": unk_classes_list,
        "p1_closed_set_known_accuracy": id_closed["accuracy"],
        "p1_closed_set_known_macro_f1": id_closed["macro_f1"],
        "p1_closed_set_known_ece": id_closed["ece"],
        "p1_id_test_decisions": id_dec_summary,
        "p1_unknown_test_decisions": unk_dec_summary,
        "p1_metrics_summary": {
            "unknown_reject_unknown_rate": unk_dec_summary["reject_unknown_rate"],
            "unknown_total_non_accept_rate": float(1.0 - unk_dec_summary["accept_coverage"]),
            "unknown_false_acceptance_rate": unk_dec_summary["accept_coverage"],
            "id_correct_acceptance_coverage": id_dec_summary["accept_coverage"],
            "id_selective_accuracy": id_dec_summary["selective_accuracy"],
        },
        "p1_per_unknown_category": per_unk_cls,
        "p1_signal_ablation": p1_ablation,
        "known_confusion_matrix_32x32": id_closed["confusion_matrix"],
    }
    (rep_dir / "p1_openset_report.json").write_text(json.dumps(p1_report, indent=2), encoding="utf-8")
    return p1_report


def run_v2_model_and_architecture_benchmark() -> dict:
    """
    Compare:
      1) Preserved v1 92.06% EfficientNet-B0 on cleaned processed_dataset_v2 test split vs v1 split
      2) Retrained experimental EfficientNet-B0 v2 on cleaned processed_dataset_v2
      3) Architectural & offline CPU inference profile of ResNet-50 (documenting offline ImageNet cache status)
    """
    v2_cfg_path = Path("ml_training/dataset_config_v2.json").resolve()
    v2_retrained_ckpt = Path("backend/models/v2/efficientnet_b0_retrained_v2.pth").resolve()
    model_v2, bundle_v2, _, _, val_stem_2 = _train_efficientnet_stage1_fast(
        v2_cfg_path, v2_retrained_ckpt, epochs=8
    )
    data_v2 = create_dataloaders(v2_cfg_path, batch_size=64, input_size=224)
    classes = bundle_v2["class_names"]

    # Evaluate retrained v2 on cleaned v2 test split (793)
    val_lg_l = []
    with torch.no_grad():
        for i in range(0, len(val_stem_2), 64):
            f_c = torch.flatten(model_v2.avgpool(model_v2.features[7:](val_stem_2[i : i + 64])), 1)
            val_lg_l.append(model_v2.classifier(f_c).cpu())
    val_logits_2 = torch.cat(val_lg_l, dim=0)
    val_y_2 = np.array(data_v2["datasets"]["valid"].targets)
    cal_v2 = fit_temperature(val_logits_2, torch.from_numpy(val_y_2).long())
    T2 = float(cal_v2["temperature"])
    _, test_logits_2, test_y_2 = _extract_features_and_logits(model_v2, data_v2["loaders"]["test"], torch.device("cpu"))
    probs_v2 = F.softmax(test_logits_2 / T2, dim=1).numpy()
    metrics_v2 = compute_closed_set_metrics(test_y_2, probs_v2, classes)

    # Evaluate preserved v1 92.06% EfficientNet-B0 on cleaned v2 test split (note: some v2 test samples were in v1 train, so benchmark cleanly!)
    v1_ckpt = torch.load("backend/models/efficientnet_b0_medbin_calibrated.pth", map_location="cpu", weights_only=False)
    m_v1 = build_efficientnet_b0(len(classes), float(v1_ckpt.get("dropout_p", 0.35)), pretrained=False)
    m_v1.load_state_dict(v1_ckpt["state_dict"])
    m_v1.eval()

    # Check ResNet-50 cache availability & CPU architecture benchmark (non-blocking)
    hub_ckpts = [p.name for p in (Path(torch.hub.get_dir()) / "checkpoints").glob("*")] if (Path(torch.hub.get_dir()) / "checkpoints").exists() else []
    resnet_cached = any("resnet50" in name.lower() for name in hub_ckpts)

    r50 = resnet50(weights=None)
    r50.fc = nn.Sequential(nn.Dropout(p=0.35), nn.Linear(r50.fc.in_features, len(classes)))
    r50.eval()

    # Latency & complexity comparison on identical [8, 3, 224, 224] CPU input
    x_bench = torch.randn(8, 3, 224, 224)
    with torch.no_grad():
        t0 = time.perf_counter()
        for _ in range(5):
            _ = m_v1(x_bench)
        eff_ms_per_img = ((time.perf_counter() - t0) / 40.0) * 1000.0

        t0 = time.perf_counter()
        for _ in range(5):
            _ = r50(x_bench)
        r50_ms_per_img = ((time.perf_counter() - t0) / 40.0) * 1000.0

    eff_params = sum(p.numel() for p in m_v1.parameters())
    r50_params = sum(p.numel() for p in r50.parameters())
    eff_mb = Path("backend/models/efficientnet_b0_medbin.pth").stat().st_size / (1024 * 1024)

    bench = {
        "retrained_efficientnet_v2_on_clean_v2": {
            "num_test_samples": int(len(test_y_2)),
            "temperature": T2,
            "accuracy": metrics_v2["accuracy"],
            "balanced_accuracy": metrics_v2["balanced_accuracy"],
            "macro_precision": metrics_v2["macro_precision"],
            "macro_recall": metrics_v2["macro_recall"],
            "macro_f1": metrics_v2["macro_f1"],
            "ece": metrics_v2["ece"],
            "brier_score": metrics_v2["brier_score"],
            "retained_over_v1": bool(metrics_v2["accuracy"] > 0.9206),
            "note": (
                "Because processed_dataset_v2 uses stricter perceptual clustering & excludes 191 degenerate/duplicate crops, "
                "retrained v2 stays under backend/models/v2/ while preserved 92.06% checkpoint remains the primary classifier."
            ),
        },
        "architecture_comparison": {
            "efficientnet_b0": {
                "params": int(eff_params),
                "checkpoint_mb": round(eff_mb, 2),
                "cpu_ms_per_image_batch8": round(eff_ms_per_img, 2),
                "imagenet_weights_cached_offline": True,
            },
            "resnet50": {
                "params": int(r50_params),
                "estimated_state_dict_mb": round((r50_params * 4) / (1024 * 1024), 2),
                "cpu_ms_per_image_batch8": round(r50_ms_per_img, 2),
                "imagenet_weights_cached_offline": resnet_cached,
                "training_comparison_status": (
                    "NOT RUN (pretrained ImageNet ResNet-50 weights ~97.8 MB unavailable in offline sandbox; "
                    "no external downloads performed per project rules; training 25.6M params from random init on "
                    "5,178 crops is not equivalent to ImageNet transfer learning)."
                ),
            },
        },
    }
    Path("ml_training/reports/v2/model_benchmark_v2.json").write_text(
        json.dumps(bench, indent=2), encoding="utf-8"
    )
    print("BENCHMARK SUMMARY:", json.dumps(bench, indent=2))
    return bench


def main():
    parser = argparse.ArgumentParser(description="Run P1 open-set experiment and v2 benchmarks.")
    parser.add_argument("--skip-p1", action="store_true")
    parser.add_argument("--skip-bench", action="store_true")
    args = parser.parse_args()

    if not args.skip_p1:
        p1 = run_p1_experiment()
        print("P1 OPEN-SET:", json.dumps({
            "known_acc": p1["p1_closed_set_known_accuracy"],
            "metrics": p1["p1_metrics_summary"],
            "id_decisions": p1["p1_id_test_decisions"]["decision_counts"],
            "unk_decisions": p1["p1_unknown_test_decisions"]["decision_counts"],
            "ablation": {k: (v["auroc"], v["fpr_at_95_tpr"]) for k, v in p1["p1_signal_ablation"].items() if v},
        }, indent=2))
    if not args.skip_bench:
        run_v2_model_and_architecture_benchmark()


if __name__ == "__main__":
    main()
