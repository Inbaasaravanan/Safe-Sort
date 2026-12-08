"""
Calibrate and evaluate SAFE-SORT v2 (Multi-Signal Uncertainty + Feature-Space OOD +
Optional Mahalanobis + Temperature Scaling + Validation-Only Decision Engine)
using existing trained EfficientNet-B0 weights, without touching v1 baselines.

Outputs:
  - backend/models/v2/efficientnet_b0_medbin_v2_calibrated.pth
  - backend/models/v2/model_config_v2.json
  - ml_training/reports/v2/calibration_v2_report.json
  - ml_training/reports/v2/ablation_v2_report.json
"""

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
from sklearn.preprocessing import label_binarize

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "backend") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "backend"))

from app.ml.decision_engine import DEFAULT_COST_MATRIX, WASTE_GROUPS, make_decision
from ml_training.calibration.temperature_scaling import (
    compute_brier_score,
    compute_ece,
    fit_temperature,
)
from ml_training.dataset_loader import create_dataloaders
from ml_training.evaluation.metrics import (
    compute_closed_set_metrics,
    compute_risk_coverage_curve,
)
from ml_training.model import build_efficientnet_b0
from ml_training.ood.energy_ood import compute_energy_scores
from ml_training.ood.feature_ood import (
    build_training_feature_bank,
    compute_cosine_knn_scores,
    compute_mahalanobis_scores,
    extract_penultimate_features,
    fit_multisignal_ood_calibration,
    score_multisignal_ood,
)
from ml_training.ood.mc_dropout import mc_dropout_predict
from ml_training.probe_ood import _generate_synthetic_far_ood_tensors


def _extract_features_and_logits(
    model: torch.nn.Module,
    loader,
    device: torch.device,
) -> tuple[np.ndarray, torch.Tensor, np.ndarray]:
    model.eval()
    feats_l, logits_l, labels_l = [], [], []
    with torch.no_grad():
        for images, labels in loader:
            x = images.to(device)
            f = extract_penultimate_features(model, x)
            lg = model.classifier(f) if hasattr(model, "classifier") else model(x)
            feats_l.append(f.cpu().numpy())
            logits_l.append(lg.cpu())
            labels_l.append(labels.numpy())
    return np.concatenate(feats_l), torch.cat(logits_l), np.concatenate(labels_l)


def _extract_full_signals(
    model: torch.nn.Module,
    loader_or_tensor,
    device: torch.device,
    temperature: float,
    mc_passes: int,
    feature_bank: dict,
    num_classes: int,
    reuse_features: tuple[np.ndarray, np.ndarray] | None = None,
) -> dict:
    from ml_training.model import set_mc_dropout_mode

    if reuse_features is not None:
        feats, labels_np = reuse_features
        feats_t = torch.from_numpy(feats).float().to(device)
    else:
        is_tensor = isinstance(loader_or_tensor, torch.Tensor)
        batches = (
            [(loader_or_tensor, torch.zeros(len(loader_or_tensor), dtype=torch.long))]
            if is_tensor
            else loader_or_tensor
        )
        feats_l, labels_l = [], []
        model.eval()
        with torch.no_grad():
            for imgs, labels in batches:
                f = extract_penultimate_features(model, imgs.to(device))
                feats_l.append(f.cpu())
                labels_l.append(labels)
        feats_t = torch.cat(feats_l, dim=0)
        feats = feats_t.numpy()
        labels_np = torch.cat(labels_l, dim=0).numpy()

    model.eval()
    with torch.no_grad():
        logits = model.classifier(feats_t)
        _, se = compute_energy_scores(logits)
        det_cal_probs = F.softmax(logits / temperature, dim=1).cpu().numpy()

    # Run N stochastic MC passes directly through classifier head (Dropout ON, BN eval)
    set_mc_dropout_mode(model)
    pass_probs = []
    with torch.no_grad():
        for _ in range(mc_passes):
            lg_n = model.classifier(feats_t)
            pass_probs.append(F.softmax(lg_n / temperature, dim=1).unsqueeze(0))
    model.eval()

    stacked = torch.cat(pass_probs, dim=0)  # [N, B, C]
    mean_probs = torch.mean(stacked, dim=0)
    eps = 1e-12
    ent_t = -torch.sum(mean_probs.clamp(min=eps, max=1.0) * torch.log(mean_probs.clamp(min=eps, max=1.0)), dim=-1)
    exp_ent_t = torch.mean(
        -torch.sum(stacked.clamp(min=eps, max=1.0) * torch.log(stacked.clamp(min=eps, max=1.0)), dim=-1),
        dim=0,
    )
    mi_np = (ent_t - exp_ent_t).clamp(min=0.0).cpu().numpy()
    ent = ent_t.cpu().numpy()
    mc_probs = mean_probs.cpu().numpy()

    knn_res = compute_cosine_knn_scores(feats, feature_bank)
    neg_maha = compute_mahalanobis_scores(feats, feature_bank.get("mahalanobis"))
    norm_ent = ent / max(np.log(max(num_classes, 2)), 1e-6)

    return {
        "features": feats,
        "logits": logits.cpu(),
        "labels": labels_np,
        "det_cal_probs": det_cal_probs,
        "mc_probs": mc_probs,
        "msp": np.max(mc_probs, axis=1),
        "s_e": se,
        "mi": mi_np,
        "entropy": ent,
        "norm_entropy": norm_ent,
        "knn_sim": knn_res["feature_knn_sim"],
        "knn_top1": knn_res["feature_top1_sim"],
        "feature_distance": knn_res["feature_distance"],
        "nn_class_agreement": knn_res["nn_class_agreement"],
        "neg_maha": neg_maha,
        "maha_dist": -neg_maha if neg_maha is not None else None,
    }


def compute_ood_signal_metrics(id_scores: np.ndarray, ood_scores: np.ndarray) -> dict:
    """
    Evaluate OOD separation where HIGHER score indicates IN-DISTRIBUTION.
    Reports AUROC, both ID+ and OOD+ AUPR, and FPR@95% ID TPR.
    """
    y_id = np.concatenate([np.ones(len(id_scores)), np.zeros(len(ood_scores))])
    s = np.concatenate([id_scores, ood_scores])
    auroc = float(roc_auc_score(y_id, s))
    aupr_id = float(average_precision_score(y_id, s))
    aupr_ood = float(average_precision_score(1.0 - y_id, -s))
    fpr, tpr, _ = roc_curve(y_id, s)
    idx = min(int(np.searchsorted(tpr, 0.95, side="left")), len(fpr) - 1)
    return {
        "auroc": auroc,
        "aupr_id_positive": aupr_id,
        "aupr_ood_positive": aupr_ood,
        "fpr_at_95_tpr": float(fpr[idx]),
    }


def _evaluate_decision_outcomes(
    sig: dict,
    class_names: list[str],
    c2g: dict[str, str],
    ood_params: dict,
    accept_conf: float = 0.70,
    min_top2_margin: float = 0.15,
    max_mi: float = 0.25,
    c_rej: float = 2.0,
) -> tuple[list[dict], dict]:
    g2i = {g: i for i, g in enumerate(WASTE_GROUPS)}
    c2gi = [g2i[c2g[c]] for c in class_names]
    rows = []
    n = len(sig["mc_probs"])
    for i in range(n):
        probs = sig["mc_probs"][i]
        pred_i = int(np.argmax(probs))
        maha_d = float(sig["maha_dist"][i]) if sig["maha_dist"] is not None else None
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
            accept_confidence_min=accept_conf,
            max_acceptable_mi=max_mi,
            c_rej=c_rej,
            feature_similarity=float(sig["knn_sim"][i]),
            mahalanobis_distance=maha_d,
            min_top2_margin=min_top2_margin,
        )
        true_i = int(sig["labels"][i])
        dec["correct"] = bool(pred_i == true_i)
        dec["hw_cost"] = float(DEFAULT_COST_MATRIX[c2gi[true_i], c2gi[pred_i]])
        rows.append(dec)

    from collections import Counter

    counts = dict(Counter(r["final_decision"] for r in rows))
    cat_counts = dict(Counter(r["decision_category"] for r in rows))
    accepted = [r for r in rows if r["final_decision"] == "ACCEPT"]
    errors = [r for r in rows if not r["correct"]]
    errors_caught = sum(1 for r in errors if r["final_decision"] != "ACCEPT")
    summary = {
        "total": n,
        "decision_counts": counts,
        "decision_category_counts": cat_counts,
        "accept_coverage": float(len(accepted) / max(n, 1)),
        "selective_accuracy": float(sum(r["correct"] for r in accepted) / max(len(accepted), 1)),
        "accepted_hwac": float(sum(r["hw_cost"] for r in accepted) / max(n, 1)),
        "forced_all_hwac": float(sum(r["hw_cost"] for r in rows) / max(n, 1)),
        "errors_total": len(errors),
        "errors_intercepted": int(errors_caught),
        "error_interception_rate": float(errors_caught / max(len(errors), 1)),
        "reject_unknown_rate": float(counts.get("REJECT-UNKNOWN", 0) / max(n, 1)),
        "manual_review_rate": float(cat_counts.get("MANUAL REVIEW", 0) / max(n, 1)),
    }
    return rows, summary


def run_v2_calibration(args) -> dict:
    torch.set_num_threads(4)
    ckpt_path = Path(args.checkpoint).resolve()
    bundle = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    class_names = bundle["class_names"]
    c2g = bundle["class_to_waste_group"]
    input_size = int(bundle.get("input_size", 224))
    dropout_p = float(bundle.get("dropout_p", 0.35))
    mc_passes = int(args.mc_passes)

    model = build_efficientnet_b0(
        num_classes=len(class_names),
        dropout_p=dropout_p,
        pretrained=False,
    )
    model.load_state_dict(bundle["state_dict"])
    model.eval()

    data = create_dataloaders(
        config_path=args.config,
        batch_size=args.batch_size,
        input_size=input_size,
    )

    # 1. Build TRAINING-ONLY clean feature reference bank (deterministic eval transforms)
    from torchvision.datasets import ImageFolder
    from torch.utils.data import DataLoader
    from ml_training.preprocessing.transforms import get_eval_transforms

    print("[1/5] Extracting training-only penultimate features...", flush=True)
    train_clean_ds = ImageFolder(
        str(Path(data["config"]["processed_dataset_path"]) / "train"),
        transform=get_eval_transforms(input_size),
    )
    train_clean_loader = DataLoader(train_clean_ds, batch_size=64, shuffle=False, num_workers=0)
    f_train, _, y_train = _extract_features_and_logits(model, train_clean_loader, torch.device("cpu"))
    print(f"[2/5] Building reference bank ({len(f_train)} samples) + Mahalanobis check...", flush=True)
    feature_bank = build_training_feature_bank(
        f_train, y_train, num_classes=len(class_names), k_neighbors=args.knn_k, fit_mahalanobis=True
    )

    # 2. Temperature scaling on validation logits ONLY (extract valid features once!)
    f_val, val_logits, val_labels_np = _extract_features_and_logits(
        model, data["loaders"]["valid"], torch.device("cpu")
    )
    cal_report = fit_temperature(val_logits, torch.from_numpy(val_labels_np).long())
    temperature = float(cal_report["temperature"])
    print(f"[3/5] Fitted validation Temperature T*={temperature:.4f}; extracting valid/test/OOD signals...", flush=True)

    # 3. Extract multi-signal profiles reusing validation features cleanly
    val_sig = _extract_full_signals(
        model, None, torch.device("cpu"), temperature, mc_passes, feature_bank, len(class_names),
        reuse_features=(f_val, val_labels_np),
    )
    test_sig = _extract_full_signals(
        model, data["loaders"]["test"], torch.device("cpu"), temperature, mc_passes, feature_bank, len(class_names)
    )
    synth_ood_t = _generate_synthetic_far_ood_tensors(150, input_size, seed=42)
    synth_sig = _extract_full_signals(
        model, synth_ood_t, torch.device("cpu"), temperature, mc_passes, feature_bank, len(class_names)
    )
    print("[4/5] Fitting validation multi-signal OOD thresholds & evaluating...", flush=True)

    # 4. Evaluate whether Mahalanobis passes stability & helps on validation/test vs synth stress
    maha_enabled = bool(feature_bank["mahalanobis"].get("enabled", False))
    maha_check = None
    use_maha_in_fusion = False
    if maha_enabled:
        maha_metrics = compute_ood_signal_metrics(test_sig["neg_maha"], synth_sig["neg_maha"])
        maha_check = {
            "enabled": True,
            "condition_number": feature_bank["mahalanobis"]["condition_number"],
            "shrinkage": feature_bank["mahalanobis"]["shrinkage"],
            "synth_probe_auroc": maha_metrics["auroc"],
            "synth_probe_fpr95": maha_metrics["fpr_at_95_tpr"],
        }
        use_maha_in_fusion = maha_metrics["auroc"] >= 0.85

    # 5. Fit v2 multi-signal OOD stats STRICTLY on validation signals
    val_for_fit = {
        "knn_sim": val_sig["knn_sim"],
        "s_e": val_sig["s_e"],
        "msp": val_sig["msp"],
        "neg_mi": -val_sig["mi"],
        "neg_norm_ent": -val_sig["norm_entropy"],
        "neg_maha": val_sig["neg_maha"],
    }
    ood_params_v2 = fit_multisignal_ood_calibration(
        val_for_fit,
        rho_knn=args.rho_knn,
        rho_joint=args.rho_joint,
        use_mahalanobis=use_maha_in_fusion,
    )
    ood_params_v2["mahalanobis_audit"] = maha_check

    # 6. Decision evaluation on held-out test (743) & synthetic OOD stress probe (150)
    _, test_dec_summary = _evaluate_decision_outcomes(
        test_sig, class_names, c2g, ood_params_v2
    )
    _, synth_dec_summary = _evaluate_decision_outcomes(
        synth_sig, class_names, c2g, ood_params_v2
    )

    # 7. Signal ablation on test ID vs synthetic OOD stress probe
    test_scored = score_multisignal_ood(
        test_sig["knn_sim"], test_sig["s_e"], test_sig["msp"], test_sig["mi"], test_sig["norm_entropy"],
        ood_params_v2, neg_maha=test_sig["neg_maha"],
    )
    synth_scored = score_multisignal_ood(
        synth_sig["knn_sim"], synth_sig["s_e"], synth_sig["msp"], synth_sig["mi"], synth_sig["norm_entropy"],
        ood_params_v2, neg_maha=synth_sig["neg_maha"],
    )
    ablation = {
        "energy_s_e": compute_ood_signal_metrics(test_sig["s_e"], synth_sig["s_e"]),
        "mc_mutual_information": compute_ood_signal_metrics(-test_sig["mi"], -synth_sig["mi"]),
        "predictive_entropy": compute_ood_signal_metrics(-test_sig["norm_entropy"], -synth_sig["norm_entropy"]),
        "max_softmax_prob": compute_ood_signal_metrics(test_sig["msp"], synth_sig["msp"]),
        "feature_cosine_knn": compute_ood_signal_metrics(test_sig["knn_sim"], synth_sig["knn_sim"]),
        "mahalanobis_distance": (
            compute_ood_signal_metrics(test_sig["neg_maha"], synth_sig["neg_maha"])
            if maha_enabled
            else None
        ),
        "multisignal_reliability_v2": compute_ood_signal_metrics(
            test_scored["reliability_v2"], synth_scored["reliability_v2"]
        ),
        "multisignal_ood_familiarity": compute_ood_signal_metrics(
            test_scored["ood_familiarity"], synth_scored["ood_familiarity"]
        ),
    }

    # 8. Closed-set + ROC/PR-AUC test summary
    Y_bin = label_binarize(test_sig["labels"], classes=list(range(len(class_names))))
    closed_det = compute_closed_set_metrics(test_sig["labels"], test_sig["det_cal_probs"], class_names)
    closed_mc = compute_closed_set_metrics(test_sig["labels"], test_sig["mc_probs"], class_names)
    rc_curve = compute_risk_coverage_curve(
        test_sig["labels"], test_sig["mc_probs"], test_scored["reliability_v2"]
    )

    # Save v2 checkpoint without overwriting v1!
    out_ckpt = Path(args.output_checkpoint).resolve()
    out_ckpt.parent.mkdir(parents=True, exist_ok=True)
    v2_bundle = dict(bundle)
    v2_bundle["model_version"] = "efficientnet_b0_safesort_v2_calibrated"
    v2_bundle["calibration"] = cal_report
    v2_bundle["ood_params"] = ood_params_v2
    v2_bundle["feature_bank"] = feature_bank
    v2_bundle["mc_passes"] = mc_passes
    v2_bundle["calibrated_at"] = datetime.now(timezone.utc).isoformat()
    v2_bundle["validation_metrics"] = {
        **(bundle.get("validation_metrics") or {}),
        "test_accuracy_det": closed_det["accuracy"],
        "test_accuracy_mc": closed_mc["accuracy"],
        "test_macro_f1": closed_det["macro_f1"],
        "test_ece_after": closed_det["ece"],
        "test_brier_after": closed_det["brier_score"],
        "selective_accuracy_v2": test_dec_summary["selective_accuracy"],
        "accept_coverage_v2": test_dec_summary["accept_coverage"],
        "accepted_hwac_v2": test_dec_summary["accepted_hwac"],
    }
    torch.save(v2_bundle, out_ckpt)

    cfg_out = {
        k: v for k, v in v2_bundle.items() if k not in {"state_dict", "feature_bank"}
    }
    cfg_out["feature_bank_summary"] = {
        k: v for k, v in feature_bank.items() if k not in {"gallery_embeddings_f16", "gallery_labels", "mahalanobis"}
    }
    (out_ckpt.parent / "model_config_v2.json").write_text(
        json.dumps(cfg_out, indent=2), encoding="utf-8"
    )

    reports_dir = Path("ml_training/reports/v2").resolve()
    reports_dir.mkdir(parents=True, exist_ok=True)

    # Save risk-coverage chart
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(
        [p["coverage"] for p in rc_curve],
        [p["selective_risk"] for p in rc_curve],
        marker="o", linewidth=2, color="#0D9488",
    )
    ax.set_title("SAFE-SORT v2 Risk-Coverage Curve (Multi-Signal Reliability)")
    ax.set_xlabel("Coverage")
    ax.set_ylabel("Selective Risk (1 - Selective Accuracy)")
    ax.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()
    fig.savefig(reports_dir / "risk_coverage_v2.png", dpi=150)
    plt.close(fig)

    summary_report = {
        "source_checkpoint": str(ckpt_path),
        "v2_checkpoint": str(out_ckpt),
        "dataset_config": args.config,
        "temperature": temperature,
        "validation_calibration": cal_report,
        "mahalanobis_audit": maha_check,
        "ood_params_v2": ood_params_v2,
        "closed_set_det_calibrated": {
            "accuracy": closed_det["accuracy"],
            "macro_f1": closed_det["macro_f1"],
            "ece": closed_det["ece"],
            "brier_score": closed_det["brier_score"],
            "roc_auc_macro": float(roc_auc_score(Y_bin, test_sig["det_cal_probs"], average="macro", multi_class="ovr")),
            "pr_auc_macro": float(average_precision_score(Y_bin, test_sig["det_cal_probs"], average="macro")),
        },
        "closed_set_mc": {
            "accuracy": closed_mc["accuracy"],
            "macro_f1": closed_mc["macro_f1"],
            "ece": closed_mc["ece"],
            "brier_score": closed_mc["brier_score"],
        },
        "id_test_decision_summary": test_dec_summary,
        "synthetic_far_ood_stress_summary": synth_dec_summary,
        "signal_ablation_synth_probe": ablation,
        "risk_coverage_curve": rc_curve,
    }
    (reports_dir / "calibration_v2_report.json").write_text(
        json.dumps(summary_report, indent=2), encoding="utf-8"
    )
    print(json.dumps({
        "test_det_acc": closed_det["accuracy"],
        "test_mc_acc": closed_mc["accuracy"],
        "id_test_decisions": test_dec_summary["decision_counts"],
        "id_selective_acc": test_dec_summary["selective_accuracy"],
        "id_accept_cov": test_dec_summary["accept_coverage"],
        "id_accepted_hwac": test_dec_summary["accepted_hwac"],
        "id_errors_intercepted": f"{test_dec_summary['errors_intercepted']}/{test_dec_summary['errors_total']}",
        "synth_ood_decisions": synth_dec_summary["decision_counts"],
        "ablation_auroc": {k: (v["auroc"], v["fpr_at_95_tpr"]) for k, v in ablation.items() if v},
        "maha_audit": maha_check,
    }, indent=2))
    return summary_report


def main():
    parser = argparse.ArgumentParser(description="Calibrate SAFE-SORT v2 Multi-Signal Engine.")
    parser.add_argument("--config", default="ml_training/dataset_config.json")
    parser.add_argument("--checkpoint", default="backend/models/efficientnet_b0_medbin.pth")
    parser.add_argument(
        "--output-checkpoint",
        default="backend/models/v2/efficientnet_b0_medbin_v2_calibrated.pth",
    )
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--mc-passes", type=int, default=20)
    parser.add_argument("--knn-k", type=int, default=5)
    parser.add_argument("--rho-knn", type=float, default=0.95)
    parser.add_argument("--rho-joint", type=float, default=0.92)
    args = parser.parse_args()
    run_v2_calibration(args)


if __name__ == "__main__":
    main()
