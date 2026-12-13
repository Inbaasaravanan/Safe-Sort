"""
Phase 4: Intelligent Rejection & Cost-Sensitive Decision Engine Validation.

Evaluates the full SAFE-SORT decision engine (`make_decision` + `apply_indian_bmw_and_context_policy`)
across held-out MedBin + External test samples, genuine COCO non-biomedical OOD photos,
degraded low-quality specimens, and safety-sensitive / ambiguous pair boundaries.

Generates under ml_training/reports/v3/:
  - intelligent_rejection_validation.json
  - decision_boundary_report.json
  - rejection_ablation_report.json
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageEnhance, ImageFilter
from torch.utils.data import DataLoader, Dataset

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "backend") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "backend"))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.ml.decision_engine import DEFAULT_COST_MATRIX, make_decision
from app.ml.indian_bmw_rules import apply_indian_bmw_and_context_policy
from app.services.image_quality_service import assess_image_quality
from app.services.preprocessing_service import prepare_inference_input
from ml_training.dataset_loader_v3 import FixedTaxonomyImageDataset
from ml_training.evaluation.metrics import compute_selective_and_safety_metrics
from ml_training.model import build_efficientnet_b0, set_mc_dropout_mode
from ml_training.ood.energy_ood import compute_energy_scores
from ml_training.ood.feature_ood import compute_cosine_knn_scores, score_multisignal_ood
from ml_training.preprocessing.transforms import get_eval_transforms


class _PILListDataset(Dataset):
    def __init__(self, images: list[Image.Image], labels: list[int], tfm):
        self.images = images
        self.labels = labels
        self.tfm = tfm

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        return self.tfm(self.images[i].convert("RGB")), self.labels[i]


def _extract_signals_from_loader(model, loader, T: float, feature_bank: dict, device: torch.device, n_passes: int = 20) -> dict:
    feats_l, probs_l, se_l, mi_l, pe_l, labels_l = [], [], [], [], [], []
    eps = 1e-12
    with torch.inference_mode():
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            model.eval()
            det_f = torch.flatten(model.avgpool(model.features(x)), 1)
            det_lg = model.classifier(det_f)
            _, se = compute_energy_scores(det_lg)

            set_mc_dropout_mode(model)
            pl = [F.softmax(model.classifier(det_f) / T, dim=1).unsqueeze(0) for _ in range(n_passes)]
            model.eval()
            stk = torch.cat(pl, dim=0)
            mp = torch.mean(stk, dim=0)
            pe = -torch.sum(mp.clamp(min=eps) * torch.log(mp.clamp(min=eps)), dim=-1)
            ee = torch.mean(-torch.sum(stk.clamp(min=eps) * torch.log(stk.clamp(min=eps)), dim=-1), dim=0)
            mi = torch.clamp(pe - ee, min=0.0)

            feats_l.append(det_f.cpu().numpy())
            probs_l.append(mp.cpu().numpy())
            se_l.append(np.asarray(se))
            mi_l.append(mi.cpu().numpy())
            pe_l.append(pe.cpu().numpy())
            labels_l.append(y.numpy())

    feats_np = np.concatenate(feats_l, axis=0)
    probs_np = np.concatenate(probs_l, axis=0)
    knn = compute_cosine_knn_scores(feats_np, feature_bank)["feature_knn_sim"]
    return {
        "mc_probs": probs_np,
        "msp": np.max(probs_np, axis=1),
        "s_e": np.concatenate(se_l, axis=0),
        "mi": np.concatenate(mi_l, axis=0),
        "entropy": np.concatenate(pe_l, axis=0),
        "knn_sim": knn,
        "labels": np.concatenate(labels_l, axis=0),
    }


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    v3_root = REPO_ROOT / "ml_training" / "processed_dataset_v3"
    v3_ckpt = REPO_ROOT / "backend" / "models" / "v3" / "efficientnet_b0_safesort_v3_expanded.pth"
    cal_path = REPO_ROOT / "backend" / "models" / "v3" / "calibrated_thresholds_v3.json"
    ood_dir = REPO_ROOT / "ml_training" / "external_datasets" / "real_non_biomedical_ood"
    rep_dir = REPO_ROOT / "ml_training" / "reports" / "v3"
    rep_dir.mkdir(parents=True, exist_ok=True)

    bundle = torch.load(v3_ckpt, map_location="cpu", weights_only=False)
    class_names = list(bundle["class_names"])
    c2g = dict(bundle["class_to_waste_group"])
    ood_params = bundle["ood_params"]
    cal_ovr = json.loads(cal_path.read_text(encoding="utf-8"))
    T = float(bundle["calibration"]["temperature"])
    fb = bundle["feature_bank"]

    model = build_efficientnet_b0(len(class_names), dropout_p=float(bundle.get("dropout_p", 0.35)), pretrained=False).to(device)
    model.load_state_dict(bundle["state_dict"])
    model.eval()
    tfm = get_eval_transforms(224)

    # Known datasets
    med_ds = FixedTaxonomyImageDataset(v3_root / "test_medbin", class_names, transform=tfm, preload_side=224)
    ext_ds = FixedTaxonomyImageDataset(v3_root / "test_external", class_names, transform=tfm, preload_side=224)
    med_loader = DataLoader(med_ds, batch_size=32, shuffle=False, num_workers=0, pin_memory=(device.type == "cuda"))
    ext_loader = DataLoader(ext_ds, batch_size=32, shuffle=False, num_workers=0, pin_memory=(device.type == "cuda"))

    print("[Phase 4] Extracting signals on held-out known tests & COCO test_ood...", flush=True)
    sig_med = _extract_signals_from_loader(model, med_loader, T, fb, device)
    sig_ext = _extract_signals_from_loader(model, ext_loader, T, fb, device)

    sig_id = {
        k: np.concatenate([sig_med[k], sig_ext[k]], axis=0)
        for k in ("mc_probs", "msp", "s_e", "mi", "entropy", "knn_sim", "labels")
    }

    # COCO Real OOD (test_ood)
    test_ood_files = sorted((ood_dir / "test_ood").rglob("*.jpg"))
    ood_imgs = []
    for p in test_ood_files:
        with Image.open(p) as im:
            ood_imgs.append(im.convert("RGB").copy())
    ood_loader = DataLoader(_PILListDataset(ood_imgs, [0] * len(ood_imgs), tfm), batch_size=32, shuffle=False, num_workers=0)
    sig_ood = _extract_signals_from_loader(model, ood_loader, T, fb, device) if ood_imgs else None

    # Controlled degraded LOW-QUALITY set (blur, severe dark, tiny crop) from 60 MedBin images across classes
    lq_imgs, lq_tensors, lq_qualities = [], [], []
    for idx in np.linspace(0, len(med_ds.samples) - 1, min(60, len(med_ds.samples)), dtype=int):
        fpath, _ = med_ds.samples[idx]
        with Image.open(fpath) as im:
            rgb = im.convert("RGB")
        mode = idx % 3
        if mode == 0:
            deg = rgb.filter(ImageFilter.GaussianBlur(radius=6.0))
        elif mode == 1:
            deg = ImageEnhance.Brightness(rgb).enhance(0.10)
        else:
            deg = rgb.resize((44, 44), Image.Resampling.BILINEAR)
        t_in, bg, fg = prepare_inference_input(deg, input_size=224, use_robust_foreground=False)
        q_info = assess_image_quality(deg, bg_info=bg, fg_meta=fg, use_foreground_aware=True)
        lq_imgs.append(deg)
        lq_tensors.append(t_in.squeeze(0))
        lq_qualities.append(q_info)

    lq_loader = DataLoader(list(zip(lq_tensors, [0] * len(lq_tensors))), batch_size=32, shuffle=False)
    sig_lq = _extract_signals_from_loader(model, lq_loader, T, fb, device)

    # Full decision-engine evaluation under multiple c_rej / cost_matrix configurations
    group_names = ["Infectious", "Sharps", "Pharmaceutical", "Radioactive", "General"]
    g2i = {g: i for i, g in enumerate(group_names)}
    c2g_idx = np.array([g2i.get(c2g.get(c, "General"), 4) for c in class_names], dtype=np.int64)

    custom_strict_cm = DEFAULT_COST_MATRIX.copy()
    custom_strict_cm[1, :] *= 1.5  # Double-guard Sharps misrouting risk
    custom_strict_cm[1, 1] = 0.0

    configs = [
        ("msp_only_065", {"mode": "msp", "c_rej": 2.0, "cost_matrix": None, "enable_ctx": False}),
        ("energy_only", {"mode": "energy", "c_rej": 2.0, "cost_matrix": None, "enable_ctx": False}),
        ("knn_only", {"mode": "knn", "c_rej": 2.0, "cost_matrix": None, "enable_ctx": False}),
        ("mi_only", {"mode": "mi", "c_rej": 2.0, "cost_matrix": None, "enable_ctx": False}),
        ("fused_ood_familiarity", {"mode": "familiarity", "c_rej": 2.0, "cost_matrix": None, "enable_ctx": False}),
        ("full_safesort_crej_1_0", {"mode": "full", "c_rej": 1.0, "cost_matrix": None, "enable_ctx": False}),
        ("full_safesort_crej_2_0_default", {"mode": "full", "c_rej": 2.0, "cost_matrix": None, "enable_ctx": False}),
        ("full_safesort_crej_2_0_with_bmw_ctx", {"mode": "full", "c_rej": 2.0, "cost_matrix": None, "enable_ctx": True}),
        ("full_safesort_crej_3_0", {"mode": "full", "c_rej": 3.0, "cost_matrix": None, "enable_ctx": False}),
        ("full_safesort_strict_sharps_cm", {"mode": "full", "c_rej": 2.0, "cost_matrix": custom_strict_cm.tolist(), "enable_ctx": False}),
    ]

    def _run_mode(sig_arr: dict, mode_cfg: dict, qualities=None):
        n = len(sig_arr["mc_probs"])
        mode = mode_cfg["mode"]
        decisions = []
        gate_counts = Counter()
        id_fam = score_multisignal_ood(
            sig_arr["knn_sim"],
            sig_arr["s_e"],
            sig_arr["msp"],
            sig_arr["mi"],
            sig_arr["entropy"] / np.log(len(class_names)),
            ood_params,
        )["ood_familiarity"]

        for i in range(n):
            probs = sig_arr["mc_probs"][i]
            pred_i = int(np.argmax(probs))
            q_i = qualities[i] if qualities is not None else {"image_quality_status": "SUITABLE", "suitable_for_accept": True, "issues": []}
            if mode == "full":
                dec = make_decision(
                    calibrated_probs=probs,
                    predicted_class_idx=pred_i,
                    class_names=class_names,
                    class_to_waste_group=c2g,
                    energy_score=float(-sig_arr["s_e"][i]),
                    s_e_score=float(sig_arr["s_e"][i]),
                    predictive_entropy=float(sig_arr["entropy"][i]),
                    mutual_information=float(sig_arr["mi"][i]),
                    ood_params=ood_params,
                    c_rej=mode_cfg["c_rej"],
                    feature_similarity=float(sig_arr["knn_sim"][i]),
                    image_quality=q_i,
                    use_calibrated_thresholds=True,
                    calibrated_overrides=cal_ovr,
                    allow_low_quality_decision=True,
                    cost_matrix=mode_cfg["cost_matrix"],
                )
                if mode_cfg["enable_ctx"]:
                    dec = apply_indian_bmw_and_context_policy(
                        dec, probs, class_names, class_names[pred_i], c2g.get(class_names[pred_i], "General"),
                        enable_indian_bmw_rules=True, enable_context_review=True, calibrated_confidence=float(probs[pred_i]),
                    )
                fd = dec["final_decision"]
                if dec.get("ood_status") == "OUT_OF_DISTRIBUTION":
                    gate_counts["strong_ood_gate"] += 1
                if dec.get("ood_status") == "BORDERLINE_OOD":
                    gate_counts["mild_ood_gate"] += 1
                if float(dec.get("expected_misrouting_cost", 0.0)) > float(mode_cfg["c_rej"]):
                    gate_counts["hazard_cost_gate"] += 1
                if float(sig_arr["mi"][i]) > float(cal_ovr["max_acceptable_mi"]):
                    gate_counts["mi_gate"] += 1
                if float(probs[pred_i]) < float(cal_ovr["accept_confidence_min"]):
                    gate_counts["conf_gate"] += 1
                if dec.get("top2_margin", 1.0) < float(cal_ovr["min_top2_margin"]):
                    gate_counts["top2_margin_gate"] += 1
                if dec.get("context_review_triggered"):
                    gate_counts["bmw_context_guard"] += 1
                if q_i.get("image_quality_status") != "SUITABLE":
                    gate_counts["quality_gate"] += 1
            elif mode == "msp":
                fd = "ACCEPT" if float(sig_arr["msp"][i]) >= float(cal_ovr["accept_confidence_min"]) else "REJECT-UNKNOWN"
            elif mode == "energy":
                fd = "ACCEPT" if float(sig_arr["s_e"][i]) >= float(cal_ovr["s_e_threshold"]) else "REJECT-UNKNOWN"
            elif mode == "knn":
                fd = "ACCEPT" if float(sig_arr["knn_sim"][i]) >= float(cal_ovr["tau_knn"]) else "REJECT-UNKNOWN"
            elif mode == "mi":
                fd = "ACCEPT" if float(sig_arr["mi"][i]) <= float(cal_ovr["max_acceptable_mi"]) else "HUMAN REVIEW"
            else:  # familiarity
                fd = "ACCEPT" if float(id_fam[i]) >= float(cal_ovr["tau_ood_familiarity"]) else "REJECT-UNKNOWN"
            decisions.append(fd)
        return np.array(decisions), dict(Counter(decisions)), dict(gate_counts)

    ablation_rows = {}
    for cfg_name, cfg_val in configs:
        id_decs, id_counts, id_gates = _run_mode(sig_id, cfg_val)
        id_acc_mask = id_decs == "ACCEPT"
        if sig_ood is not None:
            ood_decs, ood_counts, ood_gates = _run_mode(sig_ood, cfg_val)
            ood_acc_mask = ood_decs == "ACCEPT"
            ood_rej_unknown_mask = ood_decs == "REJECT-UNKNOWN"
        else:
            ood_decs, ood_counts, ood_gates = np.array([]), {}, {}
            ood_acc_mask = None
            ood_rej_unknown_mask = None

        sel_metrics = compute_selective_and_safety_metrics(
            y_true_known=sig_id["labels"],
            probs_known=sig_id["mc_probs"],
            accepted_known_mask=id_acc_mask,
            accepted_unknown_mask=ood_acc_mask,
            class_to_group_idx=c2g_idx,
            cost_matrix=np.asarray(cfg_val["cost_matrix"] or DEFAULT_COST_MATRIX, dtype=np.float64),
        )
        ablation_rows[cfg_name] = {
            "known_combined_n994": {
                "counts": id_counts,
                "accept_coverage": round(sel_metrics["prediction_coverage"], 4),
                "selective_accuracy": round(sel_metrics["selective_accuracy"], 4),
                "hazard_weighted_accepted_cost": round(sel_metrics["hazard_weighted_accepted_cost"] or 0.0, 5),
                "gate_activations": id_gates,
            },
            "real_coco_test_ood": {
                "n_samples": len(ood_decs),
                "counts": ood_counts,
                "false_acceptance_rate": round(float(sel_metrics["false_acceptance_rate_unknown"] or 0.0), 4),
                "non_accept_rejection_or_review_rate": round(float(1.0 - (sel_metrics["false_acceptance_rate_unknown"] or 0.0)), 4),
                "strict_reject_unknown_rate": round(float(np.mean(ood_rej_unknown_mask)) if ood_rej_unknown_mask is not None and len(ood_rej_unknown_mask) else 0.0, 4),
                "gate_activations": ood_gates,
            },
        }

    # Degraded low-quality validation under full pipeline
    lq_decs, lq_counts, lq_gates = _run_mode(sig_lq, configs[6][1], qualities=lq_qualities)

    # Selected boundary stress checks (confusable & high-risk classes + borderline cases)
    boundary_targets = ["syringe", "syringe_needle", "tweezer_metal", "tweezers_plastic", "pill", "capsule", "gauze", "Radioactive_objects"]
    boundary_summary = {}
    id_decs_full, _, _ = _run_mode(sig_id, configs[7][1])
    for cname in boundary_targets:
        if cname not in class_names:
            continue
        ci = class_names.index(cname)
        m = sig_id["labels"] == ci
        if not np.any(m):
            continue
        c_counts = Counter(id_decs_full[m].tolist())
        boundary_summary[cname] = {
            "support": int(np.sum(m)),
            "counts_with_bmw_ctx": dict(c_counts),
            "accept_rate": round(c_counts.get("ACCEPT", 0) / int(np.sum(m)), 4),
            "human_review_rate": round(c_counts.get("HUMAN REVIEW", 0) / int(np.sum(m)), 4),
            "mean_msp": round(float(np.mean(sig_id["msp"][m])), 4),
            "mean_knn": round(float(np.mean(sig_id["knn_sim"][m])), 4),
            "mean_mi": round(float(np.mean(sig_id["mi"][m])), 5),
        }

    (rep_dir / "rejection_ablation_report.json").write_text(
        json.dumps({"generated_at": datetime.now(timezone.utc).isoformat(), "ablations": ablation_rows}, indent=2),
        encoding="utf-8",
    )
    (rep_dir / "decision_boundary_report.json").write_text(
        json.dumps(
            {
                "generated_at": datetime.now(timezone.utc).isoformat(),
                "low_quality_stress_test_n60": {"counts": lq_counts, "gates": lq_gates},
                "confusable_and_high_risk_class_boundaries": boundary_summary,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (rep_dir / "intelligent_rejection_validation.json").write_text(
        json.dumps(
            {
                "generated_at": datetime.now(timezone.utc).isoformat(),
                "policy_documentation": {
                    "c_rej_default": 2.0,
                    "cost_matrix_note": "Project-defined configurable safety policy (not an official WHO mandate).",
                },
                "recommended_production_config": ablation_rows["full_safesort_crej_2_0_with_bmw_ctx"],
                "no_ctx_guard_comparison": ablation_rows["full_safesort_crej_2_0_default"],
                "low_quality_degradation_validation": {"n": len(lq_decs), "counts": lq_counts},
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print("[Phase 4 Complete] Wrote intelligent_rejection_validation.json, decision_boundary_report.json, rejection_ablation_report.json.", flush=True)


if __name__ == "__main__":
    main()
