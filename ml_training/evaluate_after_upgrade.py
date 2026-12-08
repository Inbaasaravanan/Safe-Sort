"""
Final Held-Out Evaluation Report Generator (Before vs After Upgrade).
Runs strictly on processed_dataset (v1):
  - valid (719)
  - test (743) original crops (NEVER touched during calibration)
  - test (743) synthetic real-world non-uniform composites (seed=42 matching baseline!)
  - synthetic far-OOD stress probe (150)
  - raw dataset/test uncropped scenes (29)
"""

import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "backend") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "backend"))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.ml.decision_engine import DEFAULT_COST_MATRIX, WASTE_GROUPS, make_decision
from app.ml.preprocessing import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    preprocess_for_inference,
    robust_localize_and_normalize_foreground,
)
from app.services.image_quality_service import assess_image_quality
from ml_training.audit_baseline_pipeline import (
    RISK_RANK,
    _load_split_items,
    extract_all_signals_gpu,
    make_synthetic_composite,
    wilson_ci,
)
from ml_training.model import build_efficientnet_b0
from ml_training.ood.feature_ood import score_multisignal_ood
from ml_training.probe_ood import _generate_synthetic_far_ood_tensors


def evaluate_with_calibrated_policy(
    sig: dict,
    labels: np.ndarray | None,
    qualities: list[dict],
    class_names: list[str],
    c2g: dict[str, str],
    ood_params: dict,
    calibrated_overrides: dict,
    fg_meta_list: list[dict] | None = None,
) -> dict:
    n = len(sig["mc_probs"])
    g2i = {g: i for i, g in enumerate(WASTE_GROUPS)}
    dec_counts = Counter()
    case_counts = Counter()
    gate_counts = Counter()
    safety_crit = []
    confusions = Counter()
    records = []

    tau_knn = float(calibrated_overrides["tau_knn"])
    tau_knn_hard = float(calibrated_overrides["tau_knn_hard"])
    tau_fam = float(calibrated_overrides["tau_ood_familiarity"])
    tau_fam_hard = float(calibrated_overrides["tau_ood_familiarity_hard"])
    tau_rel = float(calibrated_overrides["tau_reliability_v2"])
    s_e_thr = float(calibrated_overrides["s_e_threshold"])
    acc_conf = float(calibrated_overrides["accept_confidence_min"])
    min_margin = float(calibrated_overrides["min_top2_margin"])
    max_mi = float(calibrated_overrides["max_acceptable_mi"])

    scored = score_multisignal_ood(
        sig["knn_sim"], sig["s_e"], np.max(sig["mc_probs"], axis=1),
        sig["mi"], sig["norm_entropy"], ood_params,
    )
    ood_fam_arr = scored["ood_familiarity"]
    rel_v2_arr = scored["reliability_v2"]

    for i in range(n):
        probs = sig["mc_probs"][i]
        order = np.argsort(-probs)
        pred_idx = int(order[0])
        cal_conf = float(probs[pred_idx])
        top2_margin = float(probs[pred_idx] - probs[int(order[1])]) if len(order) > 1 else 1.0
        knn_sim = float(sig["knn_sim"][i])
        s_e = float(sig["s_e"][i])
        mi = float(sig["mi"][i])
        ent = float(sig["entropy"][i])
        maha_d = float(sig["maha_dist"][i]) if sig["maha_dist"] is not None else None
        q_info = qualities[i]
        fg_m = fg_meta_list[i] if fg_meta_list is not None else {}
        loc_unc = bool(fg_m.get("localization_uncertain", False))

        pred_cls = class_names[pred_idx]
        pred_grp = c2g[pred_cls]
        exp_cost = sum(float(probs[k]) * float(DEFAULT_COST_MATRIX[g2i[c2g[class_names[k]]], g2i[pred_grp]]) for k in range(len(class_names)))

        dec = make_decision(
            calibrated_probs=probs,
            predicted_class_idx=pred_idx,
            class_names=class_names,
            class_to_waste_group=c2g,
            energy_score=float(sig["energy"][i]),
            s_e_score=s_e,
            predictive_entropy=ent,
            mutual_information=mi,
            ood_params=ood_params,
            feature_similarity=knn_sim,
            mahalanobis_distance=maha_d,
            image_quality=q_info,
            use_calibrated_thresholds=True,
            calibrated_overrides=calibrated_overrides,
            localization_uncertain=loc_unc,
        )

        gates = {
            "ev_knn_hard": knn_sim < tau_knn_hard,
            "ev_fam_deep_conf": (ood_fam_arr[i] < tau_fam_hard) and (knn_sim < tau_knn) and (cal_conf < 0.85),
            "ev_energy_and_mild_conf": (s_e < s_e_thr) and (knn_sim < tau_knn) and (ood_fam_arr[i] < tau_fam) and (cal_conf < 0.82),
            "ev_knn_low": knn_sim < tau_knn,
            "ev_fam_breach": ood_fam_arr[i] < tau_fam,
            "low_cal_conf": cal_conf < acc_conf,
            "low_top2_margin": top2_margin < min_margin,
            "high_mi": mi > max_mi,
            "low_reliability_v2": rel_v2_arr[i] < tau_rel,
            "high_expected_cost": exp_cost > 2.0,
            "quality_not_suitable": q_info["image_quality_status"] != "SUITABLE",
            "loc_uncertain_low_knn": loc_unc and (knn_sim < tau_knn + 0.04),
        }
        for gk, gv in gates.items():
            if gv:
                gate_counts[gk] += 1

        dec_counts[dec["final_decision"]] += 1
        case_counts[dec.get("case_type", "")] += 1
        true_idx = int(labels[i]) if labels is not None else -1
        correct = (pred_idx == true_idx) if labels is not None else False
        if labels is not None and not correct:
            confusions[(class_names[true_idx], pred_cls)] += 1
        if labels is not None and dec["final_decision"] == "ACCEPT" and not correct:
            true_grp = c2g[class_names[true_idx]]
            if RISK_RANK[pred_grp] < RISK_RANK[true_grp]:
                safety_crit.append(
                    {
                        "sample_idx": i,
                        "true_class": class_names[true_idx],
                        "true_group": true_grp,
                        "pred_class": pred_cls,
                        "pred_group": pred_grp,
                        "cal_conf": round(cal_conf, 4),
                        "knn_sim": round(knn_sim, 4),
                        "expected_cost": round(exp_cost, 4),
                    }
                )
        records.append(
            {
                "true_idx": true_idx,
                "pred_idx": pred_idx,
                "correct": correct,
                "decision": dec["final_decision"],
                "exp_cost": exp_cost,
                "gates": gates,
            }
        )

    per_class = {}
    if labels is not None:
        by_cls = defaultdict(list)
        for r in records:
            by_cls[r["true_idx"]].append(r)
        for ci, cn in enumerate(class_names):
            cr = by_cls[ci]
            tot = len(cr)
            t1 = sum(1 for r in cr if r["correct"])
            ac = sum(1 for r in cr if r["decision"] == "ACCEPT")
            ac_ok = sum(1 for r in cr if r["decision"] == "ACCEPT" and r["correct"])
            rv = sum(1 for r in cr if r["decision"] == "HUMAN REVIEW")
            rj = sum(1 for r in cr if r["decision"] == "REJECT-UNKNOWN")
            lo, hi = wilson_ci(ac, tot)
            per_class[cn] = {
                "who_group": c2g[cn],
                "support": tot,
                "data_limited": tot < 30,
                "top1_accuracy": round(t1 / max(tot, 1), 4),
                "accept_count": ac,
                "accept_rate": round(ac / max(tot, 1), 4),
                "accept_wilson_95ci": [round(lo, 4), round(hi, 4)],
                "human_review_rate": round(rv / max(tot, 1), 4),
                "reject_unknown_rate": round(rj / max(tot, 1), 4),
                "selective_accuracy": round(ac_ok / max(ac, 1), 4) if ac > 0 else None,
            }

    gate_ablation = {}
    for gk in gate_counts.keys() | {"ev_knn_hard", "ev_knn_low", "ev_fam_breach", "low_cal_conf", "low_top2_margin", "high_mi", "low_reliability_v2", "high_expected_cost", "quality_not_suitable"}:
        w_acc = 0
        w_ok = 0
        for r in records:
            if not any(v for k, v in r["gates"].items() if k != gk):
                w_acc += 1
                if r["correct"]:
                    w_ok += 1
        gate_ablation[gk] = {
            "fire_count": int(gate_counts[gk]),
            "fire_rate": round(gate_counts[gk] / max(n, 1), 4),
            "accept_rate_if_removed": round(w_acc / max(n, 1), 4),
            "delta_accept_rate": round((w_acc - dec_counts["ACCEPT"]) / max(n, 1), 4),
            "sel_acc_if_removed": round(w_ok / max(w_acc, 1), 4) if (labels is not None and w_acc > 0) else None,
        }

    top1_ok = sum(1 for r in records if r["correct"]) if labels is not None else 0
    acc_n = dec_counts["ACCEPT"]
    acc_ok_n = sum(1 for r in records if r["decision"] == "ACCEPT" and r["correct"]) if labels is not None else 0
    acc_hwac = sum(r["exp_cost"] for r in records if r["decision"] == "ACCEPT") / max(acc_n, 1) if acc_n > 0 else 0.0
    fg_act = (
        round(sum(1 for m in fg_meta_list if m.get("applied")) / max(n, 1), 4)
        if fg_meta_list is not None
        else None
    )

    return {
        "n_samples": n,
        "top1_accuracy": round(top1_ok / max(n, 1), 4) if labels is not None else None,
        "decision_counts": dict(dec_counts),
        "case_counts": dict(case_counts),
        "accept_rate": round(acc_n / max(n, 1), 4),
        "human_review_rate": round(dec_counts["HUMAN REVIEW"] / max(n, 1), 4),
        "reject_unknown_rate": round(dec_counts["REJECT-UNKNOWN"] / max(n, 1), 4),
        "selective_accuracy": round(acc_ok_n / max(acc_n, 1), 4) if (labels is not None and acc_n > 0) else None,
        "accepted_mean_expected_cost": round(acc_hwac, 4),
        "fg_activation_rate": fg_act,
        "signal_means": {
            "cal_conf": round(float(sig["mc_probs"].max(axis=1).mean()), 4),
            "knn_sim": round(float(sig["knn_sim"].mean()), 4),
            "s_e": round(float(sig["s_e"].mean()), 4),
            "mi": round(float(sig["mi"].mean()), 4),
        },
        "safety_critical_errors": safety_crit,
        "top_confusions": [{"true": k[0], "pred": k[1], "count": v} for k, v in confusions.most_common(10)],
        "gate_ablation": gate_ablation,
        "per_class": per_class,
    }


def main():
    ckpt_path = REPO_ROOT / "backend" / "models" / "v2" / "efficientnet_b0_medbin_v2_calibrated.pth"
    cal_path = REPO_ROOT / "backend" / "models" / "v2" / "calibrated_thresholds_v2.json"
    cal_overrides = json.loads(cal_path.read_text(encoding="utf-8"))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Final after-upgrade evaluation on device={device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})")

    bundle = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    class_names = bundle["class_names"]
    c2g = bundle["class_to_waste_group"]
    temperature = float((bundle.get("calibration") or {}).get("temperature", 1.0))
    ood_params = bundle["ood_params"]
    feature_bank = bundle["feature_bank"]
    mc_passes = int(bundle.get("mc_passes", 20))

    model = build_efficientnet_b0(len(class_names), float(bundle.get("dropout_p", 0.35)), pretrained=False)
    model.load_state_dict(bundle["state_dict"])
    model.to(device).eval()
    gallery_t = torch.from_numpy(np.asarray(feature_bank["gallery_embeddings_f16"], dtype=np.float32)).to(device)

    v1_root = REPO_ROOT / "ml_training" / "processed_dataset"
    test_paths, test_labels = _load_split_items(v1_root / "test", class_names)

    # 1. Original held-out test (743) with foreground-aware quality + robust preprocessing
    orig_tensors, orig_q, orig_meta = [], [], []
    for p in test_paths:
        with Image.open(p) as im:
            rgb = im.convert("RGB")
        norm_rgb, fg_meta = robust_localize_and_normalize_foreground(rgb, model=model, device=device)
        orig_tensors.append(preprocess_for_inference(norm_rgb, 224))
        orig_q.append(assess_image_quality(rgb, fg_meta=fg_meta, use_foreground_aware=True))
        orig_meta.append(fg_meta)

    # 2. Synthetic composites on test (743) with exact same seed=42 as baseline audit
    rng = np.random.default_rng(42)
    comp_tensors, comp_q, comp_meta = [], [], []
    for p in test_paths:
        comp = make_synthetic_composite(p, rng)
        norm_c, fg_c = robust_localize_and_normalize_foreground(comp, model=model, device=device)
        comp_tensors.append(preprocess_for_inference(norm_c, 224))
        comp_q.append(assess_image_quality(comp, fg_meta=fg_c, use_foreground_aware=True))
        comp_meta.append(fg_c)

    # 3. Synthetic far-OOD (150)
    synth_t = _generate_synthetic_far_ood_tensors(150, 224, seed=42)
    mean_np, std_np = np.array(IMAGENET_MEAN, dtype=np.float32), np.array(IMAGENET_STD, dtype=np.float32)
    synth_tensors, synth_q, synth_meta = [], [], []
    for i in range(len(synth_t)):
        arr = np.clip((synth_t[i].permute(1, 2, 0).numpy() * std_np + mean_np) * 255.0, 0, 255).astype(np.uint8)
        pil_s = Image.fromarray(arr)
        norm_s, fg_s = robust_localize_and_normalize_foreground(pil_s, model=model, device=device)
        synth_tensors.append(preprocess_for_inference(norm_s, 224))
        synth_q.append(assess_image_quality(pil_s, fg_meta=fg_s, use_foreground_aware=True))
        synth_meta.append(fg_s)

    # 4. Raw multi-object dataset/test scenes (29)
    raw_paths = sorted((REPO_ROOT / "ml_training" / "dataset" / "test").glob("*.jpg"))
    raw_tensors, raw_q, raw_meta = [], [], []
    for p in raw_paths:
        with Image.open(p) as im:
            rgb = im.convert("RGB")
        norm_r, fg_r = robust_localize_and_normalize_foreground(rgb, model=model, device=device)
        raw_tensors.append(preprocess_for_inference(norm_r, 224))
        raw_q.append(assess_image_quality(rgb, fg_meta=fg_r, use_foreground_aware=True))
        raw_meta.append(fg_r)

    orig_sig = extract_all_signals_gpu(model, orig_tensors, gallery_t, temperature, mc_passes, device, maha_cfg=feature_bank.get("mahalanobis"))
    comp_sig = extract_all_signals_gpu(model, comp_tensors, gallery_t, temperature, mc_passes, device, maha_cfg=feature_bank.get("mahalanobis"))
    synth_sig = extract_all_signals_gpu(model, synth_tensors, gallery_t, temperature, mc_passes, device, maha_cfg=feature_bank.get("mahalanobis"))
    raw_sig = extract_all_signals_gpu(model, raw_tensors, gallery_t, temperature, mc_passes, device, maha_cfg=feature_bank.get("mahalanobis"))

    report = {
        "device_used": str(device),
        "calibrated_thresholds_used": cal_overrides,
        "test_original_after": evaluate_with_calibrated_policy(
            orig_sig, test_labels, orig_q, class_names, c2g, ood_params, cal_overrides, orig_meta
        ),
        "test_synthetic_composite_after": evaluate_with_calibrated_policy(
            comp_sig, test_labels, comp_q, class_names, c2g, ood_params, cal_overrides, comp_meta
        ),
        "synthetic_far_ood_after": evaluate_with_calibrated_policy(
            synth_sig, None, synth_q, class_names, c2g, ood_params, cal_overrides, synth_meta
        ),
        "raw_multiobject_test_scenes_29": evaluate_with_calibrated_policy(
            raw_sig, None, raw_q, class_names, c2g, ood_params, cal_overrides, raw_meta
        ),
    }

    out_path = REPO_ROOT / "ml_training" / "reports" / "v2" / "final_after_upgrade_report.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    for k in ("test_original_after", "test_synthetic_composite_after", "synthetic_far_ood_after", "raw_multiobject_test_scenes_29"):
        s = report[k]
        print(
            f"[{k}] n={s['n_samples']} top1={s['top1_accuracy']} "
            f"accept={s['accept_rate']} review={s['human_review_rate']} rej_unk={s['reject_unknown_rate']} "
            f"sel_acc={s['selective_accuracy']} fg_act={s['fg_activation_rate']} "
            f"safety_crit={len(s['safety_critical_errors'])} sig={s['signal_means']}"
        )
    print(f"Saved final after-upgrade report to {out_path}")


if __name__ == "__main__":
    main()
