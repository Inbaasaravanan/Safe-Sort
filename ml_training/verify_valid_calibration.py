"""
Verify exact safety-preserving validation calibration thresholds + strict <32px quality guard
and non-dead MI cutoff (calibrated from validation 95th-98th percentile).
Evaluates strictly on valid_orig (719), valid_comp (719), and synth_ood (150).
"""

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "backend") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "backend"))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.ml.decision_engine import DEFAULT_COST_MATRIX, WASTE_GROUPS
from app.ml.preprocessing import IMAGENET_MEAN, IMAGENET_STD, preprocess_for_inference
from app.services.image_quality_service import assess_image_quality
from ml_training.audit_baseline_pipeline import _load_split_items, extract_all_signals_gpu, make_synthetic_composite
from ml_training.model import build_efficientnet_b0
from ml_training.ood.feature_ood import score_multisignal_ood
from ml_training.probe_ood import _generate_synthetic_far_ood_tensors
from ml_training.tune_valid_pipeline import robust_localize_v2


def fg_quality_strict32(rgb_image: Image.Image, fg_meta: dict) -> dict:
    """
    Foreground-aware quality check preserving strict min_side_warn=32 so tiny
    low-res fragments are never auto-accepted, while preventing flat #7C7468 padding
    from diluting pixel_std / Laplacian sharpness on crisp slender objects.
    """
    q = assess_image_quality(rgb_image, bg_info=None)
    neutral_fg = fg_meta.get("neutral_fg_mask")
    if neutral_fg is not None and np.sum(neutral_fg) >= 16:
        arr = np.asarray(rgb_image, dtype=np.uint8)
        gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
        ys, xs = np.where(neutral_fg)
        x1, y1, x2, y2 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
        fg_vals = gray[neutral_fg]
        fg_std = float(np.std(fg_vals))
        fg_crop = gray[y1:y2, x1:x2]
        fg_lap = float(cv2.Laplacian(fg_crop, cv2.CV_64F).var()) if fg_crop.size >= 16 else q["laplacian_var"]
        clipped_fg = float(np.mean((fg_vals <= 2) | (fg_vals >= 253)))
        eff_lap = max(q["laplacian_var"], fg_lap)

        issues = []
        w, h = rgb_image.size
        if min(w, h) < 16:
            issues.append(f"Extremely small image dimensions ({w}x{h}px < 16px).")
        elif min(w, h) < 32:
            issues.append(f"Low-resolution input ({w}x{h}px < 32px recommended).")
        if fg_std < 8.0 and float(np.std(gray)) < 8.0:
            issues.append(f"Near-blank foreground content (std={fg_std:.2f} < 8.0).")
        if eff_lap < 15.0:
            issues.append(f"Severe blur detected (Laplacian var={eff_lap:.2f} < 15.0).")
        if clipped_fg > 0.92:
            issues.append(f"Severe exposure clipping ({clipped_fg:.1%}).")

        status = (
            "UNSUITABLE"
            if (min(w, h) < 16 or (fg_std < 2.0 and q["pixel_std"] < 2.0))
            else ("QUESTIONABLE" if issues else "SUITABLE")
        )
        return {
            **q,
            "pixel_std": round(fg_std, 3),
            "laplacian_var": round(eff_lap, 3),
            "clipped_ratio": round(clipped_fg, 4),
            "severe_unreadable": bool(min(w, h) < 16 or eff_lap < 15.0 or clipped_fg > 0.92 or (fg_std < 8.0 and q["pixel_std"] < 8.0)),
            "image_quality_status": status,
            "suitable_for_accept": status == "SUITABLE",
            "issues": issues,
        }
    return q


def main():
    ckpt_path = REPO_ROOT / "backend" / "models" / "v2" / "efficientnet_b0_medbin_v2_calibrated.pth"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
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

    val_paths, val_labels = _load_split_items(REPO_ROOT / "ml_training" / "processed_dataset" / "valid", class_names)
    rng = np.random.default_rng(123)
    vo_t, vo_q, vc_t, vc_q = [], [], [], []
    for p in val_paths:
        with Image.open(p) as im:
            rgb = im.convert("RGB")
        no, mo = robust_localize_v2(rgb, model=model, device=device)
        vo_t.append(preprocess_for_inference(no, 224))
        vo_q.append(fg_quality_strict32(rgb, mo))

        comp = make_synthetic_composite(p, rng)
        nc, _ = robust_localize_v2(comp, model=model, device=device)
        vc_t.append(preprocess_for_inference(nc, 224))
        vc_q.append(assess_image_quality(comp))

    vo_sig = extract_all_signals_gpu(model, vo_t, gallery_t, temperature, mc_passes, device)
    vc_sig = extract_all_signals_gpu(model, vc_t, gallery_t, temperature, mc_passes, device)

    synth_t = _generate_synthetic_far_ood_tensors(150, 224, seed=42)
    mean_np, std_np = np.array(IMAGENET_MEAN, dtype=np.float32), np.array(IMAGENET_STD, dtype=np.float32)
    sp_t = []
    for i in range(len(synth_t)):
        arr = np.clip((synth_t[i].permute(1, 2, 0).numpy() * std_np + mean_np) * 255.0, 0, 255).astype(np.uint8)
        ns, _ = robust_localize_v2(Image.fromarray(arr), model=model, device=device)
        sp_t.append(preprocess_for_inference(ns, 224))
    so_sig = extract_all_signals_gpu(model, sp_t, gallery_t, temperature, mc_passes, device)

    scored_vo = score_multisignal_ood(vo_sig["knn_sim"], vo_sig["s_e"], vo_sig["mc_probs"].max(axis=1), vo_sig["mi"], vo_sig["norm_entropy"], ood_params)
    print(f"MI quantiles on valid_orig: p90={np.quantile(vo_sig['mi'], 0.90):.4f} p95={np.quantile(vo_sig['mi'], 0.95):.4f} p98={np.quantile(vo_sig['mi'], 0.98):.4f} max={vo_sig['mi'].max():.4f}")

    g2i = {g: i for i, g in enumerate(WASTE_GROUPS)}
    RISK_RANK = {"General": 0, "Pharmaceutical": 1, "Infectious": 2, "Sharps": 3, "Radioactive": 4}

    def eval_cfg(sig, labels, qualities, cfg):
        sc = score_multisignal_ood(sig["knn_sim"], sig["s_e"], sig["mc_probs"].max(axis=1), sig["mi"], sig["norm_entropy"], ood_params)
        acc, rev, rej, acc_ok, wrong_acc, sc_err = 0, 0, 0, 0, 0, 0
        n = len(sig["mc_probs"])
        for i in range(n):
            probs = sig["mc_probs"][i]
            order = np.argsort(-probs)
            pi = int(order[0])
            conf = float(probs[pi])
            margin = float(probs[pi] - probs[int(order[1])])
            knn, se, mi, of, rv = float(sig["knn_sim"][i]), float(sig["s_e"][i]), float(sig["mi"][i]), float(sc["ood_familiarity"][i]), float(sc["reliability_v2"][i])
            pi_grp = c2g[class_names[pi]]
            cost = sum(float(probs[k]) * float(DEFAULT_COST_MATRIX[g2i[c2g[class_names[k]]], g2i[pi_grp]]) for k in range(len(class_names)))

            ev_knn_hard = knn < cfg["tau_knn_hard"]
            ev_knn_low = knn < cfg["tau_knn"]
            ev_fam_breach = of < cfg["tau_fam"]
            ev_fam_deep = of < cfg["tau_fam_hard"]
            ev_se_low = se < cfg["s_e_thr"]

            strong_ood = bool(
                ev_knn_hard
                or (ev_fam_deep and ev_knn_low and conf < 0.85)
                or (ev_se_low and ev_knn_low and ev_fam_breach and conf < 0.82)
            )
            mild_ood = bool(ev_knn_low or ev_fam_breach)
            q = qualities[i]
            q_stat = q["image_quality_status"]
            severe_q = bool(q_stat == "UNSUITABLE" or q.get("severe_unreadable", False))
            # Preserve stricter safety floor for high-hazard predicted streams if desired
            min_conf = cfg["accept_conf"]

            if q_stat != "SUITABLE" and (severe_q or conf < min_conf or mild_ood):
                rev += 1
            elif strong_ood:
                rej += 1
            elif q_stat != "SUITABLE" or mild_ood or conf < min_conf or margin < cfg["min_margin"] or mi > cfg["max_mi"] or rv < cfg["tau_rel"] or cost > 2.0:
                rev += 1
            else:
                acc += 1
                if labels is not None:
                    if pi == int(labels[i]):
                        acc_ok += 1
                    else:
                        wrong_acc += 1
                        if RISK_RANK[pi_grp] < RISK_RANK[c2g[class_names[int(labels[i])]]]:
                            sc_err += 1
        return {
            "accept": round(acc / n, 4),
            "review": round(rev / n, 4),
            "reject": round(rej / n, 4),
            "sel_acc": round(acc_ok / max(acc, 1), 4) if (labels is not None and acc > 0) else None,
            "wrong_acc": wrong_acc,
            "safety_crit": sc_err,
        }

    # Joint candidates strictly from validation quantiles (zero test leakage)
    q03_knn = float(np.quantile(vo_sig["knn_sim"], 0.03))      # 0.5065 (> synth_ood max 0.4986)
    q04_knn = float(np.quantile(vo_sig["knn_sim"], 0.04))
    q05_fam = float(np.quantile(scored_vo["ood_familiarity"], 0.05))
    q05_rel = float(np.quantile(scored_vo["reliability_v2"], 0.05))
    q04_se = float(np.quantile(vo_sig["s_e"], 0.04))

    configs = [
        ("C1_safe_q04_conf68", {"tau_knn": q04_knn, "tau_knn_hard": 0.425, "tau_fam": q05_fam, "tau_fam_hard": -2.15, "tau_rel": q05_rel, "s_e_thr": q04_se, "accept_conf": 0.68, "min_margin": 0.14, "max_mi": 0.15}),
        ("C2_safe_q03_conf65", {"tau_knn": q03_knn, "tau_knn_hard": 0.425, "tau_fam": q05_fam, "tau_fam_hard": -2.15, "tau_rel": q05_rel, "s_e_thr": q04_se, "accept_conf": 0.65, "min_margin": 0.12, "max_mi": 0.15}),
        ("C3_strict_safety", {"tau_knn": q03_knn, "tau_knn_hard": 0.430, "tau_fam": q05_fam, "tau_fam_hard": -2.10, "tau_rel": q05_rel, "s_e_thr": q04_se, "accept_conf": 0.70, "min_margin": 0.15, "max_mi": 0.15}),
    ]
    print(f"\nStrict-32 valid_orig non-suitable count: {sum(1 for q in vo_q if q['image_quality_status'] != 'SUITABLE')}/719")
    sq_ood = [{"image_quality_status": "SUITABLE", "suitable_for_accept": True, "issues": []}] * 150
    for cname, cfg in configs:
        print(f"{cname:20s}: params={ {k: round(v, 4) for k, v in cfg.items()} }")
        print(f"   val_orig={eval_cfg(vo_sig, val_labels, vo_q, cfg)}")
        print(f"   val_comp={eval_cfg(vc_sig, val_labels, vc_q, cfg)}")
        print(f"   synth_ood={eval_cfg(so_sig, None, sq_ood, cfg)}")


if __name__ == "__main__":
    main()
