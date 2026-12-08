"""
SAFE-SORT Step 3 Diagnostic & Baseline Evaluation Script (CUDA-accelerated).

CRITICAL DATA SPLIT POLICY:
- Uses ml_training/processed_dataset (v1) ONLY because the active checkpoint
  (backend/models/v2/efficientnet_b0_medbin_v2_calibrated.pth) was trained on v1.
- Never tunes any threshold on the test split (743 samples).
- Synthetic composite real-world stress tests are generated in memory only
  without modifying any dataset image on disk and are explicitly labeled
  SYNTHETIC COMPOSITE TESTS (not actual clinical camera validation).
"""

import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter
from torchvision.datasets import ImageFolder

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "backend") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "backend"))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.ml.decision_engine import DEFAULT_COST_MATRIX, WASTE_GROUPS, make_decision
from app.ml.preprocessing import (
    NEUTRAL_BG_RGB,
    detect_uniform_background_foreground,
    normalize_clinical_foreground,
    preprocess_for_inference,
)
from app.services.image_quality_service import assess_image_quality
from ml_training.model import build_efficientnet_b0, set_mc_dropout_mode
from ml_training.ood.feature_ood import score_multisignal_ood
from ml_training.probe_ood import _generate_synthetic_far_ood_tensors

RISK_RANK = {
    "General": 0,
    "Pharmaceutical": 1,
    "Infectious": 2,
    "Sharps": 3,
    "Radioactive": 4,
}


def wilson_ci(successes: int, total: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if total <= 0:
        return 0.0, 0.0
    p = successes / total
    denom = 1.0 + (z * z) / total
    center = (p + (z * z) / (2.0 * total)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * total)) / total)) / denom
    return max(0.0, center - half), min(1.0, center + half)


def _make_realistic_background(kind: str, h: int, w: int, rng: np.random.Generator) -> Image.Image:
    if kind == "hospital_wood_desk":
        base = rng.uniform([115, 85, 58], [168, 132, 96])
        x = np.linspace(0, 14, w, dtype=np.float32)[None, :]
        y = np.linspace(0, 4, h, dtype=np.float32)[:, None]
        grain = np.sin(y * 9.0 + np.sin(x * 1.4) * 2.5) * 14.0 + rng.normal(0, 5.5, (h, w))
        arr = np.clip(base[None, None, :] + grain[:, :, None], 0, 255).astype(np.uint8)
        return Image.fromarray(arr)

    if kind == "clinical_cloth_drape":
        base = rng.uniform([155, 185, 195], [205, 222, 228])
        gx = np.sin(np.arange(w, dtype=np.float32)[None, :] * 1.3) * 8.0
        gy = np.sin(np.arange(h, dtype=np.float32)[:, None] * 1.3) * 8.0
        weave = gx + gy + rng.normal(0, 6.0, (h, w))
        arr = np.clip(base[None, None, :] + weave[:, :, None], 0, 255).astype(np.uint8)
        return Image.fromarray(arr)

    if kind == "stainless_clinical_tray":
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        grad = (xx / max(w, 1) * 42.0) - (yy / max(h, 1) * 22.0)
        base = rng.uniform([145, 152, 160], [185, 194, 204])
        streaks = rng.normal(0, 4.0, (h, 1)) + rng.normal(0, 3.0, (h, w))
        arr = np.clip(base[None, None, :] + grad[:, :, None] + streaks[:, :, None], 0, 255).astype(np.uint8)
        img = Image.fromarray(arr)
        draw = ImageDraw.Draw(img)
        draw.rounded_rectangle([14, 14, w - 14, h - 14], radius=24, outline=(95, 105, 118), width=4)
        return img

    if kind == "speckled_counter":
        base = rng.uniform([170, 168, 160], [225, 220, 212])
        noise = rng.normal(0, 16.0, (h, w, 3))
        arr = np.clip(base[None, None, :] + noise, 0, 255).astype(np.uint8)
        img = Image.fromarray(arr)
        draw = ImageDraw.Draw(img)
        for _ in range(25):
            cx, cy = int(rng.integers(0, w)), int(rng.integers(0, h))
            r = int(rng.integers(2, 7))
            col = tuple(int(c) for c in rng.integers(90, 155, size=3))
            draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=col)
        return img

    # cluttered_bench
    base = rng.uniform([110, 118, 126], [190, 192, 185])
    arr = np.clip(base[None, None, :] + rng.normal(0, 11.0, (h, w, 3)), 0, 255).astype(np.uint8)
    img = Image.fromarray(arr)
    draw = ImageDraw.Draw(img)
    for _ in range(4):
        x1, y1 = int(rng.integers(0, w // 2)), int(rng.integers(0, h // 2))
        x2, y2 = x1 + int(rng.integers(35, 95)), y1 + int(rng.integers(35, 95))
        if x1 < 40 or x2 > w - 40:
            col = tuple(int(c) for c in rng.integers(60, 200, size=3))
            draw.rectangle([x1, y1, x2, y2], fill=col)
    return img


def make_synthetic_composite(crop_path: Path, rng: np.random.Generator) -> Image.Image:
    """Place a neutral-background MedBin crop onto a realistic non-uniform scene."""
    with Image.open(crop_path) as im:
        rgb = im.convert("RGB")
    arr = np.asarray(rgb, dtype=np.uint8)
    bg_dist = np.linalg.norm(arr.astype(np.float32) - NEUTRAL_BG_RGB.astype(np.float32), axis=2)
    mask_u8 = (bg_dist >= 12.0).astype(np.uint8) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask_u8 = cv2.morphologyEx(mask_u8, cv2.MORPH_CLOSE, kernel)

    fg_rgba = Image.fromarray(np.dstack([arr, mask_u8]), mode="RGBA")
    angle = float(rng.uniform(-32.0, 32.0))
    fg_rot = fg_rgba.rotate(angle, resample=Image.Resampling.BICUBIC, expand=True)

    canvas_w = int(rng.integers(340, 460))
    canvas_h = int(rng.integers(300, 420))
    bg_kinds = [
        "hospital_wood_desk",
        "clinical_cloth_drape",
        "stainless_clinical_tray",
        "speckled_counter",
        "cluttered_bench",
    ]
    bg = _make_realistic_background(bg_kinds[int(rng.integers(0, len(bg_kinds)))], canvas_h, canvas_w, rng)

    scale_frac = float(rng.uniform(0.38, 0.72))
    target_box = int(min(canvas_w, canvas_h) * scale_frac)
    rw, rh = fg_rot.size
    ratio = min(target_box / max(rw, 1), target_box / max(rh, 1))
    nw, nh = max(16, int(round(rw * ratio))), max(16, int(round(rh * ratio)))
    fg_scaled = fg_rot.resize((nw, nh), Image.Resampling.BICUBIC)

    # Subtle ambient drop shadow
    alpha_mask = fg_scaled.split()[-1]
    shadow_alpha = alpha_mask.filter(ImageFilter.GaussianBlur(radius=4))
    shadow_layer = Image.new("RGBA", (nw, nh), (20, 22, 26, 0))
    shadow_layer.putalpha(shadow_alpha.point(lambda a: int(a * 0.35)))

    max_dx = max(1, canvas_w - nw - 16)
    max_dy = max(1, canvas_h - nh - 16)
    px = int(rng.integers(8, max(9, max_dx)))
    py = int(rng.integers(8, max(9, max_dy)))

    comp = bg.convert("RGBA")
    comp.alpha_composite(shadow_layer, dest=(min(canvas_w - nw, px + 5), min(canvas_h - nh, py + 6)))
    comp.alpha_composite(fg_scaled, dest=(px, py))
    out = comp.convert("RGB")

    # Realistic lighting / light camera blur variations
    out = ImageEnhance.Brightness(out).enhance(float(rng.uniform(0.80, 1.22)))
    blur_sigma = float(rng.choice([0.0, 0.0, 0.45, 0.75]))
    if blur_sigma > 0.0:
        out = out.filter(ImageFilter.GaussianBlur(radius=blur_sigma))
    return out


def extract_all_signals_gpu(
    model: nn.Module,
    tensors: list[torch.Tensor],
    gallery_t: torch.Tensor,
    temperature: float,
    mc_passes: int,
    device: torch.device,
    k_neighbors: int = 5,
    batch_size: int = 64,
    maha_cfg: dict | None = None,
) -> dict:
    n = len(tensors)
    det_logits_list, feats_list, mc_probs_list, mi_list, norm_ent_list, ent_list = (
        [],
        [],
        [],
        [],
        [],
        [],
    )
    knn_sim_list = []

    use_maha = bool(
        maha_cfg and maha_cfg.get("enabled") and "class_means" in maha_cfg and "precision_matrix" in maha_cfg
    )
    means_t = torch.from_numpy(np.asarray(maha_cfg["class_means"], dtype=np.float32)).to(device) if use_maha else None
    prec_t = torch.from_numpy(np.asarray(maha_cfg["precision_matrix"], dtype=np.float32)).to(device) if use_maha else None
    maha_list = []

    num_classes = model.classifier[-1].out_features
    log_k = math.log(max(num_classes, 2))
    safe_temp = max(float(temperature), 0.05)

    for start in range(0, n, batch_size):
        batch = torch.cat(tensors[start : start + batch_size], dim=0).to(device, non_blocking=True)
        model.eval()
        with torch.inference_mode():
            pooled = torch.flatten(model.avgpool(model.features(batch)), 1)
            logits = model.classifier(pooled)
            det_logits_list.append(logits.cpu())
            feats_list.append(pooled.cpu())

            q_norm = F.normalize(pooled.float(), p=2, dim=1)
            sims = q_norm @ gallery_t.T  # [B, N_gallery] on GPU
            topk_vals, _ = torch.topk(sims, k=min(k_neighbors, gallery_t.shape[0]), dim=1)
            knn_sim_list.append(torch.mean(topk_vals, dim=1).cpu().numpy())

            if use_maha:
                diff = pooled.float().unsqueeze(1) - means_t.unsqueeze(0)  # [B, C, D]
                proj = torch.matmul(diff, prec_t)
                sq = torch.clamp(torch.sum(proj * diff, dim=-1), min=0.0)
                maha_list.append(torch.sqrt(torch.min(sq, dim=1).values).cpu().numpy())

        # Vectorized MC Dropout passes on GPU with BatchNorm locked in eval()
        set_mc_dropout_mode(model)
        with torch.inference_mode():
            b_cur = pooled.shape[0]
            expanded = pooled.unsqueeze(0).expand(mc_passes, b_cur, -1).reshape(mc_passes * b_cur, -1)
            mc_logits = model.classifier(expanded).reshape(mc_passes, b_cur, num_classes)
            pass_probs = F.softmax(mc_logits / safe_temp, dim=-1)  # [N, B, C]
            mean_probs = torch.mean(pass_probs, dim=0)
            eps = 1e-12
            p_clamped = mean_probs.clamp(min=eps, max=1.0)
            pred_ent = -torch.sum(p_clamped * torch.log(p_clamped), dim=-1)
            pass_clamped = pass_probs.clamp(min=eps, max=1.0)
            exp_ent = torch.mean(-torch.sum(pass_clamped * torch.log(pass_clamped), dim=-1), dim=0)
            mi = (pred_ent - exp_ent).clamp(min=0.0)

            mc_probs_list.append(mean_probs.cpu().numpy())
            ent_list.append(pred_ent.cpu().numpy())
            norm_ent_list.append((pred_ent / max(log_k, 1e-6)).cpu().numpy())
            mi_list.append(mi.cpu().numpy())
        model.eval()

    det_logits_t = torch.cat(det_logits_list, dim=0)
    s_e = torch.logsumexp(det_logits_t, dim=1).numpy()
    det_cal_probs = F.softmax(det_logits_t / safe_temp, dim=1).numpy()

    return {
        "det_cal_probs": det_cal_probs,
        "mc_probs": np.concatenate(mc_probs_list, axis=0),
        "s_e": s_e,
        "energy": -s_e,
        "entropy": np.concatenate(ent_list, axis=0),
        "norm_entropy": np.concatenate(norm_ent_list, axis=0),
        "mi": np.concatenate(mi_list, axis=0),
        "knn_sim": np.concatenate(knn_sim_list, axis=0),
        "maha_dist": np.concatenate(maha_list, axis=0) if use_maha else None,
    }


def evaluate_gates_and_decisions(
    sig: dict,
    labels: np.ndarray | None,
    quality_list: list[dict],
    class_names: list[str],
    c2g: dict[str, str],
    ood_params: dict,
    fg_applied_list: list[bool] | None = None,
) -> dict:
    tau_knn = float(ood_params["tau_knn"])
    tau_knn_hard = float(ood_params["tau_knn_hard"])
    tau_ood_fam = float(ood_params["tau_ood_familiarity"])
    tau_ood_fam_hard = float(ood_params.get("tau_ood_familiarity_hard", min(tau_ood_fam - 0.65, -2.05)))
    tau_rel = float(ood_params["tau_reliability_v2"])
    s_e_thr = float(ood_params["s_e_threshold"])
    accept_conf_min = 0.70
    min_margin = 0.15
    max_mi = 0.25
    c_rej = 2.0

    g2i = {g: i for i, g in enumerate(WASTE_GROUPS)}
    n = len(sig["mc_probs"])

    records = []
    gate_counts = Counter()
    decision_counts = Counter()
    case_counts = Counter()
    safety_critical = []

    gate_names = [
        "ev_knn_hard",
        "ev_fam_deep_conf",
        "ev_energy_and_mild_conf",
        "ev_knn_low",
        "ev_fam_breach",
        "ev_energy_low",
        "low_cal_conf",
        "low_top2_margin",
        "high_mi",
        "low_reliability_v2",
        "high_expected_cost",
        "quality_not_suitable",
    ]

    scored_batch = score_multisignal_ood(
        sig["knn_sim"],
        sig["s_e"],
        np.max(sig["mc_probs"], axis=1),
        sig["mi"],
        sig["norm_entropy"],
        ood_params,
    )
    ood_fam_arr = scored_batch["ood_familiarity"]
    rel_v2_arr = scored_batch["reliability_v2"]

    for i in range(n):
        probs = sig["mc_probs"][i]
        order = np.argsort(-probs)
        pred_idx = int(order[0])
        cal_conf = float(probs[pred_idx])
        top2_margin = float(probs[pred_idx] - probs[int(order[1])]) if len(order) >= 2 else 1.0
        knn_sim = float(sig["knn_sim"][i])
        s_e = float(sig["s_e"][i])
        mi = float(sig["mi"][i])
        ent = float(sig["entropy"][i])
        ood_fam = float(ood_fam_arr[i])
        rel_v2 = float(rel_v2_arr[i])
        q_info = quality_list[i]
        maha_d = float(sig["maha_dist"][i]) if sig["maha_dist"] is not None else None

        pred_cls = class_names[pred_idx]
        pred_grp = c2g.get(pred_cls, "General")
        pred_gi = g2i[pred_grp]
        exp_cost = sum(float(probs[k]) * float(DEFAULT_COST_MATRIX[g2i[c2g[class_names[k]]], pred_gi]) for k in range(len(class_names)))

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
        )

        gates = {
            "ev_knn_hard": knn_sim < tau_knn_hard,
            "ev_fam_deep_conf": (ood_fam < tau_ood_fam_hard) and (cal_conf < 0.85),
            "ev_energy_and_mild_conf": (s_e < s_e_thr) and ((knn_sim < tau_knn) or (ood_fam < tau_ood_fam)) and (cal_conf < 0.85),
            "ev_knn_low": knn_sim < tau_knn,
            "ev_fam_breach": ood_fam < tau_ood_fam,
            "ev_energy_low": s_e < s_e_thr,
            "low_cal_conf": cal_conf < accept_conf_min,
            "low_top2_margin": top2_margin < min_margin,
            "high_mi": mi > max_mi,
            "low_reliability_v2": rel_v2 < tau_rel,
            "high_expected_cost": exp_cost > c_rej,
            "quality_not_suitable": q_info.get("image_quality_status", "SUITABLE") != "SUITABLE",
        }
        for gk, gv in gates.items():
            if gv:
                gate_counts[gk] += 1

        decision_counts[dec["final_decision"]] += 1
        case_counts[dec.get("case_type", dec["final_decision"])] += 1

        true_idx = int(labels[i]) if labels is not None else -1
        correct = (pred_idx == true_idx) if labels is not None else False
        if labels is not None and dec["final_decision"] == "ACCEPT" and not correct:
            true_cls = class_names[true_idx]
            true_grp = c2g[true_cls]
            if RISK_RANK[pred_grp] < RISK_RANK[true_grp]:
                safety_critical.append(
                    {
                        "sample_idx": i,
                        "true_class": true_cls,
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
                "case_type": dec.get("case_type", ""),
                "cal_conf": cal_conf,
                "top2_margin": top2_margin,
                "mi": mi,
                "knn_sim": knn_sim,
                "s_e": s_e,
                "ood_fam": ood_fam,
                "rel_v2": rel_v2,
                "exp_cost": exp_cost,
                "norm_ent": float(sig["norm_entropy"][i]),
                "gates": gates,
                "fg_applied": fg_applied_list[i] if fg_applied_list is not None else False,
            }
        )

    # Leave-one-gate-out ablation (independent impact on ACCEPT rate)
    leave_one_out = {}
    for gname in gate_names:
        would_accept = 0
        correct_acc = 0
        for rec in records:
            other_fired = any(v for k, v in rec["gates"].items() if k != gname)
            if not other_fired:
                would_accept += 1
                if rec["correct"]:
                    correct_acc += 1
        leave_one_out[gname] = {
            "fire_count": int(gate_counts[gname]),
            "fire_rate": round(gate_counts[gname] / max(n, 1), 4),
            "accept_if_removed": int(would_accept),
            "accept_rate_if_removed": round(would_accept / max(n, 1), 4),
            "delta_accept_rate": round((would_accept - decision_counts["ACCEPT"]) / max(n, 1), 4),
            "sel_acc_if_removed": round(correct_acc / max(would_accept, 1), 4) if labels is not None else None,
        }

    # Per-class metrics (with Wilson 95% CI & DATA-LIMITED <30 flag)
    per_class = {}
    confusion_pairs = Counter()
    if labels is not None:
        by_cls = defaultdict(list)
        for rec in records:
            by_cls[rec["true_idx"]].append(rec)
            if not rec["correct"]:
                confusion_pairs[(class_names[rec["true_idx"]], class_names[rec["pred_idx"]])] += 1

        for c_idx, c_name in enumerate(class_names):
            cls_recs = by_cls[c_idx]
            tot = len(cls_recs)
            top1_ok = sum(1 for r in cls_recs if r["correct"])
            acc_cnt = sum(1 for r in cls_recs if r["decision"] == "ACCEPT")
            acc_ok = sum(1 for r in cls_recs if r["decision"] == "ACCEPT" and r["correct"])
            rev_cnt = sum(1 for r in cls_recs if r["decision"] == "HUMAN REVIEW")
            rej_cnt = sum(1 for r in cls_recs if r["decision"] == "REJECT-UNKNOWN")
            ci_lo, ci_hi = wilson_ci(acc_cnt, tot)
            per_class[c_name] = {
                "who_group": c2g[c_name],
                "support": tot,
                "data_limited": tot < 30,
                "top1_accuracy": round(top1_ok / max(tot, 1), 4),
                "accept_count": acc_cnt,
                "accept_rate": round(acc_cnt / max(tot, 1), 4),
                "accept_wilson_95ci": [round(ci_lo, 4), round(ci_hi, 4)],
                "human_review_rate": round(rev_cnt / max(tot, 1), 4),
                "reject_unknown_rate": round(rej_cnt / max(tot, 1), 4),
                "selective_accuracy": round(acc_ok / max(acc_cnt, 1), 4) if acc_cnt > 0 else None,
            }

    # Signal correlation matrix
    corr_keys = ["knn_sim", "s_e", "cal_conf", "mi", "norm_ent", "ood_fam", "rel_v2", "top2_margin", "exp_cost"]
    mat = np.array([[r[k] for k in corr_keys] for r in records], dtype=np.float64)
    corr = {}
    if len(records) >= 3:
        c_mat = np.corrcoef(mat, rowvar=False)
        for ii, ki in enumerate(corr_keys):
            corr[ki] = {kj: round(float(c_mat[ii, jj]), 3) for jj, kj in enumerate(corr_keys)}

    top1_total = sum(1 for r in records if r["correct"]) if labels is not None else 0
    acc_total = decision_counts["ACCEPT"]
    acc_correct = sum(1 for r in records if r["decision"] == "ACCEPT" and r["correct"]) if labels is not None else 0
    acc_hwac = (
        sum(r["exp_cost"] for r in records if r["decision"] == "ACCEPT") / max(acc_total, 1)
        if acc_total > 0
        else 0.0
    )

    return {
        "n_samples": n,
        "top1_accuracy": round(top1_total / max(n, 1), 4) if labels is not None else None,
        "decision_counts": dict(decision_counts),
        "case_counts": dict(case_counts),
        "accept_rate": round(acc_total / max(n, 1), 4),
        "human_review_rate": round(decision_counts["HUMAN REVIEW"] / max(n, 1), 4),
        "reject_unknown_rate": round(decision_counts["REJECT-UNKNOWN"] / max(n, 1), 4),
        "selective_accuracy": round(acc_correct / max(acc_total, 1), 4) if (labels is not None and acc_total > 0) else None,
        "accepted_mean_expected_cost": round(acc_hwac, 4),
        "fg_activation_rate": (
            round(sum(1 for x in fg_applied_list if x) / max(n, 1), 4) if fg_applied_list is not None else None
        ),
        "signal_means": {
            "cal_conf": round(float(np.mean([r["cal_conf"] for r in records])), 4),
            "knn_sim": round(float(np.mean([r["knn_sim"] for r in records])), 4),
            "s_e": round(float(np.mean([r["s_e"] for r in records])), 4),
            "mi": round(float(np.mean([r["mi"] for r in records])), 4),
            "ood_fam": round(float(np.mean([r["ood_fam"] for r in records])), 4),
            "rel_v2": round(float(np.mean([r["rel_v2"] for r in records])), 4),
        },
        "safety_critical_errors": safety_critical,
        "top_confusions": [
            {"true": k[0], "pred": k[1], "count": v} for k, v in confusion_pairs.most_common(12)
        ],
        "gate_ablation": leave_one_out,
        "signal_correlations": corr,
        "per_class": per_class,
    }


def _load_split_items(split_dir: Path, class_names: list[str]) -> tuple[list[Path], np.ndarray]:
    ds = ImageFolder(str(split_dir))
    assert ds.classes == class_names, "Class order mismatch vs checkpoint!"
    paths = [Path(p) for p, _ in ds.samples]
    labels = np.array([y for _, y in ds.samples], dtype=np.int64)
    return paths, labels


def _prepare_baseline_inputs(paths: list[Path], composite: bool = False, seed: int = 42):
    rng = np.random.default_rng(seed)
    tensors, qualities, fg_flags = [], [], []
    for p in paths:
        if composite:
            rgb = make_synthetic_composite(p, rng)
        else:
            with Image.open(p) as im:
                rgb = im.convert("RGB")
        bg_info = detect_uniform_background_foreground(rgb)
        norm_rgb, fg_meta = normalize_clinical_foreground(rgb, bg_info=bg_info)
        q_info = assess_image_quality(rgb, bg_info=bg_info)
        t = preprocess_for_inference(norm_rgb, input_size=224)
        tensors.append(t)
        qualities.append(q_info)
        fg_flags.append(bool(fg_meta.get("applied", False)))
    return tensors, qualities, fg_flags


def main():
    ckpt_path = REPO_ROOT / "backend" / "models" / "v2" / "efficientnet_b0_medbin_v2_calibrated.pth"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running baseline Step 3 audit on device={device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})")

    bundle = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    class_names = bundle["class_names"]
    c2g = bundle["class_to_waste_group"]
    temperature = float((bundle.get("calibration") or {}).get("temperature", 1.0))
    ood_params = bundle["ood_params"]
    feature_bank = bundle["feature_bank"]
    mc_passes = int(bundle.get("mc_passes", 20))

    model = build_efficientnet_b0(
        num_classes=len(class_names),
        dropout_p=float(bundle.get("dropout_p", 0.35)),
        pretrained=False,
    )
    model.load_state_dict(bundle["state_dict"])
    model.to(device)
    model.eval()

    gallery_t = torch.from_numpy(
        np.asarray(feature_bank["gallery_embeddings_f16"], dtype=np.float32)
    ).to(device)

    v1_root = REPO_ROOT / "ml_training" / "processed_dataset"
    val_paths, val_labels = _load_split_items(v1_root / "valid", class_names)
    test_paths, test_labels = _load_split_items(v1_root / "test", class_names)

    print(f"Loaded v1 valid={len(val_paths)}, test={len(test_paths)}")
    val_tensors, val_qual, val_fg = _prepare_baseline_inputs(val_paths, composite=False)
    test_tensors, test_qual, test_fg = _prepare_baseline_inputs(test_paths, composite=False)
    test_comp_tensors, test_comp_qual, test_comp_fg = _prepare_baseline_inputs(
        test_paths, composite=True, seed=42
    )

    val_sig = extract_all_signals_gpu(
        model, val_tensors, gallery_t, temperature, mc_passes, device,
        maha_cfg=feature_bank.get("mahalanobis"),
    )
    test_sig = extract_all_signals_gpu(
        model, test_tensors, gallery_t, temperature, mc_passes, device,
        maha_cfg=feature_bank.get("mahalanobis"),
    )
    test_comp_sig = extract_all_signals_gpu(
        model, test_comp_tensors, gallery_t, temperature, mc_passes, device,
        maha_cfg=feature_bank.get("mahalanobis"),
    )

    # Synthetic OOD stress probe (150)
    synth_ood = _generate_synthetic_far_ood_tensors(150, 224, seed=42)
    synth_list = [synth_ood[i : i + 1] for i in range(len(synth_ood))]
    synth_qual = [{"image_quality_status": "SUITABLE", "suitable_for_accept": True, "issues": []} for _ in range(len(synth_list))]
    synth_sig = extract_all_signals_gpu(
        model, synth_list, gallery_t, temperature, mc_passes, device,
        maha_cfg=feature_bank.get("mahalanobis"),
    )

    report = {
        "device_used": str(device),
        "dataset_split_policy": "processed_dataset (v1) strictly; processed_dataset_v2 excluded",
        "valid_original_baseline": evaluate_gates_and_decisions(
            val_sig, val_labels, val_qual, class_names, c2g, ood_params, val_fg
        ),
        "test_original_baseline": evaluate_gates_and_decisions(
            test_sig, test_labels, test_qual, class_names, c2g, ood_params, test_fg
        ),
        "test_synthetic_composite_baseline": evaluate_gates_and_decisions(
            test_comp_sig, test_labels, test_comp_qual, class_names, c2g, ood_params, test_comp_fg
        ),
        "synthetic_far_ood_baseline": evaluate_gates_and_decisions(
            synth_sig, None, synth_qual, class_names, c2g, ood_params, None
        ),
    }

    out_path = REPO_ROOT / "ml_training" / "reports" / "v2" / "audit_baseline_diagnosis.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    for k in ("valid_original_baseline", "test_original_baseline", "test_synthetic_composite_baseline", "synthetic_far_ood_baseline"):
        s = report[k]
        print(
            f"[{k}] n={s['n_samples']} top1={s['top1_accuracy']} "
            f"accept={s['accept_rate']} review={s['human_review_rate']} rej_unk={s['reject_unknown_rate']} "
            f"sel_acc={s['selective_accuracy']} fg_act={s['fg_activation_rate']} "
            f"safety_crit={len(s['safety_critical_errors'])} sig={s['signal_means']}"
        )
    print(f"Saved full baseline diagnosis to {out_path}")


if __name__ == "__main__":
    main()
