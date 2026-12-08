"""
Evaluate MC Dropout sensitivity across dropout rates p in {0.20, 0.35, 0.50}
and compare baseline vs v2 SAFE-SORT behavior cleanly on held-out test crops.
"""

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "backend") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "backend"))

from app.ml.decision_engine import make_decision
from app.ml.preprocessing import preprocess_for_inference
from app.services.feature_ood_service import compute_feature_space_similarity, extract_backbone_embedding
from app.services.image_quality_service import assess_image_quality
from ml_training.calibration.temperature_scaling import compute_brier_score, compute_ece
from ml_training.dataset_loader import create_dataloaders
from ml_training.model import build_efficientnet_b0, set_mc_dropout_mode
from ml_training.ood.energy_ood import compute_energy_scores
from ml_training.ood.mc_dropout import mc_dropout_predict


def run_dropout_and_scene_checks() -> dict:
    torch.set_num_threads(4)
    ckpt = Path("backend/models/v2/efficientnet_b0_medbin_v2_calibrated.pth").resolve()
    bundle = torch.load(ckpt, map_location="cpu", weights_only=False)
    classes = bundle["class_names"]
    c2g = bundle["class_to_waste_group"]
    T = float(bundle["calibration"]["temperature"])
    ood_params = bundle["ood_params"]
    feature_bank = bundle["feature_bank"]

    model = build_efficientnet_b0(len(classes), float(bundle.get("dropout_p", 0.35)), pretrained=False)
    model.load_state_dict(bundle["state_dict"])
    model.eval()

    data = create_dataloaders("ml_training/dataset_config.json", batch_size=64, input_size=224)
    feats_l, labels_l = [], []
    with torch.no_grad():
        for imgs, y in data["loaders"]["test"]:
            feats_l.append(torch.flatten(model.avgpool(model.features(imgs)), 1))
            labels_l.append(y)
    test_feats = torch.cat(feats_l, dim=0)
    y_test = torch.cat(labels_l, dim=0).numpy()

    dropout_sweep = []
    for p in (0.20, 0.35, 0.50):
        for m in model.modules():
            if isinstance(m, nn.Dropout):
                m.p = p
        set_mc_dropout_mode(model)
        pass_probs = []
        with torch.no_grad():
            for _ in range(20):
                lg = model.classifier(test_feats)
                pass_probs.append(F.softmax(lg / T, dim=1).unsqueeze(0))
        model.eval()
        stacked = torch.cat(pass_probs, dim=0)
        mean_p = torch.mean(stacked, dim=0)
        eps = 1e-12
        ent = -torch.sum(mean_p.clamp(min=eps) * torch.log(mean_p.clamp(min=eps)), dim=-1)
        exp_ent = torch.mean(-torch.sum(stacked.clamp(min=eps) * torch.log(stacked.clamp(min=eps)), dim=-1), dim=0)
        mi = (ent - exp_ent).clamp(min=0.0).numpy()
        mp = mean_p.numpy()
        acc = float(np.mean(np.argmax(mp, axis=1) == y_test))
        dropout_sweep.append(
            {
                "dropout_p_eval": p,
                "trained_dropout_p": float(bundle.get("dropout_p", 0.35)),
                "mc_accuracy": round(acc, 6),
                "ece": round(compute_ece(mp, y_test), 6),
                "brier_score": round(compute_brier_score(mp, y_test), 6),
                "mean_predictive_entropy": round(float(np.mean(ent.numpy())), 6),
                "mean_mutual_information": round(float(np.mean(mi)), 6),
            }
        )

    # Restore trained p
    for m in model.modules():
        if isinstance(m, nn.Dropout):
            m.p = float(bundle.get("dropout_p", 0.35))

    # Evaluate raw uncropped test scene photos (29) under v2 multi-signal decision engine
    raw_scene_dir = Path("ml_training/dataset/test")
    raw_dec = Counter()
    raw_ood = Counter()
    raw_sims, raw_confs = [], []
    for jp in sorted(raw_scene_dir.glob("*.jpg")):
        with Image.open(jp) as im:
            rgb = im.convert("RGB")
        q_info = assess_image_quality(rgb)
        x = preprocess_for_inference(rgb, 224)
        with torch.no_grad():
            det_lg = model(x)
            _, se = compute_energy_scores(det_lg)
        emb = extract_backbone_embedding(model, x)
        f_res = compute_feature_space_similarity(emb, feature_bank)
        mc = mc_dropout_predict(model, x, temperature=T, n_passes=20)
        probs = mc["mean_probs"][0]
        pred_i = int(np.argmax(probs))
        dec = make_decision(
            calibrated_probs=probs,
            predicted_class_idx=pred_i,
            class_names=classes,
            class_to_waste_group=c2g,
            energy_score=float(-se[0]),
            s_e_score=float(se[0]),
            predictive_entropy=float(mc["predictive_entropy"][0]),
            mutual_information=float(mc["mutual_information"][0]),
            ood_params=ood_params,
            feature_similarity=f_res["feature_similarity"],
            mahalanobis_distance=f_res["mahalanobis_distance"],
            image_quality=q_info,
        )
        raw_dec[dec["final_decision"]] += 1
        raw_ood[dec["ood_status"]] += 1
        raw_sims.append(f_res["feature_similarity"])
        raw_confs.append(float(probs[pred_i]))

    out = {
        "dropout_sensitivity_sweep": dropout_sweep,
        "raw_uncropped_29_scenes_v2": {
            "total_scenes": len(raw_confs),
            "decision_counts": dict(raw_dec),
            "ood_status_counts": dict(raw_ood),
            "mean_feature_similarity": round(float(np.mean(raw_sims)), 4),
            "mean_calibrated_confidence": round(float(np.mean(raw_confs)), 4),
        },
    }
    Path("ml_training/reports/v2/uncertainty_and_scene_v2_report.json").write_text(
        json.dumps(out, indent=2), encoding="utf-8"
    )
    print(json.dumps(out, indent=2))
    return out


if __name__ == "__main__":
    run_dropout_and_scene_checks()
