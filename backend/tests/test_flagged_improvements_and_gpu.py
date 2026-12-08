import io
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn
from PIL import Image, ImageFilter

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.extensions import db  # noqa: E402
from app.ml.decision_engine import make_decision  # noqa: E402
from app.models import ModelMetadata, Prediction  # noqa: E402
from app.services.uncertainty_service import _set_mc_dropout_mode  # noqa: E402
from tests.conftest import auth_headers  # noqa: E402
from tests.test_real_world_suite import (  # noqa: E402
    _composite_background,
    _make_furniture_chair_image,
    _make_mobile_phone_image,
    _setup_v2_operator,
    _to_png_bytes,
)


def _make_textured_table_composite(crop_path: Path) -> Image.Image:
    """Create deterministic non-uniform wood/speckle composite to test robust foreground crop."""
    rng = np.random.default_rng(99)
    h, w = 340, 420
    x = np.linspace(0, 12, w, dtype=np.float32)[None, :]
    y = np.linspace(0, 4, h, dtype=np.float32)[:, None]
    grain = np.sin(y * 8.0 + np.sin(x * 1.4) * 2.0) * 16.0 + rng.normal(0, 6.0, (h, w))
    bg = np.clip(np.array([150, 118, 86], dtype=np.float32)[None, None, :] + grain[:, :, None], 0, 255).astype(np.uint8)

    with Image.open(crop_path) as im:
        obj = im.convert("RGB").resize((190, 190), Image.Resampling.BICUBIC)
    arr = np.asarray(obj, dtype=np.uint8)
    neutral = np.array([124, 116, 104], dtype=np.float32)
    mask = np.linalg.norm(arr.astype(np.float32) - neutral, axis=2) >= 12.0
    patch = bg[70:260, 115:305]
    bg[70:260, 115:305] = np.where(mask[:, :, None], arr, patch)
    return Image.fromarray(bg)


def test_mc_dropout_preserves_batchnorm_eval_and_enables_dropout():
    v2_ckpt = REPO_ROOT / "backend" / "models" / "v2" / "efficientnet_b0_medbin_v2_calibrated.pth"
    if not v2_ckpt.is_file():
        pytest.skip("v2 checkpoint not present.")
    from app.services.prediction_service import _build_inference_model

    bundle = torch.load(v2_ckpt, map_location="cpu", weights_only=False)
    model = _build_inference_model(len(bundle["class_names"]), float(bundle.get("dropout_p", 0.35)))
    model.load_state_dict(bundle["state_dict"])

    _set_mc_dropout_mode(model)
    bn_layers = [m for m in model.modules() if isinstance(m, nn.BatchNorm2d)]
    do_layers = [m for m in model.modules() if isinstance(m, (nn.Dropout, nn.Dropout2d, nn.Dropout3d))]
    assert len(bn_layers) > 0
    assert len(do_layers) > 0
    assert all(not m.training for m in bn_layers), "BatchNorm must stay in eval() mode during MC Dropout"
    assert all(m.training for m in do_layers), "Dropout modules must be active during MC Dropout"


def test_calibrated_hazard_and_decision_safety_gates():
    cfg = json.loads((REPO_ROOT / "backend" / "models" / "v2" / "model_config_v2.json").read_text(encoding="utf-8"))
    ood_params = cfg["ood_params"]
    classes = cfg["class_names"]
    c2g = cfg["class_to_waste_group"]

    # Dangerous misrouting check: Sharps item with 35% mass on Radioactive/Sharps vs General predicted -> cost > c_rej=2.0
    probs = np.full(len(classes), 0.001, dtype=np.float64)
    gen_idx = classes.index("paperbox")
    sharps_idx = classes.index("syringe")
    probs[gen_idx] = 0.69
    probs[sharps_idx] = 0.273
    probs /= probs.sum()

    dec = make_decision(
        calibrated_probs=probs,
        predicted_class_idx=gen_idx,
        class_names=classes,
        class_to_waste_group=c2g,
        energy_score=-4.5,
        s_e_score=4.5,
        predictive_entropy=0.75,
        mutual_information=0.05,
        ood_params=ood_params,
        feature_similarity=0.72,
        image_quality={"image_quality_status": "SUITABLE", "suitable_for_accept": True, "issues": []},
        use_calibrated_thresholds=True,
    )
    assert dec["expected_misrouting_cost"] > 2.0
    assert dec["final_decision"] == "HUMAN REVIEW", f"Dangerous Sharps->General cost must block ACCEPT: {dec}"

    # High softmax confidence on unrelated non-MedBin embedding (low knn_sim < tau_knn_hard) must REJECT-UNKNOWN
    probs_overconf = np.full(len(classes), 0.0005, dtype=np.float64)
    probs_overconf[gen_idx] = 0.98
    probs_overconf /= probs_overconf.sum()
    dec_ood = make_decision(
        calibrated_probs=probs_overconf,
        predicted_class_idx=gen_idx,
        class_names=classes,
        class_to_waste_group=c2g,
        energy_score=-3.0,
        s_e_score=3.0,
        predictive_entropy=0.2,
        mutual_information=0.01,
        ood_params=ood_params,
        feature_similarity=0.35,
        image_quality={"image_quality_status": "SUITABLE", "suitable_for_accept": True, "issues": []},
        use_calibrated_thresholds=True,
    )
    assert dec_ood["final_decision"] == "REJECT-UNKNOWN"

    # Uncertain localization fallback with weak feature support must route to HUMAN REVIEW
    dec_loc = make_decision(
        calibrated_probs=probs_overconf,
        predicted_class_idx=gen_idx,
        class_names=classes,
        class_to_waste_group=c2g,
        energy_score=-4.5,
        s_e_score=4.5,
        predictive_entropy=0.15,
        mutual_information=0.01,
        ood_params=ood_params,
        feature_similarity=0.535,
        image_quality={"image_quality_status": "SUITABLE", "suitable_for_accept": True, "issues": []},
        use_calibrated_thresholds=True,
        localization_uncertain=True,
    )
    assert dec_loc["final_decision"] == "HUMAN REVIEW"


def test_flagged_e2e_gpu_formats_composites_and_empty_uploads(client, app, admin_user):
    app.config["USE_ROBUST_FOREGROUND_PREPROCESSING"] = True
    app.config["USE_FOREGROUND_AWARE_QUALITY"] = True
    app.config["USE_CALIBRATED_THRESHOLDS"] = True
    app.config["USE_GPU_KNN_AND_BATCHED_MC"] = True

    op_tok = _setup_v2_operator(client, app, email="flagged_op@safesort.test")
    syr_dir = REPO_ROOT / "ml_training" / "processed_dataset" / "test" / "syringe"
    pill_dir = REPO_ROOT / "ml_training" / "processed_dataset" / "test" / "pill"
    syr_img = next(p for p in sorted(syr_dir.glob("*.png")) if min(Image.open(p).size) >= 64)
    pill_img = next(p for p in sorted(pill_dir.glob("*.png")) if min(Image.open(p).size) >= 48)

    # 1. Textured non-uniform table composite -> robust foreground crops & classifies known item cleanly
    tex_comp = _make_textured_table_composite(pill_img)
    r_tex = client.post(
        "/api/predictions",
        headers=auth_headers(op_tok),
        data={"image": (_to_png_bytes(tex_comp), "pill_wood_desk.png")},
        content_type="multipart/form-data",
    )
    assert r_tex.status_code == 201
    p_tex = r_tex.get_json()["prediction"]
    assert p_tex["predicted_class"] == "pill"
    assert p_tex["final_decision"] == "ACCEPT"
    assert p_tex["quality_details"]["foreground_normalized"] is True

    # 2. JPEG & WEBP rotated upload support
    with Image.open(syr_img) as im:
        rot_rgb = im.convert("RGB").rotate(20, fillcolor=(245, 245, 245))
    for fmt, ext in [("JPEG", "jpg"), ("WEBP", "webp")]:
        buf = io.BytesIO()
        rot_rgb.save(buf, format=fmt)
        buf.seek(0)
        rf = client.post(
            "/api/predictions",
            headers=auth_headers(op_tok),
            data={"image": (buf, f"rot_syr.{ext}")},
            content_type="multipart/form-data",
        )
        assert rf.status_code == 201
        pf = rf.get_json()["prediction"]
        assert pf["final_decision"] in {"ACCEPT", "HUMAN REVIEW"}

    # 3. Unknown objects rejected cleanly even with robust preprocessing ON
    for lbl, probe in [("phone.png", _make_mobile_phone_image()), ("chair.png", _make_furniture_chair_image())]:
        ru = client.post(
            "/api/predictions",
            headers=auth_headers(op_tok),
            data={"image": (_to_png_bytes(probe), lbl)},
            content_type="multipart/form-data",
        )
        assert ru.status_code == 201
        pu = ru.get_json()["prediction"]
        assert pu["final_decision"] == "REJECT-UNKNOWN"
        assert pu["predicted_class"] is None

    # 4. Empty upload & no-file upload -> HTTP 400
    r_empty = client.post(
        "/api/predictions",
        headers=auth_headers(op_tok),
        data={"image": (io.BytesIO(b""), "empty.png")},
        content_type="multipart/form-data",
    )
    assert r_empty.status_code == 400
    r_missing = client.post(
        "/api/predictions",
        headers=auth_headers(op_tok),
        data={},
        content_type="multipart/form-data",
    )
    assert r_missing.status_code == 400

    # 5. Model status endpoint reports CUDA + active flags
    ms = client.get("/api/model/status").get_json()
    assert ms["feature_flags"]["USE_CALIBRATED_THRESHOLDS"] is True
    assert ms["feature_flags"]["USE_ROBUST_FOREGROUND_PREPROCESSING"] is True
    if torch.cuda.is_available():
        assert ms["compute_device"]["cuda_available"] is True
        svc = app.extensions["safe_sort_prediction_service"]
        assert svc._device.type == "cuda"
        assert next(svc._model.parameters()).device.type == "cuda"
        assert svc._gpu_feature_bank["gallery_t"].device.type == "cuda"
        assert p_tex["quality_details"]["inference_device"] == "cuda"
