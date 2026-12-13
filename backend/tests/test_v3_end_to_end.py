import io
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.ml.localizer_service import MedBinSpatialLocalizer, propose_object_rois  # noqa: E402
from tests.conftest import auth_headers  # noqa: E402
from tests.test_real_world_suite import _setup_v2_operator, _to_png_bytes  # noqa: E402


def test_localizer_model_forward_and_roi_proposal_shapes():
    loc = MedBinSpatialLocalizer(pretrained=False)
    loc.eval()
    dummy = torch.zeros((1, 3, 320, 320), dtype=torch.float32)
    hm, wh, off = loc(dummy)
    assert hm.shape == (1, 1, 20, 20)
    assert wh.shape == (1, 2, 20, 20)
    assert off.shape == (1, 2, 20, 20)

    rgb = np.full((480, 640, 3), 200, dtype=np.uint8)
    props = propose_object_rois(loc, rgb, torch.device("cpu"), input_size=320, score_thresh=0.95)
    assert isinstance(props, list)


def test_four_way_low_quality_and_indian_bmw_e2e_api(client, app, admin_user):
    app.config["USE_ROBUST_FOREGROUND_PREPROCESSING"] = True
    app.config["USE_FOREGROUND_AWARE_QUALITY"] = True
    app.config["USE_CALIBRATED_THRESHOLDS"] = True
    app.config["USE_INDIAN_BMW_RULES"] = True
    app.config["USE_CONTEXT_DEPENDENT_BMW_REVIEW"] = True
    app.config["USE_LOW_QUALITY_DECISION"] = True

    op_tok = _setup_v2_operator(client, app, email="v3_flow_op@safesort.test")

    # 1. Pure black blurry frame -> LOW QUALITY distinct 4th outcome
    black = Image.new("RGB", (240, 240), (2, 2, 2))
    r_low = client.post(
        "/api/predictions",
        headers=auth_headers(op_tok),
        data={"image": (_to_png_bytes(black), "dark_unreadable.png")},
        content_type="multipart/form-data",
    )
    assert r_low.status_code == 201
    p_low = r_low.get_json()["prediction"]
    assert p_low["final_decision"] == "LOW QUALITY"
    assert p_low["decision_category"] == "LOW QUALITY"
    assert p_low["predicted_class"] is None
    assert "Retake" in (p_low.get("recommended_bin") or "")

    # 2. Known needle sample -> ACCEPT + Indian BMW White Sharps container guidance
    needle_dir = REPO_ROOT / "ml_training" / "processed_dataset" / "test" / "needle"
    needle_img = next(p for p in sorted(needle_dir.glob("*.png")) if min(Image.open(p).size) >= 48)
    with Image.open(needle_img) as im:
        im_rgb = im.convert("RGB")
    r_needle = client.post(
        "/api/predictions",
        headers=auth_headers(op_tok),
        data={"image": (_to_png_bytes(im_rgb), "needle_check.png")},
        content_type="multipart/form-data",
    )
    assert r_needle.status_code == 201
    p_needle = r_needle.get_json()["prediction"]
    assert p_needle["final_decision"] == "ACCEPT"
    assert p_needle["predicted_class"] == "needle"
    assert p_needle["bmw_bin"] == "White"
    assert "White" in (p_needle.get("recommended_bin") or "")


def test_v3_expanded_artifacts_and_localizer_ready_if_present(client, app, admin_user):
    v3_ckpt = REPO_ROOT / "backend" / "models" / "v3" / "efficientnet_b0_safesort_v3_expanded.pth"
    loc_ckpt = REPO_ROOT / "backend" / "models" / "v3" / "medbin_localizer_v3.pth"
    assert v3_ckpt.is_file() and loc_ckpt.is_file(), "v3 and localizer checkpoints must exist."

    app.config["MODEL_DIR"] = REPO_ROOT / "backend" / "models"
    app.config["USE_ROBUST_FOREGROUND_PREPROCESSING"] = False
    app.config["USE_FOREGROUND_AWARE_QUALITY"] = True
    app.config["USE_CALIBRATED_THRESHOLDS"] = True
    app.config["USE_INDIAN_BMW_RULES"] = True
    app.config["USE_CONTEXT_DEPENDENT_BMW_REVIEW"] = True
    app.config["USE_LOW_QUALITY_DECISION"] = True
    app.config["USE_LOCALIZER_DETECTOR"] = True
    app.config["USE_V3_EXPANDED_MODEL"] = True
    app.config["USE_V2_SECONDARY_VERIFIER"] = True
    app.extensions.pop("safe_sort_prediction_service", None)

    op_tok = _setup_v2_operator(client, app, email="v3_expanded_op@safesort.test")
    admin_tok = client.post(
        "/api/auth/login",
        json={"email": "admin@safesort.test", "password": "AdminPass123"},
    ).get_json()["token"]
    from app.extensions import db as _db
    from app.models import ModelMetadata

    mm = ModelMetadata.query.first()
    if mm:
        mm.model_status = "calibrated_ready"
        _db.session.commit()

    ms = client.get("/api/model/status").get_json()
    assert ms["verified_classes"] == 41
    assert "urine_bag" in ms["verified_class_names"]
    assert "medical_cap" in ms["verified_class_names"]
    assert ms["feature_flags"]["USE_INDIAN_BMW_RULES"] is True
    assert ms["feature_flags"]["USE_V3_EXPANDED_MODEL"] is True
    assert ms["feature_flags"]["USE_LOCALIZER_DETECTOR"] is True
    assert ms["feature_flags"]["USE_V2_SECONDARY_VERIFIER"] is True

    adm_ms = client.get("/api/admin/model-status", headers=auth_headers(admin_tok))
    assert adm_ms.status_code == 200
    assert adm_ms.get_json()["model"]["model_version"] == "efficientnet_b0_safesort_v3_expanded"

    adm_dash = client.get("/api/admin/dashboard", headers=auth_headers(admin_tok))
    assert adm_dash.status_code == 200
    assert adm_dash.get_json()["model"]["model_version"] == "efficientnet_b0_safesort_v3_expanded"

    # Held-out MedBin clear syringe and pill (>=32px) must ACCEPT after cal_conf fix
    syr_img = REPO_ROOT / "ml_training" / "processed_dataset_v3" / "test_medbin" / "syringe" / "train_img1150_ann3820.png"
    with Image.open(syr_img) as im:
        r_s = client.post(
            "/api/predictions",
            headers=auth_headers(op_tok),
            data={"image": (_to_png_bytes(im.convert("RGB")), "heldout_syringe.png")},
            content_type="multipart/form-data",
        )
    assert r_s.status_code == 201
    p_s = r_s.get_json()["prediction"]
    assert p_s["predicted_class"] == "syringe"
    assert p_s["final_decision"] == "ACCEPT"
    assert p_s["v2_verifier"]["checked"] is True
    assert p_s["v2_verifier"]["agrees_with_v3"] is True

    pill_img = REPO_ROOT / "ml_training" / "processed_dataset_v3" / "test_medbin" / "pill" / "test_img10_ann77.png"
    with Image.open(pill_img) as im:
        r_p = client.post(
            "/api/predictions",
            headers=auth_headers(op_tok),
            data={"image": (_to_png_bytes(im.convert("RGB")), "heldout_pill.png")},
            content_type="multipart/form-data",
        )
    assert r_p.status_code == 201
    p_p = r_p.get_json()["prediction"]
    assert p_p["predicted_class"] == "pill"
    assert p_p["final_decision"] == "ACCEPT"
    assert p_p["v2_verifier"]["checked"] is True

    # Real held-out OAK-D external images: urine_bag (Red) and medical_cap (Yellow)
    urine_img = sorted((REPO_ROOT / "ml_training" / "processed_dataset_v3" / "test_external" / "urine_bag").glob("*.jpg"))[0]
    with Image.open(urine_img) as im:
        r_u = client.post(
            "/api/predictions",
            headers=auth_headers(op_tok),
            data={"image": (_to_png_bytes(im.convert("RGB")), "ext_urine_bag.png")},
            content_type="multipart/form-data",
        )
    assert r_u.status_code == 201
    p_u = r_u.get_json()["prediction"]
    assert p_u["predicted_class"] == "urine_bag"
    assert p_u["final_decision"] == "ACCEPT"
    assert p_u["bmw_bin"] == "Red"
    assert p_u["v2_verifier"]["status"] == "SKIPPED_V3_EXCLUSIVE_CLASS"

    cap_img = sorted((REPO_ROOT / "ml_training" / "processed_dataset_v3" / "test_external" / "medical_cap").glob("*.jpg"))[0]
    with Image.open(cap_img) as im:
        r_c = client.post(
            "/api/predictions",
            headers=auth_headers(op_tok),
            data={"image": (_to_png_bytes(im.convert("RGB")), "ext_medical_cap.png")},
            content_type="multipart/form-data",
        )
    assert r_c.status_code == 201
    p_c = r_c.get_json()["prediction"]
    assert p_c["predicted_class"] == "medical_cap"
    assert p_c["final_decision"] == "ACCEPT"
    assert p_c["bmw_bin"] == "Yellow"

    for extra_cls, exp_bin in [("medical_glasses", "Red"), ("shoe_cover", "Red")]:
        ex_img = sorted((REPO_ROOT / "ml_training" / "processed_dataset_v3" / "test_external" / extra_cls).glob("*.jpg"))[0]
        with Image.open(ex_img) as im:
            rx = client.post(
                "/api/predictions",
                headers=auth_headers(op_tok),
                data={"image": (_to_png_bytes(im.convert("RGB")), f"ext_{extra_cls}.png")},
                content_type="multipart/form-data",
            )
        assert rx.status_code == 201
        px = rx.get_json()["prediction"]
        assert px["predicted_class"] == extra_cls
        assert px["final_decision"] == "ACCEPT"
        assert px["bmw_bin"] == exp_bin
