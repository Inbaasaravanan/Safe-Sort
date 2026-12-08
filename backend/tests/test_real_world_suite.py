import io
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image, ImageDraw, ImageFilter

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.extensions import db  # noqa: E402
from app.ml.decision_engine import make_decision  # noqa: E402
from app.models import ModelMetadata  # noqa: E402
from tests.conftest import auth_headers  # noqa: E402

NEUTRAL_BG_RGB = np.array([124, 116, 104], dtype=np.uint8)


def _to_png_bytes(pil_img: Image.Image) -> io.BytesIO:
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    buf.seek(0)
    return buf


def _composite_background(crop_path: Path, bg_rgb: tuple[int, int, int]) -> Image.Image:
    with Image.open(crop_path) as im:
        arr = np.asarray(im.convert("RGB").resize((224, 224), Image.Resampling.BICUBIC), dtype=np.uint8)
    mask = np.linalg.norm(arr.astype(np.float32) - NEUTRAL_BG_RGB.astype(np.float32), axis=2) < 12.0
    bg = np.full_like(arr, bg_rgb, dtype=np.uint8)
    fg_obj = np.where(mask[:, :, None], bg, arr)
    canvas = np.full((300, 420, 3), bg_rgb, dtype=np.uint8)
    canvas[38:262, 98:322] = fg_obj
    return Image.fromarray(canvas)


def _make_mobile_phone_image() -> Image.Image:
    im = Image.new("RGB", (320, 320), (210, 200, 185))
    d = ImageDraw.Draw(im)
    d.rounded_rectangle([95, 45, 225, 275], radius=18, fill=(24, 28, 36), outline=(70, 78, 90), width=4)
    d.rounded_rectangle([104, 62, 216, 252], radius=8, fill=(38, 98, 175))
    for r in range(3):
        for c in range(3):
            d.rounded_rectangle(
                [118 + c * 30, 82 + r * 36, 140 + c * 30, 104 + r * 36],
                radius=5,
                fill=(240, 190 - r * 40, 60 + c * 50),
            )
    return im


def _make_toy_blocks_image() -> Image.Image:
    im = Image.new("RGB", (320, 320), (242, 244, 246))
    d = ImageDraw.Draw(im)
    d.rectangle([60, 170, 260, 260], fill=(220, 45, 45), outline=(140, 20, 20), width=3)
    d.rectangle([90, 110, 230, 170], fill=(245, 205, 35), outline=(160, 130, 15), width=3)
    d.ellipse([125, 55, 195, 115], fill=(45, 135, 225), outline=(25, 80, 150), width=3)
    return im


def _make_furniture_chair_image() -> Image.Image:
    im = Image.new("RGB", (320, 320), (235, 232, 226))
    d = ImageDraw.Draw(im)
    d.rectangle([95, 50, 115, 270], fill=(138, 86, 48))
    d.rectangle([205, 50, 225, 270], fill=(138, 86, 48))
    d.rectangle([95, 60, 225, 110], fill=(154, 98, 56))
    d.rectangle([85, 170, 235, 192], fill=(128, 76, 40))
    return im


def _setup_v2_operator(client, app, email: str = "suite_op@safesort.test"):
    v2_ckpt = REPO_ROOT / "backend" / "models" / "v2" / "efficientnet_b0_medbin_v2_calibrated.pth"
    if not v2_ckpt.is_file():
        pytest.skip("Calibrated v2 checkpoint not present.")

    with app.app_context():
        meta = ModelMetadata.query.first()
        meta.model_file_path = str(v2_ckpt)
        meta.model_status = "calibrated_ready"
        db.session.commit()

    reg = client.post(
        "/api/auth/register",
        json={
            "name": "Suite Operator",
            "email": email,
            "password": "Password123",
            "requested_role": "operator",
        },
    )
    assert reg.status_code in (201, 409)
    login = client.post(
        "/api/auth/login",
        json={"email": email, "password": "Password123"},
    )
    assert login.status_code == 200
    return login.get_json()["token"]


def test_real_world_cases_1_to_11_end_to_end(client, app, admin_user):
    op_tok = _setup_v2_operator(client, app)

    syr_dir = REPO_ROOT / "ml_training" / "processed_dataset" / "test" / "syringe"
    pill_dir = REPO_ROOT / "ml_training" / "processed_dataset" / "test" / "pill"
    syr_img = next(p for p in sorted(syr_dir.glob("*.png")) if min(Image.open(p).size) >= 32)
    pill_img = next(p for p in sorted(pill_dir.glob("*.png")) if min(Image.open(p).size) >= 32)

    # TEST 1: Known supported biomedical waste -> ACCEPT
    with syr_img.open("rb") as f:
        r1 = client.post(
            "/api/predictions",
            headers=auth_headers(op_tok),
            data={"image": (f, syr_img.name)},
            content_type="multipart/form-data",
        )
    assert r1.status_code == 201
    p1 = r1.get_json()["prediction"]
    assert p1["decision_category"] == "ACCEPT"
    assert p1["predicted_class"] == "syringe"
    assert p1["waste_category"] == "Sharps"
    assert p1["gradcam_path"] is not None
    assert client.get(f"/api/predictions/{p1['id']}/gradcam", headers=auth_headers(op_tok)).status_code == 200

    # TEST 2: Supported biomedical waste on different backgrounds (white studio, blue tray, dark countertop) -> ACCEPT
    for bg_name, rgb in [("white", (250, 250, 250)), ("blue_tray", (205, 226, 244)), ("dark_desk", (42, 46, 54))]:
        comp = _composite_background(pill_img, rgb)
        r2 = client.post(
            "/api/predictions",
            headers=auth_headers(op_tok),
            data={"image": (_to_png_bytes(comp), f"pill_{bg_name}.png")},
            content_type="multipart/form-data",
        )
        assert r2.status_code == 201
        p2 = r2.get_json()["prediction"]
        assert p2["decision_category"] == "ACCEPT", f"Expected ACCEPT on {bg_name}, got {p2}"
        assert p2["predicted_class"] == "pill"
        assert p2["image_quality_status"] == "SUITABLE"

    # TEST 3, 4, 5: Wrong / unrelated non-biomedical objects (mobile phone, toy, furniture) -> REJECT-UNKNOWN
    for label, probe_img in [
        ("phone.png", _make_mobile_phone_image()),
        ("toy.png", _make_toy_blocks_image()),
        ("furniture.png", _make_furniture_chair_image()),
    ]:
        rood = client.post(
            "/api/predictions",
            headers=auth_headers(op_tok),
            data={"image": (_to_png_bytes(probe_img), label)},
            content_type="multipart/form-data",
        )
        assert rood.status_code == 201
        po = rood.get_json()["prediction"]
        assert po["final_decision"] == "REJECT-UNKNOWN", f"{label} unexpectedly yielded {po}"
        assert po["predicted_class"] is None

    # TEST 6: Unsupported / cross-domain biomedical waste (Case C) -> withhold auto-class & route to MANUAL REVIEW
    cfg = json.loads((REPO_ROOT / "backend" / "models" / "v2" / "model_config_v2.json").read_text(encoding="utf-8"))
    ood_params = cfg["ood_params"]
    classes = cfg["class_names"]
    c2g = cfg["class_to_waste_group"]
    case_c = make_decision(
        calibrated_probs=np.eye(len(classes))[0] * 0.44 + np.ones(len(classes)) * (0.56 / len(classes)),
        predicted_class_idx=0,
        class_names=classes,
        class_to_waste_group=c2g,
        energy_score=-2.4,
        s_e_score=2.4,
        predictive_entropy=2.2,
        mutual_information=0.07,
        ood_params=ood_params,
        feature_similarity=0.505,  # Biomedical-proximate (> tau_knn_hard 0.444, < tau_knn 0.530)
        image_quality={"image_quality_status": "SUITABLE", "suitable_for_accept": True, "issues": []},
    )
    assert case_c["decision_category"] == "MANUAL REVIEW"
    assert case_c["withhold_prediction"] is True
    assert case_c["case_type"] == "CASE_C_UNSUPPORTED_OR_CROSS_DOMAIN"

    # TEST 7: Blurry biomedical waste image -> MANUAL REVIEW (withhold auto-class, never false ACCEPT or non-medical REJECT-UNKNOWN)
    with Image.open(syr_img) as im:
        blurry_syr = im.convert("RGB").filter(ImageFilter.GaussianBlur(radius=6))
    r7 = client.post(
        "/api/predictions",
        headers=auth_headers(op_tok),
        data={"image": (_to_png_bytes(blurry_syr), "blurry_syringe.png")},
        content_type="multipart/form-data",
    )
    assert r7.status_code == 201
    p7 = r7.get_json()["prediction"]
    assert p7["decision_category"] == "MANUAL REVIEW"
    assert p7["final_decision"] == "HUMAN REVIEW"
    assert p7["predicted_class"] is None
    assert p7["review_status"] == "pending"

    # TEST 8: Invalid / corrupted upload -> HTTP 400
    bad = client.post(
        "/api/predictions",
        headers=auth_headers(op_tok),
        data={"image": (io.BytesIO(b"corrupt-bytes"), "broken.jpg")},
        content_type="multipart/form-data",
    )
    assert bad.status_code == 400

    # TEST 9, 10, 11: Auth `/me`, History, Analysis JSON, Grad-CAM & Uncertainty verified
    me = client.get("/api/auth/me", headers=auth_headers(op_tok))
    assert me.status_code == 200
    hist = client.get("/api/operator/predictions", headers=auth_headers(op_tok))
    assert hist.status_code == 200
    assert len(hist.get_json()["predictions"]) >= 8

    analysis = client.get(f"/api/predictions/{p1['id']}/analysis", headers=auth_headers(op_tok))
    assert analysis.status_code == 200
    aj = analysis.get_json()
    assert aj["uncertainty_signals"]["mutual_information"] is not None
    assert aj["open_set_signals"]["ood_score"] is not None
    assert aj["quality_details"]["recommended_action"]

    # GPU execution verification when CUDA hardware is available
    if torch.cuda.is_available():
        svc = app.extensions["safe_sort_prediction_service"]
        assert svc._device.type == "cuda"
