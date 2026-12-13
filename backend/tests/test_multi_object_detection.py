import io
import json
import secrets
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFilter

from app import create_app
from app.extensions import db
from app.ml.localizer_service import deduplicate_proposals
from app.models import Prediction, PredictionObject, Review, User

BACKEND_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = BACKEND_ROOT.parent
REAL_MODELS_DIR = BACKEND_ROOT / "models"
V3_CKPT = REAL_MODELS_DIR / "v3" / "efficientnet_b0_safesort_v3_expanded.pth"
LOCALIZER_CKPT = REAL_MODELS_DIR / "v3" / "medbin_localizer_v3.pth"

SINGLE_SYRINGE_IMG = (
    BACKEND_ROOT
    / "uploads"
    / "1d5185db7133474c9c25c7459455653f_Thin_medical_syringe_isolated_on_white.jpg"
)
MULTI_BIOMED_IMG_1 = (
    PROJECT_ROOT
    / "ml_training"
    / "dataset"
    / "test"
    / "IMG_E0123_JPG.rf.5383212c84972d718e440de09e35d85a.jpg"
)
MULTI_BIOMED_IMG_2 = (
    PROJECT_ROOT
    / "ml_training"
    / "dataset"
    / "test"
    / "IMG_0184_JPG.rf.7397e23b4d701eae5e2672fd92d48ab6.jpg"
)
OVERLAP_BIOMED_IMG = (
    PROJECT_ROOT
    / "ml_training"
    / "dataset"
    / "test"
    / "IMG_20240504_174751_jpg.rf.0eb03b7fb7d8437048e0b1266afbf955.jpg"
)
OOD_PROBE_1 = BACKEND_ROOT / "uploads" / "3b9ba9af7c2c4877973476b5bda04c25_ood_probe.png"
OOD_PROBE_2 = BACKEND_ROOT / "uploads" / "5860d4078026422fa6832c21ea44d694_test2_checkerboard_ood.png"


def _image_to_bytes(image: Image.Image, fmt: str = "PNG") -> io.BytesIO:
    buf = io.BytesIO()
    image.save(buf, format=fmt)
    buf.seek(0)
    return buf


def _file_to_bytes(path: Path) -> io.BytesIO:
    return io.BytesIO(path.read_bytes())


def _create_multi_object_test_app(tmp_path: Path, enable_multi: bool = True):
    return create_app(
        "testing",
        test_config={
            "SECRET_KEY": secrets.token_hex(32),
            "JWT_SECRET_KEY": secrets.token_hex(32),
            "SQLALCHEMY_DATABASE_URI": f"sqlite:///{(tmp_path / 'multi_test.db').as_posix()}",
            "UPLOAD_FOLDER": tmp_path / "uploads",
            "GRADCAM_FOLDER": tmp_path / "gradcam",
            "MODEL_DIR": REAL_MODELS_DIR,
            "CALIBRATED_THRESHOLDS_PATH": REAL_MODELS_DIR / "v3" / "calibrated_thresholds_v3.json",
            "USE_V3_EXPANDED_MODEL": True,
            "USE_ROBUST_FOREGROUND_PREPROCESSING": True,
            "USE_FOREGROUND_AWARE_QUALITY": True,
            "USE_CALIBRATED_THRESHOLDS": True,
            "USE_GPU_KNN_AND_BATCHED_MC": True,
            "USE_INDIAN_BMW_RULES": True,
            "USE_CONTEXT_DEPENDENT_BMW_REVIEW": True,
            "USE_LOW_QUALITY_DECISION": True,
            "USE_LOCALIZER_DETECTOR": True,
            "USE_V2_SECONDARY_VERIFIER": True,
            "USE_MULTI_OBJECT_DETECTION": enable_multi,
        },
    )


def _register_and_login(client, email: str, password: str = "SafePass123"):
    reg = client.post(
        "/api/auth/register",
        json={
            "name": "Multi Object Tester",
            "email": email,
            "password": password,
            "requested_role": "operator",
        },
    )
    assert reg.status_code == 201
    login = client.post("/api/auth/login", json={"email": email, "password": password})
    assert login.status_code == 200
    token = login.get_json()["token"]
    return {"Authorization": f"Bearer {token}"}


def test_part_containment_nms_suppresses_nested_subparts_but_keeps_neighbors():
    proposals = [
        {"bbox": [50, 50, 350, 260], "score": 0.88, "area_ratio": 0.25},
        {"bbox": [70, 80, 140, 140], "score": 0.91, "area_ratio": 0.014},  # nested small tip inside primary object
        {"bbox": [370, 60, 560, 280], "score": 0.79, "area_ratio": 0.16},  # distinct adjacent object
    ]
    kept = deduplicate_proposals(proposals, nms_iou=0.42, containment_iom=0.55, max_part_area_ratio=0.45)
    assert len(kept) == 2
    bboxes = [item["bbox"] for item in kept]
    assert [50, 50, 350, 260] in bboxes
    assert [370, 60, 560, 280] in bboxes


@pytest.mark.skipif(
    not (V3_CKPT.is_file() and LOCALIZER_CKPT.is_file() and SINGLE_SYRINGE_IMG.is_file() and MULTI_BIOMED_IMG_1.is_file()),
    reason="Real V3, localizer checkpoints, or test images are unavailable.",
)
def test_multi_object_scenarios_a_to_e_and_single_image_preservation(tmp_path):
    app = _create_multi_object_test_app(tmp_path, enable_multi=True)
    with app.app_context():
        client = app.test_client()
        op1_headers = _register_and_login(client, "op1_multi@safesort.test")
        op2_headers = _register_and_login(client, "op2_multi@safesort.test")

        # Scenario A: Single thin syringe photo -> localized crop yields accurate syringe prediction + single object record
        resp_a = client.post(
            "/api/predictions",
            headers=op1_headers,
            data={
                "image": (_file_to_bytes(SINGLE_SYRINGE_IMG), "syringe_single.jpg"),
                "inspection_mode": "auto",
            },
            content_type="multipart/form-data",
        )
        assert resp_a.status_code == 201
        pred_a = resp_a.get_json()["prediction"]
        print(f"\n[A Single Syringe] count={pred_a['object_count']} multi={pred_a['is_multi_object']} class={pred_a['predicted_class']} decision={pred_a['final_decision']} objects={[(o['object_number'], o['bbox'], o['predicted_class'], round(o['calibrated_confidence'], 3), o['final_decision']) for o in pred_a['detected_objects']]}")
        assert pred_a["object_count"] == 1
        assert pred_a["is_multi_object"] is False
        assert pred_a["predicted_class"] == "syringe"
        assert len(pred_a["detected_objects"]) == 1
        assert len(pred_a["detected_objects"][0]["bbox"]) == 4

        crop_resp = client.get(f"/api/predictions/{pred_a['id']}/objects/1/crop", headers=op1_headers)
        assert crop_resp.status_code == 200
        gcam_resp = client.get(f"/api/predictions/{pred_a['id']}/objects/1/gradcam", headers=op1_headers)
        assert gcam_resp.status_code == 200

        # Scenario A2: Explicit single mode preserves whole-image classification workflow
        resp_single_mode = client.post(
            "/api/predictions",
            headers=op1_headers,
            data={
                "image": (_file_to_bytes(SINGLE_SYRINGE_IMG), "syringe_forced_single.jpg"),
                "inspection_mode": "single",
            },
            content_type="multipart/form-data",
        )
        assert resp_single_mode.status_code == 201
        pred_sm = resp_single_mode.get_json()["prediction"]
        assert pred_sm["is_multi_object"] is False
        assert pred_sm["detected_objects"] == []

        # Scenario B: Multi-object biomedical waste tray (IMG_E0123: syringe, paperbox x2, plastic_medical_bottle)
        resp_b = client.post(
            "/api/predictions",
            headers=op1_headers,
            data={
                "image": (_file_to_bytes(MULTI_BIOMED_IMG_1), "multi_tray.jpg"),
                "inspection_mode": "multi",
            },
            content_type="multipart/form-data",
        )
        assert resp_b.status_code == 201
        pred_b = resp_b.get_json()["prediction"]
        print(f"[B Multi-Object IMG_E0123] count={pred_b['object_count']} multi={pred_b['is_multi_object']} parent={pred_b['final_decision']} summary={pred_b.get('detection_summary')} objects={[(o['object_number'], o['bbox'], o['predicted_class'], round(o['calibrated_confidence'], 3), round(o['mutual_information'], 4), o['final_decision']) for o in pred_b['detected_objects']]}")
        assert pred_b["is_multi_object"] is True
        assert pred_b["object_count"] >= 2
        assert len(pred_b["detected_objects"]) == pred_b["object_count"]

        db_objects = PredictionObject.query.filter_by(prediction_id=pred_b["id"]).order_by(PredictionObject.object_index).all()
        assert len(db_objects) == pred_b["object_count"]
        for obj in pred_b["detected_objects"]:
            assert obj["final_decision"] in {"ACCEPT", "REJECT-UNKNOWN", "REJECT-UNCERTAIN", "HUMAN REVIEW"}
            assert len(obj["bbox"]) == 4
            assert obj["calibrated_confidence"] is not None
            assert obj["mutual_information"] is not None
            assert client.get(f"/api/predictions/{pred_b['id']}/objects/{obj['object_number']}/crop", headers=op1_headers).status_code == 200
            assert client.get(f"/api/predictions/{pred_b['id']}/objects/{obj['object_number']}/gradcam", headers=op1_headers).status_code == 200

        # Verify RBAC isolation for per-object crop and gradcam routes
        assert client.get(f"/api/predictions/{pred_b['id']}/objects/1/crop", headers=op2_headers).status_code == 403
        assert client.get(f"/api/predictions/{pred_b['id']}/objects/1/gradcam", headers=op2_headers).status_code == 403

        # Scenario C: Overlapping biomedical waste objects image -> multiple detections without duplicate IoU explosion
        if OVERLAP_BIOMED_IMG.is_file():
            resp_c = client.post(
                "/api/predictions",
                headers=op1_headers,
                data={"image": (_file_to_bytes(OVERLAP_BIOMED_IMG), "overlap_waste.jpg")},
                content_type="multipart/form-data",
            )
            assert resp_c.status_code == 201
            pred_c = resp_c.get_json()["prediction"]
            print(f"[C Overlapping] count={pred_c['object_count']} objects={[(o['object_number'], o['bbox'], o['predicted_class'], o['final_decision']) for o in pred_c['detected_objects']]}")
            assert pred_c["object_count"] >= 2
            # No excessive overlapping duplicates
            boxes = [o["bbox"] for o in pred_c["detected_objects"]]
            for i in range(len(boxes)):
                for j in range(i + 1, len(boxes)):
                    b1, b2 = boxes[i], boxes[j]
                    ix1, iy1 = max(b1[0], b2[0]), max(b1[1], b2[1])
                    ix2, iy2 = min(b1[2], b2[2]), min(b1[3], b2[3])
                    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
                    area1 = max(1, (b1[2] - b1[0]) * (b1[3] - b1[1]))
                    area2 = max(1, (b2[2] - b2[0]) * (b2[3] - b2[1]))
                    iou = inter / max(1, area1 + area2 - inter)
                    assert iou <= 0.43

        # Scenario D1: Empty background frame -> "No biomedical waste objects detected." (zero background classification)
        wood_bg = np.full((384, 384, 3), (185, 162, 132), dtype=np.uint8)
        empty_img = Image.fromarray(wood_bg)
        resp_empty = client.post(
            "/api/predictions",
            headers=op1_headers,
            data={"image": (_image_to_bytes(empty_img), "empty_table.png"), "inspection_mode": "auto"},
            content_type="multipart/form-data",
        )
        assert resp_empty.status_code == 201
        pred_empty = resp_empty.get_json()["prediction"]
        print(f"[D1 Empty BG] count={pred_empty['object_count']} decision={pred_empty['final_decision']} reason={pred_empty['rejection_reason']}")
        assert pred_empty["final_decision"] == "NO OBJECTS DETECTED"
        assert pred_empty["object_count"] == 0
        assert pred_empty["predicted_class"] is None
        assert pred_empty["detected_objects"] == []
        assert "No biomedical waste objects detected" in pred_empty["rejection_reason"]

        # Scenario D2: Unrelated non-biomedical multi-object scene -> never ACCEPT
        if OOD_PROBE_1.is_file() and OOD_PROBE_2.is_file():
            ood_canvas = Image.new("RGB", (640, 384), (218, 222, 226))
            with Image.open(OOD_PROBE_1) as p1, Image.open(OOD_PROBE_2) as p2:
                ood_canvas.paste(p1.convert("RGB").resize((220, 220)), (48, 82))
                ood_canvas.paste(p2.convert("RGB").resize((220, 220)), (360, 82))
        else:
            ood_canvas = Image.new("RGB", (512, 384), (218, 222, 226))
            draw = ImageDraw.Draw(ood_canvas)
            for row in range(8):
                for col in range(8):
                    fill = (25, 25, 25) if (row + col) % 2 == 0 else (235, 235, 235)
                    draw.rectangle([48 + col * 24, 80 + row * 24, 72 + col * 24, 104 + row * 24], fill=fill)
        resp_d = client.post(
            "/api/predictions",
            headers=op1_headers,
            data={"image": (_image_to_bytes(ood_canvas), "household_ood.png"), "inspection_mode": "multi"},
            content_type="multipart/form-data",
        )
        assert resp_d.status_code == 201
        pred_d = resp_d.get_json()["prediction"]
        print(f"[D2 Household OOD] count={pred_d['object_count']} decision={pred_d['final_decision']} objects={[(o['object_number'], o['predicted_class'], round(o['calibrated_confidence'], 3), o['final_decision']) for o in pred_d['detected_objects']]}")
        assert pred_d["final_decision"] in {"NO OBJECTS DETECTED", "REJECT-UNKNOWN", "HUMAN REVIEW"}
        for obj in pred_d["detected_objects"]:
            assert obj["final_decision"] != "ACCEPT"

        # Scenario E: Blurry / low-resolution multi-object image -> blurry detections must NOT be blindly ACCEPTed
        with Image.open(MULTI_BIOMED_IMG_1) as src:
            blurry_lowres = (
                src.convert("RGB")
                .resize((120, 90), Image.Resampling.BILINEAR)
                .resize((640, 480), Image.Resampling.BILINEAR)
                .filter(ImageFilter.GaussianBlur(radius=3.5))
            )
        resp_e = client.post(
            "/api/predictions",
            headers=op1_headers,
            data={"image": (_image_to_bytes(blurry_lowres, fmt="JPEG"), "blurry_multi.jpg"), "inspection_mode": "multi"},
            content_type="multipart/form-data",
        )
        assert resp_e.status_code == 201
        pred_e = resp_e.get_json()["prediction"]
        print(f"[E Blurry Multi] count={pred_e['object_count']} decision={pred_e['final_decision']} objects={[(o['object_number'], o['image_quality_status'], o['predicted_class'], o['final_decision']) for o in pred_e['detected_objects']]}")
        assert pred_e["final_decision"] in {"HUMAN REVIEW", "REJECT-UNKNOWN", "NO OBJECTS DETECTED"}
        if pred_e["object_count"] > 0:
            assert any(
                o["final_decision"] in {"HUMAN REVIEW", "REJECT-UNKNOWN"}
                for o in pred_e["detected_objects"]
            )
            assert pred_e["final_decision"] != "ACCEPT"

        # Scenario Error Handling: detector failure returns structured JSON error instead of crashing
        import app.ml.localizer_service as loc_mod

        def _boom(*args, **kwargs):
            raise RuntimeError("Simulated detector CUDA failure")

        original_propose = loc_mod.propose_object_rois
        loc_mod.propose_object_rois = _boom
        try:
            resp_err = client.post(
                "/api/predictions",
                headers=op1_headers,
                data={"image": (_file_to_bytes(MULTI_BIOMED_IMG_2), "detector_fail.jpg"), "inspection_mode": "multi"},
                content_type="multipart/form-data",
            )
        finally:
            loc_mod.propose_object_rois = original_propose
        assert resp_err.status_code == 500
        assert "Object detection failed" in resp_err.get_json()["error"]

        # Verify invalid inspection_mode returns 400 cleanly
        resp_bad_mode = client.post(
            "/api/predictions",
            headers=op1_headers,
            data={"image": (_file_to_bytes(SINGLE_SYRINGE_IMG), "bad_mode.jpg"), "inspection_mode": "invalid_mode"},
            content_type="multipart/form-data",
        )
        assert resp_bad_mode.status_code == 400
