import io
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image, ImageFilter

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.extensions import db  # noqa: E402
from app.ml.decision_engine import make_decision  # noqa: E402
from app.models import ModelMetadata, Prediction  # noqa: E402
from app.services.image_quality_service import assess_image_quality  # noqa: E402
from ml_training.ood.feature_ood import (  # noqa: E402
    build_training_feature_bank,
    compute_cosine_knn_scores,
    fit_multisignal_ood_calibration,
)
from tests.conftest import auth_headers  # noqa: E402


def _make_v2_ood_params():
    rng = np.random.default_rng(42)
    val_signals = {
        "knn_sim": rng.uniform(0.55, 0.92, size=80),
        "s_e": rng.uniform(2.2, 6.8, size=80),
        "msp": rng.uniform(0.58, 0.99, size=80),
        "neg_mi": -rng.uniform(0.002, 0.10, size=80),
        "neg_norm_ent": -rng.uniform(0.02, 0.52, size=80),
    }
    return fit_multisignal_ood_calibration(val_signals, rho_knn=0.95, rho_joint=0.92)


def test_image_quality_detects_tiny_blank_and_blurry_inputs():
    tiny_img = Image.new("RGB", (12, 12), color=(150, 150, 150))
    q_tiny = assess_image_quality(tiny_img)
    assert q_tiny["image_quality_status"] == "UNSUITABLE"
    assert q_tiny["suitable_for_accept"] is False

    blank_img = Image.new("RGB", (128, 128), color=(200, 200, 200))
    q_blank = assess_image_quality(blank_img)
    assert q_blank["image_quality_status"] == "UNSUITABLE"
    assert q_blank["suitable_for_accept"] is False

    arr = np.zeros((128, 128, 3), dtype=np.uint8)
    arr[20:100, 30:90] = [220, 40, 40]
    sharp = Image.fromarray(arr)
    blurred = sharp.filter(ImageFilter.GaussianBlur(radius=18))
    q_blur = assess_image_quality(blurred)
    assert q_blur["laplacian_var"] < 15.0
    assert q_blur["suitable_for_accept"] is False


def test_feature_bank_cosine_knn_separates_distant_embeddings():
    rng = np.random.default_rng(7)
    # Two clean training clusters in R^32
    f_c0 = rng.normal(loc=[1.0] * 16 + [0.0] * 16, scale=0.08, size=(40, 32))
    f_c1 = rng.normal(loc=[0.0] * 16 + [1.0] * 16, scale=0.08, size=(40, 32))
    f_train = np.concatenate([f_c0, f_c1], axis=0).astype(np.float32)
    y_train = np.array([0] * 40 + [1] * 40)

    bank = build_training_feature_bank(f_train, y_train, num_classes=2, k_neighbors=5, fit_mahalanobis=True)
    id_query = rng.normal(loc=[1.0] * 16 + [0.0] * 16, scale=0.08, size=(5, 32)).astype(np.float32)
    ood_query = rng.normal(loc=[-1.0] * 32, scale=0.08, size=(5, 32)).astype(np.float32)

    id_res = compute_cosine_knn_scores(id_query, bank)
    ood_res = compute_cosine_knn_scores(ood_query, bank)
    assert np.mean(id_res["feature_knn_sim"]) > 0.90
    assert np.mean(ood_res["feature_knn_sim"]) < 0.0
    assert np.mean(ood_res["feature_distance"]) > 1.0


def test_v2_decision_engine_accept_manual_review_disagreement_and_reject_unknown():
    ood_params = _make_v2_ood_params()
    classes = ["syringe", "pill", "paperbox"]
    mapping = {"syringe": "Sharps", "pill": "Pharmaceutical", "paperbox": "General"}

    # 1. ACCEPT: High conf, high feature similarity, low MI, suitable quality
    d_accept = make_decision(
        calibrated_probs=np.array([0.94, 0.04, 0.02]),
        predicted_class_idx=0,
        class_names=classes,
        class_to_waste_group=mapping,
        energy_score=-5.2,
        s_e_score=5.2,
        predictive_entropy=0.18,
        mutual_information=0.01,
        ood_params=ood_params,
        feature_similarity=0.87,
        image_quality={"image_quality_status": "SUITABLE", "suitable_for_accept": True, "issues": []},
    )
    assert d_accept["final_decision"] == "ACCEPT"
    assert d_accept["decision_category"] == "ACCEPT"
    assert len(d_accept["top_3_predictions"]) == 3

    # 2. MANUAL REVIEW: Unusual known item (high feature similarity >= tau_knn, low confidence & close top-2)
    d_ambig = make_decision(
        calibrated_probs=np.array([0.52, 0.44, 0.04]),
        predicted_class_idx=0,
        class_names=classes,
        class_to_waste_group=mapping,
        energy_score=-4.8,
        s_e_score=4.8,
        predictive_entropy=0.82,
        mutual_information=0.19,
        ood_params=ood_params,
        feature_similarity=0.86,
        image_quality={"image_quality_status": "SUITABLE", "suitable_for_accept": True, "issues": []},
    )
    assert d_ambig["final_decision"] == "HUMAN REVIEW"
    assert d_ambig["decision_category"] == "MANUAL REVIEW"
    assert d_ambig["signal_disagreement"] is True

    # 3. MANUAL REVIEW: Signal disagreement (very confident softmax yet mild unfamiliar feature similarity, NOT extreme OOD)
    d_disagree = make_decision(
        calibrated_probs=np.array([0.92, 0.05, 0.03]),
        predicted_class_idx=0,
        class_names=classes,
        class_to_waste_group=mapping,
        energy_score=-5.0,
        s_e_score=5.0,
        predictive_entropy=0.25,
        mutual_information=0.02,
        ood_params=ood_params,
        feature_similarity=float(ood_params["tau_knn"]) - 0.03,
        image_quality={"image_quality_status": "SUITABLE", "suitable_for_accept": True, "issues": []},
    )
    assert d_disagree["final_decision"] == "HUMAN REVIEW"
    assert d_disagree["signal_disagreement"] is True

    # 4. MANUAL REVIEW: Unsuitable tiny/blank image is never auto-accepted even if high confidence
    d_unsuitable = make_decision(
        calibrated_probs=np.array([0.95, 0.03, 0.02]),
        predicted_class_idx=0,
        class_names=classes,
        class_to_waste_group=mapping,
        energy_score=-5.0,
        s_e_score=5.0,
        predictive_entropy=0.15,
        mutual_information=0.01,
        ood_params=ood_params,
        feature_similarity=0.88,
        image_quality={
            "image_quality_status": "UNSUITABLE",
            "suitable_for_accept": False,
            "issues": ["Near-blank image"],
        },
    )
    assert d_unsuitable["final_decision"] == "HUMAN REVIEW"
    assert d_unsuitable["decision_category"] == "MANUAL REVIEW"

    # 5. REJECT-UNKNOWN: Strong multi-signal OOD (distant features + weak OOD familiarity/energy)
    d_unknown = make_decision(
        calibrated_probs=np.array([0.42, 0.31, 0.27]),
        predicted_class_idx=0,
        class_names=classes,
        class_to_waste_group=mapping,
        energy_score=-1.5,
        s_e_score=1.5,
        predictive_entropy=1.06,
        mutual_information=0.28,
        ood_params=ood_params,
        feature_similarity=0.31,
        image_quality={"image_quality_status": "SUITABLE", "suitable_for_accept": True, "issues": []},
    )
    assert d_unknown["final_decision"] == "REJECT-UNKNOWN"
    assert d_unknown["decision_category"] == "REJECT-UNKNOWN"
    assert d_unknown["ood_status"] == "OUT_OF_DISTRIBUTION"


def test_api_upload_validation_and_calibrated_v2_end_to_end_persistence(client, app):
    client.post(
        "/api/auth/register",
        json={
            "name": "V2 Operator",
            "email": "v2_op@safesort.test",
            "password": "Password123",
            "requested_role": "operator",
        },
    )
    op_tok = client.post(
        "/api/auth/login",
        json={"email": "v2_op@safesort.test", "password": "Password123"},
    ).get_json()["token"]

    v2_ckpt = REPO_ROOT / "backend" / "models" / "v2" / "efficientnet_b0_medbin_v2_calibrated.pth"
    if not v2_ckpt.is_file():
        pytest.skip("Calibrated v2 checkpoint not present yet.")

    with app.app_context():
        meta = ModelMetadata.query.first()
        meta.model_file_path = str(v2_ckpt)
        meta.model_status = "calibrated_ready"
        db.session.commit()

    # 1. Invalid extension & corrupted / empty image rejected cleanly with HTTP 400
    bad_ext = client.post(
        "/api/predictions",
        headers=auth_headers(op_tok),
        data={"image": (io.BytesIO(b"hello"), "notes.txt")},
        content_type="multipart/form-data",
    )
    assert bad_ext.status_code == 400

    empty_img = client.post(
        "/api/predictions",
        headers=auth_headers(op_tok),
        data={"image": (io.BytesIO(b""), "empty.png")},
        content_type="multipart/form-data",
    )
    assert empty_img.status_code == 400

    corrupt_img = client.post(
        "/api/predictions",
        headers=auth_headers(op_tok),
        data={"image": (io.BytesIO(b"not-a-valid-png-stream"), "corrupt.png")},
        content_type="multipart/form-data",
    )
    assert corrupt_img.status_code == 400

    # 2. Very small 12x12 image -> stored with UNSUITABLE quality flag and never ACCEPT
    tiny_buf = io.BytesIO()
    Image.new("RGB", (12, 12), color=(90, 120, 140)).save(tiny_buf, format="PNG")
    tiny_buf.seek(0)
    tiny_resp = client.post(
        "/api/predictions",
        headers=auth_headers(op_tok),
        data={"image": (tiny_buf, "tiny.png")},
        content_type="multipart/form-data",
    )
    assert tiny_resp.status_code == 201
    tiny_pred = tiny_resp.get_json()["prediction"]
    assert tiny_pred["image_quality_status"] == "UNSUITABLE"
    assert tiny_pred["final_decision"] != "ACCEPT"

    # 3. Synthetic checkerboard OOD pattern -> detected outside MedBin gallery as REJECT-UNKNOWN
    grid = (np.indices((224, 224)).sum(axis=0) // 16) % 2
    chk = np.where(grid[:, :, None] == 0, np.array([15, 220, 40]), np.array([230, 30, 210])).astype(np.uint8)
    ood_buf = io.BytesIO()
    Image.fromarray(chk).save(ood_buf, format="PNG")
    ood_buf.seek(0)
    ood_resp = client.post(
        "/api/predictions",
        headers=auth_headers(op_tok),
        data={"image": (ood_buf, "checkerboard_ood.png")},
        content_type="multipart/form-data",
    )
    assert ood_resp.status_code == 201
    ood_pred = ood_resp.get_json()["prediction"]
    assert ood_pred["final_decision"] == "REJECT-UNKNOWN"
    assert ood_pred["decision_category"] == "REJECT-UNKNOWN"
    assert ood_pred["feature_similarity"] is not None
    assert len(ood_pred["top_3_predictions"]) == 3

    # 4. Real known MedBin test image (>=32px suitable pill crop) -> ACCEPT with persisted DB fields & /analysis endpoint
    sample_dir = REPO_ROOT / "ml_training" / "processed_dataset" / "test" / "pill"
    if sample_dir.is_dir():
        suitable_crops = [
            p for p in sorted(sample_dir.glob("*.png"))
            if min(Image.open(p).size) >= 32
        ]
        sample_img = suitable_crops[0]
        with sample_img.open("rb") as f:
            id_resp = client.post(
                "/api/predictions",
                headers=auth_headers(op_tok),
                data={"image": (f, sample_img.name)},
                content_type="multipart/form-data",
            )
        assert id_resp.status_code == 201
        id_pred = id_resp.get_json()["prediction"]
        assert id_pred["final_decision"] == "ACCEPT"
        assert id_pred["predicted_class"] == "pill"
        assert id_pred["waste_category"] == "Pharmaceutical"
        assert id_pred["feature_similarity"] is not None and id_pred["feature_similarity"] > 0.5
        assert len(id_pred["top_3_predictions"]) == 3

        analysis_resp = client.get(
            f"/api/predictions/{id_pred['id']}/analysis",
            headers=auth_headers(op_tok),
        )
        assert analysis_resp.status_code == 200
        a_json = analysis_resp.get_json()
        assert "uncertainty_signals" in a_json
        assert "open_set_signals" in a_json

    # 5. Held-out P1 class & Dataset v2 integrity verification + endpoint sweep
    v2_rep = REPO_ROOT / "ml_training" / "reports" / "v2" / "dataset_v2_report.json"
    p1_rep = REPO_ROOT / "ml_training" / "reports" / "v2" / "p1_split_report.json"
    p1_open_rep = REPO_ROOT / "ml_training" / "reports" / "v2" / "p1_openset_report.json"
    if v2_rep.is_file():
        import json
        d2 = json.loads(v2_rep.read_text(encoding="utf-8"))
        assert d2["cleaning_audit"]["excluded_counts"]["tiny_mask_area"] == 177
        assert d2["cleaning_audit"]["excluded_counts"]["exact_duplicate_crop"] == 14
        for pair, ck in d2["leakage_checks"].items():
            assert ck["shared_source_prefixes"] == 0, f"v2 {pair} leaked"
            assert ck["shared_crop_sha256"] == 0, f"v2 {pair} crop hash leaked"
    if p1_rep.is_file():
        import json
        p1 = json.loads(p1_rep.read_text(encoding="utf-8"))
        assert p1["num_known_classes"] == 32
        assert p1["num_unknown_classes"] == 5
        for pair, ck in p1["leakage_checks"].items():
            assert ck["shared_source_prefixes"] == 0, f"p1 {pair} leaked"
    if p1_open_rep.is_file():
        import json
        p1o = json.loads(p1_open_rep.read_text(encoding="utf-8"))
        assert p1o["p1_metrics_summary"]["unknown_reject_unknown_rate"] >= 0.85
        assert p1o["p1_metrics_summary"]["unknown_false_acceptance_rate"] <= 0.10
        assert p1o["p1_signal_ablation"]["multisignal_ood_familiarity"]["auroc"] >= 0.95

    # Verify remaining operator & system endpoints cleanly
    assert client.get("/api/health").status_code == 200
    assert client.get("/api/model/status").status_code == 200
    assert client.get("/api/dataset/status").status_code == 200
    assert client.get("/api/operator/dashboard", headers=auth_headers(op_tok)).status_code == 200
    assert len(client.get("/api/operator/predictions", headers=auth_headers(op_tok)).get_json()["predictions"]) >= 2

    with app.app_context():
        assert Prediction.query.count() >= 2
