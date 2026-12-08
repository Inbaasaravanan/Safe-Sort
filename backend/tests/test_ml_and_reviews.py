import io
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

# Allow importing ml_training package from repository root during pytest
REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.extensions import db  # noqa: E402
from app.ml.decision_engine import make_decision  # noqa: E402
from app.models import ModelMetadata  # noqa: E402
from ml_training.calibration.temperature_scaling import fit_temperature  # noqa: E402
from ml_training.ood.energy_ood import (  # noqa: E402
    compute_energy_scores,
    fit_validation_ood_parameters,
)
from ml_training.ood.mc_dropout import mc_dropout_predict  # noqa: E402
from ml_training.training.model import build_efficientnet_b0, set_mc_dropout_mode  # noqa: E402
from tests.conftest import auth_headers  # noqa: E402


def test_temperature_scaling_calibrates_without_changing_accuracy():
    torch.manual_seed(0)
    # Construct deliberately overconfident validation logits
    labels = torch.tensor([0, 1, 2, 0, 1, 2, 0, 1, 2, 0])
    logits = torch.tensor(
        [
            [8.0, 0.1, 0.1],
            [0.1, 8.0, 0.1],
            [0.1, 0.1, 8.0],
            [0.2, 6.0, 0.1],  # wrong confident prediction
            [0.1, 7.5, 0.2],
            [0.1, 0.2, 7.0],
            [7.2, 0.1, 0.1],
            [5.5, 0.2, 0.1],  # wrong confident prediction
            [0.2, 0.1, 6.5],
            [7.0, 0.2, 0.1],
        ]
    )

    raw_preds = logits.argmax(dim=1)
    report = fit_temperature(logits, labels)
    scaled_preds = (logits / report["temperature"]).argmax(dim=1)

    assert torch.equal(raw_preds, scaled_preds)
    assert report["temperature"] > 1.0
    assert report["after"]["nll"] <= report["before"]["nll"]


def test_mc_dropout_keeps_batchnorm_in_eval_mode():
    model = build_efficientnet_b0(num_classes=4, dropout_p=0.5, pretrained=False)
    set_mc_dropout_mode(model)

    bn_modules = [m for m in model.modules() if isinstance(m, torch.nn.BatchNorm2d)]
    dropout_modules = [m for m in model.modules() if isinstance(m, torch.nn.Dropout)]

    assert len(bn_modules) > 0
    assert len(dropout_modules) > 0
    assert all(not m.training for m in bn_modules)
    assert all(m.training for m in dropout_modules)

    x = torch.randn(2, 3, 224, 224)
    out = mc_dropout_predict(model, x, temperature=1.0, n_passes=5)
    assert out["mean_probs"].shape == (2, 4)
    assert np.allclose(out["mean_probs"].sum(axis=1), 1.0, atol=1e-5)
    assert np.all(out["predictive_entropy"] >= 0.0)
    assert np.all(out["mutual_information"] >= 0.0)


def test_energy_ood_and_decision_engine_four_outcomes():
    in_logits = torch.tensor([[10.0, 0.5, 0.2], [0.1, 9.5, 0.3]])
    ood_logits = torch.tensor([[0.2, 0.1, 0.0], [0.0, 0.1, -0.1]])

    _, s_e_in = compute_energy_scores(in_logits)
    _, s_e_ood = compute_energy_scores(ood_logits)
    assert np.mean(s_e_in) > np.mean(s_e_ood)

    ood_params = fit_validation_ood_parameters(
        val_s_e=np.array([9.5, 10.0, 10.2, 9.8]),
        val_mi=np.array([0.01, 0.02, 0.015, 0.01]),
        rho=0.95,
        lambda_weight=0.5,
    )

    classes = ["class_a", "class_b"]
    mapping = {"class_a": "General", "class_b": "Sharps"}

    # 1. ACCEPT
    d_accept = make_decision(
        calibrated_probs=np.array([0.96, 0.04]),
        predicted_class_idx=0,
        class_names=classes,
        class_to_waste_group=mapping,
        energy_score=-10.0,
        s_e_score=10.0,
        predictive_entropy=0.1,
        mutual_information=0.01,
        ood_params=ood_params,
    )
    assert d_accept["final_decision"] == "ACCEPT"

    # 2. REJECT-UNKNOWN
    d_unknown = make_decision(
        calibrated_probs=np.array([0.55, 0.45]),
        predicted_class_idx=0,
        class_names=classes,
        class_to_waste_group=mapping,
        energy_score=-1.0,
        s_e_score=1.0,
        predictive_entropy=0.68,
        mutual_information=0.20,
        ood_params=ood_params,
    )
    assert d_unknown["final_decision"] == "REJECT-UNKNOWN"

    # 3. REJECT-UNCERTAIN
    d_uncertain = make_decision(
        calibrated_probs=np.array([0.52, 0.48]),
        predicted_class_idx=0,
        class_names=classes,
        class_to_waste_group=mapping,
        energy_score=-10.0,
        s_e_score=10.0,
        predictive_entropy=0.69,
        mutual_information=0.60,
        ood_params=ood_params,
    )
    assert d_uncertain["final_decision"] == "REJECT-UNCERTAIN"

    # 4. HUMAN REVIEW (borderline confidence triggers escalation)
    d_review = make_decision(
        calibrated_probs=np.array([0.62, 0.38]),
        predicted_class_idx=0,
        class_names=classes,
        class_to_waste_group=mapping,
        energy_score=-10.0,
        s_e_score=10.0,
        predictive_entropy=0.66,
        mutual_information=0.10,
        ood_params=ood_params,
    )
    assert d_review["final_decision"] == "HUMAN REVIEW"


def test_end_to_end_prediction_gradcam_and_supervisor_review_flow(client, app, admin_user):
    # Create an isolated synthetic PyTorch EfficientNet-B0 checkpoint ONLY inside test temp dir
    with app.app_context():
        model_dir = Path(app.config["MODEL_DIR"])
        model_dir.mkdir(parents=True, exist_ok=True)
        ckpt_path = model_dir / "efficientnet_b0_medbin.pth"

        model = build_efficientnet_b0(num_classes=2, dropout_p=0.3, pretrained=False)
        bundle = {
            "architecture": "EfficientNet-B0",
            "mode": "test_bundle",
            "input_size": 224,
            "dropout_p": 0.3,
            "mc_passes": 3,
            "class_names": ["syringe", "bandage"],
            "class_to_waste_group": {"syringe": "Sharps", "bandage": "Infectious"},
            "calibration": {"temperature": 1.0},
            "ood_params": {
                "rho": 0.95,
                "lambda_weight": 0.5,
                "tau_open": -5.0,
                "s_e_threshold": -100.0,
                "stats": {"mu_e": 0.0, "sigma_e": 1.0, "mu_mi": 0.0, "sigma_mi": 1.0},
            },
            "state_dict": model.state_dict(),
        }
        torch.save(bundle, ckpt_path)

        meta = ModelMetadata.query.first()
        meta.model_file_path = str(ckpt_path)
        meta.model_status = "calibrated_ready"
        meta.calibration_temperature = 1.0
        meta.ood_threshold = -5.0
        meta.training_date = datetime.now(timezone.utc)
        db.session.commit()

    # Register & approve supervisor, register operator
    client.post(
        "/api/auth/register",
        json={
            "name": "Op Inference",
            "email": "op_inf@safesort.test",
            "password": "Password123",
            "requested_role": "operator",
        },
    )
    sup_reg = client.post(
        "/api/auth/register",
        json={
            "name": "Sup Reviewer",
            "email": "sup_rev@safesort.test",
            "password": "Password123",
            "requested_role": "supervisor",
        },
    ).get_json()["user"]

    admin_tok = client.post(
        "/api/auth/login",
        json={"email": "admin@safesort.test", "password": "AdminPass123"},
    ).get_json()["token"]
    client.patch(
        f"/api/admin/users/{sup_reg['id']}",
        headers=auth_headers(admin_tok),
        json={"account_status": "active"},
    )

    op_tok = client.post(
        "/api/auth/login",
        json={"email": "op_inf@safesort.test", "password": "Password123"},
    ).get_json()["token"]
    sup_tok = client.post(
        "/api/auth/login",
        json={"email": "sup_rev@safesort.test", "password": "Password123"},
    ).get_json()["token"]

    # Create valid in-memory PNG
    img_buf = io.BytesIO()
    Image.new("RGB", (128, 128), color=(120, 180, 160)).save(img_buf, format="PNG")
    img_buf.seek(0)

    pred_resp = client.post(
        "/api/predictions",
        headers=auth_headers(op_tok),
        data={"image": (img_buf, "test_waste.png")},
        content_type="multipart/form-data",
    )
    assert pred_resp.status_code == 201
    pred_data = pred_resp.get_json()["prediction"]
    pred_id = pred_data["id"]
    assert pred_data["final_decision"] in {
        "ACCEPT",
        "REJECT-UNKNOWN",
        "REJECT-UNCERTAIN",
        "HUMAN REVIEW",
    }
    assert pred_data["gradcam_path"] is not None

    # Image and Grad-CAM endpoints serve real PNG/image bytes
    img_resp = client.get(
        f"/api/predictions/{pred_id}/image", headers=auth_headers(op_tok)
    )
    assert img_resp.status_code == 200
    assert len(img_resp.data) > 0

    cam_resp = client.get(
        f"/api/predictions/{pred_id}/gradcam", headers=auth_headers(op_tok)
    )
    assert cam_resp.status_code == 200
    assert len(cam_resp.data) > 0

    # Escalate for human review if not automatically queued
    if pred_data["final_decision"] != "HUMAN REVIEW":
        esc = client.post(
            f"/api/predictions/{pred_id}/request-review",
            headers=auth_headers(op_tok),
        )
        assert esc.status_code == 201

    pending = client.get("/api/reviewer/pending", headers=auth_headers(sup_tok))
    assert pending.status_code == 200
    assert len(pending.get_json()["reviews"]) == 1

    rev_submit = client.post(
        f"/api/reviewer/review/{pred_id}",
        headers=auth_headers(sup_tok),
        json={
            "review_status": "corrected",
            "final_verified_class": "syringe",
            "comments": "Verified needle/syringe item.",
        },
    )
    assert rev_submit.status_code == 200
    rev_json = rev_submit.get_json()["review"]
    assert rev_json["review_status"] == "corrected"
    assert rev_json["final_verified_class"] == "syringe"
    assert rev_json["reviewer_id"] == sup_reg["id"]

    # Admin analytics reflects real DB counts
    analytics = client.get("/api/admin/analytics", headers=auth_headers(admin_tok))
    assert analytics.status_code == 200
    assert len(analytics.get_json()["decision_distribution"]) == 1


def test_real_calibrated_medbin_model_end_to_end_prediction(client, app):
    real_ckpt = REPO_ROOT / "backend" / "models" / "efficientnet_b0_medbin_calibrated.pth"
    sample_dir = REPO_ROOT / "ml_training" / "processed_dataset" / "test" / "syringe"
    if not real_ckpt.is_file() or not sample_dir.is_dir():
        pytest.skip("Calibrated MedBin checkpoint or processed test sample not available.")

    sample_img = next(sample_dir.glob("*.png"))

    with app.app_context():
        meta = ModelMetadata.query.first()
        meta.model_file_path = str(real_ckpt)
        meta.model_status = "calibrated_ready"
        db.session.commit()

    client.post(
        "/api/auth/register",
        json={
            "name": "Real Model Op",
            "email": "real_op@safesort.test",
            "password": "Password123",
            "requested_role": "operator",
        },
    )
    op_tok = client.post(
        "/api/auth/login",
        json={"email": "real_op@safesort.test", "password": "Password123"},
    ).get_json()["token"]

    with sample_img.open("rb") as f:
        resp = client.post(
            "/api/predictions",
            headers=auth_headers(op_tok),
            data={"image": (f, sample_img.name)},
            content_type="multipart/form-data",
        )
    assert resp.status_code == 201
    pred = resp.get_json()["prediction"]
    assert pred["final_decision"] in {
        "ACCEPT",
        "REJECT-UNKNOWN",
        "REJECT-UNCERTAIN",
        "HUMAN REVIEW",
    }
    assert pred["raw_confidence"] is not None
    assert pred["calibrated_confidence"] is not None
    assert pred["energy_score"] is not None
    assert pred["mutual_information"] is not None
    assert pred["gradcam_path"] is not None
    assert (
        client.get(
            f"/api/predictions/{pred['id']}/gradcam", headers=auth_headers(op_tok)
        ).status_code
        == 200
    )
