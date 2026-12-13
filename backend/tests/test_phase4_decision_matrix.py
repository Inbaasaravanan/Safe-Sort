import json
import numpy as np
import torch
import torch.nn as nn

from app.ml.decision_engine import (
    DEFAULT_COST_MATRIX,
    WASTE_GROUPS,
    make_decision,
    resolve_cost_matrix,
)
from app.services.rejection_service import evaluate_rejection_policy
from app.services.uncertainty_service import estimate_mc_uncertainty


def _dummy_v2_ood_params() -> dict:
    return {
        "version": "safesort_v2_multisignal",
        "stats_v2": {
            "knn_sim": {"mu": 0.78, "sigma": 0.08},
            "s_e": {"mu": 3.2, "sigma": 0.8},
            "msp": {"mu": 0.90, "sigma": 0.10},
            "neg_mi": {"mu": -0.02, "sigma": 0.02},
            "neg_norm_ent": {"mu": -0.10, "sigma": 0.12},
        },
        "weights": {"s_e": 0.4, "knn_sim": 0.4, "neg_mi": 0.2},
        "ood_familiarity_weights": {"s_e": 0.5, "knn_sim": 0.5},
        "tau_knn": 0.55,
        "tau_knn_hard": 0.40,
        "tau_ood_familiarity": -1.75,
        "tau_ood_familiarity_hard": -2.40,
        "tau_reliability_v2": -1.80,
        "s_e_threshold": 1.25,
        "tau_norm_ent_p95": 0.45,
    }


def _dummy_probs(num_classes: int, top_idx: int, top_prob: float, second_idx: int = 1, second_prob: float = 0.02):
    probs = np.full(num_classes, max(1e-6, (1.0 - top_prob - second_prob) / max(num_classes - 2, 1)), dtype=np.float64)
    probs[top_idx] = top_prob
    probs[second_idx] = second_prob
    probs /= probs.sum()
    return probs


def test_mc_uncertainty_reports_predictive_variance_on_split_and_spatial_paths():
    class TinyNet(nn.Module):
        def __init__(self, spatial_dropout: bool = False):
            super().__init__()
            blocks = [nn.Conv2d(3, 8, kernel_size=3, padding=1), nn.BatchNorm2d(8), nn.ReLU()]
            if spatial_dropout:
                blocks.append(nn.Dropout2d(p=0.3))
            self.features = nn.Sequential(*blocks)
            self.avgpool = nn.AdaptiveAvgPool2d(1)
            self.classifier = nn.Sequential(nn.Dropout(p=0.4), nn.Linear(8, 5))

        def forward(self, x):
            f = torch.flatten(self.avgpool(self.features(x)), 1)
            return self.classifier(f)

    torch.manual_seed(7)
    x = torch.randn(1, 3, 16, 16)
    head_only = TinyNet(spatial_dropout=False)
    spatial = TinyNet(spatial_dropout=True)

    res_split = estimate_mc_uncertainty(head_only, x, temperature=1.0, n_passes=12, batched=True)
    res_spatial = estimate_mc_uncertainty(spatial, x, temperature=1.0, n_passes=12, batched=True)

    for res in (res_split, res_spatial):
        assert "predictive_variance" in res
        assert "top_class_variance" in res
        assert 0.0 <= res["predictive_variance"] <= 1.0
        assert 0.0 <= res["top_class_variance"] <= 1.0
        assert res["predictive_variance"] > 0.0


def test_configurable_cost_matrix_and_c_rej_policy():
    classes = ["syringe", "gauze", "pill", "glove", "general_item"]
    c2g = {
        "syringe": "Sharps",
        "gauze": "Infectious",
        "pill": "Pharmaceutical",
        "glove": "General",
        "general_item": "General",
    }
    ood_params = _dummy_v2_ood_params()
    # Prediction leans General (idx=4, p=0.72) with non-trivial weight on Sharps (idx=0, p=0.22)
    probs = _dummy_probs(5, top_idx=4, top_prob=0.72, second_idx=0, second_prob=0.22)

    # Under default policy (cost Sharps->General = 10 -> E[cost] >= 2.2 > c_rej=2.0), triggers HUMAN REVIEW
    dec_default = evaluate_rejection_policy(
        calibrated_probs=probs,
        predicted_class_idx=4,
        class_names=classes,
        class_to_waste_group=c2g,
        energy_score=-3.5,
        s_e_score=3.5,
        predictive_entropy=0.7,
        mutual_information=0.01,
        ood_params=ood_params,
        feature_similarity=0.82,
        c_rej=2.0,
    )
    assert dec_default["final_decision"] == "HUMAN REVIEW"
    assert dec_default["hazard_cost_policy"]["c_rej"] == 2.0
    assert "not an official WHO mandate" in dec_default["hazard_cost_policy"]["policy_origin"]

    # Custom higher penalty matrix should preserve override provenance cleanly
    custom_cm = DEFAULT_COST_MATRIX.copy()
    custom_cm[0, 4] = 15.0
    dec_custom = evaluate_rejection_policy(
        calibrated_probs=probs,
        predicted_class_idx=4,
        class_names=classes,
        class_to_waste_group=c2g,
        energy_score=-3.5,
        s_e_score=3.5,
        predictive_entropy=0.7,
        mutual_information=0.01,
        ood_params=ood_params,
        feature_similarity=0.82,
        c_rej=1.5,
        cost_matrix=custom_cm.tolist(),
    )
    assert dec_custom["final_decision"] == "HUMAN REVIEW"
    assert dec_custom["expected_misrouting_cost"] > dec_default["expected_misrouting_cost"]
    assert dec_custom["hazard_cost_policy"]["cost_matrix_source"] == "explicit_override"

    try:
        resolve_cost_matrix(cost_matrix=[[1.0, 2.0]])
        assert False, "Expected ValueError on non-5x5 cost matrix"
    except ValueError:
        pass


def test_decision_engine_boundary_matrix_states():
    classes = ["syringe", "needle", "gauze", "pill", "mask"]
    c2g = {"syringe": "Sharps", "needle": "Sharps", "gauze": "Infectious", "pill": "Pharmaceutical", "mask": "Infectious"}
    ood_params = _dummy_v2_ood_params()
    cal_ovr = {
        "accept_confidence_min": 0.65,
        "min_top2_margin": 0.12,
        "max_acceptable_mi": 0.12,
        "tau_knn": 0.55,
        "tau_knn_hard": 0.40,
        "tau_ood_familiarity": -1.75,
        "tau_ood_familiarity_hard": -2.40,
        "tau_reliability_v2": -1.80,
        "s_e_threshold": 1.25,
    }
    good_q = {"image_quality_status": "SUITABLE", "suitable_for_accept": True, "issues": []}

    # 1. Reliable known syringe -> ACCEPT
    d_accept = make_decision(
        calibrated_probs=_dummy_probs(5, 0, 0.94, 1, 0.03),
        predicted_class_idx=0,
        class_names=classes,
        class_to_waste_group=c2g,
        energy_score=-3.6,
        s_e_score=3.6,
        predictive_entropy=0.28,
        mutual_information=0.01,
        ood_params=ood_params,
        feature_similarity=0.85,
        image_quality=good_q,
        use_calibrated_thresholds=True,
        calibrated_overrides=cal_ovr,
        allow_low_quality_decision=True,
    )
    assert d_accept["final_decision"] == "ACCEPT"

    # 2. Familiar k-NN but high epistemic MI -> MANUAL REVIEW (withholds neither arbitrary warning nor OOD)
    d_high_mi = make_decision(
        calibrated_probs=_dummy_probs(5, 0, 0.85, 1, 0.06),
        predicted_class_idx=0,
        class_names=classes,
        class_to_waste_group=c2g,
        energy_score=-3.2,
        s_e_score=3.2,
        predictive_entropy=0.55,
        mutual_information=0.18,
        ood_params=ood_params,
        feature_similarity=0.80,
        image_quality=good_q,
        use_calibrated_thresholds=True,
        calibrated_overrides=cal_ovr,
        allow_low_quality_decision=True,
    )
    assert d_high_mi["final_decision"] == "HUMAN REVIEW"

    # 3. Familiar k-NN + borderline confidence -> MANUAL REVIEW
    d_borderline = make_decision(
        calibrated_probs=_dummy_probs(5, 2, 0.56, 4, 0.30),
        predicted_class_idx=2,
        class_names=classes,
        class_to_waste_group=c2g,
        energy_score=-3.0,
        s_e_score=3.0,
        predictive_entropy=0.85,
        mutual_information=0.03,
        ood_params=ood_params,
        feature_similarity=0.77,
        image_quality=good_q,
        use_calibrated_thresholds=True,
        calibrated_overrides=cal_ovr,
        allow_low_quality_decision=True,
    )
    assert d_borderline["final_decision"] == "HUMAN REVIEW"

    # 4. Low MI + strong OOD -> REJECT-UNKNOWN
    d_ood = make_decision(
        calibrated_probs=_dummy_probs(5, 3, 0.60, 4, 0.15),
        predicted_class_idx=3,
        class_names=classes,
        class_to_waste_group=c2g,
        energy_score=-0.4,
        s_e_score=0.4,
        predictive_entropy=1.0,
        mutual_information=0.01,
        ood_params=ood_params,
        feature_similarity=0.31,
        image_quality=good_q,
        use_calibrated_thresholds=True,
        calibrated_overrides=cal_ovr,
        allow_low_quality_decision=True,
    )
    assert d_ood["final_decision"] == "REJECT-UNKNOWN"

    # 5. Severe low image quality -> LOW QUALITY
    d_lq = make_decision(
        calibrated_probs=_dummy_probs(5, 0, 0.50, 1, 0.25),
        predicted_class_idx=0,
        class_names=classes,
        class_to_waste_group=c2g,
        energy_score=-2.0,
        s_e_score=2.0,
        predictive_entropy=1.1,
        mutual_information=0.05,
        ood_params=ood_params,
        feature_similarity=0.60,
        image_quality={"image_quality_status": "UNSUITABLE", "suitable_for_accept": False, "severe_unreadable": True, "issues": ["Blurry focus"]},
        use_calibrated_thresholds=True,
        calibrated_overrides=cal_ovr,
        allow_low_quality_decision=True,
    )
    assert d_lq["final_decision"] == "LOW QUALITY"


def test_api_upload_error_handling_and_routes(app, client):
    import io
    from app.cli import provision_admin_account
    from app.models import Prediction, PredictionObject, User
    from app.extensions import db

    # Register & activate operator and provision supervisor for RBAC check
    reg = client.post(
        "/api/auth/register",
        json={"name": "Upload Op", "email": "up_op@safesort.test", "password": "SafePass123", "requested_role": "operator"},
    )
    assert reg.status_code == 201
    login = client.post("/api/auth/login", json={"email": "up_op@safesort.test", "password": "SafePass123"})
    assert login.status_code == 200
    op_tok = login.get_json()["token"]
    op_headers = {"Authorization": f"Bearer {op_tok}"}

    # Missing file -> 400
    r_missing = client.post("/api/predictions", headers=op_headers, data={}, content_type="multipart/form-data")
    assert r_missing.status_code == 400
    assert "No image" in r_missing.get_json()["error"]

    # Unsupported extension -> 400
    r_ext = client.post(
        "/api/predictions",
        headers=op_headers,
        data={"image": (io.BytesIO(b"hello"), "notes.txt")},
        content_type="multipart/form-data",
    )
    assert r_ext.status_code == 400
    assert "Unsupported file format" in r_ext.get_json()["error"]

    # Empty 0-byte upload -> 400 (not 500)
    app.config["MODEL_DIR"].mkdir(parents=True, exist_ok=True)
    # Force model path readiness check using dummy file when MODEL_DIR lacks checkpoint
    r_empty = client.post(
        "/api/predictions",
        headers=op_headers,
        data={"image": (io.BytesIO(b""), "empty.jpg")},
        content_type="multipart/form-data",
    )
    assert r_empty.status_code in {400, 503}

    # Verify supervisor access to stored object endpoints
    with app.app_context():
        provision_admin_account("Sys Admin", "sys@safesort.test", "AdminPass123")
        sup = User(name="Sup", email="sup@safesort.test", role="supervisor", account_status="active")
        sup.set_password("SupPass123")
        db.session.add(sup)
        op = User.query.filter_by(email="up_op@safesort.test").first()
        upload_dir = app.config["UPLOAD_FOLDER"]
        upload_dir.mkdir(parents=True, exist_ok=True)
        (upload_dir / "crop1.png").write_bytes(b"pngbytes")
        pred = Prediction(
            user_id=op.id,
            image_path="orig.png",
            final_decision="HUMAN REVIEW",
            quality_details=json.dumps({"is_multi_object": True}),
        )
        db.session.add(pred)
        db.session.flush()
        pobj = PredictionObject(
            prediction_id=pred.id,
            object_index=1,
            bbox_json=json.dumps([0, 0, 50, 50]),
            crop_path="crop1.png",
            predicted_class="syringe",
            calibrated_confidence=0.72,
            final_decision="HUMAN REVIEW",
        )
        db.session.add(pobj)
        db.session.commit()
        pred_id = pred.id

    sup_tok = client.post("/api/auth/login", json={"email": "sup@safesort.test", "password": "SupPass123"}).get_json()["token"]
    sup_headers = {"Authorization": f"Bearer {sup_tok}"}
    r_detail = client.get(f"/api/predictions/{pred_id}", headers=sup_headers)
    assert r_detail.status_code == 200
    assert len(r_detail.get_json()["prediction"]["detected_objects"]) == 1
    r_crop = client.get(f"/api/predictions/{pred_id}/objects/1/crop", headers=sup_headers)
    assert r_crop.status_code == 200

