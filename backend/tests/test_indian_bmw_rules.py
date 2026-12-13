import numpy as np
import pytest

from app.ml.decision_engine import make_decision
from app.ml.indian_bmw_rules import (
    INDIAN_BMW_RULES_MAP,
    apply_indian_bmw_and_context_policy,
    evaluate_context_dependent_bmw_review,
    get_indian_bmw_rule,
)


def test_all_mapped_classes_have_valid_indian_bmw_fields():
    assert len(INDIAN_BMW_RULES_MAP) >= 41
    for cls_name, rule in INDIAN_BMW_RULES_MAP.items():
        assert rule.waste_class == cls_name
        assert rule.who_waste_group in {
            "Infectious",
            "Sharps",
            "Pharmaceutical",
            "Radioactive",
            "General",
        }
        assert rule.bmw_bin
        assert rule.recommended_bin
        assert rule.bmw_category
        assert rule.recommended_action


def test_specific_indian_bmw_schedule_i_bins():
    assert get_indian_bmw_rule("needle")["bmw_bin"] == "White"
    assert get_indian_bmw_rule("scalpel")["bmw_bin"] == "White"
    assert get_indian_bmw_rule("medical_gloves")["bmw_bin"] == "Red"
    assert get_indian_bmw_rule("medical_infusion_bag")["bmw_bin"] == "Red"
    assert get_indian_bmw_rule("urine_bag")["bmw_bin"] == "Red"
    assert get_indian_bmw_rule("glass_bottle")["bmw_bin"] == "Blue"
    assert get_indian_bmw_rule("gauze")["bmw_bin"] == "Yellow"
    assert get_indian_bmw_rule("Mask")["bmw_bin"] == "Yellow"
    assert get_indian_bmw_rule("medical_cap")["bmw_bin"] == "Yellow"
    assert "AERB" in get_indian_bmw_rule("Radioactive_objects")["bmw_bin"]
    assert "Mercury" in get_indian_bmw_rule("mercury_thermometer")["bmw_bin"]


def test_syringe_context_guard_triggers_when_needle_uncertain():
    class_names = ["Mask", "needle", "syringe"]
    probs_ambiguous = np.array([0.04, 0.08, 0.88], dtype=np.float32)
    res_amb = evaluate_context_dependent_bmw_review(
        predicted_class="syringe",
        calibrated_probs=probs_ambiguous,
        class_names=class_names,
        calibrated_confidence=0.88,
        top2_margin=0.80,
    )
    assert res_amb["requires_manual_review"] is True
    assert "needle" in res_amb["review_reason"].lower()

    probs_clear_barrel = np.array([0.01, 0.01, 0.98], dtype=np.float32)
    res_clear = evaluate_context_dependent_bmw_review(
        predicted_class="syringe",
        calibrated_probs=probs_clear_barrel,
        class_names=class_names,
        calibrated_confidence=0.98,
        top2_margin=0.97,
    )
    assert res_clear["requires_manual_review"] is False
    assert res_clear["context_warning"] is not None


def test_drug_packaging_requires_manual_expiry_verification():
    res = evaluate_context_dependent_bmw_review(
        predicted_class="drug_packaging",
        calibrated_probs=np.array([0.96, 0.04], dtype=np.float32),
        class_names=["drug_packaging", "pill"],
        calibrated_confidence=0.96,
        top2_margin=0.92,
    )
    assert res["requires_manual_review"] is True
    assert "expiry" in res["review_reason"].lower()


def test_four_way_decision_engine_low_quality_and_bmw_enrichment():
    class_names = ["gauze", "needle", "syringe", "drug_packaging"]
    waste_map = {
        "gauze": "Infectious",
        "needle": "Sharps",
        "syringe": "Sharps",
        "drug_packaging": "Pharmaceutical",
    }
    ood_params = {
        "s_e_threshold": 0.0,
        "s_e_mean": 4.0,
        "s_e_std": 1.0,
        "mi_mean": 0.01,
        "mi_std": 0.01,
        "tau_open": -2.0,
        "tau_knn": 0.50,
    }
    probs = np.array([0.92, 0.03, 0.03, 0.02], dtype=np.float32)

    low_q = make_decision(
        calibrated_probs=probs,
        predicted_class_idx=0,
        class_names=class_names,
        class_to_waste_group=waste_map,
        energy_score=-4.5,
        s_e_score=4.5,
        predictive_entropy=0.15,
        mutual_information=0.01,
        ood_params=ood_params,
        feature_similarity=0.82,
        image_quality={
            "image_quality_status": "UNSUITABLE",
            "severe_unreadable": True,
            "issues": ["image too dark"],
        },
        allow_low_quality_decision=True,
    )
    assert low_q["final_decision"] == "LOW QUALITY"
    assert low_q["decision_category"] == "LOW QUALITY"

    enriched_low = apply_indian_bmw_and_context_policy(
        low_q, probs, class_names, "gauze", "Infectious",
        enable_indian_bmw_rules=True, enable_context_review=True,
    )
    assert "Retake" in enriched_low["recommended_bin"]

    # High-confidence accept on needle gets White Sharps container guidance
    probs_needle = np.array([0.02, 0.95, 0.02, 0.01], dtype=np.float32)
    accepted = make_decision(
        calibrated_probs=probs_needle,
        predicted_class_idx=1,
        class_names=class_names,
        class_to_waste_group=waste_map,
        energy_score=-5.0,
        s_e_score=5.0,
        predictive_entropy=0.10,
        mutual_information=0.01,
        ood_params=ood_params,
        feature_similarity=0.88,
        image_quality={"image_quality_status": "SUITABLE", "issues": []},
        allow_low_quality_decision=True,
    )
    assert accepted["final_decision"] == "ACCEPT"
    enriched_needle = apply_indian_bmw_and_context_policy(
        accepted, probs_needle, class_names, "needle", "Sharps",
        enable_indian_bmw_rules=True, enable_context_review=True,
    )
    assert enriched_needle["final_decision"] == "ACCEPT"
    assert enriched_needle["bmw_bin"] == "White"

    # Context-dependent escalation: drug_packaging accepted mathematically -> MANUAL REVIEW
    probs_drug = np.array([0.01, 0.01, 0.02, 0.96], dtype=np.float32)
    accepted_drug = make_decision(
        calibrated_probs=probs_drug,
        predicted_class_idx=3,
        class_names=class_names,
        class_to_waste_group=waste_map,
        energy_score=-5.0,
        s_e_score=5.0,
        predictive_entropy=0.10,
        mutual_information=0.01,
        ood_params=ood_params,
        feature_similarity=0.88,
        image_quality={"image_quality_status": "SUITABLE", "issues": []},
        allow_low_quality_decision=True,
    )
    assert accepted_drug["final_decision"] == "ACCEPT"
    escalated = apply_indian_bmw_and_context_policy(
        accepted_drug, probs_drug, class_names, "drug_packaging", "Pharmaceutical",
        enable_indian_bmw_rules=True, enable_context_review=True,
    )
    assert escalated["final_decision"] == "HUMAN REVIEW"
    assert escalated["decision_category"] == "MANUAL REVIEW"
    assert escalated["context_review_triggered"] is True

    # Regression check for cal_conf=0.0 bug: high-confidence clear syringe/pill must ACCEPT!
    cls_sp = ["Mask", "needle", "syringe", "pill"]
    map_sp = {"Mask": "Infectious", "needle": "Sharps", "syringe": "Sharps", "pill": "Pharmaceutical"}
    probs_clear_syr = np.array([0.01, 0.005, 0.98, 0.005], dtype=np.float32)
    core_syr = make_decision(
        calibrated_probs=probs_clear_syr,
        predicted_class_idx=2,
        class_names=cls_sp,
        class_to_waste_group=map_sp,
        energy_score=-5.5,
        s_e_score=5.5,
        predictive_entropy=0.10,
        mutual_information=0.005,
        ood_params=ood_params,
        feature_similarity=0.80,
        image_quality={"image_quality_status": "SUITABLE", "issues": []},
        allow_low_quality_decision=True,
    )
    assert core_syr["calibrated_confidence"] == pytest.approx(0.98, abs=1e-4)
    final_syr = apply_indian_bmw_and_context_policy(
        core_syr, probs_clear_syr, cls_sp, "syringe", "Sharps",
        enable_indian_bmw_rules=True, enable_context_review=True,
    )
    assert final_syr["final_decision"] == "ACCEPT"
    assert final_syr["context_review_triggered"] is False

    probs_clear_pill = np.array([0.01, 0.01, 0.01, 0.97], dtype=np.float32)
    core_pill = make_decision(
        calibrated_probs=probs_clear_pill,
        predicted_class_idx=3,
        class_names=cls_sp,
        class_to_waste_group=map_sp,
        energy_score=-5.8,
        s_e_score=5.8,
        predictive_entropy=0.10,
        mutual_information=0.005,
        ood_params=ood_params,
        feature_similarity=0.82,
        image_quality={"image_quality_status": "SUITABLE", "issues": []},
        allow_low_quality_decision=True,
    )
    final_pill = apply_indian_bmw_and_context_policy(
        core_pill, probs_clear_pill, cls_sp, "pill", "Pharmaceutical",
        enable_indian_bmw_rules=True, enable_context_review=True,
    )
    assert final_pill["final_decision"] == "ACCEPT"
    assert final_pill["context_review_triggered"] is False


def test_secondary_v2_verifier_never_auto_accepts_and_flags_conflict():
    import torch
    import torch.nn as nn
    from app.ml.secondary_verifier import SecondaryV2Verifier

    class _DummyV2(nn.Module):
        def __init__(self, target_idx: int, num_classes: int):
            super().__init__()
            self.target_idx = target_idx
            self.num_classes = num_classes

        def forward(self, x):
            out = torch.full((x.size(0), self.num_classes), -4.0)
            out[:, self.target_idx] = 4.0
            return out

    v2_classes = ["Mask", "gauze", "syringe"]
    dummy_tensor = torch.zeros((1, 3, 224, 224))

    # 1. Even if V2 agrees strongly on 'gauze', HUMAN REVIEW or REJECT-UNKNOWN never becomes ACCEPT
    v2_agree = SecondaryV2Verifier(
        _DummyV2(1, 3), v2_classes, 1.0, "v2_test", torch.device("cpu")
    )
    dec_hr, tel_hr = v2_agree.verify_prediction(
        dummy_tensor, "gauze", 0.60,
        {"final_decision": "HUMAN REVIEW", "decision_category": "MANUAL REVIEW", "reason": "low conf"},
    )
    assert dec_hr["final_decision"] == "HUMAN REVIEW"
    assert tel_hr["agrees_with_v3"] is True

    # 2. If V3 accepts 'Mask' at 0.85 confidence while V2 predicts 'gauze' at ~0.99 -> escalate to HUMAN REVIEW
    dec_conf, tel_conf = v2_agree.verify_prediction(
        dummy_tensor, "Mask", 0.85,
        {"final_decision": "ACCEPT", "decision_category": "ACCEPT", "reason": "ok"},
    )
    assert dec_conf["final_decision"] == "HUMAN REVIEW"
    assert tel_conf["escalated_for_disagreement"] is True

    # 3. V3-exclusive class skips disagreement check cleanly
    dec_excl, tel_excl = v2_agree.verify_prediction(
        dummy_tensor, "urine_bag", 0.96,
        {"final_decision": "ACCEPT", "decision_category": "ACCEPT", "reason": "ok"},
    )
    assert dec_excl["final_decision"] == "ACCEPT"
    assert tel_excl["status"] == "SKIPPED_V3_EXCLUSIVE_CLASS"



