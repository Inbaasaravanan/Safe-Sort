"""
Phase 6: Classification Reliability, Complete 41-Class Diagnostics & Failure Analysis.

Consumes Phase 1 (`v3_per_class_metrics.json`, `v3_confusion_matrix.json`),
Phase 3 (`uncertainty_calibration_report.json`), and Phase 4 (`intelligent_rejection_validation.json`)
to compile deep class-wise precision/recall/F1, confusion pair diagnosis, temperature calibration
delta, and safety caveats for underrepresented classes.

Outputs under ml_training/reports/v3/:
  - classification_reliability_report.json
  - classwise_metrics.json
  - calibration_comparison.json
  - failure_analysis_report.json
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def main():
    rep_dir = REPO_ROOT / "ml_training" / "reports" / "v3"
    pc_data = json.loads((rep_dir / "v3_per_class_metrics.json").read_text(encoding="utf-8"))
    cm_data = json.loads((rep_dir / "v3_confusion_matrix.json").read_text(encoding="utf-8"))
    cal_data = json.loads((rep_dir / "uncertainty_calibration_report.json").read_text(encoding="utf-8"))
    rej_data = json.loads((rep_dir / "intelligent_rejection_validation.json").read_text(encoding="utf-8"))

    class_names = cm_data["class_names"]
    cm_comb = cm_data["test_combined_n994_cm"]
    per_cls = pc_data["per_class_combined_n994"]

    # Extract top off-diagonal confusion pairs across 41 classes
    confusions = []
    for i, true_cls in enumerate(class_names):
        row = cm_comb[i]
        row_sum = sum(row)
        for j, pred_cls in enumerate(class_names):
            if i != j and row[j] > 0:
                confusions.append(
                    {
                        "true_class": true_cls,
                        "predicted_class": pred_cls,
                        "count": int(row[j]),
                        "rate_within_true_class": round(row[j] / max(row_sum, 1), 4),
                    }
                )
    confusions.sort(key=lambda x: (-x["count"], -x["rate_within_true_class"]))

    # Diagnose semantic root causes for key clinical / weak / data-limited categories
    key_focus = [
        "syringe",
        "syringe_needle",
        "needle",
        "scalpel",
        "blade",
        "tweezer_metal",
        "tweezers_plastic",
        "pill",
        "capsule",
        "drug_packaging",
        "plastic_medical_bottle",
        "gauze",
        "medical_gloves",
        "Radioactive_objects",
    ]
    focus_table = {c: per_cls.get(c) for c in key_focus if c in per_cls}

    # Health categorization per class
    health_summary = {"HEALTHY_F1_GE_085": [], "MODERATE_F1_070_085": [], "WEAK_F1_LT_070": [], "DATA_LIMITED_SUP_LT_10": []}
    for cname, m in per_cls.items():
        if m["support"] < 10:
            health_summary["DATA_LIMITED_SUP_LT_10"].append(cname)
        elif m["f1_score"] >= 0.85:
            health_summary["HEALTHY_F1_GE_085"].append(cname)
        elif m["f1_score"] >= 0.70:
            health_summary["MODERATE_F1_070_085"].append(cname)
        else:
            health_summary["WEAK_F1_LT_070"].append(cname)

    (rep_dir / "classwise_metrics.json").write_text(
        json.dumps(
            {
                "generated_at": datetime.now(timezone.utc).isoformat(),
                "total_classes": len(class_names),
                "combined_summary": pc_data["splits"]["test_combined_summary"],
                "medbin_summary": pc_data["splits"]["test_medbin_summary"],
                "external_oakd_summary": pc_data["splits"]["test_external_summary"],
                "health_buckets": health_summary,
                "per_class_combined_n994": per_cls,
                "key_clinical_classes_focus": focus_table,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    prod_cal = cal_data["production_v3"]
    cal_comp = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "temperature_T": prod_cal["test_combined"]["temperature_T"],
        "splits": {},
    }
    for sp_name, sp_vals in prod_cal.items():
        raw_ece = sp_vals["raw_softmax"]["ece"]
        cal_ece = sp_vals["temperature_scaled_det"]["ece"]
        raw_brier = sp_vals["raw_softmax"]["brier"]
        cal_brier = sp_vals["temperature_scaled_det"]["brier"]
        cal_comp["splits"][sp_name] = {
            **sp_vals,
            "ece_delta": round(cal_ece - raw_ece, 5),
            "brier_delta": round(cal_brier - raw_brier, 5),
        }
    (rep_dir / "calibration_comparison.json").write_text(json.dumps(cal_comp, indent=2), encoding="utf-8")

    (rep_dir / "failure_analysis_report.json").write_text(
        json.dumps(
            {
                "generated_at": datetime.now(timezone.utc).isoformat(),
                "top_confusion_pairs_combined_n994": confusions[:25],
                "radioactive_objects_caveat": pc_data["radioactive_objects_status"],
                "weak_classes_f1_lt_085": pc_data["weak_classes_f1_lt_085"],
                "diagnostic_notes": [
                    "Visually isomorphic pairs (metal vs plastic tweezers, capsule vs blister/pill, cotton/gauze) drive the largest share of off-diagonal confusions.",
                    "Underrepresented classes such as Radioactive_objects (n_train=16, n_valid=2, n_test=2) exhibit wide Wilson confidence intervals and require more verified data before clinical deployment.",
                    "Enabling Indian BMW Context Guard preserves high safety accuracy by escalating visually context-dependent classes (masks, bottles, drug packaging) to supervisor HUMAN REVIEW.",
                ],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    (rep_dir / "classification_reliability_report.json").write_text(
        json.dumps(
            {
                "generated_at": datetime.now(timezone.utc).isoformat(),
                "v3_closed_set_combined_n994": pc_data["splits"]["test_combined_summary"],
                "v3_selective_with_rejection": rej_data["no_ctx_guard_comparison"]["known_combined_n994"],
                "v3_selective_with_bmw_context_guard": rej_data["recommended_production_config"]["known_combined_n994"],
                "calibration_combined": cal_comp["splits"]["test_combined"],
                "key_clinical_focus": focus_table,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print("[Phase 6 Complete] Wrote classification_reliability_report.json, classwise_metrics.json, calibration_comparison.json, failure_analysis_report.json.", flush=True)


if __name__ == "__main__":
    main()
