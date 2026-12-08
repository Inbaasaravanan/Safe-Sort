"""
Generate publication-grade summary charts from verified v1 and v2 JSON evaluation reports:
  - ml_training/reports/v2/confusion_matrix_v2.png
  - ml_training/reports/v2/signal_ablation_comparison.png
  - ml_training/reports/v2/p1_per_unknown_rejection.png
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def generate_all_charts() -> list[str]:
    rep_v2 = Path("ml_training/reports/v2").resolve()
    rep_v2.mkdir(parents=True, exist_ok=True)
    generated = []

    # 1. Confusion Matrix (37x37 + WHO 5x5) from evaluation_report_safesort.json
    safesort_path = Path("ml_training/reports/evaluation_report_safesort.json")
    ds_cfg_path = Path("ml_training/dataset_config.json")
    if safesort_path.is_file() and ds_cfg_path.is_file():
        rep = json.loads(safesort_path.read_text(encoding="utf-8"))
        cfg = json.loads(ds_cfg_path.read_text(encoding="utf-8"))
        cm37 = np.array(rep["temperature_calibrated_test"]["confusion_matrix"])
        classes = cfg["verified_classes"]
        c2g = cfg["verified_class_mapping"]
        groups = ["Infectious", "Sharps", "Pharmaceutical", "Radioactive", "General"]
        g2i = {g: i for i, g in enumerate(groups)}
        cm5 = np.zeros((5, 5), dtype=int)
        for i in range(len(classes)):
            for j in range(len(classes)):
                cm5[g2i[c2g[classes[i]]], g2i[c2g[classes[j]]]] += cm37[i, j]

        fig, axes = plt.subplots(1, 2, figsize=(15, 6), gridspec_kw={"width_ratios": [1.3, 1.0]})
        axes[0].imshow(cm37, interpolation="nearest", cmap=plt.cm.Blues)
        axes[0].set_title("37-Class Test Confusion Matrix (SAFE-SORT 92.06%)")
        axes[0].set_xlabel("Predicted Class Index")
        axes[0].set_ylabel("True Class Index")

        im5 = axes[1].imshow(cm5, interpolation="nearest", cmap=plt.cm.Teal if hasattr(plt.cm, "Teal") else plt.cm.Greens)
        axes[1].set_title("WHO 5-Stream Aggregated Confusion (95.56%)")
        axes[1].set_xticks(range(5))
        axes[1].set_xticklabels(groups, rotation=30, ha="right")
        axes[1].set_yticks(range(5))
        axes[1].set_yticklabels(groups)
        axes[1].set_xlabel("Predicted Waste Stream")
        axes[1].set_ylabel("True Waste Stream")
        thresh = cm5.max() / 2.0
        for r in range(5):
            for c in range(5):
                axes[1].text(
                    c, r, str(cm5[r, c]),
                    ha="center", va="center",
                    color="white" if cm5[r, c] > thresh else "black",
                    fontsize=10, fontweight="bold",
                )
        plt.tight_layout()
        p1_chart = rep_v2 / "confusion_matrix_v2.png"
        fig.savefig(p1_chart, dpi=150)
        plt.close(fig)
        generated.append(str(p1_chart))

    # 2. Signal Ablation Comparison (Synth Far-OOD vs P1 Real Held-Out Classes)
    cal_v2_path = rep_v2 / "calibration_v2_report.json"
    p1_path = rep_v2 / "p1_openset_report.json"
    if cal_v2_path.is_file() and p1_path.is_file():
        c2 = json.loads(cal_v2_path.read_text(encoding="utf-8"))
        p1 = json.loads(p1_path.read_text(encoding="utf-8"))
        ab_syn = c2["signal_ablation_synth_probe"]
        ab_p1 = p1["p1_signal_ablation"]

        keys = [
            ("energy_s_e", "Energy s_E"),
            ("mahalanobis_distance", "Mahalanobis"),
            ("mc_mutual_information", "MC Dropout MI"),
            ("max_softmax_prob", "Calibrated MSP"),
            ("predictive_entropy", "Pred. Entropy"),
            ("feature_cosine_knn", "Cosine k-NN"),
            ("multisignal_ood_familiarity", "Multi-Signal OOD"),
        ]
        labels = [lbl for k, lbl in keys if ab_p1.get(k) and ab_syn.get(k)]
        p1_auroc = [ab_p1[k]["auroc"] for k, _ in keys if ab_p1.get(k) and ab_syn.get(k)]
        syn_auroc = [ab_syn[k]["auroc"] for k, _ in keys if ab_p1.get(k) and ab_syn.get(k)]
        p1_fpr = [ab_p1[k]["fpr_at_95_tpr"] for k, _ in keys if ab_p1.get(k) and ab_syn.get(k)]
        syn_fpr = [ab_syn[k]["fpr_at_95_tpr"] for k, _ in keys if ab_p1.get(k) and ab_syn.get(k)]

        x = np.arange(len(labels))
        w = 0.36
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        axes[0].bar(x - w / 2, p1_auroc, width=w, label="Protocol P1 (Real Held-Out)", color="#0D9488")
        axes[0].bar(x + w / 2, syn_auroc, width=w, label="Synthetic Far-OOD Probe", color="#0F172A")
        axes[0].set_ylim(0.5, 1.03)
        axes[0].set_xticks(x)
        axes[0].set_xticklabels(labels, rotation=25, ha="right")
        axes[0].set_ylabel("AUROC (Higher is Better)")
        axes[0].set_title("Open-Set OOD Signal Ablation: AUROC")
        axes[0].legend()
        axes[0].grid(axis="y", linestyle="--", alpha=0.4)

        axes[1].bar(x - w / 2, p1_fpr, width=w, label="Protocol P1 (Real Held-Out)", color="#D97706")
        axes[1].bar(x + w / 2, syn_fpr, width=w, label="Synthetic Far-OOD Probe", color="#DC2626")
        axes[1].set_ylim(0.0, 1.05)
        axes[1].set_xticks(x)
        axes[1].set_xticklabels(labels, rotation=25, ha="right")
        axes[1].set_ylabel("FPR @ 95% TPR (Lower is Better)")
        axes[1].set_title("Open-Set OOD Signal Ablation: FPR@95")
        axes[1].legend()
        axes[1].grid(axis="y", linestyle="--", alpha=0.4)

        plt.tight_layout()
        ab_chart = rep_v2 / "signal_ablation_comparison.png"
        fig.savefig(ab_chart, dpi=150)
        plt.close(fig)
        generated.append(str(ab_chart))

        # 3. P1 Per-Unknown Class Rejection Breakdown
        per_unk = p1["p1_per_unknown_category"]
        u_classes = list(per_unk.keys())
        r_unk = [per_unk[c]["reject_unknown_rate"] * 100.0 for c in u_classes]
        r_man = [per_unk[c]["manual_review_rate"] * 100.0 for c in u_classes]
        r_acc = [per_unk[c]["false_acceptance_rate"] * 100.0 for c in u_classes]

        fig, ax = plt.subplots(figsize=(9, 4.8))
        ux = np.arange(len(u_classes))
        ax.bar(ux, r_unk, label="REJECT-UNKNOWN", color="#DC2626")
        ax.bar(ux, r_man, bottom=r_unk, label="MANUAL REVIEW", color="#F59E0B")
        ax.bar(ux, r_acc, bottom=np.array(r_unk) + np.array(r_man), label="FALSE ACCEPT", color="#64748B")
        ax.set_xticks(ux)
        ax.set_xticklabels(u_classes, rotation=20, ha="right")
        ax.set_ylabel("Percentage of Held-Out Samples (%)")
        ax.set_ylim(0, 105)
        ax.set_title("Protocol P1 Rejection Breakdown per Unseen MedBin Class (N=795)")
        ax.legend()
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        plt.tight_layout()
        u_chart = rep_v2 / "p1_per_unknown_rejection.png"
        fig.savefig(u_chart, dpi=150)
        plt.close(fig)
        generated.append(str(u_chart))

    print("Generated charts:", generated)
    return generated


if __name__ == "__main__":
    generate_all_charts()
