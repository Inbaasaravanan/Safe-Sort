# Calibration, OOD Detection & Indian BMW 2016 Decision Policy Report

**Active `v3` Calibration Bundle:** [`backend/models/v3/efficientnet_b0_safesort_v3_expanded.pth`](backend/models/v3/efficientnet_b0_safesort_v3_expanded.pth)  
**Threshold Config:** [`backend/models/v3/calibrated_thresholds_v3.json`](backend/models/v3/calibrated_thresholds_v3.json)  
**Indian BMW Rules Module:** [`backend/app/ml/indian_bmw_rules.py`](backend/app/ml/indian_bmw_rules.py)  
**4-Way Decision Engine:** [`backend/app/ml/decision_engine.py`](backend/app/ml/decision_engine.py)  

---

## 1. Validation-Only Calibration & Uncertainty Summary (`v3`, 41 Classes)

Strictly fitted on `valid` (`n=1,089`: `872` MedBin + `217` Medical Waste 4.0 RGB) and `train` (`n=6,175` training-only reference embeddings), zero test tuning:

- **Fitted Temperature (`T*`):** `0.8886`
- **Validation Calibration Improvement (`n=1,089`):**
  - **NLL:** `0.2607` -> **`0.2426`**
  - **ECE:** `0.0521` -> **`0.0271`** (`48%` reduction)
  - **Brier Score:** `0.0832` -> **`0.0790`**
- **Test Calibration Error (ECE):**
  - Held-Out `test_medbin` (`n=793`): **`0.0352`** (improved vs `v1=0.0651`, `v2=0.0616`)
  - Held-Out `test_external` (`n=201`): **`0.0420`** (improved vs `v2=0.1077`)
- **Multi-Signal OOD Cutoffs (`v3` validation quantiles):**
  - `tau_knn = 0.6744` (`tau_knn_hard = 0.6144`)
  - `tau_ood_familiarity = -1.3204` (`tau_ood_familiarity_hard = -1.7704`)
  - `tau_reliability_v2 = -1.3512`
  - `s_e_threshold = 2.0498`
- **Far-OOD Separation (`synth_far_ood n=150` vs `test_medbin n=793`):**
  - **AUROC:** **`0.9999`** (`0.99987`)
  - **AUPR:** **`1.0000`** (`0.99998`)
  - **FPR @ 95% TPR:** **`0.0%`**

---

## 2. Four-Way Intelligent Decision Engine (`USE_LOW_QUALITY_DECISION=true`)

Preserving full backward compatibility when `TestingConfig` flags are `false`:

1. **`ACCEPT`:** In-distribution embedding support (`k-NN >= tau_knn`), low MC Mutual Information (`MI`), sufficient top-2 margin & calibrated confidence, low WHO hazard misrouting cost (`R <= 2.0`), and suitable image quality. Outputs predicted class + exact **Indian BMW 2016 Recommended Bin**.
2. **`REJECT-UNKNOWN`:** Strong multi-signal OOD divergence (`k-NN < tau_knn_hard` or joint familiarity & energy OOD breach). Prediction withheld to avoid dangerous silent misrouting of non-biomedical objects.
3. **`MANUAL REVIEW` (`HUMAN REVIEW` / `MANUAL REVIEW`):** Borderline confidence/MI, signal disagreement, high hazard cost (`R > 2.0`), multiple localized objects, OR **context-dependent Indian BMW ambiguity**. Enters Supervisor Review queue cleanly.
4. **`LOW QUALITY`:** Distinct 4th gate (`CASE_E_LOW_QUALITY`) triggered for blurry, dark/clipped, tiny, or unreadable uploads. Withholds sorting and instructs operator to recapture a sharp, well-lit image without polluting supervisor queues.

---

## 3. Indian Bio-Medical Waste Management Rules (2016) & Context Guards

Implemented across all `41` classes under `USE_INDIAN_BMW_RULES=true` & `USE_CONTEXT_DEPENDENT_BMW_REVIEW=true`:
- **Yellow Bag/Container:** Infectious/soiled dressings (`gauze`, `bandage`, `cotton_swab`, `iodine_swab`, `Bloody_objects`), masks/caps (`Mask`, `N95`, `medical_cap`), expired/discarded pharmaceuticals (`capsule`, `pill`, `unguent`).
- **Red Bag/Container:** Contaminated recyclable plastics & rubber (`medical_gloves`, `medical_infusion_bag`, `plastic_medical_bag`, `shoe_cover`, `medical_glasses`, `urine_bag`, `single_channel_pipette`, plastic labware).
- **White Container (Translucent Puncture-Proof):** Sharps (`needle`, `blade`, `scalpel`, fixed-needle syringe).
- **Blue Box/Container:** Glassware & metallic items (`glass_bottle`, `transferpettor_glass`, `tweezer_metal`, clean glass `reagent_tube`).
- **Specialized Streams:** `Radioactive_objects` -> AERB Lead-Shielded Container; `mercury_thermometer` -> Sealed Hazardous Mercury Spill Protocol (never incinerate/autoclave); `Electronic_thermometer` -> E-Waste; `Oxygen_cylinder` -> Vendor Return; clean `paperbox` / `covid_buffer_box` -> General Dry Waste.
- **Visual Context Escalation (`MANUAL REVIEW`):**
  - `syringe`: Triggers `MANUAL REVIEW` when `p(needle) >= 0.03`, `confidence < 0.90`, or `top2_margin < 0.55`, always attaching needle-detachment bin instructions (`White` with needle vs `Red` barrel only).
  - `drug_packaging`: Triggers `MANUAL REVIEW` because a photograph alone cannot verify expired waste vs active pharmacy stock vs clean outer paper carton.
