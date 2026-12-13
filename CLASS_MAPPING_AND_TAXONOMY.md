# Class Mapping and Taxonomy Report (`41` Verified Classes)

**Primary Dataset:** MedBin (`37` verified active classes, `CC BY 4.0`)  
**Trusted Expansion:** Medical Waste 4.0 (`4` distinct new PPE/clinical classes + `3` verified semantic overlaps, `CC BY 4.0`)  
**Config File:** [`ml_training/dataset_config_v3.json`](ml_training/dataset_config_v3.json)  
**Indian BMW Rules Engine:** [`backend/app/ml/indian_bmw_rules.py`](backend/app/ml/indian_bmw_rules.py)  

---

## 1. Strict Semantic Alignment & No-Forced-Merge Policy

External classes from Medical Waste 4.0 were mapped **only** after inspecting actual sample RGB images and checking semantic compatibility with Indian Bio-Medical Waste Management Rules (2016) and WHO categories:

| External Folder (Medical Waste 4.0) | Mapping Action | Canonical Class (`v3`) | Rationale |
|---|---|---|---|
| `gauze` (`131` RGB) | Direct overlap -> MedBin | `gauze` | Visually and clinically matches MedBin surgical gauze (`Yellow` BMW bin). |
| `glove_pair_latex`, `glove_pair_nitrile`, `glove_pair_surgery`, `glove_single_latex`, `glove_single_nitrile`, `glove_single_surgery` (`634` RGB total) | Direct overlap -> MedBin | `medical_gloves` | Matches MedBin disposable exam/surgical gloves (`Red` BMW bin). |
| `test_tube` (`121` RGB) | Verified visual overlap -> MedBin | `reagent_tube` | Visual comparison confirms blue-capped laboratory test tubes identical to MedBin `reagent_tube`. |
| `medical_cap` (`102` RGB) | **New expanded class** | **`medical_cap`** | Kept distinct from `Mask` / `N95` (surgical bouffant cap vs respiratory face mask). |
| `medical_glasses` (`106` RGB) | **New expanded class** | **`medical_glasses`** | Clear polycarbonate protective goggles have no MedBin counterpart; mapped cleanly as recyclable plastic PPE (`Red` BMW bin). |
| `shoe_cover_pair`, `shoe_cover_single` (`221` RGB combined) | **New expanded class** | **`shoe_cover`** | Merged single/pair views of blue disposable shoe covers cleanly as `shoe_cover` (`Red` BMW bin). |
| `urine_bag` (`100` RGB) | **New expanded class** | **`urine_bag`** | Never merged into `medical_infusion_bag`; clinical urine collection bags remain distinct (`Red` BMW bin after draining). |

---

## 2. Complete `41`-Class Taxonomy (WHO Stream + Indian BMW Rules 2016 Bin)

| # | Class Name | Origin | WHO Waste Stream | Indian BMW Rules 2016 Bin | Context-Dependent Guard |
|---|---|---|---|---|---|
| 1 | `Bloody_objects` | MedBin | Infectious | **Yellow** (Soiled / Anatomical) | No |
| 2 | `Electronic_thermometer` | MedBin | General | **E-Waste / Non-BMW** (Disinfect first) | No |
| 3 | `Mask` | MedBin | Infectious | **Yellow** (Soiled PPE / Mask) | Unused stock note |
| 4 | `N95` | MedBin | Infectious | **Yellow** (Soiled Respirator) | Unused stock note |
| 5 | `Oxygen_cylinder` | MedBin | General | **Pressurized Gas Return / Non-BMW** | No |
| 6 | `Radioactive_objects` | MedBin | Radioactive | **Radioactive Shielded (AERB)** | Radiation SOP |
| 7 | `bandage` | MedBin | Infectious | **Yellow** (Soiled Dressing) | No |
| 8 | `blade` | MedBin | Sharps | **White** (Puncture-Proof Sharps) | No |
| 9 | `capsule` | MedBin | Pharmaceutical | **Yellow** (If Expired / Discarded) | Yes (expiry check) |
| 10 | `cotton_swab` | MedBin | Infectious | **Yellow** (Soiled Swab) | No |
| 11 | `covid_buffer` | MedBin | Infectious | **Red** (Diagnostic Plastic Vial) | No |
| 12 | `covid_buffer_box` | MedBin | General | **General / Non-BMW** (If clean) | No |
| 13 | `covid_test_case` | MedBin | Infectious | **Red** (Plastic Diagnostic Cassette) | No |
| 14 | `drug_packaging` | MedBin | Pharmaceutical | **Yellow** (Expired) / **General** (Clean box) | **Yes -> `MANUAL REVIEW`** |
| 15 | `gauze` | MedBin + MW4 | Infectious | **Yellow** (Soiled Gauze) | No |
| 16 | `glass_bottle` | MedBin | Sharps | **Blue** (Glassware, non-cytotoxic) | Yes (cytotoxic check) |
| 17 | `harris_uni_core` | MedBin | Infectious | **Red** (Plastic Device Body) | No |
| 18 | `harris_uni_core_cap` | MedBin | Infectious | **Red** (Plastic Cap) | No |
| 19 | `iodine_swab` | MedBin | Infectious | **Yellow** (Soiled / Chemical Swab) | No |
| 20 | `medical_cap` | **MW4 (New)** | Infectious | **Yellow** (Disposable Surgical Cap) | No |
| 21 | `medical_glasses` | **MW4 (New)** | Infectious | **Red** (Plastic Eye Shield/Goggles) | No |
| 22 | `medical_gloves` | MedBin + MW4 | Infectious | **Red** (Contaminated Gloves) | No |
| 23 | `medical_infusion_bag` | MedBin | Infectious | **Red** (IV Bag, non-cytotoxic) | Cytotoxic warning |
| 24 | `mercury_thermometer` | MedBin | Sharps | **Hazardous Mercury Spill Protocol** | Do Not Incinerate |
| 25 | `needle` | MedBin | Sharps | **White** (Puncture-Proof Sharps) | No |
| 26 | `paperbox` | MedBin | General | **General / Non-BMW** (Clean carton) | No |
| 27 | `pill` | MedBin | Pharmaceutical | **Yellow** (If Expired / Discarded) | Yes (expiry check) |
| 28 | `plastic_medical_bag` | MedBin | Infectious | **Red** (Contaminated Plastic Bag) | No |
| 29 | `plastic_medical_bottle` | MedBin | Pharmaceutical | **Red** (Empty) / **Yellow** (Chemical residue) | Yes |
| 30 | `reagent_tube` | MedBin + MW4 | Infectious | **Blue** (Glass) / **Yellow** (Culture) | Yes |
| 31 | `reagent_tube_cap` | MedBin | Infectious | **Red** (Plastic Closure) | No |
| 32 | `scalpel` | MedBin | Sharps | **White** (Puncture-Proof Sharps) | No |
| 33 | `shoe_cover` | **MW4 (New)** | Infectious | **Red** (Plastic Shoe Cover) | No |
| 34 | `single_channel_pipette` | MedBin | Infectious | **Red** (Contaminated Lab Plastic) | No |
| 35 | `syringe` | MedBin | Sharps | **Red** (No needle) / **White** (Needle attached) | **Yes (needle check)** |
| 36 | `transferpettor_glass` | MedBin | Sharps | **Blue** (Glass Lab Pipette) | No |
| 37 | `transferpettor_plastic` | MedBin | Infectious | **Red** (Plastic Transfer Pipette) | No |
| 38 | `tweezer_metal` | MedBin | Infectious | **Blue** (Metallic / CSSD Reprocess) | No |
| 39 | `tweezer_plastic` | MedBin | Infectious | **Red** (Disposable Plastic Forceps) | No |
| 40 | `unguent` | MedBin | Pharmaceutical | **Yellow** (Discarded Topical Medicine) | Yes (expiry check) |
| 41 | `urine_bag` | **MW4 (New)** | Infectious | **Red** (Drained Urine Collection Bag) | No |
