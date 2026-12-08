# SAFE-SORT Methodology & Paper-to-Implementation Consistency Audit

This document reconciles written research descriptions ([SAFE_SORT_RESEARCH_REPORT.md](file:///i:/Safe%20Sort%20Project/SAFE_SORT_RESEARCH_REPORT.md) and manuscript drafts) with the **actual verified implementation** across [backend/app/ml/](file:///i:/Safe%20Sort%20Project/backend/app/ml/) and [backend/app/services/](file:///i:/Safe%20Sort%20Project/backend/app/services/).

---

## 1. Key Discrepancies Identified Between Paper Text & Actual Code

| Paper / Prior Report Claim | Actual Code Implementation | Required Paper Update |
| :--- | :--- | :--- |
| **"Reliability score $r(x) = \text{Norm}(s_E) - \lambda \cdot \text{Norm}(\text{MI})$"** | Only active in legacy `v1` branch (`ood_params["version"] != "safesort_v2_multisignal"`). **Active production `v2` bundle** computes a `5`-signal $z$-score fusion `reliability_v2` weighting `knn_sim` (`0.45`), `s_E` (`0.15`), `msp` (`0.15`), `-MI` (`0.15`), `-norm_ent` (`0.10`), plus a `3`-signal `ood_familiarity` (`0.65 knn_sim + 0.20 s_E + 0.15 -norm_ent`). | Update Section 3 / Methodology equations to document **both** `v1` baseline formula and actual active `v2` `5`-signal `reliability_v2` + `3`-signal `ood_familiarity` equations verbatim. |
| **Mahalanobis distance fused into `v2` decision** | `LedoitWolf` covariance matrix passes numerical conditioning (`cond=380.98`), so `mahalanobis_distance` is logged diagnostically in MySQL, **but excluded from `weights` / `ood_familiarity_weights`** because probe AUROC (`0.8416`) fell below the `0.85` inclusion bar (`calibrate_v2.py` line 317). | Explicitly state Mahalanobis distance is diagnostic/audit-only in the deployed fusion weights. |
| **"MI > 0.25 intercepts high uncertainty"** (static heuristic threshold) | On validation crops (`N=719`), 95th percentile MI is `0.1048`, 98th is `0.1289`, max is `0.2376`. Static `0.25` **never fired (`0/719` valid, `0/743` test)**. Calibrated `USE_CALIBRATED_THRESHOLDS` mode sets `max_acceptable_mi = 0.125` (~`97.5th` validation percentile), activating live MI rejection (`12/743` = `1.62%` on test). | Document validation-calibrated MI percentile cutoff (`0.125`) when `USE_CALIBRATED_THRESHOLDS=True` vs legacy `0.25`. |
| **"`evidence_cnt >= 2` double-counting $s_E$ + $F_{\text{ood}}$ into `REJECT-UNKNOWN`"** | Because $F_{\text{ood}}$ (`ood_familiarity`) already includes $s_E$ ($r = 0.825$) and $\text{NormEnt}$, pairing `ev_energy_low` with `ev_fam_breach` double-counted weak logit energy into `REJECT-UNKNOWN` even for valid MedBin syringes (`21.21%` false unknown rate). `USE_CALIBRATED_THRESHOLDS=True` requires feature-bank `k-NN` mismatch (`ev_knn_low` / `ev_knn_hard`) for `CASE_B_OOD_UNKNOWN`, routing biomedical-proximate items cleanly to `HUMAN REVIEW`. | Update decision pseudocode (`SAFE_SORT_RESEARCH_REPORT.md` §7.5) and `backend/models/v2/calibrated_thresholds_v2.json` rationale. |
| **"`29` raw scenes blocked 29/29 via full-frame resize; clinicians must manually crop cluttered trays"** | Added configurable CUDA spatial-attention + Lab-contrast + needle-preserving GrabCut preprocessing (`USE_ROBUST_FOREGROUND_PREPROCESSING`), lifting synthetic non-uniform composite `test` accuracy from **`31.76% -> 71.60%`** and `ACCEPT` rate from **`1.48% -> 47.11%`** at `97.14%` selective accuracy, while preserving fallback to full image if localization is uncertain. | Document optional `USE_ROBUST_FOREGROUND_PREPROCESSING` localization pipeline alongside fallback safety guarantees. |
| **"Tests run via `backend\.venv\Scripts\python.exe`"** | `.venv` was retired cleanly; project executes on system-wide Python `3.14.7` (`C:\Python314\python.exe`) with PyTorch `2.15.0+cu132` (`CUDA 13.2`, RTX 2050). | Replace `.venv` commands with global `python` commands and `GPU_DIAGNOSTIC.md` reference. |
| **"`inference_service.py` runs inference; MySQL awaiting first sessions; `charts/PipelineDiagram.jsx`"** | Live Flask routes use `PredictionService` (`backend/app/services/prediction_service.py`); `SafeSortInferenceService` (`backend/app/ml/inference_service.py`) is an unused duplicate module. MySQL `safe_sort` actively stores populated rows (`predictions`, `reviews`, `users`, `activity_logs`). `PipelineDiagram.jsx` resides under `frontend/src/components/landing/`. | Correct module paths and live database state in §10 and §12. |

---

## 2. Exact Verified Mathematical Formulation

### 2.1 Preprocessing & Foreground Normalization
1. **Input Integrity & Suitability (`image_quality_service.py`):**
   - Decodes RGB via Pillow `Image.open(...).convert("RGB")` (strictly **RGB**, not BGR).
   - Measures dimensions $(W, H)$, pixel contrast std $\sigma_I$, Laplacian variance $\text{Var}(\nabla^2 I)$, and extreme clipping fraction ($I \le 2$ or $I \ge 253$).
   - Rejects (`UNSUITABLE`) when $\min(W, H) < 16$ or $\sigma_I < 2.0$; warns (`QUESTIONABLE`) when $\min(W, H) < 32$, $\sigma_I < 8.0$, $\text{Var}(\nabla^2 I) < 15.0$, or clipping $> 92\%$.
   - When `USE_FOREGROUND_AWARE_QUALITY=True`, evaluates $\sigma_I$, $\text{Var}(\nabla^2 I)$, and clipping over the foreground object region (excluding neutral `#7C7468` padding) while strictly retaining the $\min(W, H) < 32$ and $< 16$ resolution protections.
2. **Configurable Foreground Localization (`USE_ROBUST_FOREGROUND_PREPROCESSING`):**
   - When OFF (`False`): applies exterior uniform-border floodfill (`normalize_clinical_foreground`) only if border uniformity $\ge 65\%$.
   - When ON (`True`): runs `robust_localize_and_normalize_foreground()`:
     - Leaves already-neutral `#7C7468` MedBin crops unchanged (`applied=False`).
     - Handles uniform studio borders (`b_mad < 6.0`) with `3x3` morphological dilation (`uniform_studio_dilated`).
     - On textured/non-uniform backgrounds, downscales to $\max(H, W) \le 240$, computes **CUDA EfficientNet multi-scale spatial feature energy** (`features[4, 6, 8]` upsampled bilinearly), fuses with CIE-$L^*a^*b^*$ border-contrast saliency, cast-shadow chrominance attenuation, and `Scharr` gradient density, refines boundaries via `cv2.grabCut` (`GC_INIT_WITH_MASK`, `3` iterations), recovers adjacent thin sharp edges (preserving needles/blades/pipette tips), validates area fraction $[0.015, 0.88]$, dominant component coherence ($\ge 0.48$), foreground/background separation, and perimeter saturation ($< 0.35$).
     - If any localization coherence check fails (`localization_uncertain=True`), preserves the original uncropped image safely and propagates `localization_uncertain=True` to the decision engine.
     - Otherwise crops with $8\%$ margins (min `6 px`), paints external background pixels `(124, 116, 104)`, square-pads cleanly, resizes via `BICUBIC` to $224 \times 224$, and normalizes with ImageNet `mean = [0.485, 0.456, 0.406]`, `std = [0.229, 0.224, 0.225]`.

### 2.2 Backbone Inference, Calibration & BatchNorm-Locked MC Dropout
Given normalized input tensor $x \in \mathbb{R}^{1 \times 3 \times 224 \times 224}$ on CUDA GPU:
1. Extract penultimate pooled embedding once in `eval()` + `torch.inference_mode()`:
   $$f(x) = \text{flatten}(\text{avgpool}(\text{features}(x))) \in \mathbb{R}^{1280}, \quad z(x) = W f(x) + b \in \mathbb{R}^{37}$$
2. **Temperature Scaling ($T^* = 0.978477$, fitted via L-BFGS on `valid` logits):**
   $$p_k^{\text{det}}(x) = \text{softmax}(z(x) / T^*)_k$$
3. **BatchNorm-Safe Batched MC Dropout ($N = 20$ passes, $p = 0.35$):**
   Lock all `BatchNorm2d` layers in `.eval()`, set `Dropout` modules to `.train()`, replicate $f(x)$ to $F \in \mathbb{R}^{20 \times 1280}$, and evaluate $z^{(t)} = \text{classifier}(F)$ in one batched GPU forward pass:
   $$\bar{p}_k(x) = \frac{1}{N} \sum_{t=1}^{N} \text{softmax}(z^{(t)} / T^*)_k$$
   $$H(\bar{p}) = -\sum_{k=1}^{37} \bar{p}_k \log(\bar{p}_k + \epsilon), \quad \text{NormEnt} = \frac{H(\bar{p})}{\log 37}, \quad \text{MI}(x) = \max\!\Big(0,\, H(\bar{p}) - \frac{1}{N}\sum_{t=1}^{N} H(p^{(t)})\Big)$$

### 2.3 Open-Set Signals (`Energy` + `Cosine k-NN`) & Standardization
- **Helmholtz Energy Familiarity ($T_E = 1.0$):**
  $$s_E(x) = -E(x) = \log \sum_{k=1}^{37} \exp(z_k(x))$$
- **Training-Only Penultimate Cosine $k$-NN ($N_{\text{bank}} = 5{,}572$, $d = 1{,}280$, $k = 5$, GPU-cached):**
  $$\hat{f}(x) = \frac{f(x)}{\|f(x)\|_2}, \quad \text{knn\_sim}(x) = \frac{1}{5} \sum_{i \in \text{Top}_5(\langle \hat{f}(x), \hat{f}_i^{\text{train}}\rangle)} \langle \hat{f}(x), \hat{f}_i^{\text{train}}\rangle$$
- **Validation $z$-Standardization ($N_{\text{val}} = 719$):**
  $$z_j(x) = \frac{x_j - \mu_j^{\text{val}}}{\sigma_j^{\text{val}}}$$
  with $\mu_{\text{knn}}=0.6992, \sigma_{\text{knn}}=0.1019$; $\mu_{s_E}=4.7096, \sigma_{s_E}=1.6731$; $\mu_{\text{MSP}}=0.8650, \sigma_{\text{MSP}}=0.1850$; $\mu_{-\text{MI}}=-0.0249, \sigma_{-\text{MI}}=0.0358$; $\mu_{-\text{NormEnt}}=-0.1689, \sigma_{-\text{NormEnt}}=0.1765$.
- **Active Fused Scores (`v2`):**
  $$F_{\text{ood}}(x) = 0.65\,z_{\text{knn}} + 0.20\,z_{s_E} + 0.15\,z_{-\text{NormEnt}}, \quad \text{ood\_score}(x) = \sigma\big(\tau_{\text{ood}} - F_{\text{ood}}(x)\big)$$
  $$R_{v2}(x) = 0.45\,z_{\text{knn}} + 0.15\,z_{s_E} + 0.15\,z_{\text{MSP}} + 0.15\,z_{-\text{MI}} + 0.10\,z_{-\text{NormEnt}}$$

### 2.4 Hazard-Aware Asymmetric Decision Policy (`DEFAULT_COST_MATRIX`, `c_rej = 2.0`)
Given WHO group map $h: \{0,\dots,36\} \to \{\text{Infectious}, \text{Sharps}, \text{Pharmaceutical}, \text{Radioactive}, \text{General}\}$ and cost matrix $C \in \mathbb{R}^{5\times 5}$ (`DEFAULT_COST_MATRIX`, untouched):
$$\mathcal{R}(\hat{y} \mid x) = \sum_{k=1}^{37} \bar{p}_k(x)\, C[h(k), h(\hat{y})], \quad \hat{y} = \arg\max_k \bar{p}_k(x)$$

Decision policy comparison (`USE_CALIBRATED_THRESHOLDS`):
- **Flag OFF (`v2` baseline):** $\tau_{\text{knn}} = 0.5302$, $\tau_{\text{knn\_hard}} = 0.4440$, $\tau_{\text{ood}} = -1.4012$, $\tau_{\text{rel}} = -1.4062$, $s_{E,\text{thr}} = 1.5494$, $\text{conf}_{\min} = 0.70$, $\text{margin}_{\min} = 0.15$, $\text{MI}_{\max} = 0.25$, $c_{\text{rej}} = 2.0$.
- **Flag ON (`calibrated_thresholds_v2.json`, fitted strictly on `processed_dataset/valid` $n=719$):**
  $\tau_{\text{knn}} = 0.5193$ (4th pct, strictly above synthetic far-OOD max), $\tau_{\text{knn\_hard}} = 0.4250$, $\tau_{\text{ood}} = -1.6952$ (5th pct), $\tau_{\text{ood\_hard}} = -2.1500$, $\tau_{\text{rel}} = -1.7943$ (5th pct), $s_{E,\text{thr}} = 1.2374$ (4th pct), $\text{conf}_{\min} = 0.68$, $\text{margin}_{\min} = 0.14$, $\text{MI}_{\max} = 0.125$ (~97.5th pct), $c_{\text{rej}} = 2.0$ (unchanged). Strong OOD (`REJECT-UNKNOWN`) requires k-NN dissimilarity alongside secondary breaches (`ev_knn_hard` OR `(ev_fam_deep AND ev_knn_low AND conf < 0.85)` OR `(ev_energy_low AND ev_knn_low AND ev_fam_breach AND conf < 0.82)`).
