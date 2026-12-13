# Trusted Dataset Source and License Report

**Generated:** 2026-12-08  
**Canonical Manifest:** [`ml_training/dataset_manifest.csv`](ml_training/dataset_manifest.csv)  
**Duplicate & Leakage Audit JSON:** [`ml_training/reports/v3/duplicate_detection_report.json`](ml_training/reports/v3/duplicate_detection_report.json)  

---

## 1. Source Verification Matrix

| Source Name | Role in SAFE-SORT v3 | Official Source URL | Verified License | Local Disposition |
|---|---|---|---|---|
| **MedBin (v7, 2025-02-26)** | **Primary Dataset (Preserved Untouched)** | `https://universe.roboflow.com/uob-ylti8/medbin_dataset` | **CC BY 4.0** (verified in `ml_training/dataset/README.dataset.txt`) | Retained intact (`2,119` original `640x640` images, `7,038` COCO annotations -> `6,843` segmentation-masked crops across `37` active classes). |
| **Medical Waste 4.0 (Zenodo 7643417)** | **Verified Additional Research Dataset** | `https://zenodo.org/records/7643417` | **CC BY 4.0** (`cc-by-4.0` verified via Zenodo API before download) | Downloaded (`800.76 MB`, verified `md5:ff63023bc30d77b63c2ebbc3b656fc69`). Imported `1,415` `1920x1080` RGB images across 13 classes; excluded `2,830` `640x400` monochrome stereo frames (`_l.png` / `_r.png`). |
| **HALE Lab – NITK Website** | **Audited (Not Biomedical Vision)** | `https://halelab.nitk.ac.in/datasets` | Not applicable | Live HALE Lab datasets page lists **Healthcare Text & NLP datasets only**; no biomedical waste image archive hosted directly there. |
| **TrashBox (NITK / `nikhilvenkatkumsetty`)** | **Manual Import Adapter Only (Not Auto-Downloaded)** | `https://github.com/nikhilvenkatkumsetty/TrashBox` | **`None` (`license: null` on GitHub API; `CITATION.cff` has no license terms)** | Excluded from automated download because license permissions are unspecified and images are web-scraped. Supported via gated CLI manual import only. |

---

## 2. Dataset Inspection, Hygiene & Duplicate Grouping Methodology

### 2.1 Why Medical Waste 4.0 Stereo Frames Were Excluded
Visual inspection and metadata inspection (`ml_training/reports/v3/external_dataset_inspection_report.json`) established that every capture timestamp in Medical Waste 4.0 comprises three files from an OAK-D stereo rig:
- `<timestamp>.jpeg`: `1920 x 1080` **color RGB** image (`1,415` total)
- `<timestamp>_l.png`: `640 x 400` **grayscale stereo left** image showing the camera mount frame (`1,415` total)
- `<timestamp>_r.png`: `640 x 400` **grayscale stereo right** image showing the camera mount frame (`1,415` total)

Including `_l.png` and `_r.png` in training/evaluation would leak stereo camera views across splits, triple-count physical items, and inject grayscale camera-mount artifacts into the RGB EfficientNet-B0 feature space. All `2,830` stereo monochrome files are retained in `ml_training/dataset_manifest.csv` under `split=excluded_stereo_duplicate` and `verification_status=excluded_monochrome_stereo_pair` sharing their parent capture group ID.

### 2.2 Multi-Stage Deduplication & Leakage Prevention
1. **Exact Cryptographic Hashing (`SHA-256`):** Identified zero exact byte duplicates inside `processed_dataset_v2` (`6,843` unique crop hashes, `2,103` unique source images) and zero cross-dataset exact hash overlaps between MedBin and Medical Waste 4.0.
2. **Perceptual Similarity Clustering (`64-bit dHash` + `64-bit DCT pHash`):** Applied Union-Find clustering within each canonical mapped class (`hamming(dHash) <= 6` and `hamming(pHash) <= 6`), consolidating `1,415` Medical Waste 4.0 RGB captures into **`1,273` independent visual scene clusters** (`82` near-duplicate capture bursts merged cleanly).
3. **Atomic Group Splitting:** Every `duplicate_group` cluster (`medbin_<source_sha256[:16]>` or `mw4_<mapped_class>_grp<id>`) is assigned atomically to a single split. Automated verification confirmed:
   - `cross_split_group_leakage_count`: **`0`**
   - `cross_dataset_exact_sha256_matches`: **`0`**
   - `cross_dataset_perceptual_matches`: **`0`**
   - `mw4_corrupt_files`: **`0`**

---

## 3. Canonical Manifest Schema & Verified Split Counts (`ml_training/dataset_manifest.csv`)

Exact CSV columns:
`image_id, image_path, original_dataset_name, original_source, original_class, mapped_class, image_type, license, duplicate_group, split, verification_status`

| Split | Image Count | Provenance Breakdown | Purpose |
|---|---|---|---|
| `train` | **`6,175`** | `5,178` MedBin crops + `997` Medical Waste 4.0 foreground-centered RGB | Model training & feature bank construction (`v3`) |
| `valid` | **`1,089`** | `872` MedBin crops + `217` Medical Waste 4.0 foreground-centered RGB | Temperature scaling (`T*`) & multi-signal OOD thresholding |
| `test_medbin` | **`793`** | `793` MedBin held-out crops (unchanged `processed_dataset_v2/test`) | Direct comparison against Baseline (`v1`) & SAFE-SORT (`v2`) |
| `test_external` | **`201`** | `201` unseen Medical Waste 4.0 real OAK-D RGB clusters (7 classes) | Cross-domain & new-class clinical generalization check |
| `excluded_stereo_duplicate` | **`2,830`** | OAK-D grayscale `_l.png` / `_r.png` stereo pairs | Excluded from training/eval to prevent leakage & grayscale artifacts |
| **Total Manifest Rows** | **`11,088`** | Complete lineage without deleting raw archives | Full auditability |

---

## 4. Manual HALE Lab NITK / TrashBox Verification Procedure

Because `nikhilvenkatkumsetty/TrashBox` lists `license: null` on GitHub and comprises web-scraped photographs:
1. Automated scripts do **not** download or ingest TrashBox automatically.
2. If you manually verify licensing terms for institutional/academic use and place the `Medical` subset locally under `ml_training/external_datasets/trashbox_manual/`, inspect and register it cleanly using:
```powershell
C:\Python314\python.exe -m ml_training.trusted_dataset_pipeline --import-trashbox --trashbox-dir ml_training\external_datasets\trashbox_manual --confirm-trashbox-license
```
3. Unverified web-scraped data will be quarantined into `split=eval_manual_trashbox` and never mixed silently into MedBin primary evaluation splits.
