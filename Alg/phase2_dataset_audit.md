# Phase 2 — Dataset Authenticity & Quality Audit — Project 69: IDM Indonesia (Village Development Index 2024)

- **Date:** 8 Dec 2026 (audit run 8 Dec 2026, ~15:20–15:35 PKT)
- **Auditor:** Phase 2+3 worker (parent coordinator 0eb536b7)
- **Project folder:** `~/workspace/kaggle-original/69-idm-indonesia/`
- **Dataset:** Kaggle `yobelyuantomo/idm-2024-village-tabular` ("IDM 2024 Village Tabular (AlphaEarth + geospatial)"), IDM 2024 village-level tabular, Indonesia
- **Method:** independent recomputation from disk with `working/69/phase2_audit.py` (pandas + NumPy + scikit-learn, ~20 s; no download — the 111.5 MB CSV was already on disk). Full numeric output: `working/69/phase2_audit_results.json`. Split replay and official-band check: `working/69/phase2_split_band.txt`. The live Kaggle dataset page text was fetched 8 Dec 2026 (page crawled 8 Dec 2026 15:23 UTC) and compared with the on-disk `data/DATA_DICTIONARY.md`. No live browser was available to this worker, so the Kaggle page's licence badge / file listing could not be viewed directly (see P2-1).
- **Verdict: PASS WITH QUALIFICATIONS — every dataset count in the report reproduces exactly from disk, the cleaning and the regency-grouped split replay exactly, and the one status-band exception is confirmed. But the dataset-level licence claim is unverified (P2-1), and the cleaned file carries an undisclosed derived column (P2-2).** No fabrication was found in any dataset count.

## 1. Reproduction summary — every published count verified exactly

| Claim (report / data dictionary) | Independent recomputation | Match |
|---|---|---|
| 67,558 rows, 90 columns; dtypes float64 81, str 5, int64 4 | Same | ✅ exact |
| File size 111,523,697 B; dictionary 1,763 B | Same on disk | ✅ exact |
| 0 duplicate kode_desa; 0 duplicate full rows; 0 duplicate kode_desa+desa; 67,558 unique kode_desa; 50,928 unique village names | Same | ✅ exact |
| 295 missing cells in 72 columns: access_min 214 (0.3168%), iks/ike/ikl/idm/status 3 each (0.0044%), n_px 1, desa 1, each ae_A* 1 (0.0015%) | Same | ✅ exact |
| IDM range 0.2273–1.0000, mean 0.7312, std 0.1028, median 0.7271; iks mean 0.7865, ike 0.6452, ikl 0.7620 | Same (0.73121 / 0.10281 / 0.7271; 0.78649 / 0.64517 / 0.76197) | ✅ exact |
| Status counts BERKEMBANG 22,888 (33.88%), MAJU 22,393 (33.15%), MANDIRI 16,899 (25.01%), TERTINGGAL 4,241 (6.28%), SANGAT TERTINGGAL 1,134 (1.68%), 3 missing labels; majority baseline 0.3388 | Same | ✅ exact |
| IDM = mean of sub-indices: max abs diff 0.0000667, mean abs diff 0.0000253, 0 rows differ by > 0.001 | Same (6.6667e-05 / 2.5302e-05 / 0) | ✅ exact |
| Correlations with IDM: iks 0.8101, ike 0.8489, ikl 0.7153 | Same (0.81012 / 0.84885 / 0.71534) | ✅ exact |
| Status bands: 67,554 of 67,555 labelled rows match; exactly 1 disagrees (KUPANG BERSIH, kode_desa 6213062003, IDM 0.741022, labelled BERKEMBANG) | Same — verified against the **official** Kemendes bands (ST ≤ 0.4907; T ≤ 0.5989; B ≤ 0.7072; MAJU ≤ 0.8155; MANDIRI above), not just the notebook's thresholds | ✅ exact |
| Embedding coverage 67,557/67,558 (99.9985%): 1 row all-64 missing, 0 partial | Same | ✅ exact |
| Problem rows: PENGIKIK 2101092008 (labels, no embeddings/n_px/access_min); BATU JAYA 1105022062, PULO BUNTA 1106082013, WONOREJO 6311012020 (embeddings, no labels); 0 rows missing both; 1 name-missing row 1101012003 | Same | ✅ exact |
| access_min = 0 in 4,873 rows; > 1,000 min in 864; max 3,080.84; n_px < 1,000 in 191, min 20; pop_sum = 0 in 37; built_frac = 0 in 1,222 | Same | ✅ exact |
| lon 95.039–140.989, lat −10.938–5.895; 0 rows outside Indonesia's range; 0 IDM/sub-index values outside 0–1 | Same (95.0391–140.9887; −10.9380–5.8952) | ✅ exact |
| Embedding values −0.4328–0.4519; 0 dims zero std; 0 dims std < 0.01 (min std 0.0426) | Same | ✅ exact |
| 36 provinces, 419 regencies (kode_kab); sizes 1–789, mean 161.24, median 138; 2 regencies with 1 village, 5 with < 5, 14 with < 20 | Same | ✅ exact |
| Java 22,424 villages (33.19%), outer islands 45,134; mean IDM Java 0.7780, outer 0.7080 | Same (0.77797 / 0.70798) | ✅ exact |
| Lowest province means Papua Pegunungan 0.4210 (n=390), Papua Tengah 0.4246 (n=40), Papua Selatan 0.5027 (n=55); highest Bali 0.8691 (n=630), DIY 0.8569 (n=391), Riau 0.8105 (n=1,563); 8 provinces < 0.65, 6 > 0.80 | Same | ✅ exact |
| Java: 1 SANGAT TERTINGGAL, 68 TERTINGGAL; outer islands: 1,133 and 4,173 | Same | ✅ exact |
| Covariate correlations with IDM: built_m2 0.4149, access_min −0.3563, built_frac 0.3382, pop_dens 0.3329, ntl_mean 0.3190, slope_mean −0.3088, pop_sum 0.3070, lat −0.2303, lon −0.0929 | Same | ✅ exact |
| Embedding correlations: strongest ae_A25 0.3825; 8 dims \|r\| > 0.3; none > 0.5 | Same (ae_A25 0.38251; 8; max 0.38251) | ✅ exact |
| Cleaning removes exactly 4 rows (3 missing labels, 1 missing embeddings, 0 both); clean set 67,554 rows (99.9941%); clean missing cells 214 (access_min 213, desa 1) | Same; dropped kode_desa verified as exactly 2101092008, 1105022062, 1106082013, 6311012020 | ✅ exact |
| Train median access_min 26.197 min (imputer fit on train only) | Same (replay §3) | ✅ exact |
| Split (GroupShuffleSplit, seed 42): train 48,978 / 293 regencies (72.5%), val 9,932 / 63 (14.7%), test 8,644 / 63 (12.8%); 0 regency overlap | Same — replayed exactly (first split test_size 0.15 → test 8,644/63; second split test_size 0.1765 on the remainder → train 48,978/293, val 9,932/63) | ✅ exact |

## 2. Source, organisation, and provenance

- **Source:** Kaggle dataset `yobelyuantomo/idm-2024-village-tabular`, "IDM 2024 Village Tabular (AlphaEarth + geospatial)". The uploader is a Kaggle user (yobelyuantomo), not the originating institution. The underlying labels come from **Kementerian Desa PDT** (Ministry of Villages, Disadvantaged Regions and Transmigration — a government body) via Satu Data Kemendes; village boundaries from **BPS** (Statistics Indonesia, government) via HDX COD-AB; AlphaEarth embeddings from **Google DeepMind** (company) via Google Earth Engine; WorldPop, JRC GHSL, Copernicus DEM, Malaria Atlas Project accessibility, VIIRS night lights (EOG/NOAA). The dataset therefore satisfies the user's source rule (government bodies + a company + established research programmes) at the component level.
- **Files on disk:** `data/idm2024_tabular.csv` (111,523,697 B), `data/DATA_DICTIONARY.md` (1,763 B). No licence file is shipped with the dataset. No boundary/polygon files, no raster files, and no raw IDM survey files are on disk — the table is the only data artefact, so the polygon crosswalk cannot be independently checked from disk (P2-5).
- **Construction (per the Kaggle page / dictionary):** each source is summarised inside the village polygon, then merged on `kode_desa` (one row = one village); IDM villages are matched to polygons by a **name-based crosswalk** (kab + kec + desa); the table is raw — missing values and outliers intentionally NOT treated. The Kaggle page states the construction flow in a diagram file (`dataset_construction_diagram.png` in the Data tab) that is **not** on disk here.
- **Coverage:** the dictionary and page state that ~10% of IDM villages have no polygon and are excluded. The release holds 67,558 villages; Indonesia had ~75,000+ desa in 2024, so the exclusion is plausible in magnitude but **not measurable from the table alone** (P2-5).
- **No sampling:** the notebook uses the full release; no rows are sampled or held back. The only exclusions are the four cleaning drops (§4).

## 3. Licence and permitted use — dataset-level "CC BY 4.0" NOT verified (P2-1)

- **What the report claims:** report.md header and §2.1 state the dataset is "CC BY 4.0"; audit_log_69.md Phase 1 records "License (as stated on disk): CC BY 4.0".
- **What the fetched Kaggle page text shows (8 Dec 2026, crawled 15:23 UTC):** the page text contains **no dataset-level licence field at all**. Its "Sources and licences (attribution required)" section lists **component** licences only:
  - IDM labels: Kementerian Desa PDT (Satu Data Kemendes), **ODC-By**.
  - Village boundaries: HDX COD-AB Indonesia (BPS) — no licence stated.
  - AlphaEarth Satellite Embedding V1 (Google DeepMind / Google Earth Engine), **CC-BY 4.0**.
  - WorldPop, GHSL (JRC), Copernicus DEM GLO-30, MAP accessibility (Weiss et al. 2018), VIIRS night lights (EOG) — no licences stated.
  - Citation/attribution section: "Please credit Kementerian Desa PDT (IDM), Google DeepMind AlphaEarth Foundations Satellite Embedding V1 (CC-BY 4.0), WorldPop, JRC GHSL, Copernicus DEM, Malaria Atlas Project, NOAA/EOG VIIRS."
- **What the on-disk dictionary shows:** identical in substance to the page text — the same component list, the same "attribution required" heading, and no dataset-level licence statement. The on-disk copy is a shorter/older version of the page text (see P2-4).
- **Finding:** the blanket "CC BY 4.0" for the whole dataset is **not verified from any on-disk source or from the fetched Kaggle page text**, and it is in tension with the component licences: the IDM labels — the target variable itself — are ODC-By, not CC BY 4.0. A reader who relied on the report's "CC BY 4.0" alone would wrongly conclude the whole dataset (including the labels) is under CC BY 4.0.
- **What this permits/forbids (on the evidence available):** research use with attribution is plainly intended (the page says "attribution required" and lists the credits to give). Whether the dataset as a whole may be redistributed, and under which licence, cannot be established from the evidence this worker could fetch — the Kaggle page's licence badge was not visible in the fetched page text, and no live browser was available to view it. **This needs a live-browser check of the Kaggle page's licence badge, or a user ruling, before any publication.** Until then the report should state the component licences (ODC-By for the IDM labels, CC-BY 4.0 for AlphaEarth, unstated for the rest) and attribute as the page asks, rather than the single "CC BY 4.0" label.
- **No licence conflict with this audit:** no data are redistributed; the audit works on the local copy only, for non-commercial research, with attribution in the report.

## 4. Cleaning — replays exactly, with one undisclosed derived column (P2-2)

| Step (notebook cells 16, 22) | Result |
|---|---|
| Drop rows missing labels (idm/status) | 3 rows (BATU JAYA, PULO BUNTA, WONOREJO) |
| Drop rows with all 64 embeddings missing | 1 row (PENGIKIK) |
| Rows dropped for both reasons | 0 |
| Clean set | **67,554 rows (99.9941%)** — exact |
| Remaining missing cells in clean set | **214** (access_min 213, desa 1) — exact |
| Value equality, clean vs raw on shared rows | **0 differing values** in every numeric and string column (verified by kode_desa join) |

- **P2-2 (Minor):** `idm2024_clean.csv` has **91 columns, not 90** — it carries an extra derived boolean column `is_java` (True 22,424 / False 45,130), added by notebook cell 16 from the province names before the clean file is written in cell 22. The column's values were verified to match the province rule exactly, and it is the column the island test (cell 33) uses — so it is correct, but it is **not disclosed anywhere in report §2.3**, which describes the clean set only by its row count. A reader comparing the clean file with the raw file finds an unexplained 91st column. Phase 12 should either document it in §2.3 or write the clean file without it (the island test can recompute it from `provinsi`).

## 5. Split construction — regency-grouped, replays exactly, leakage-free by design

- **Split rule (notebook cell 23):** `GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=42)` on `kode_kab` → test 8,644 rows / 63 regencies; then a second `GroupShuffleSplit(n_splits=1, test_size=0.1765, random_state=42)` on the remainder → train 48,978 rows / 293 regencies, val 9,932 rows / 63 regencies. 293 + 63 + 63 = 419 regencies; overlaps train–test 0, train–val 0, val–test 0.
- **Replay (independent implementation):** every count reproduces exactly, including the regency counts and the zero overlaps.
- **Why the grouping was necessary:** villages in the same regency share administration, roads and terrain. A random row split would leak that shared context. The grouping is the correct design and it works. The test set's status mix matches the report's Table 3 supports exactly (51 / 413 / 3,005 / 2,752 / 2,423).
- **Composition note (P2-9, Info):** the grouped split is not stratified: Java holds 2,450/8,644 = 28.3% of the test set vs 33.2% of the full clean set (train 17,411, val 2,563 Java villages). The test set is therefore somewhat more outer-island than the population. The report does not state this; it does not invalidate the split, but subgroup readings (e.g. the island test) should keep it in mind.
- **Imputation:** the median imputer is fit on train only (train median access_min 26.197 min) and applied to val/test — verified in the notebook code (cell 23) and by the replay. No target leakage in the split: the sub-indices (iks/ike/ikl) never enter any main-model feature set (they appear only in the survey ablation, cell 31, and as multi-task targets, cell 34).

## 6. The status bands — verified against the official thresholds

- The notebook's band function uses thresholds 0.4907 / 0.5990 / 0.7073 / 0.8155. These match the **official Kemendes IDM status bands** (2021 SOP, "Penentuan Status IDM": ST ≤ 0.4907; T: 0.4907 < IDM ≤ 0.5989; B: 0.5989 < IDM ≤ 0.7072; MAJU: 0.7072 < IDM ≤ 0.8155; MANDIRI: IDM > 0.8155) to within the 4-decimal rounding of the stored IDM values — the only material difference is the notebook's 0.7073 vs the official 0.7072, and no stored IDM value falls between them except the single 6-decimal row (0.741022).
- **Independent check against the official bands:** exactly **1 of 67,555 labelled rows disagrees** — KUPANG BERSIH (kode_desa 6213062003, IDM 0.741022, labelled BERKEMBANG where the band says MAJU). The report's §2.2 claim is therefore correct, and the thresholds are the published ones, not reverse-engineered from the data (the near-coincidence with the class min/max is because the official bands are what generated the labels).
- The single exception is kept in the data, undisclosed as a label correction — correct handling, and disclosed in report §6.

## 7. Missing values, duplicates, corruption, outliers

| Area | Finding |
|---|---|
| Missing values (raw) | 295 cells in 72 columns; dominated by access_min 214 (0.3168%); the 64 embedding columns each miss the same single row (PENGIKIK); labels miss 3 rows; village name misses 1 row. |
| Missing values (clean) | 214 cells: access_min 213, desa 1. The 213 access_min gaps are median-imputed inside the training pipeline (train median only). |
| Duplicates | 0 duplicate rows, 0 duplicate kode_desa, 0 duplicate kode_desa+desa pairs. 50,928 unique village names for 67,558 villages (name reuse across regencies is expected). |
| Corruption | None found. The CSV parses cleanly; all 90 columns present with the stated dtypes; no corrupt rows. |
| Outliers | access_min = 0 in 4,873 rows (villages at/inside a city — plausible, not an error); access_min > 1,000 min in 864 rows, max 3,080.84 min; n_px < 1,000 in 191 rows, min 20 px (thin polygons — the embedding mean over 20 pixels is noisy, but the row is kept and the report does not discuss it); pop_sum = 0 in 37 rows; built_frac = 0 in 1,222 rows; area_km2 up to 5,010.3 km². No outliers were dropped; none needed dropping for the stated analysis, but the 20-pixel minimum polygon is a data-quality caveat the report does not mention (P2-8, Info). |
| Label quality | Status is a near-deterministic function of the IDM score (1 exception in 67,555 under the official bands); the IDM score is the mean of the three sub-indices to within 6.7e-05. Labels are therefore internally consistent, but they are **survey labels joined by a name-based crosswalk** — any crosswalk mismatch is label noise that cannot be measured from the table alone (P2-5). |
| Imbalance | SANGAT TERTINGGAL is 1.68% overall (1,134 villages) and only 51 villages in the test set; TERTINGGAL 6.28% (413 in test). Per-class test metrics for the rarest class rest on n=51 — wide confidence intervals (Phase 10). |

## 8. Findings register (Phase 2)

| # | Severity | Finding | Evidence |
|---|---|---|---|
| P2-1 | **Major** | Dataset-level "CC BY 4.0" licence is **not verified**: neither the on-disk dictionary nor the fetched Kaggle page text states a dataset-level licence; the page lists component licences only (IDM labels **ODC-By**, AlphaEarth **CC-BY 4.0**, the rest unstated). The report's single "CC BY 4.0" label is in tension with the ODC-By labels and must not be published as-is. Needs a live-browser check of the Kaggle licence badge or a user ruling. | §3 |
| P2-2 | **Minor** | `idm2024_clean.csv` has 91 columns — an undisclosed derived `is_java` boolean (True 22,424 / False 45,130), verified correct against the province rule but not mentioned in report §2.3. | §4 |
| P2-3 | **Minor** | CV "mean ± std" uses the **population** standard deviation (ddof=0): regression 0.5189 ± 0.0494, classification 0.532 ± 0.0194; sample std (ddof=1) would be 0.0553 / 0.0217. The ddof is never stated in the report or the notebook. Bounded effect, but the number is not reproducible without knowing the convention. | §1, notebook cell 32 |
| P2-4 | **Info** | The on-disk `DATA_DICTIONARY.md` is an older, shorter version of the Kaggle page text: the live page (updated 2026-12-08, after the 6 Dec report) adds a construction diagram, class distribution, missing-values and suggested-use sections. Overlapping content matches verbatim. The report's "updated 2026-12-01" was true at build time. | §2 |
| P2-5 | **Info** | "~10% of IDM villages have no polygon and are excluded" and the name-based crosswalk are taken from the dataset documentation, not independently measured — no boundary files are on disk. Any crosswalk mismatch is unmeasurable label noise. (Already flagged as F9 in verification_log.md.) | §2, §7 |
| P2-6 | **Info** | 36 provinces present, not 38: DKI Jakarta is absent (it has no desa, only kelurahan, so it cannot appear in an IDM desa table) and Papua Barat Daya is absent (its villages remain coded under Papua Barat in this 2024 release — observed absence only; the reason is not stated on disk). | §2 |
| P2-7 | **Info** | The grouped split is not stratified by island: Java is 28.3% of the test set vs 33.2% of the clean set. Disclosed here for subgroup readings; not a defect. | §5 |
| P2-8 | **Info** | Smallest polygon has n_px = 20 (191 rows below 1,000 px): the 64-dim embedding mean over 20 pixels is noisy, but the rows are kept and the report does not discuss them. | §7 |
| P2-9 | **Info** | access_min is a 2015 accessibility surface applied to 2024 labels (disclosed in report §6, F8); 213 clean rows median-imputed. | §7 |
| P2-10 | **Info** | All headline dataset counts reproduce exactly (shapes, dtypes, missing values, duplicates, target statistics, correlations, geography, cleaning, split, band check). No fabrication or arithmetic error in any dataset count. | §1 |
| P2-11 | **Info** | The single status-band exception (KUPANG BERSIH, 0.741022, BERKEMBANG) is real and verified against the official Kemendes bands; the report's "exactly 1 disagrees" is correct. | §6 |

## 9. Open items for later phases

1. Phase 12/22: resolve P2-1 — check the Kaggle page licence badge in a live browser (or obtain a user ruling) and rewrite the licence statement as component licences + attribution; do not carry "CC BY 4.0" as the dataset licence into the paper.
2. Phase 12: document or drop the `is_java` column in the clean file (P2-2); state the CV std convention (ddof=0) wherever "± std" appears (P2-3).
3. Phase 6: carry the test-set composition (28.3% Java, n=51 rarest class) and the 20-pixel minimum polygon into the validation discussion.
4. Phase 8: the licence statement, the clean-file column count, and the CV std convention are the three dataset-side consistency items to verify against the corrected report.

---
*Phase 2 complete. All numbers above are recomputed from disk in this audit (`phase2_audit.py`, `phase2_audit_results.json`, `phase2_split_band.txt`); stored CSVs, the report and the publisher's page were used only as comparison targets, never as the source of a claimed number. The live Kaggle page text was fetched 8 Dec 2026 (crawled 8 Dec 2026 15:23 UTC) and matches the on-disk dictionary where they overlap.*
