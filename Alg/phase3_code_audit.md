# Phase 3 — Notebook Code Audit — Project 69: IDM Indonesia (Village Development Index 2024)

- **Date:** 8 Dec 2026 (audit run 8 Dec 2026 ~15:22–16:05 PKT)
- **Auditor:** Phase 2+3 worker (parent coordinator 0eb536b7)
- **Notebook audited:** `~/workspace/kaggle-original/69-idm-indonesia/69-idm-indonesia-original.ipynb`
  (36 code cells, 0 markdown, 0 comments, 0 docstrings — verified programmatically
  with `tokenize` + `ast`; cell ids unique; 8 inline PNGs; 0 error outputs; execution
  counts 1–36 sequential; the single build notebook)
- **Method:** every code cell read in full (cell dump in
  `working/69/69-idm-indonesia-original_cells.txt`); clean-kernel re-execution
  of the original notebook via **nbclient** with `~/workspace/venv_nb/bin/python`
  (nbclient 0.11.0, Python 3.12.3, scikit-learn 1.9.1, NumPy 2.5.5, pandas 3.1.1,
  LightGBM 4.7.0, XGBoost 3.4.1, SHAP 0.54.1, matplotlib 3.11.2, seaborn 0.13.2)
  in an isolated scratch dir (`working/69/reexec/`; `data/` is a symlink to the
  on-disk data dir — **no data copy**, project folder never written to).
  Independent recomputation of the split, the official status bands, and the CV
  standard-deviation convention (Phase 2). Corrected notebook built with
  `working/69/build_corrected.py` and re-executed the same way
  (`working/69/reexec_corr/`).
- **Headline verdict: NEEDS CORRECTION — one Major methodological defect, fixed in
  the corrected notebook.** The headline numbers are genuine computations: the
  clean-kernel re-execution reproduces `results_summary.csv` **byte-identically**,
  `idm2024_clean.csv` **byte-identically**, and **7 of the 8 staged figures
  md5-identically** (fig07 differs only by SHAP beeswarm jitter, §1). But the
  "best model" is selected on **test R² / test accuracy** (cells 28, 30), so the
  CV, island test, explainability and demo all use test-selected models (C-01).
  The selection is not close on the regression side and the winners are also best
  by validation on the same metrics, so no number changes when the selection is
  fixed — but the procedure violates the no-test-tuning rule and must be
  corrected. The corrected notebook fixes it, plus the undisclosed derived column
  in the clean file (C-03) and the unstated CV-std convention (C-02); its only
  numeric deltas are **none** — every model number is identical, and the only
  file that changes is the clean CSV (90 columns instead of 91). The headline
  conclusions are unchanged: XGBoost is best, 0.90 is not reached, the island
  test fails.

## 1. Clean-kernel re-execution of the ORIGINAL notebook (36 cells)

- **Command:** `~/workspace/venv_nb/bin/python run_reexec.py` — nbclient
  `NotebookClient`, kernel `python3` (venv_nb), `timeout=3600`, cwd
  `working/69/reexec/` (notebook copy only; `data/` is a symlink to the on-disk
  data dir). Log: `working/69/reexec/phase3_reexec_log.txt`.
- **Result — SUCCESS, 8 Dec 2026. Runtime 922.0 s. Exit code 0. Errors: 0.
  Execution counts: 1–36 sequential, all 36 cells.** Sources byte-identical to
  the stored notebook. Stdout compared cell-by-cell against the stored outputs:
  **35 of 36 cells byte-identical; cell 6 differs only in the 16th decimal place
  of three printed float correlations** (0.8101249185357583 vs …563, and the
  same ±2e-16 on ike/ikl) — floating-point summation-order noise between runs,
  immaterial, and below the report's 4-decimal rounding. Inline PNGs: **7 of 8
  byte-identical** to the stored inline images; the eighth (cell 34, SHAP
  fig07) differs by beeswarm jitter only (see §2). 0 numeric differences in any
  cell.
- **Headline numbers reproduced exactly (local run):**

| Metric | Stored output | Re-executed | Delta |
|---|---|---|---|
| XGBoost test R² / RMSE / MAE | 0.4537 / 0.0711 / 0.0567 | identical | 0 |
| XGBoost val R² / train R² | 0.4913 / 0.7442 | identical | 0 |
| LightGBM test R² / RMSE / MAE | 0.4532 / 0.0712 / 0.0565 | identical | 0 |
| RandomForest test R² (train 0.9475) | 0.4493 | identical | 0 |
| MLP test R² / Ridge test R² | 0.3685 / 0.3193 | identical | 0 |
| XGBoost test accuracy / macro-F1 | 0.5223 / 0.4458 | identical | 0 |
| LightGBM test accuracy / macro-F1 | 0.5162 / 0.4536 | identical | 0 |
| XGBoost CV R² mean ± std (folds 0.5138, 0.5324, 0.6053, 0.4770, 0.4661) | 0.5189 ± 0.0494 | identical | 0 |
| XGBoost CV accuracy mean ± std (folds 0.5217, 0.5673, 0.5373, 0.5210, 0.5125) | 0.532 ± 0.0194 | identical | 0 |
| Ablation test R² / accuracy: embeddings-only 0.3652 / 0.482; +covariates 0.4532 / 0.5162; survey sub-indices 0.9996 / 0.9961 | identical | 0 | 0 |
| Island transfer R²: Java→outer −0.1204 (RMSE 0.1114, acc 0.3951); outer→Java −0.6971 (RMSE 0.1031, acc 0.4167) | identical | 0 | 0 |
| Multi-task test R²: iks 0.3866, ike 0.4165, ikl 0.1660 | identical | 0 | 0 |
| Per-class XGBoost test (precision/recall/F1/support): ST 0.47/0.18/0.26/51; T 0.41/0.36/0.39/413; B 0.60/0.63/0.62/3005; MAJU 0.41/0.46/0.43/2752; MANDIRI 0.59/0.50/0.54/2423 | identical | 0 | 0 |
| XGBoost gain importance top 4: built_m2 0.2985, ntl_mean 0.0949, lon 0.0662, lat 0.0428 | identical | 0 | 0 |
| Demo (first 3 test rows): errors 0.061 / 0.0032 / 0.0081; status 1/3 correct | identical | 0 | 0 |
| Split counts: train 48,978 / 293 regencies; val 9,932 / 63; test 8,644 / 63; overlaps 0/0/0 | identical | 0 | 0 |
| 90% target reached by any model | False / False | identical | 0 |

- **Determinism:** every RNG is seeded (`random_state=42` on all models and both
  `GroupShuffleSplit`s; `np.random.RandomState(42)` for the SHAP sample). The
  re-execution reproduces every printed number to 4 dp — the notebook is
  deterministic in practice on this environment, except for the SHAP beeswarm
  jitter (fig07) and the 1e-16 float noise in cell 6.

## 2. Staged deliverables vs the re-run

| Check | Result |
|---|---|
| `results_summary.csv` (13 rows) | **Byte-identical** to the re-executed output (md5 8176bc6e…) |
| `idm2024_clean.csv` (67,554 rows) | **Byte-identical** to the re-executed output (md5 62af74c8…) |
| Figures fig01–fig06, fig08 | **All 7 md5-identical** to the re-executed figures |
| Figure fig07 (SHAP summary) | **Differs** (staged ec878cf4… vs re-executed 04566900…): same dimensions 1146×1410, 3.28% of pixels differ, mean abs pixel diff 0.94 — beeswarm point jitter, which is non-deterministic by design. The feature ordering and value ranges are unchanged. Not a defect; the same behaviour was documented in verification_log.md §6. |
| Stored inline PNGs vs staged figures | The inline images are the notebook-backend renders at lower resolution (e.g. fig01 inline 783×469 vs staged 1172×703 — the savefig dpi=150 files vs the inline dpi=100 renders), so they are not byte-identical to the staged files by construction. **Orig inline == re-executed inline byte-identically for 7 of 8 figures** (only fig07 differs, jitter); the staged on-disk figures are the deliverables and 7/8 are md5-identical either way. |
| Zip `69-idm-indonesia.zip` (13 entries) | Contains the notebook (md5 7b563426…, identical to the original), fig01–fig08, build_log.md, verification_log.md, report.md. Sizes match the on-disk files except fig07, where the zip (207,726 B) matches the on-disk file and **disagrees with verification_log.md §3's stated 208,392 B** — a stale size in the log (run-5 figure), not a project defect. The zip omits results_summary.csv, idm2024_clean.csv, report.docx/pdf/html and the data — it is a partial delivery bundle, not a full one (Phase 13/14 note). |
| Original-file integrity | md5s recorded BEFORE any run in `working/69/pre_run_md5.txt` (31 files) and verified AFTER every run: **all 31 files OK, byte-identical** (`post_run_md5.txt`, diff empty) |

## 3. Issue table (cell-by-cell)

Severity: **Critical** = the central claim is wrong; **Major** = wrong numbers or
a broken central claim; **Minor** = real defect with small or bounded effect;
**Info** = observation / limitation, no code change needed.

| # | Cell(s) | Original code (essence) | Problem | Correction | Test result |
|---|---|---|---|---|---|
| C-01 | 28, 30 (downstream: 32, 33, 34, 35) | Cell 28: `best_reg_name = reg_table.sort_values("test_R2", ...)`; cell 30: `best_cls_name = cls_table.sort_values("test_accuracy", ...)`; CV (32), island test (33), explainability (34) and demo/CSV writer (35) all use `best_reg_model` / `best_cls_model` | **MAJOR — best-model selection uses the test set.** Model selection is tuning, and the test set must never be used for it (audit integrity rules §19). Every downstream analysis is conditioned on a test-selected model. **Effect is bounded to zero in this instance:** XGBoost is also best by validation R² (0.4913 vs LightGBM 0.4879) and by validation accuracy (0.5354 vs 0.5306), so the winners and every number are unchanged when selection is fixed — but the procedure is wrong and the report's "best model" phrasing inherits it. | **Fixed in corrected notebook:** selection by `val_R2` / `val_accuracy`, prints changed to "BEST MODEL BY VAL R2 / VAL ACCURACY" plus the val-selected model's test numbers. | Corrected run: same winners (XGBoost / XGBoost), same test R² 0.4537, same accuracy 0.5223, same CV / island / SHAP / demo numbers. |
| C-02 | 32, 35 | `np.std(cv_reg_scores)` / `np.std(cv_cls_scores)` — NumPy default ddof=0 (population std) | **Minor — the CV "± std" convention is unstated.** Reported 0.5189 ± 0.0494 and 0.532 ± 0.0194 are population stds; sample std (ddof=1) would be 0.0553 / 0.0217. The values are reproducible only if the reader knows the convention, and the report never states it. | **Fixed:** prints now read "std (population, ddof=0)". Values unchanged (the CSV writer uses the same np.std, so results_summary.csv is byte-identical). | Corrected run: same CV numbers with the labelled convention. |
| C-03 | 16, 22 | Cell 16 adds `df["is_java"]`; cell 22 saves `clean.to_csv("idm2024_clean.csv")` — the saved file inherits the derived column | **Minor — the clean file carries an undisclosed derived column.** `idm2024_clean.csv` has 91 columns vs the raw file's 90; the extra `is_java` boolean (True 22,424 / False 45,130) is correct (verified against the province rule) and is what the island test uses, but it is not mentioned in report §2.3 and a reader comparing clean vs raw finds an unexplained 91st column. | **Fixed:** cell 22 now saves `clean.drop(columns=["is_java"])` (90 columns, values otherwise identical) and prints that the derived column is excluded. In-memory `clean` still carries `is_java` for cell 33. | Corrected run: clean CSV 67,554 × 90, values equal to the staged file minus `is_java`. |
| C-04 | 30 | "Best classifier" = highest test accuracy (XGBoost 0.5223); LightGBM has the higher macro-F1 on both val (0.4619 vs 0.4555) and test (0.4536 vs 0.4458) | **Minor — the "best classifier" designation is metric-dependent.** Both models' full numbers are printed in cell 30 and in report Table 2, so nothing is hidden — but the report headlines XGBoost's accuracy 0.5223 / macro-F1 0.4458 while LightGBM is the better classifier by macro-F1, the metric the report itself leads with for class balance. Phase 5/12 must decide the headline metric and state it; the corrected notebook keeps accuracy as the selection metric (the project's stated rule) and does not change the winner. | Not changed (methodology decision for Phase 5/12). | — |
| C-05 | 27 | MLP `early_stopping=True, validation_fraction=0.1` | **Info — the MLP's early-stopping split is random, not regency-grouped.** The 10% internal validation is drawn from the training rows only, so there is no leakage across the grouped split, but the early-stopping signal is not group-aware. No numeric effect demonstrated; the MLP is the 4th of 5 models and does not drive any headline. | Not changed. | MLP test R² 0.3685 reproduces exactly. |
| C-06 | 0 | `DATA_DIR` fallback `"/kaggle/input/idm-2024-village-tabular/idm2024_tabular.csv"` | **Minor — portability note.** The notebook runs as stored only where a `data/idm2024_tabular.csv` (or the Kaggle input path) exists next to it. The audit ran it via a `data/` symlink; on any other machine the relative `data/` candidate must exist. | Not changed (setup difference only). | Scratch runs resolved `data/` via symlink. |
| C-07 | 33 | Island test fits on **all** Java / all outer-island villages (train + val + test) and evaluates on the other side | **Info — the island test is a separate experiment, not a held-out test.** It reuses test-set villages in both the fit and the evaluation, so its R² values (−0.1204 / −0.6971) are not held-out estimates in the same sense as the main test numbers. The report presents it as a transfer test, which is the right framing, and it does not contaminate the main test metrics (the main models are fit on train only). | Not changed. | Island numbers reproduce exactly. |
| C-08 | 32 | CV: 5-fold `GroupKFold` on the **train portion only**, `clone(best_reg_model)` / `clone(best_cls_model)` | **Info — CV design is honest.** Folds are drawn from train only (no test rows in any fold), groups are regencies, and the imputer was fit on train only, so the CV is leakage-free. The CV is of a test-selected model (downstream of C-01); after the fix it is of a val-selected model. The test R² (0.4537) sits below the lowest CV fold (0.4661), which the report discloses honestly (§6). | Not changed. | CV numbers reproduce exactly. |
| C-09 | 23 | Split: `GroupShuffleSplit(test_size=0.15, random_state=42)` then `test_size=0.1765` on the remainder; imputer fit on train only | **Info — no leakage; split replays exactly.** Train 48,978 / 293 regencies, val 9,932 / 63, test 8,644 / 63, overlaps 0/0/0 (Phase 2 §5). The two-step construction is unusual (0.1765 is chosen to land on 63/63 regencies) but deterministic and disclosed. | Not changed. | Split replay exact. |
| C-10 | 31, 34 | Survey sub-indices appear only in the ablation (cell 31) and as multi-task targets (cell 34); never in main-model features | **Info — no target leakage in the main models.** FEATURES = 64 ae_A* + 13 covariates (n_px, area_km2, pop_sum, pop_dens, built_m2, built_frac, elev_mean, elev_std, slope_mean, access_min, ntl_mean, lon, lat) = 77. The near-deterministic survey route (R² 0.9996 / accuracy 0.9961) is presented as an ablation that exposes the trivial route, not as a model result. | Not changed. | Ablation numbers reproduce exactly. |
| C-11 | 34 | SHAP `summary_plot` on 1,000 test rows (`RandomState(42)` sample) | **Info — fig07 is non-deterministic by construction.** The beeswarm jitter is unseeded, so fig07's md5 differs on every run (three runs: three md5s; 3.28% of pixels differ, mean abs diff 0.94). Feature ordering and value ranges are unchanged. No code fix applied — seeding the jitter would change the figure for no scientific gain; the figure must be regenerated from the final run in Phase 12, not copied across runs. | Not changed. | fig07 ordering/ranges unchanged across runs. |
| C-12 | 35 | Demo uses `test_idx[:3]` — the first three test rows, all Aceh Selatan (regency 1101), incl. the name-missing village 1101012003 | **Info — demo is a convenience sample, not a random sample.** All three rows are from one held-out regency; status 1/3 correct. Disclosed in verification_log.md (F11). No code change in this phase; Phase 12 should either randomise the demo or label it as the first three test rows. | Not changed. | Demo numbers reproduce exactly. |
| C-13 | 23, 34 | `lon` / `lat` are features (top-4 gain importance: lon 0.0662, lat 0.0428) | **Info — coordinates carry signal and are disclosed as a warning.** The report §4.6 states plainly that part of the model's skill is memorising which provinces are developed, "which is exactly what fails in the island test". Honest handling; no code change. | Not changed. | Importance values reproduce exactly. |

**Issue counts:** Critical 0; Major 1 (C-01); Minor 4 (C-02, C-03, C-04, C-06);
Info 8 (C-05, C-07, C-08, C-09, C-10, C-11, C-12, C-13). Total 13 issues. No hard-coded result literals found anywhere
in the notebook (all numbers are computed in-notebook; 0 occurrences of 0.4537,
0.5223, 0.4458, 0.5189, 0.9996, 0.9961, −0.1204, −0.6971 in the source). No
manually inserted outputs found (all stored outputs are genuine execution
transcripts; the single differing cell differs only in 1e-16 float noise).

## 4. Corrected notebook

- **File:** `~/workspace/master-research-audit/working/69/69-corrected.ipynb`
  (36 code cells, 0 markdown, 0 comments, 0 docstrings — verified programmatically
  with `tokenize` + `ast`; no stored outputs yet — it is the clean pre-execution
  source). Clean pre-execution source preserved as
  `reexec_corr/69-corrected.ipynb` by the runner. Builder:
  `working/69/build_corrected.py`. All cell ids unique; the source diff against
  the original touches **only cells 22, 28, 30, 32** (verified by exact
  cell-by-cell diff).
- **Fixes applied (4 cells changed, nothing else):**
  1. **Cell 22 (C-03):** saved clean CSV excludes the derived `is_java` column.
  2. **Cell 28 (C-01):** best regression model by validation R² + selection print.
  3. **Cell 30 (C-01):** best classifier by validation accuracy + selection print.
  4. **Cell 32 (C-02):** CV std prints state the convention (population, ddof=0).
- **What was deliberately NOT changed:** the cleaning decisions (except the
  saved file's columns); the split (seed 42, regency-grouped, 48,978/9,932/8,644);
  all model implementations, hyperparameters, seeds and epoch budgets; the CV
  design (5-fold GroupKFold, train only); the ablation, island test and
  multi-task analyses; the metric definitions; the figure code and filenames;
  the accuracy-based classifier-selection metric (C-04 — a Phase 5/12 decision).
- **Corrected re-execution:** `~/workspace/venv_nb/bin/python run_corrected.py`
  (nbclient, same scratch setup, fresh `reexec_corr/` dir). **Runtime 749.3 s.
  0 errors, 36 cells, execution counts 1–36 sequential.** Log:
  `working/69/reexec_corr/phase3_reexec_corrected_log.txt`.
- **Corrected-run results (diff vs the staged deliverables):**

| Check | Result |
|---|---|
| All 5 regression models (train/val/test R², RMSE, MAE) | **Identical to staged** (XGBoost test R² 0.4537, RMSE 0.0711, MAE 0.0567) |
| Both classifiers (train/val/test accuracy, macro-F1) | **Identical to staged** (XGBoost 0.5223 / 0.4458; LightGBM 0.5162 / 0.4536) |
| Best models (C-01) | XGBoost / XGBoost, selected by val R² 0.4913 / val accuracy 0.5354 — same winners, same numbers |
| CV (C-02) | **Identical values** (0.5189 ± 0.0494; 0.532 ± 0.0194), now labelled population std |
| `results_summary.csv` | **Byte-identical** to staged (md5 8176bc6e…) |
| `idm2024_clean.csv` (C-03) | **67,554 × 90** (was × 91); values equal to staged minus `is_java` |
| Ablation / island / multi-task / per-class / importance / demo | **Identical to staged** |
| Figures | fig01–fig06, fig08 **md5-identical** to staged; fig07 **differs** (SHAP jitter only, C-11) |
| Cells differing from the original re-execution | 5 of 36: cells 22, 28, 30, 32 (the intended print/selection changes) and cell 34 (fig07 inline PNG jitter only); all other cells byte-identical stdout |

- **Reading the corrected numbers:** the corrections move **zero** model numbers.
  The val-selected winners are the same models, the CSV is byte-identical, and
  the only file that changes is the clean CSV (one derived column removed). The
  90% target is still not reached by any model. No conclusion in the report
  changes; the corrected notebook is simply the honest version of the same
  analysis.

## 5. Open items for later phases

1. Phase 12/22: adopt the corrected notebook as the final notebook (36 cells, 0
   markdown, 0 comments); replace the staged `idm2024_clean.csv` with the
   corrected run's 90-column file; regenerate fig07 from the final run (it is
   non-deterministic — never copy it across runs); update report §3.2/§4.1
   (best model selected by validation R²/accuracy) and §2.3 (clean file is 90
   columns; `is_java` is a derived in-notebook column), and §4.4 (CV std is
   population std, ddof=0).
2. Phase 5: decide the classifier headline metric — accuracy (XGBoost 0.5223)
   or macro-F1 (LightGBM 0.4536) — and state the rule (C-04). The numbers for
   both are already computed and disclosed.
3. Phase 6: note the MLP's random early-stopping split (C-05) and the island
   test's reuse of test-set villages (C-07) in the validation discussion.
4. Phase 8: verify every report number against the *corrected* run (§4 table);
   the verification_log.md §3 fig07 size (208,392 B) is stale — the on-disk
   and zipped file is 207,726 B.
5. Phase 13/14: the delivery zip is partial (no results_summary.csv,
   idm2024_clean.csv, report.docx/pdf/html, or data) — rebuild the full bundle.

---
*Phase 3 code audit complete. Original notebook and all 31 original files verified
byte-identical after every run (31/31 md5 OK). The headline numbers XGBoost test
R² 0.4537 / accuracy 0.5223 / macro-F1 0.4458, CV 0.5189 ± 0.0494 reproduce exactly;
the corrected notebook fixes test-set model selection, the clean-file derived
column, and the CV-std labelling, changing zero model numbers. Corrected notebook
executed cleanly (36 cells, 749.3 s, 0 errors); fig01–fig06 and fig08 are
md5-identical to the staged set.*
