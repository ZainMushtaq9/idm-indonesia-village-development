# Phase 12 Verification Log — Project 69 (IDM Indonesia)

## 0. Outcome

Phase 12 is complete. The final notebook (`final/69-final.ipynb`, 44 code cells) executed cleanly from scratch in run 3: **runtime 6,538.5 s (109.0 min), execution counts 1–44 sequential, 0 errors, status SUCCESS**. Headline numbers reproduce exactly (results_summary.csv and idm2024_clean.csv byte-identical to the corrected run). All six in-notebook validation arms S1–S6 ran with numbers; S7/S8 are pending (no live browser); S9 full text not fetchable. The corrected report (`final/REPORT-corrected.md`, 292 lines, 17 references, 0 placeholders) applies all 12 MUST-FIX items. Nothing has been submitted, published or modified on Kaggle/GitHub. Section 18 stays NOT VERIFIED.

## 1. Execution evidence

Environment: `~/workspace/venv_nb/bin/python`, xgboost 3.4.1, lightgbm 4.7.0, scikit-learn 1.9.1; 4 CPUs, 7 GB RAM. Runner: `run_final.py` (nbclient, kernel python3, per-cell timeout 7200 s, per-cell checkpoint write of the notebook on each cell start, run directory `final_run/` with `data/` symlinked to the original data dir).

Three attempts were needed; all three are recorded, none hidden:

- **Attempt 1** (started 8 Dec 2026 ~16:50 PKT): FAILED at 2,293.9 s in cell 37 (S2) with `AttributeError: 'numpy.random.mtrand.RandomState' object has no attribute 'integers'` — `boot_r2_gap` called `rng.integers()`, which exists only on `np.random.Generator`, not `RandomState`. Cells 1–36 had completed and already reproduced the headline exactly (results_summary.csv and idm2024_clean.csv byte-identical to the corrected run; S2 ablation rows printed before the failure matched the audit values exactly). Fix: `rng.randint(0, n, n)` in `build_final.py`; notebook rebuilt and re-verified (44 code cells, 0 markdown, 0 comments, 0 docstrings).
- **Attempt 2** (started ~17:28 PKT): killed by a **runtime restart** at ~2,487.6 s during cell 38 (S1). The runner logged `FAILED: AssertionError()` with `errors: []` — the kernel died under the restart and nbclient raised on the dead kernel. Cells 1–37 were complete (S2 done, fig09 written); S1 was in progress with no output files. No stitching was done: the run was discarded and re-run from scratch. Hardening applied before attempt 3: S1 search slimmed from 25 regression + 13 classification candidates per model to 16 + 10 (same search space, same seed 20261208; the first 15 XGBoost regression draws are identical to the killed run's), redundant test predictions removed from `run_search`, and a per-candidate checkpoint CSV (`phase12_s1_all.csv`, one row appended per candidate) added inside cell 38.
- **Attempt 3** (started 8 Dec 2026 ~18:12 PKT): **SUCCESS**, runtime 6,538.5 s, counts [1..44], errors []. Cell 28 (MLP) took ~1,701 s and cell 38 (S1) 2,874.7 s; machine load was 15–24 during the MLP cell and 2–15 during S1, which accounts for the long runtime vs the corrected run's 749.3 s. `phase12_reexec_final_log.txt` records `status: SUCCESS`, `runtime_seconds: 6538.5`, `execution_counts: [1, 2, ..., 44]`, `errors: []`. The executed notebook is `final_run/69-final-run.ipynb`, shipped byte-identical (md5 6dbb0a5c29f122ec628a8908698b533a) as `final/69-final-executed.ipynb`.

Final notebook format check (programmatic, tokenize + AST): 44 code cells, 0 markdown cells, 0 comments, 0 docstrings. Source md5: b11eeb68dae5c644bfe365451a0076dc.

## 2. Headline reproduction (exact)

`final_run/results_summary.csv` and `final_run/idm2024_clean.csv` are byte-identical to `reexec_corr/` (diff: no differences). Clean file 67,554 × 90, no `is_java` column.

| Metric | Final run | Corrected run |
|---|---|---|
| XGBoost test R² / RMSE / MAE | 0.4537 / 0.0711 / 0.0567 | identical |
| XGBoost test accuracy / macro-F1 | 0.5223 / 0.4458 | identical |
| LightGBM test R² / RMSE / MAE | 0.4532 / 0.0712 / 0.0565 | identical |
| LightGBM test accuracy / macro-F1 | 0.5162 / 0.4536 | identical |
| XGBoost val R² / val accuracy | 0.4913 / 0.5354 | identical |
| CV R² (population std) | 0.5189 ± 0.0494, folds [0.5138, 0.5324, 0.6053, 0.4770, 0.4661] | identical |
| CV accuracy (population std) | 0.532 ± 0.0194, folds [0.5217, 0.5673, 0.5373, 0.5210, 0.5125] | identical |
| Embeddings-only R² (LightGBM ablation) | 0.3652 | identical |
| Survey sub-indices R² / accuracy | 0.9996 / 0.9961 | identical |
| Sub-indices ike / iks / ikl | 0.4165 / 0.3866 / 0.1660 | identical |
| Notebook transfer experiment | −0.1204 / −0.6971 | identical |

## 3. MUST-FIX 12/12 checklist

1. **Retitle + Abstract wording — DONE.** Report title: "First Satellite-Embedding-Based Benchmark of the Indonesian Village Development Index (IDM) 2024: A Measured Partial Signal That Is Mostly Geography" (Phase 11 §4.7). Abstract uses the O-2 corrected opening ("from satellite embeddings plus geospatial covariates"), states embeddings-only 0.3652, and carries the §4.7 honest scope sentence verbatim.
2. **Geography decomposition beside every headline — DONE.** Abstract, §4.1, §4.3, §4.8 S2: province-mean 0.3106 = 68% of headline; coordinates-only 0.2282; covariates-only 0.4479; embeddings add +0.0058 (XGBoost) / +0.0119 (LightGBM).
3. **"Best model" → validation rule + tie + C-04 decision — DONE.** Abstract, §3.2, §3.3, §4.1, §4.2 use the O-3/O-9/O-10/O-11 corrected wordings; the C-04 decision (accuracy headline, LightGBM macro-F1 0.4536 beside it, seed ranges, 4-village ST basis) is stated in §3.2.
4. **Clean held-out island numbers as the headline island result — DONE.** Abstract, §4.5, §4.8 S4: −0.2739 / −0.3043 headline; notebook −0.1204/−0.6971 kept, labelled as test-reusing; same-side controls 0.0392 / 0.4178 and headline-model subsets 0.0698 / 0.4195 stated.
5. **90% gate scoped to "with these seven models as configured" — DONE.** Abstract, §3.3, §4.1, §5, §6: scoped everywhere; updated by S1 (best tuned 0.4678, still 0.4322 short; RMSE would need to fall 57%).
6. **Component licences; no dataset-level "CC BY 4.0" as verified — DONE.** Header, §2.1, §6, Data availability: "IDM labels ODC-By, AlphaEarth CC-BY 4.0, rest unstated — the dataset-level licence badge was not verified; page updated 2026-12-08". The string "CC BY 4.0" appears once in the report, in the negation "not as a single 'CC BY 4.0'". S8 live-badge check pending (no live browser).
7. **Reference list from the approved set only — DONE.** 17 references, all from Phase 7+8 §7 / Phase 4 §8: dataset, Al Azies (DOI 10.46456/jisdep.v5i3.611), Kemangi, Nugraha, Latfalia & Marliana, Brown (arXiv:2507.22291), Pettersson & Daoud (arXiv:2511.01408), Jean, Yeh, Chi, Roberts, Ploton, Chen & Guestrin, Ke et al. (no DOI), Weiss, Kementerian Desa PDT 2016 (no DOI/URL), Utami & Wijayanto 2022 (no DOI). No DOI invented for Ke et al. 2017. "First" qualified in §1 and §5 (search-only, Code-tab check pending). Venue-fit papers (Agyemang, Goodman, Arribas-Bel, Remote Sens. 2026) are cited inline only in the Submission status section as venue evidence, not in the numbered References list.
8. **CIs + second split + RMSE beside every R² + CV std convention — DONE.** Bootstrap 95% CIs for all headline metrics (§4.1), per-class Wilson CIs in Table 3, paired gaps, seed ranges, second split R² 0.5218 at RMSE 0.0717 (§4.4, §4.8 S3), population-std convention stated at every CV occurrence (sample std 0.0553 / 0.0217).
9. **ST recall/bias + calibration + targeting ban — DONE.** Table 3 + §4.2 (ST recall 0.1765, 9/51, Wilson [0.0957, 0.3025]; mean errors ST +0.0992 … MANDIRI −0.0619), §4.8 S5 (slope 0.8849, intercept 0.0880; decile gaps; compressed predicted-status distribution), targeting ban stated in the Abstract, §5 and §6 ("No targeting, certification or survey-replacement use is supported").
10. **18 overreaching sentences corrected — DONE.** All O-1…O-18 corrected wordings from Phase 9+10 §21 applied verbatim as the starting point (title, Abstract, §1, header/§2.1, §3.3, §4.1, §4.2, §4.5, §4.6, §5), including the M10 specifics: R² compared with Ridge R² (0.3193) and mean-predictor R² (0.0000) separately from accuracy vs the 0.3476 baseline; SHAP ordering softened to "agree on the top four features" with both orderings given; §6 build-history bullets kept as build-log claims with the "byte-identical to the hand-corrected CSV" clause dropped.
11. **§6 rebuilt (limitations as audited) — DONE.** §6 discloses: test-based selection in the original notebook; no tuning for headline models; no CIs in the report as submitted; geography decomposition; ST bias and calibration; split sensitivity; island failure + within-Java blindness; single-year scope + 2015 access_min surface; ~10% no-polygon exclusion + name-based crosswalk (attributed to documentation); 20-pixel minimum polygon (191 rows below 1,000 px; test MAE 0.0707 vs 0.0566 on n = 40); licence; demo labelled as a convenience sample (first three test rows, Aceh Selatan 1101, 1/3 correct, never quoted as evidence); `is_java` documented (§2.1: staged file carries it, True 22,424 / False 45,130; corrected run's file excludes it, 90 columns); data availability adds "No model files exist (no saved parameters — the audit had to refit to get them)".
12. **Figures at 300 dpi + 6 missing kinds — DONE.** All 14 figures at 300 dpi (PIL-verified, 299.9994 dpi in file metadata), in `final/figures/` and `final_run/figures/`. fig01–fig08 re-rendered at 300 dpi from the final run; fig07 regenerated from the final run, never copied. New kinds: fig09 geography decomposition, fig10 island transfer, fig11 ablation, fig12 per-class recall (Wilson CIs), fig13 CV/second-split, fig14 calibration. Captions in the report state n, set and run for every figure; fig04 caption direction ambiguity fixed ("lowest to highest").

## 4. SHOULD-FIX status (S1–S9)

- **S1 tuned-baseline — RAN, decision-relevant.** 52 configurations (16 regression + 10 classification per model, incl. the fixed config; RandomState 20261208; validation-selected; 2,874.7 s). Best tuned LightGBM test R² **0.4678** (val 0.5010, RMSE 0.0702, MAE 0.0558); tuned XGBoost **0.4603** (val 0.4958, RMSE 0.0707, MAE 0.0564). Paired bootstrap (2,000 resamples) tuned-minus-fixed: LightGBM **+0.0146 [0.0109, 0.0183]**, XGBoost **+0.0066 [0.0030, 0.0104]**. Tuning helps a little and significantly, but closes almost none of the gap: best tuned 0.4678 is still 0.4322 short of 0.90. **The 0.4537-vs-0.90 gap is not a setup artefact of the fixed configurations.** Tuned classifiers: XGBoost accuracy 0.5244, macro-F1 0.4615, ST recall 0.2549; LightGBM accuracy 0.5252, macro-F1 0.4765, ST recall 0.3922. No transformer arm: no torch in the environment (stated in the report).
- **S2 no-coordinate ablation — RAN.** Full / no-lonlat / lon-lat-only / covariates-only / embeddings-only (XGBoost R²): 0.4537 / 0.4412 / 0.2282 / 0.4479 / 0.3653; LightGBM: 0.4532 / 0.4354 / 0.2381 / 0.4413 / 0.3652. Province-mean control 0.3106. Paired bootstrap (10,000 resamples): full−no-lonlat +0.0126 [0.0043, 0.0209]; full−covariates-only +0.0058 [−0.0002, +0.0119] (**includes zero — the embeddings' marginal contribution is not significant at 95%**); full−province-mean +0.1432 [0.1262, 0.1600].
- **S3 repeated splits — RAN.** Seeds 7 / 123 / 2026, XGBoost test R² 0.5548 / 0.5218 / 0.4548 (mean 0.5105, population std 0.0416, range 0.1000); LightGBM 0.5580 / 0.5099 / 0.4514 (mean 0.5064, pop std 0.0436, range 0.1066). Seed-123 replay exact (0.5218, test n = 10,799, RMSE 0.0717). Accuracy stable (XGBoost 0.5504 / 0.5526 / 0.5494, range 0.0032); RMSE stable (0.0735 / 0.0717 / 0.0703).
- **S4 island-stratified + held-out-province — RAN.** Island-stratified split (test n = 10,677, Java share 0.3371): XGBoost R² 0.5322, LightGBM 0.5359. Held-out-province split (JAWA TIMUR, BALI, PAPUA PEGUNUNGAN, JAMBI, SULAWESI SELATAN; test n = 12,300): XGBoost R² 0.4387, RMSE 0.0785, accuracy 0.4624. Clean held-out island: −0.2739 (n = 6,194) / −0.3043 (n = 2,450); same-side controls within-Java 0.0392 / within-outer 0.4178.
- **S5 calibration — RAN.** Slope 0.8849, intercept 0.0880; decile gaps −0.0237 (decile 1) to +0.0226 (decile 10); ST predicted 19 vs true 51; MANDIRI 2,039 vs 2,423. `phase12_s5_proba.npz` saved (y_te_r, y_te_c, pred_reg_xgb, pred_cls_xgb, proba_xgb, proba_lgb; all n = 8,644). ST recall 0.1765, Wilson [0.0957, 0.3025].
- **S6 class-weighted classifier — RAN.** XGBoost ST recall 0.1765 → **0.5098** (26/51, Wilson [0.3768, 0.6414]), accuracy 0.5223 → 0.5083, macro-F1 0.4458 → 0.4799. LightGBM ST recall 0.2549 → 0.3333, accuracy 0.5162 → 0.5049, macro-F1 0.4536 → 0.4728. The 0.18 recall is partly fixable at a cost of 0.014 accuracy points; even weighted, half of the most left-behind villages are missed.
- **S7 Code-tab live check — PENDING (not possible).** No live browser is available to this subagent. Recorded as pending; no web search is claimed as a substitute. The report qualifies "first" accordingly.
- **S8 licence-badge live check — PENDING (not possible).** Same reason. The report states component licences and that the dataset-level badge was not verified.
- **S9 Al Azies full text — NOT FETCHABLE.** Web search returned only the Garuda abstract (99.5%, 75,261 villages, IKE > IKL > IKS, DOI 10.46456/jisdep.v5i3.611); `browser.open` on the DOI URL failed with a network/DNS error and was not retried (developer instruction, 8 Dec 2026). The report characterises Al Azies at abstract level only.

NICE-TO-HAVE: N1 transformer/TabPFN — not run (no torch), listed as future work in the report. N2 second IDM year — not done, future work. N3 per-province error figure — not done, future work. N4 thin-polygon sensitivity — not done (caveat stays a direction, not a measurement; disclosed in §6). N5 CV all models — not done (scope sentence in the report: CV covers only the best models; LightGBM's audit-measured CV ties at 0.5189). N6 MLP group-aware early stopping — not done (random-split disclosure stays in §3.3).

CANNOT-FIX (X1–X6): all disclosed in the report §6, none claimed away (test set already spent; ~10% no-polygon + name-based crosswalk unmeasurable; single year; environmental dimension barely visible; publisher-computed embedding means; survey labels are the ground truth).

## 5. Inline images

The headless run stored 14 inline `image/png` outputs (one per figure cell), but at lower resolution than the saved files (e.g. fig01 inline 783×469 vs saved 2,348×1,407). Each inline image was replaced with its own saved 300-dpi PNG (aspect-ratio matched per cell, all within 2%, confirming the cell→file mapping). Final count: **14 inline images**, all 300 dpi, notebook still validates with nbformat and execution counts 1–44 intact.

## 6. Figures (all 300 dpi, PIL-verified)

fig01_idm_hist (2,348×1,407), fig02_subindex_hist (3,045×1,233), fig03_cov_corr (2,569×2,254), fig04_idm_by_province (3,156×2,100), fig05_confusion_matrix (2,386×2,048), fig06_pred_vs_true (1,898×1,869), fig07_shap_summary (2,289×2,819), fig08_feature_importance (2,424×1,869), fig09_geography_decomposition (2,737×1,407), fig10_island_transfer (2,807×1,407), fig11_ablation (2,772×1,407), fig12_per_class_recall (2,772×1,349), fig13_cv_second_split (2,560×1,407), fig14_calibration (3,031×1,494). All read (299.9994, 299.9994) dpi. Copies in `final/figures/` are md5-identical to `final_run/figures/`.

## 7. Deliverables (in `~/workspace/master-research-audit/working/69/final/`)

- `69-final.ipynb` — final notebook source (44 code cells, 0 md / 0 comments / 0 docstrings; md5 b11eeb68dae5c644bfe365451a0076dc).
- `69-final-executed.ipynb` — executed copy, byte-identical to `final_run/69-final-run.ipynb` (md5 6dbb0a5c29f122ec628a8908698b533a).
- `REPORT-corrected.md` — 292 lines, 17 references, 0 placeholders (sweep for TODO/FIXME/XXX/placeholder/TBD/Lorem: 0 hits); "NOT SUBMITTED"; target PLOS ONE, fallback Remote Sensing (MDPI), stretch Nature Communications.
- `results_summary.csv` (13 rows) + `phase12_s1.csv`, `phase12_s2.csv`, `phase12_s3.csv`, `phase12_s4.csv`, `phase12_s5_deciles.csv`, `phase12_s6.csv`, `phase12_s6_per_class_recall.csv`, `phase12_s1_all_candidates.csv` (52 rows) — each with a `provenance` column (corrected base vs Phase 12 arm).
- `phase12_s1.json`, `phase12_s2.json`, `phase12_s3.json`, `phase12_s4.json`, `phase12_s5.json`, `phase12_s6.json`, `phase12_arms_summary.json`, `phase12_s5_proba.npz` (762,194 bytes).
- `figures/` — 14 PNGs at 300 dpi.
- This log: `phase12_verification_log.md`.

## 8. Originals md5

Pre-run snapshot `pre_run_md5.txt` (31 files): `md5sum -c` returned **31/31 OK, 0 FAILED** at task start. Post-run re-verification: **31/31 OK**; `post_run_md5.txt` is byte-identical to `pre_run_md5.txt`. No original file was modified, overwritten or deleted. Nothing was submitted, published or modified on Kaggle/GitHub.

## 9. Reconciliations (recorded, not silently repaired)

Phase 11 §0.1 (carried): (1) embeddings-only 0.3652 (LightGBM ablation) vs 0.3653 (XGBoost arm) — both correct for their own model; the report labels each by model and never merges them. (2) Covariates-add +0.0880 (LightGBM) vs +0.0884 (XGBoost). (3) Covariates-only 0.4479 (XGBoost) vs 0.4532 (LightGBM Table 4 arm). (4) Within-Java R² 0.0392 (same-side control) vs 0.0698 (headline-model subset). (5) Within-outer 0.4178 vs 0.4195 (same distinction). (6) ST Wilson CI "roughly [0.09, 0.31]" vs exact [0.0957, 0.3025]. (7) Majority baseline 0.3388 (overall) vs 0.3476 (test-set). (8) Second-split test size 10,799 vs published 8,644 (different split, 13 regencies overlap). (9) "First" window is days, not months; dataset first-publication date not verified. (10) Al Azies DOI identical across phases. (11) Phase 9+10 §2.1 vs §3 embeddings-only (same as (1)).

New in Phase 12: (12) Paired bootstrap full−no-lonlat: audit +0.0125 [0.0046, 0.0208] vs Phase 12 re-run +0.0126 [0.0043, 0.0209] — same procedure, Monte Carlo noise from different RNG draws; both agree to the third decimal. The report quotes the audit values in the Abstract (M2 wording verbatim) and the Phase 12 values in §4.3 with the agreement stated. (13) Full−province-mean: audit +0.1431 [0.1262, 0.1602] vs Phase 12 +0.1432 [0.1262, 0.1600] — same cause. (14) `phase12_s1_all.csv` (per-candidate checkpoint written inside cell 38) has misaligned columns for classification rows: the header is written from the first (regression) row, so classification values land under regression column names. The authoritative S1 files are `phase12_s1.csv`/`phase12_s1.json` (pandas-written, correct columns); the shipped `final/phase12_s1_all_candidates.csv` was rebuilt by parsing the 52 printed dict rows from cell 38 of the executed notebook (ast.literal_eval, 52 rows verified: 16+16 regression, 10+10 classification). The raw misaligned file stays in `final_run/` only and is not shipped. (15) Inline images: the headless run stored 14 lower-resolution inline renders; they were replaced with the 300-dpi saved PNGs (see §5). (16) S1 search size was reduced after the attempt-2 runtime-restart kill, from 25 regression + 13 classification candidates per model to 16 + 10 (same search space, same seed; documented in §1). (17) Attempt-3 runtime 6,538.5 s vs corrected run 749.3 s: the difference is the 8 arm cells (S1 alone 2,874.7 s) plus machine load (MLP cell 28 took ~1,701 s under load 15–24).

## 10. Residuals for Phase 22

- S7 (Kaggle Code-tab live check) and S8 (licence-badge live check) still pending — need a live browser or a user ruling.
- S9 (Al Azies full text) still not fetchable.
- N1–N6 remain future work (transformer arm needs torch; temporal arm needs a second IDM year; per-province error figure; thin-polygon threshold analysis; CV all models; MLP group-aware early stopping).
- The tuned LightGBM (R² 0.4678) is reported as an arm result, not adopted as the headline — the headline stays the fixed-configuration XGBoost 0.4537 by the pre-stated validation rule; a future revision may need to decide whether the tuned configuration becomes the headline.
- The report's venue recommendation (PLOS ONE target) is a recommendation only; nothing is submitted.
