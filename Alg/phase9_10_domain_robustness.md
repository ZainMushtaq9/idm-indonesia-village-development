# Phases 9+10 — Domain Review & Statistical Robustness — Project 69: IDM Indonesia (Village Development Index 2024)

- **Date:** 8 Dec 2026
- **Worker:** Phases 9+10 worker (parent coordinator 0eb536b7)
- **Scope:** Phase 9 domain-expert review (what satellite-embedding prediction of the
  Indonesian Village Development Index actually measures, and what it does not measure
  for village targeting, certification, national deployment, or causal analysis of
  development) and Phase 10 robustness / sensitivity (error analysis, calibration,
  the 90% gate, winner's-curse / selection assessment, split sensitivity, validation
  design, open items, verbatim overreaching sentences in report.md).
- **Sources read first:** `audit_logs/audit_log_69.md` (Phases 1–6);
  `working/69/phase2_dataset_audit.md`; `working/69/phase3_code_audit.md`;
  `working/69/phase4_novelty.md`; `working/69/phase5_6_model_validation.md`
  (+ `phase5_6_results.json`); `kaggle-original/69-idm-indonesia/report.md`
  (full text, 193 lines); `working/68/phase9_10_domain_robustness.md`
  (structure precedent).
- **Machine discipline:** all new numbers below come from (A) the Phase 5+6 stored
  per-row test predictions (`phase5_6_predictions.npz` — XGBoost/LightGBM seed-42
  refits, verified against the corrected run in §1 of the script) joined to the
  replayed test rows (cleaning + split replayed exactly as in
  `phase5_6_refit.py`; the npz's `y_te_r`/`y_te_c` match the replayed test rows
  exactly, and XGB test R² recomputed from the npz is 0.4537), and (B) light
  refits run in this phase (`phase9_10_analysis.py`, log `phase9_10_log.txt`,
  runtime 170.9 s): XGBoost + LightGBM ablation arms on the same split, a
  province-mean geography control, paired bootstrap (10,000 resamples, seed 42),
  and one second-split refit (GroupShuffleSplit seed 123). The full notebook was
  NOT re-executed. No original file was modified; nothing was sent to
  Kaggle/GitHub. Results: `phase9_10_results.json`.
- **Headline verdict: the corrected benchmark is an honest, well-audited
  measurement of a partial satellite signal on this exact IDM 2024 dataset —
  XGBoost scores test R² 0.4537 (bootstrap 95% CI 0.4352–0.4714, n = 8,644) and
  status accuracy 0.5223 — but the headline is mostly geography and covariates,
  not embeddings: a model that knows nothing about a village except its province
  scores R² 0.3106 (68% of the headline), coordinates alone score 0.2282, the
  13 covariates alone score 0.4479, and the 64 AlphaEarth embedding dimensions
  add only +0.0058 R² on top of the covariates; dropping longitude/latitude
  costs only 0.0125 R² (paired 95% CI 0.0046–0.0208) because the covariates
  already encode geography; the model does not generalise across Indonesia's
  core geographic divide (clean held-out island R² −0.2739 / −0.3043, worse
  than the subset mean in both directions), explains essentially no
  within-Java variation (test R² 0.0698 on Java vs 0.4195 on the outer
  islands), misses four in five of the most left-behind villages (SANGAT
  TERTINGGAL recall 0.18, Wilson 95% CI 0.096–0.303, on n = 51), systematically
  over-predicts the poorest villages by +0.099 IDM points, barely sees the
  environmental dimension (R² 0.1660), and its headline R² moves by +0.0681
  on a second split at near-identical RMSE — so this is a first benchmark on
  this exact dataset and a measured partial signal, not a substitute for the
  IDM survey, not a village-targeting or certification tool, not evidence the
  model generalises nationally, and not a causal analysis of development.**

## 0. Settled facts used as the starting point (Phases 2–6, not re-litigated here)

- Dataset Kaggle `yobelyuantomo/idm-2024-village-tabular` (IDM 2024 village-level
  tabular, Indonesia); raw 67,558 rows × 90 cols; cleaned 67,554 rows (4 dropped:
  3 missing labels, 1 missing embeddings); split train 48,978 / val 9,932 / test
  8,644 by regency (293/63/63 regencies, 0 overlap, seed 42); 36 provinces, 419
  regencies; Java 22,424 villages (33.19%), mean IDM Java 0.7780 vs outer 0.7080.
- **Phase 2:** PASS WITH QUALIFICATIONS — every dataset count reproduces exactly;
  1 Major (P2-1 licence "CC BY 4.0" NOT verified: page/dictionary list component
  licences only — IDM labels **ODC-By**, AlphaEarth **CC-BY 4.0**, rest unstated);
  2 Minor (P2-2 clean file carries undisclosed derived `is_java`, 91 cols; P2-3 CV
  "± std" is the population std, ddof=0, unstated); 8 Info (P2-4 dictionary older
  than live page; P2-5 ~10% no-polygon + name-based crosswalk unmeasurable from
  disk; P2-6 36 provinces not 38; P2-7 test set 28.3% Java vs 33.2% overall;
  P2-8 smallest polygon n_px = 20; P2-9 access_min is a 2015 surface on 2024
  labels; P2-10 all counts exact; P2-11 band exception confirmed).
  Status bands verified against the official Kemendes bands: exactly **1 of
  67,555** labelled rows disagrees (KUPANG BERSIH, IDM 0.741022, BERKEMBANG).
- **Phase 3:** NEEDS CORRECTION — original notebook re-executes cleanly (922.0 s,
  36/36, 0 errors); `results_summary.csv` and `idm2024_clean.csv` byte-identical;
  7/8 figures md5-identical (fig07 SHAP jitter only). 1 Major (C-01 best model
  selected on test R² / test accuracy — effect nil, same winners by val), 4 Minor
  (C-02 CV std convention; C-03 `is_java` column; C-04 "best classifier" is
  metric-dependent — LightGBM leads on macro-F1; C-06 portability), 8 Info
  (C-05 MLP random early-stopping split; C-07 island test reuses test villages;
  C-08 CV honest, train-only; C-09 split replays; C-10 no target leakage in main
  models; C-11 fig07 non-deterministic; C-12 demo is first 3 test rows, one
  regency; C-13 lon/lat carry signal, disclosed as a warning). Corrected notebook
  re-executed cleanly (749.3 s); **zero model numbers change**; clean CSV 90 cols.
- **Phase 4:** novelty Strong in dataset-specific (E); Moderate in C/F/G/H/J-diagnostic;
  Weak in D/I; None in A/B/J-operational. Closest prior work: Al Azies (2024,
  JISDeP 5(3), DOI 10.46456/jisdep.v5i3.611) — Decision Tree 99.5% on 75,261
  villages using the labels' own sub-indices; Pettersson & Daoud (2025,
  arXiv:2511.01408) — AlphaEarth embeddings → DHS wealth, closest methodological
  neighbour; Nugraha et al. (2025, Sustainability 17, 6707) — only prior IDM
  regression (ANN R² 0.76 on 92 villages, survey variables). Title
  "Satellite-Embedding-Only" NARROWED (headline is embeddings + covariates;
  embeddings-only R² 0.3652). **22 banned claims; 11 open items.** "First ML
  benchmark on this exact dataset" defensible as far as search establishes, with
  the Kaggle Code-tab live check still pending and the dataset only days old.
- **Phase 5+6:** independent refits reproduce the corrected run exactly at 4 dp
  (all 7 models, deltas < 0.00006). XGBoost test R² **0.4537** [bootstrap 95% CI
  0.4352, 0.4714] / RMSE 0.0711 / MAE 0.0567; accuracy **0.5223** [0.5118, 0.5329]
  / macro-F1 0.4458; CV R² **0.5189 ± 0.0494** (population std), accuracy CV
  0.532 ± 0.0194; island-held-out R² **−0.1204 / −0.6971** (notebook replay).
  Issues: 0 critical, **4 major** (M1 XGBoost–LightGBM win not significant —
  R² gap +0.0005, CI [−0.0044, +0.0054], 41.8% of resamples ≤ 0; CV means tie
  exactly 0.5189; M2 classifier headline metric-conditional; M3 island failure;
  M4 no hyperparameter tuning), 10 minor, 2 info — 16 total. **C-04 SETTLED:**
  headline classifier metric = accuracy (XGBoost 0.5223), LightGBM macro-F1
  0.4536 stated beside it. Check tally 4 PASS / 3 qualified PASS / 1 PARTIAL
  (check 7, robustness — the ranking, not the numbers). Clean held-out island
  test (new in Phase 5+6): Java→outer R² **−0.2739**, outer→Java **−0.3043**;
  same-side controls within-Java **0.0392** vs within-outer **0.4178**. 90% gate
  confirmed failed (best bootstrap R² upper bound 0.4714).

---

# PART A — PHASE 9: DOMAIN REVIEW

## 1. Domain verdict (one sentence)

**On the IDM 2024 village-level tabular release (Kaggle
`yobelyuantomo/idm-2024-village-tabular`; 67,558 villages, cleaned 67,554,
regency-grouped split 48,978 / 9,932 / 8,644, seed 42), XGBoost scores test
R² 0.4537 (bootstrap 95% CI 0.4352–0.4714) and status accuracy 0.5223
(macro-F1 0.4458) — a real, reproducible, first satellite-embedding benchmark
on this exact dataset whose signal is mostly geography and geospatial
covariates rather than the embeddings (province identity alone: R² 0.3106;
coordinates alone: 0.2282; covariates alone: 0.4479; embeddings add +0.0058
on top of covariates), whose headline is an outer-island result (within-Java
test R² 0.0698 vs within-outer 0.4195), which fails outright across the
Java/outer-island divide (clean held-out R² −0.2739 / −0.3043), misses four
in five of the most left-behind villages (ST recall 0.18, n = 51), barely
sees the environmental dimension (R² 0.1660), and whose R² moves by +0.0681
on a second split at near-identical RMSE — and not a substitute for the IDM
survey, not a village-targeting or certification tool, not evidence the
model generalises nationally, and not a causal analysis of development,
because the labels come from a 2024 survey joined by a name-based crosswalk
to polygons that exclude ~10% of villages, the evaluation is a single year
with a single fixed split, and the task as built cannot distinguish a model
that learned village development from one that learned which provinces are
developed.**

## 2. What the benchmark actually measures

### 2.1 The task, in domain terms

- The task the numbers describe is: *given a village's 64 AlphaEarth embedding
  means, 11 geospatial covariates and its coordinates, predict the IDM score
  (0–1) the Ministry of Villages computed from a village survey, and the
  five-class status banded from that score* — on villages in 63 regencies the
  model never saw. Nothing in the task is a development *intervention* or a
  development *cause*: the features are snapshots of built-up area, lights,
  population, elevation, slope, accessibility and location, and the target is
  a composite survey score. A model that scores well here has learned a
  statistical association between what a village looks like from space (and
  where it is) and what a survey said about it — not why the village is
  developed, and not what would make it more developed.
- The status task is, in effect, a re-derivation of the banding. Status is a
  near-deterministic function of the IDM score (1 exception in 67,555 labelled
  rows under the official Kemendes bands, Phase 2 §6), and the IDM score is
  the mean of the three sub-indices to 6.7e-05. The classifier is therefore
  asked to recover a banding of a score it is also asked to predict — which
  is why its accuracy (0.5223) is only modestly above the test-set majority
  baseline (0.3476, §5.4 of Phase 5+6) and why its errors concentrate between
  adjacent bands (§12.3): a small regression error near a band boundary flips
  the class. The classification numbers add almost no information beyond the
  regression numbers; they repackage them in a coarser, boundary-sensitive
  form. The honest headline format is: "XGBoost test R² 0.4537 (bootstrap 95%
  CI 0.4352–0.4714, n = 8,644), RMSE 0.0711, MAE 0.0567; status accuracy
  0.5223 (CI 0.5118–0.5329), macro-F1 0.4458; LightGBM statistically tied
  (R² 0.4532, accuracy 0.5162, macro-F1 0.4536); CV R² 0.5189 ± 0.0494
  (population std); second split (seed 123) R² 0.5218; embeddings-only R²
  0.3652; covariates-only R² 0.4479; province-mean control R² 0.3106;
  clean held-out island R² −0.2739 / −0.3043."

### 2.2 What the numbers mean — as a prediction task

- R² 0.4537 is far above the mean predictor (R² 0.0000 by definition) and far
  above the linear floor (Ridge 0.3193), and the win over Ridge/MLP is real.
  But the absolute level is the story: the model leaves 54.6% of test IDM
  variance unexplained; 16.2% of test villages have |error| > 0.10 IDM
  points (a tenth of the whole 0–1 scale), 3.4% have |error| > 0.15, and only
  52.3% are within 0.05 (§11). A village predicted at 0.75 could truly be
  anywhere from ~0.64 to ~0.86 at the 90% residual interval (q05 −0.120,
  q95 +0.117) — which spans two status bands. The model ranks villages
  within a region better than it scores them: it is a coarse ranking signal,
  not a measurement.
- The runners-up are not meaningfully worse: RandomForest scores 0.4493 with
  train R² 0.9475 (gap 0.4982 — memorisation, not learning), and LightGBM
  ties XGBoost on every test metric (R² gap +0.0005, CI includes zero;
  CV means tie exactly, 0.5189). The ordering XGBoost > LightGBM >
  RandomForest is a fact about these seven fixed configurations, and it is
  the *expected* ordering for tabular gradient boosting (Phase 4, sources
  24–25) — which is itself evidence that the ranking carries no modelling
  discovery. The one ordering that does carry information is the ablation
  ordering (§3): covariates > embeddings, and geography ≈ covariates.
- The per-class table (§12.3) shows the classifier fails the same way the
  regressor does, only coarser: the two rarest classes are the worst
  predicted (ST F1 0.26, T F1 0.39), the middle class is the easiest (B F1
  0.62), and the confusion is concentrated between adjacent bands
  (e.g. 242 of 413 TERTINGGAL villages predicted BERKEMBANG; 1,064 of 2,423
  MANDIRI villages predicted MAJU). This is the expected shape for a
  banded-score classifier with noisy score predictions, not a class-specific
  failure mode — except for ST, where the failure is also a sample-size and
  a systematic-bias failure (§5).

### 2.3 What the numbers do NOT mean

1. **No substitute for the IDM survey is demonstrated.** The survey is the
   ground truth the model is scored against; the model reproduces 45% of its
   variance on held-out regencies and 0% of its variance across islands.
   A survey replacement would need to match the survey's own reliability on
   the villages that matter most — and it fails exactly there (§5: ST recall
   0.18, systematic over-prediction of the poorest villages by +0.099).
2. **No village-targeting or certification tool is demonstrated.** Targeting
   the most left-behind villages with this model would miss 42 of 51 ST
   villages in the test set (29 of them classified one band up, as
   TERTINGGAL), and would systematically over-rate poor villages (§5). No
   decision threshold, no cost analysis, no targeting evaluation exists in
   the project.
3. **No claim about Indonesian villages in general is supportable.** The
   modelled population is: villages with polygons in this 2024 release, in
   the 63 test regencies, in one year. The island test (§4) shows the model
   does not transfer across the Java/outer-island divide, and the same-side
   controls show it barely explains within-Java variation at all.
4. **No claim about other years, other indices, or other countries.**
   Single year (2024), single index (IDM), no temporal signal (§7). The
   AlphaEarth embeddings are annual fields, but only the 2024 field is used;
   no 2023→2024 or 2024→2025 test exists.
5. **No claim that the model learned what development is.** §3: the
   embeddings — the only features that are genuinely "satellite" in the
   learned sense — add +0.0058 R² on top of the covariates, and the
   province-mean control (no village features at all) recovers 68% of the
   headline. The benchmark cannot support any sentence of the form "the
   model learned to see development from space" without the geography
   decomposition beside it.
6. **No claim that 0.4537 is the dataset's ceiling.** §17: the number is the
   best of seven fixed, untuned configurations on one split; the second
   split already moves it by +0.0681.
7. **No causal claim.** No intervention, no counterfactual, no temporal
   variation, no identification strategy. Built-up area and night lights
   correlate with IDM (0.4149, 0.3190); nothing in the project says building
   more, or lighting more, would raise a village's IDM — and the island
   failure (§4) is consistent with the association being region-specific
   rather than causal.

## 3. The geography-memorisation mechanism — quantified (new in this phase)

This is the central new measurement of Phase 9. Light refits (XGBoost and
LightGBM, seed 42, same split, same hyperparameters as the notebook) on
feature subsets, plus two no-feature geography controls:

| Arm (test set, n = 8,644) | Features | XGBoost R² | LightGBM R² | XGBoost accuracy / macro-F1 |
|---|---|---|---|---|
| Full headline | 77 (64 emb + 13 cov) | **0.4537** | 0.4532 | 0.5223 / 0.4458 |
| Embeddings only | 64 | 0.3653 | 0.3652 | 0.4920 / 0.4429 |
| Covariates only | 13 (incl. lon/lat) | 0.4479 | 0.4413 | 0.5212 / 0.4225 |
| Covariates excl. lon/lat | 11 | 0.3639 | 0.3580 | — |
| lon/lat only | 2 | 0.2282 | 0.2381 | 0.4277 / 0.3137 |
| No lon/lat | 75 (64 emb + 11 cov) | 0.4412 | 0.4354 | 0.5121 / 0.4542 |
| **Province-mean control** | 0 (train province mean) | **0.3106** | — | — |
| Java-mean control | 0 (train Java/outer mean) | 0.1347 | — | — |

Paired bootstrap (10,000 resamples, seed 42, XGBoost test predictions):

| Gap | Point | 95% CI | Reading |
|---|---|---|---|
| Full − no-lonlat | +0.0125 | [0.0046, 0.0208] | Coordinates add little *given* the other 75 features (0.14% of resamples ≤ 0 — significant, but small) |
| Full − embeddings-only | +0.0884 | [0.0764, 0.1002] | Covariates add 0.088 R² on top of embeddings |
| Covariates-only − embeddings-only | +0.0826 | [0.0695, 0.0956] | Covariates alone beat embeddings alone |
| lonlat-only − embeddings-only | −0.1371 | [−0.1568, −0.1175] | Embeddings beat coordinates alone — but coordinates alone still reach 0.2282 |
| Full − province-mean | +0.1431 | [0.1262, 0.1602] | The full model beats pure province identity by 0.143 R² |

Reading, stated precisely:

- **Geography is most of the headline.** Knowing nothing about a village
  except its province — no satellite data, no covariates, no coordinates —
  predicts test IDM at R² 0.3106, which is **68% of the headline 0.4537**.
  Knowing only its coordinates (lon/lat) reaches R² 0.2282 (XGBoost) /
  0.2381 (LightGBM) — **half the headline from two numbers** — and
  classification accuracy 0.4277, well above the test-set majority baseline
  (0.3476). The model does not need to see a village to place it: where it
  is, is most of what the model knows.
- **The covariates already encode geography, which is why dropping lon/lat
  costs so little.** Full − no-lonlat is only +0.0125 R². The coordinates'
  marginal contribution is small *because* built_m2, ntl_mean, pop_dens,
  access_min and the rest are themselves geographically structured: a
  village's built-up area and night lights already say which province it
  is in. The report's warning (§4.6, "part of the model's skill is
  memorising which provinces are developed") is correct, but its scope was
  understated: the memorisation is not carried by lon/lat alone (gain
  importance 0.0662 / 0.0428, 3rd/4th) — it is carried by the whole
  covariate set. Removing lon/lat does not remove the geography; it removes
  0.0125 R² of it. The Phase 12 no-coordinate ablation must therefore be
  understood as a *lon/lat* ablation, not a *geography* ablation — the
  geography control that actually removes geography is the province-mean
  baseline (0.3106), and the honest decomposition is: **province identity
  0.3106 + village-level signal 0.1431 = headline 0.4537**.
- **The embeddings are nearly redundant with the covariates.** Embeddings
  alone score 0.3653; covariates alone score 0.4479; together 0.4537 — so
  the 64 AlphaEarth dimensions add only **+0.0058 R² (XGBoost; +0.0119 for
  LightGBM)** on top of the 13 covariates, and the covariates add +0.0884
  on top of the embeddings. The title's "Satellite-Embedding-Only" is wrong
  in both directions at once: the headline is not embeddings-only (it is
  embeddings + covariates), and the embeddings are the *smaller* half of
  the signal. A paper whose title leads with embeddings must state, in the
  same breath, that the embeddings contribute ~0.006–0.012 R² beyond
  covariates that any GIS analyst already has.
- **The classification arms tell the same story, with one twist.**
  Covariates-only accuracy (0.5212) is within 0.0011 of the full model
  (0.5223); embeddings-only accuracy is 0.4920; lon/lat-only is 0.4277.
  But dropping lon/lat *raises* macro-F1 (0.4542 vs 0.4458) while lowering
  accuracy by 0.0102 — the coordinates help overall accuracy slightly and
  hurt class balance slightly, consistent with coordinates pushing
  predictions toward the majority bands of developed provinces. Neither
  change is large; the C-04 headline (accuracy, XGBoost) is unaffected.
- **What this does not mean.** It does not mean the covariates are
  "cheating": built-up area, lights, population and accessibility are
  legitimate satellite-derived (or satellite-adjacent) predictors, and the
  grouped split is honest — the test regencies are genuinely unseen. It
  means the headline's *interpretation* must change: the model is a
  geography-aware covariate model with an embedding garnish, not an
  embedding model. The deployment-relevant question is not "how good are
  the embeddings" but "how much village-level signal is there beyond
  province identity" — and the measured answer is **0.1431 R²**.

## 4. The island failure — what it means for a national deployment claim

- **The failure is real under both versions of the test.** The notebook's
  transfer experiment (fits on all Java / all outer villages, reusing test
  villages — Phase 3, C-07) gives R² −0.1204 / −0.6971; the clean held-out
  variant (Phase 5+6 §5.6: fit on train-only Java / outer, evaluate on
  test-only outer / Java) gives **−0.2739 / −0.3043** — in both directions
  the model is worse than predicting the subset mean (RMSE 13–14% above the
  mean predictor's), and Java→outer accuracy (0.4057) is below the
  test-outer majority baseline (0.4375). The magnitudes differ between the
  two versions, so the notebook's −0.1204 / −0.6971 must never be quoted as
  held-out estimates (issue m10) — but the verdict is the same under both.
  The final paper must cite the clean numbers (−0.2739 / −0.3043) for any
  generalisation claim and keep the notebook numbers labelled as the
  transfer experiment as built.
- **The same-side controls, recomputed in this phase from the stored test
  predictions, sharpen the meaning.** On the published test set, the headline
  model scores R² **0.0698 on Java villages (n = 2,450)** vs **0.4195 on
  outer-island villages (n = 6,194)** — at essentially identical MAE (0.0567
  vs 0.0566). The R² gap is a variance gap, not an error gap: test-Java IDM
  has variance 0.0053 vs test-outer 0.0088, and Java villages are more
  uniformly developed (mean 0.8011 vs 0.7166). The headline R² 0.4537 is
  therefore, in large part, an outer-island result: the model explains
  outer-island variation and essentially does not explain within-Java
  variation. A "national" model that cannot explain variation within the
  most developed third of the country is not a national model — it is an
  outer-island ranking model with a Java blind spot.
- **The mechanism is identified, not just asserted — and it is broader than
  lon/lat.** §3 shows the geography signal is carried by the covariates as
  much as by the coordinates. The report's §4.5 interpretation — "what
  built-up surface and night lights mean in Java is not what they mean in
  Papua or Maluku" — is plausible but untested as a mechanism: an equally
  consistent reading is that the *relationship* is the same and the *range*
  is different (Java's IDM range is compressed, so the same slope explains
  less variance), or that the province-identity component of the signal
  (0.3106 of the headline) simply has no counterpart to transfer to. The
  final paper must present the failure as a measured fact with the
  variance decomposition beside it, and must not present the built-up/lights
  "meaning" sentence as a finding (§21, O-18).
- **What the failure does and does not undermine.** It does not undermine
  the headline as a *within-distribution* number: the grouped split is
  honest, the test set is genuinely held out by regency, and the headline
  reproduces exactly under independent refit. It does bound what the
  headline means: the model generalises across regencies *within* the same
  broad geography, not across Indonesia's core geographic divide. Any
  deployment claim must carry that bound, and any sentence of the form
  "national satellite-only IDM model" must be deleted — the report's own
  §4.5 says "any claim of a national satellite-only IDM model must survive
  this test, and this one does not", and that sentence is correct and must
  be kept.

## 5. The rarest class — what recall 0.18 means for the most left-behind villages

- **The number, with its uncertainty.** XGBoost test recall for SANGAT
  TERTINGGAL is **0.1765 (9/51)**, Wilson 95% CI **[0.0957, 0.3025]** —
  even the upper bound is 0.30. LightGBM does slightly better (13/51,
  recall 0.2549), and the 4-village difference is the whole of LightGBM's
  macro-F1 edge (§5.1 of Phase 5+6). TERTINGGAL recall is 0.3632 (150/413,
  Wilson [0.3183, 0.4106]). The classifier predicts SANGAT TERTINGGAL only
  **19 times** in the whole test set (true count 51) and TERTINGGAL 366
  times (true 413); of the 51 true ST villages, 29 are predicted one band
  up (TERTINGGAL), 13 two bands up (BERKEMBANG), and none three or four
  bands up — the errors are all *upward*, toward more developed.
- **The regression side shows the same bias, and it is systematic, not
  noise.** Mean signed error by true band (this phase, §11): ST **+0.0992**
  (MAE 0.1001 — the model over-predicts the poorest villages by a tenth of
  an IDM point on average), T +0.0624, B +0.0350, MAJU −0.0049, MANDIRI
  **−0.0619**. The predictions are shrunk toward the middle: poor villages
  are rated too developed, developed villages too poor. This is the
  ordinary regression-to-the-mean shrinkage of a model that explains 45%
  of variance (§13 calibration: slope 0.8849, intercept 0.0880) — but its
  *consequence* is concentrated exactly where it matters most: the villages
  the IDM exists to identify as left-behind are the ones the model most
  systematically flatters. Four in five ST villages would be missed by any
  targeting rule built on this classifier, and the ones missed would be
  recorded as one or two bands better off than they are.
- **The sample-size caveat cuts both ways.** n = 51 is small, so the recall
  estimate is noisy (CI width 0.21) — but the *direction* is corroborated
  three ways: the regression mean error (+0.0992) on the same 51 villages,
  the TERTINGGAL band's +0.0624 mean error on n = 413, and the classifier's
  predicted-status distribution (§13: ST predicted 0.22% vs true 0.59%;
  MANDIRI predicted 23.6% vs true 28.0% — the whole distribution is
  compressed toward the middle bands). No per-class claim about ST should be
  made without the n = 51 attached, and no targeting use should be claimed
  at all.
- **The domain consequence.** The IDM's policy purpose is identifying
  left-behind villages for development attention. A model whose worst
  errors are a systematic over-rating of exactly those villages fails the
  task's own purpose, even at the headline's accuracy level. The report
  states this honestly in §5 ("four in five of the most left-behind villages
  would be missed") — that sentence is correct and must be kept, with the
  Wilson CI and the +0.099 mean error beside it.

## 6. The sub-index pattern — the environmental dimension is barely visible from space

- **The numbers (Phase 3, corrected run; LightGBM multi-task, cell 34):**
  economic ike R² **0.4165**, social iks **0.3866**, environmental ikl
  **0.1660**. The economic dimension is the most visible from space, the
  social next, the environmental barely visible at all. The pattern is
  consistent with the feature set: built-up area, night lights and
  population are economic proxies; nothing in the 77 features measures
  environmental resilience directly (no vegetation, water, sanitation or
  disaster-risk feature beyond elevation/slope), and the environmental
  sub-index is the one whose survey content (waste, water, disaster
  preparedness) has the weakest satellite signature.
- **What it limits.** Any claim that this approach "monitors the
  environmental dimension of development" is banned (Phase 4) and must stay
  banned: R² 0.1660 means 83% of environmental variance is unexplained, and
  the environmental sub-index is one third of the IDM score by construction
  (IDM is the mean of the three). The headline R² 0.4537 is therefore partly
  a weighted average of a visible economic dimension and a nearly invisible
  environmental one — and a model that cannot see a third of its own target
  cannot be presented as monitoring that target. The report states this
  honestly in §5 ("The environmental sub-index (R2 0.1660) is the least
  visible from space, which limits any claim that this approach monitors the
  environmental dimension of development") — correct, keep it, and add the
  0.1660 to the abstract's sub-index sentence, which currently gives only
  the ranking without the environmental number's weakness being visible.
- **The survey ablation is the mirror image, and it is the paper's most
  important diagnostic.** Using the three sub-indices as features gives test
  R² 0.9996 / accuracy 0.9961 — because IDM *is* the mean of the sub-indices
  (Phase 2 §1) and status is a banding of IDM. The notebook presents this as
  an ablation that *exposes* the trivial route, not as a model result, and
  the main models never see the sub-indices (FEATURES = 77; verified from
  cell 23). That framing is honest and must be preserved: it is the
  demonstration that the 99.5% in Al Azies (2024) is a property of the
  labels, not of satellite predictability — and it is also the bound on what
  "90%" would mean: a model that predicted the score perfectly would
  classify perfectly, so the ceiling is not structural, it is a matter of
  satellite visibility (§17).

## 7. The single-year limitation — no temporal claim is possible

- **The data are one year: 2024.** All labels, all embeddings, all covariates
  are 2024 (except access_min, which is a 2015 surface applied to 2024
  labels — disclosed in report §6, F8). There is no second year anywhere in
  the project: no 2023 labels to train on and 2024 to test on, no 2024→2025
  forward test, no change-over-time target. The model has never been asked
  whether a village that *became* more developed would be *seen* to become
  more developed — which is the question any monitoring use would need
  answered.
- **Consequences.** (a) No sentence may claim the model "monitors",
  "tracks", or "detects change in" development — it scores a single
  cross-section. The report's §7 next step ("temporal embeddings") is the
  right direction and must stay a *next step*, not a claim. (b) The 2024
  cross-section cannot distinguish a stable association from a transient
  one: the built-up/lights→IDM association measured in 2024 might not hold
  in 2025, and nothing in the project tests that. (c) The access_min
  temporal mismatch (2015 surface, 2024 labels) is a small version of the
  same problem inside the feature set — disclosed, bounded (213 clean rows
  imputed; the 10 imputed test rows have MAE 0.0492, no worse than the
  rest, §11), and not a defect, but it must stay disclosed wherever
  access_min is listed as a feature. (d) The IDM bands themselves are
  versioned (2021 SOP thresholds, Phase 2 §6); a future IDM revision would
  change the status labels without changing the villages.
- **What would be needed:** a second IDM year joined to the same village
  polygons, with the same embedding vintage, and a forward-in-time test
  (train 2023, test 2024) plus a change-score test. None exists on disk;
  the §19 design records it as the temporal arm, not as work done here.

## 8. Which metric should lead, and why

**Test R² (regression) and test accuracy (classification) must lead together,
with the bootstrap CIs, the LightGBM tie, and the province-mean control
beside them; neither may lead alone, and R² must never be quoted without
RMSE.**

1. R² says XGBoost (best of the seven fixed configurations); the R² *gap*
   to LightGBM (+0.0005, CI [−0.0044, +0.0054]) says the ranking is a tie.
   Reporting R² alone presents a selection-rule outcome as a modelling win;
   reporting the tie alone hides the fact that the absolute level (0.4537)
   is the honest negative result. Both must appear in every headline
   sentence, with the CI beside the point estimate.
2. **RMSE must lead beside R², because R² is composition-sensitive and RMSE
   is not.** §14: a second split moves R² by +0.0681 while RMSE moves by
   only +0.0006 (0.0711 → 0.0717). R² is a variance-relative metric: it
   rises when the test set's IDM variance rises, even when the model's
   errors do not change. Any headline that quotes 0.4537 without 0.0711
   invites the reader to mistake a split-composition artefact for model
   quality.
3. Accuracy must lead beside macro-F1, because the C-04 decision (§5.1 of
   Phase 5+6) settles accuracy as the headline metric (XGBoost 0.5223) with
   LightGBM's macro-F1 0.4536 beside it — and because macro-F1 is
   seed-unstable (range 0.0319 across three seeds, larger than the 0.0078
   gap) while accuracy is stable (range 0.0010). The per-class recall table
   must lead beside accuracy, because accuracy 0.5223 hides recall 0.18 on
   the rarest class.
4. The province-mean control (R² 0.3106) must lead beside XGBoost, because
   it is the no-learning floor that is actually informative here: the model
   beats pure province identity by 0.1431 R² points, and that 0.1431 — not
   0.4537 — is the village-level signal. Any headline without the control
   invites the reader to mistake geography for village signal.
5. The honest headline format is: "XGBoost test R² 0.4537 (bootstrap 95% CI
   0.4352–0.4714, n = 8,644), RMSE 0.0711, MAE 0.0567; status accuracy
   0.5223 (CI 0.5118–0.5329), macro-F1 0.4458; LightGBM statistically tied
   (R² 0.4532, accuracy 0.5162, macro-F1 0.4536); CV R² 0.5189 ± 0.0494
   (population std); second split (seed 123) R² 0.5218, RMSE 0.0717;
   embeddings-only R² 0.3652; province-mean control R² 0.3106; clean
   held-out island R² −0.2739 / −0.3043."

## 9. Reporting-standards check (spatial prediction / TRIPOD+AI-adjacent)

There is no single reporting standard for satellite→development-index
prediction, so the project is judged against the applicable pieces: grouped /
spatial validation (Roberts et al. 2017; Ploton et al. 2020), leakage control,
uncertainty reporting, and the TRIPOD+AI expectations for prediction models
(transparent reporting of participants, predictors, outcome, model
development and performance, including calibration and subgroup performance).

| Item (standard) | Verdict | Evidence |
|---|---|---|
| Grouped / spatial validation | Met, and stricter than the IDM literature | Regency-grouped split + GroupKFold; every retrieved IDM paper uses a random split or none (Phase 4 §2.1) |
| No test use for tuning | Met in the corrected notebook | Cells 28/30 select by val R² / val accuracy (Phase 3, C-01 fixed; Phase 5+6 check 1 PASS) — but the report still says "best model" without the val rule (§21, O-3/O-9/O-10) |
| Baselines reported | Met in form, qualified in substance | Majority baseline (0.3388 overall; test-set 0.3476 — m4) and mean predictor (R² 0.0000) reported; the province-mean control (0.3106) is new in this phase and was never reported |
| Uncertainty (CIs, repeated seeds) | Absent from the project | No CIs in the project; audit adds them (Phase 5+6 §5.5, §14 here); single fixed split; seed sensitivity measured only by the audit (3 seeds) |
| Hyperparameter tuning / configuration disclosure | Not met | All settings fixed a priori, no search (M4); hyperparameters are stated, not searched |
| Independent validation (CV) | Partial | 5-fold GroupKFold exists on train only — but it CVs only the best models (m5), its mean overstates test (test below the lowest fold, m6), and its std convention was unstated (C-02) |
| Per-class / subgroup reporting | Partial | Per-class table exists (cell 30) — but no CIs were reported (added here, §12.3/§14.2) and no per-province or per-island error table existed (added here, §12.2) |
| Calibration | Absent from the project | No calibration analysis in the project; audit adds it (§13): slope 0.8849, intercept 0.0880; decile gaps up to 0.024; classifier compresses toward middle bands |
| Ablations | Met, and the strongest part of the project | Embeddings-only / +covariates / survey-sub-indices arms exist and are honestly framed; this phase adds the covariates-only, lon/lat-only, no-lonlat and province-mean arms (§3) |
| Code / data availability | Partial | Notebook + CSVs + figures present; no model files (no saved parameters or predictions — the audit had to refit to get them); data via Kaggle (public; licence unresolved, P2-1) |
| Limitations disclosed | Partial | Report §6 discloses the 0.90 miss, the island failure, the CV/test gap, the crosswalk limit, the 2015 access surface and the untested transformers honestly — but the title, Abstract and §§1/4/5 contain the 18 overreaching sentences catalogued in §21, and the geography decomposition, the ST bias, the calibration and the split sensitivity are undisclosed (new in this phase) |
| Intended use, target population | Stated honestly in scope | The report claims only a benchmark on this dataset and disclaims first-model-overall — the overreach is in individual sentences, not in the paper's stated scope |

**Net assessment:** as a *reproducible benchmarking report* the work is above
the field's median (exact counts, a leakage-free grouped split that is
stricter than the standard, an honest demo intent, a disclosed licence
discrepancy, no SOTA or first-model-overall claim); as a *development
measurement tool* it scores near zero on the validity half — which is fine,
because it is not one, provided the final paper says so in the same breath
as its numbers. The standards failure in the current report.md is not the
absence of a deployment evaluation; it is that individual sentences borrow
more than the evidence supports ("satellite-embedding-only", "best model",
"satellite data alone predicts the IDM at R2 0.4537", "no model comes close
to 90%") while the headline itself rests on a single split and a geography
signal the paper never measured.

## 10. Honest scope sentence (for the final paper)

> On the IDM 2024 village-level tabular release (Kaggle
> `yobelyuantomo/idm-2024-village-tabular`; 67,558 villages, cleaned 67,554),
> XGBoost (150 trees, depth 6, fixed configuration, selected by validation
> R²) scores test R² 0.4537 (bootstrap 95% CI 0.4352–0.4714, n = 8,644),
> RMSE 0.0711, MAE 0.0567, and status accuracy 0.5223 (macro-F1 0.4458),
> with grouped cross-validation R² 0.5189 ± 0.0494 (population std) and a
> second split scoring R² 0.5218 at RMSE 0.0717 — but LightGBM is
> statistically tied (R² 0.4532, accuracy 0.5162, macro-F1 0.4536); a model
> that knows only a village's province scores R² 0.3106, coordinates alone
> score 0.2282, the covariates alone score 0.4479, and the 64 AlphaEarth
> embedding dimensions add only +0.0058 R² on top of the covariates; the
> model explains essentially no within-Java variation (test R² 0.0698 vs
> 0.4195 outer-island) and fails outright across the Java/outer-island
> divide (clean held-out R² −0.2739 / −0.3043); it misses four in five of
> the most left-behind villages (SANGAT TERTINGGAL recall 0.18, n = 51)
> and systematically over-predicts the poorest villages by +0.099 IDM
> points; and the environmental sub-index is barely visible from space
> (R² 0.1660) — so this is a first satellite-embedding benchmark on this
> exact dataset and a measured partial signal, not a substitute for the
> IDM survey, not a village-targeting or certification tool, not evidence
> the model generalises nationally, and not a causal analysis of
> development.

---

# PART B — PHASE 10: ROBUSTNESS / SENSITIVITY

## 11. Error-analysis summary (detail in §12)

- **Errors are regression errors with a long tail, and they are biased, not
  just noisy.** XGBoost test residuals (n = 8,644): mean −0.0032, sd 0.0711,
  median −0.0030, q05 −0.1202, q95 +0.1165, min −0.2765, max +0.2758. 16.2%
  of villages have |error| > 0.10, 3.4% > 0.15, 0.42% > 0.20; only 52.3%
  are within 0.05. The error is not "the model confuses two similar
  villages" — it is "the model shrinks every village toward its region's
  mean" (§5, §13).
- **Errors are worst where the villages are poorest.** ST MAE 0.1001 (mean
  error +0.0992), T MAE 0.0725 (+0.0624), MANDIRI MAE 0.0684 (−0.0619);
  the middle bands are the best predicted (MAJU MAE 0.0460). The error
  grows at both ends of the IDM scale and its sign flips: over-prediction
  at the bottom, under-prediction at the top.
- **Errors concentrate geographically, not randomly.** Worst provinces by
  MAE: NUSA TENGGARA BARAT 0.0891 (n = 118, mean error +0.0854 — a whole
  province systematically over-predicted), JAMBI 0.0756 (n = 916), JAWA
  TIMUR R² −0.6778 (n = 1,179, MAE 0.0626, mean error −0.0333),
  DAERAH ISTIMEWA YOGYAKARTA R² −1.9108 (n = 143). Worst regencies (n ≥ 30):
  JAMBI 1572 MAE 0.1185 (n = 63, mean error −0.1185, mean IDM 0.887 — a
  high-IDM regency systematically under-predicted), JAMBI 1506 MAE 0.1040
  (n = 114, +0.0905), NTB 5201 MAE 0.0891 (n = 118, +0.0854). Whole
  regencies are biased in one direction — the model misses regency-level
  structure that no village feature captures.
- **Errors are worse on thin polygons, as the data quality caveat predicts.**
  Test villages with n_px < 1,000 (n = 40): MAE 0.0707 vs 0.0566 for the
  rest, R² 0.2163 — the embedding mean over < 1,000 pixels is noisier, and
  the errors show it. Small n, so this is a direction, not a proof — but
  the report never mentions it (P2-8), and it should.
- **No error is a labelling error on the available evidence — and the one
  known labelling exception is in the data, not the model.** The single
  status-band exception (KUPANG BERSIH, IDM 0.741022, labelled BERKEMBANG)
  is a 0.0015% label inconsistency, far too small to move any error
  statistic. What the project never did: no sampled manual review of the
  model's worst-error villages against any ground source (impossible from
  the table alone — the crosswalk cannot be checked, P2-5), no analysis of
  whether errors track polygon size, elevation or access beyond the
  thin-polygon check above.

## 12. Error analysis (recomputed in this phase from the stored predictions)

All counts below are recomputed from `phase5_6_predictions.npz` (verified:
XGBoost test R² from the npz is 0.4537; `y_te_r`/`y_te_c` match the replayed
test rows exactly) joined to the replayed test rows.

### 12.1 Residual distribution — XGBoost, test set (n = 8,644)

| Quantity | Value |
|---|---|
| Mean residual (pred − true) | −0.0032 |
| SD / median | 0.0711 / −0.0030 |
| q05 / q25 / q75 / q95 | −0.1202 / −0.0514 / +0.0433 / +0.1165 |
| Min / max | −0.2765 / +0.2758 |
| MAE / RMSE | 0.0567 / 0.0711 |
| \|error\| > 0.10 / > 0.15 / > 0.20 | 16.23% / 3.41% / 0.42% |
| \|error\| ≤ 0.05 | 52.28% |
| Over-predict / under-predict | 48.3% / 51.7% |

Reading: the residual distribution is roughly symmetric in the aggregate
(mean −0.0032) but wide — the 90% interval spans 0.24 IDM points, more than
two status bands. The aggregate symmetry hides the band-conditional bias
(§12.2): the mean is near zero only because the +0.099 bias at the bottom
cancels the −0.062 bias at the top.

### 12.2 Error by subgroup — band, island, province, regency

**By true IDM band** (within-band R² is not reported: a band's IDM variance
is a fraction of the total, so within-band R² is deeply negative by
construction and uninterpretable — MAE and mean error are the honest
statistics here):

| True band | n | MAE | Mean error (pred − true) | RMSE |
|---|---|---|---|---|
| SANGAT TERTINGGAL | 51 | 0.1001 | **+0.0992** | 0.1168 |
| TERTINGGAL | 413 | 0.0725 | **+0.0624** | 0.0861 |
| BERKEMBANG | 3,004 | 0.0541 | +0.0350 | 0.0684 |
| MAJU | 2,753 | 0.0460 | −0.0049 | 0.0589 |
| MANDIRI | 2,423 | 0.0684 | **−0.0619** | 0.0822 |

**By island** (test set, stored predictions):

| Subgroup | n | MAE | Mean error | R² | Accuracy |
|---|---|---|---|---|---|
| Java | 2,450 | 0.0567 | −0.0212 | **0.0698** | 0.5045 |
| Outer islands | 6,194 | 0.0566 | +0.0039 | **0.4195** | 0.5294 |

The MAEs are identical (0.0567 vs 0.0566) while the R²s differ by 0.35 —
the R² gap is the variance gap (test-Java IDM variance 0.0053 vs
test-outer 0.0088), not an error gap. This is the same composition effect
as §14: R² measures the model against the subgroup's own variance, so a
low-variance subgroup looks unlearnable even when its errors are average.

**By province** (worst 5 by MAE; full table in `phase9_10_results.json`):

| Province | n | MAE | Mean error | R² | Mean IDM |
|---|---|---|---|---|---|
| NUSA TENGGARA BARAT | 118 | 0.0891 | +0.0854 | −1.9751 | 0.7606 |
| JAMBI | 916 | 0.0756 | +0.0224 | 0.0599 | 0.7447 |
| PAPUA TENGAH | 8 | 0.0718 | +0.0573 | — | 0.4833 |
| RIAU | 218 | 0.0635 | −0.0041 | 0.3134 | 0.7920 |
| KALIMANTAN BARAT | 250 | 0.0632 | +0.0212 | 0.3396 | 0.7848 |

Best by MAE: SUMATERA SELATAN 0.0367 (n = 512), SULAWESI TENGGARA 0.0398
(n = 244), SULAWESI SELATAN 0.0415 (n = 108). Lowest province R² (n ≥ 20):
DIY −1.9108 (n = 143, MAE 0.0580, mean error −0.0531), NTB −1.9751,
JAWA TIMUR −0.6778 (n = 1,179). A negative within-province R² means the
model does worse than that province's own mean on its villages — the
model's village-level signal fails inside the most developed provinces.

**By regency** (worst 5, n ≥ 30; full table in `phase9_10_results.json`):

| kode_kab | Province | n | MAE | Mean error | Mean IDM |
|---|---|---|---|---|---|
| 1572 | JAMBI | 63 | 0.1185 | −0.1185 | 0.8870 |
| 1506 | JAMBI | 114 | 0.1040 | +0.0905 | 0.6993 |
| 5201 | NUSA TENGGARA BARAT | 118 | 0.0891 | +0.0854 | 0.7606 |
| 1203 | SUMATERA UTARA | 204 | 0.0833 | −0.0802 | 0.6981 |
| 1507 | JAMBI | 72 | 0.0827 | +0.0653 | 0.6968 |

Best regencies (n ≥ 30): SUMATERA SELATAN 1608 MAE 0.0324 (n = 304),
1611 MAE 0.0355 (n = 144), SUMATERA UTARA 1211 MAE 0.0372 (n = 160).
Three of the five worst regencies are in Jambi — a province-level
systematic error, not village-level noise.

### 12.3 Classification errors — confusion matrix (XGBoost, test, n = 8,644)

Rows true, columns predicted (ST / T / B / MAJU / MANDIRI):

| True \ Pred | ST | T | B | MAJU | MANDIRI | Recall |
|---|---|---|---|---|---|---|
| SANGAT TERTINGGAL (51) | **9** | 29 | 13 | 0 | 0 | 0.18 |
| TERTINGGAL (413) | 6 | **150** | 242 | 15 | 0 | 0.36 |
| BERKEMBANG (3,005) | 2 | 174 | **1,897** | 739 | 193 | 0.63 |
| MAJU (2,752) | 2 | 11 | 834 | **1,259** | 646 | 0.46 |
| MANDIRI (2,423) | 0 | 2 | 157 | 1,064 | **1,200** | 0.50 |

Reading: the confusion is almost entirely between adjacent bands — 29/51
ST villages go one band up, 242/413 T villages go one band up, 1,064/2,423
MANDIRI villages go one band down. The classifier never confuses ST with
MAJU or MANDIRI, and never predicts ST for a MANDIRI village. This is the
signature of a banded-score classifier with noisy score predictions: the
errors are boundary crossings, not class confusions. The one exception to
the "adjacent only" pattern is the *direction*: ST and T errors are
upward, MANDIRI errors are downward — the shrinkage bias (§5) again.

### 12.4 Where the model fails, in one paragraph

XGBoost fails by shrinking every village toward its region's mean: it
over-rates the poorest villages by +0.099 IDM points and under-rates the
most developed by −0.062, misses 42 of 51 SANGAT TERTINGGAL villages (all
upward), and scores worse than a province mean inside the most developed
provinces (DIY R² −1.91, Jawa Timur −0.68); it succeeds, when it succeeds,
by ranking outer-island villages within their provinces on the back of
built-up area, lights and geography — most reliably on the middle bands
(BERKEMBANG recall 0.63) and least reliably where the IDM exists to matter
most. The common cause is not a training bug — the refits reproduce
exactly, the losses behave as reported — it is that the satellite signal
is a coarse, geographically structured proxy for a survey composite, and
none of the seven fixed configurations extracts more than a partial ranking
from it.

## 13. Sensitivity and worst-case bounds

| Sensitivity | Measurement | Effect on headline |
|---|---|---|
| Second split (GroupShuffleSplit seed 123, new in this phase) | XGBoost test R² 0.5218, RMSE 0.0717, MAE 0.0570, accuracy 0.5526, macro-F1 0.4257; test 10,799 rows / 63 regencies; 13 regencies overlap the published test set | **+0.0681 R²** vs the published split (0.4537) — ~7× the bootstrap SE (0.0092) — at RMSE +0.0006. R² is composition-sensitive; RMSE is not |
| Training seed (42/7/123, Phase 5+6 §5.7) | Test R² 0.4537 / 0.4561 / 0.4497 (mean 0.4532 ± 0.0032); accuracy 0.5223 / 0.5219 / 0.5213 (range 0.0010); macro-F1 0.4458 / 0.4777 / 0.4545 (range 0.0319) | Range 0.0064 on R²; published seed 42 is mid-range — the headline is not a lucky-seed pick |
| Feature arms (new, §3) | lon/lat-only 0.2282; embeddings-only 0.3653; covariates-only 0.4479; no-lonlat 0.4412; province-mean 0.3106 | The headline's geography share (0.3106) dwarfs the embeddings' marginal share (+0.0058) |
| CV folds (notebook) | R² folds [0.5138, 0.5324, 0.6053, 0.4770, 0.4661], mean 0.5189 ± 0.0494 (pop); accuracy folds [0.5217, 0.5673, 0.5373, 0.5210, 0.5125] | Fold spread 0.1392 on R² — the CV mean overstates test by 0.0652, and test sits below the lowest fold |
| Island transfer (clean held-out, Phase 5+6) | −0.2739 / −0.3043; same-side within-Java 0.0392 vs within-outer 0.4178 | The headline does not survive the geographic divide in either direction |
| Test-selection (see §16) | Winner's curse 0.0000 points on the selected metrics (same winners by val); but the *ranking* is a tie, not a win | Negligible on the numbers; the procedure is fixed in the corrected notebook, and the report still states "best model" without the val rule |

So the coherent worst case for the headline is: **the published 0.4537 is
0.5218 on a second split — the headline carries a split-to-split variation
of ~0.07 in R², seven times its own bootstrap SE — while its RMSE is
stable to 0.0006, and the part of it that is not province identity is
0.1431 R² points.** The paper must carry the second-split number beside the
headline, and must quote RMSE beside R², not in a caveat three sections
later. The second-split number is a *measured* second point, not a bound:
the true split-to-split spread is unknown from two splits, and the honest
statement is that the headline's sampling uncertainty (±0.018 on R²)
understates its split uncertainty (~±0.07).

## 14. Subgroup confidence intervals and the composition effect

### 14.1 Headline CIs (paired bootstrap, 10,000 resamples, seed 42 — Phase 5+6 §5.5, verified in this phase against the stored predictions)

| Quantity | n | Point estimate [95% CI] |
|---|---|---|
| XGBoost test R² | 8,644 | 0.4537 [0.4352, 0.4714] |
| LightGBM test R² | 8,644 | 0.4532 [0.4347, 0.4710] |
| XGBoost − LightGBM, test R² | 8,644 | +0.0005 [−0.0044, +0.0054], 41.8% ≤ 0 |
| XGBoost test accuracy | 8,644 | 0.5223 [0.5118, 0.5329] |
| LightGBM test accuracy | 8,644 | 0.5162 [0.5057, 0.5267] |
| XGBoost − LightGBM, accuracy | 8,644 | +0.0061 [−0.0008, +0.0130], 4.4% ≤ 0 |
| XGBoost test macro-F1 | 8,644 | 0.4458 [0.4163, 0.4750] |
| LightGBM test macro-F1 | 8,644 | 0.4536 [0.4231, 0.4827] |
| XGBoost − LightGBM, macro-F1 | 8,644 | −0.0077 [−0.0288, +0.0105], 22.9% ≥ 0 |

Reading: with n = 8,644 the headline R² is nailed down to ±0.018 points;
the uncertainty that matters is not sampling uncertainty but the subgroup
spread (§14.2), the split sensitivity (§13, ±0.07) and the geography
decomposition (§3), which the headline CI hides. The XGBoost R² CI
[0.4352, 0.4714] sits 0.43 points below the 90% gate — "90% not honestly
reachable" is a confidence statement for *these models* (§17) — but the
gate was evaluated on test, and the "not reachable" claim is unscoped
(Phase 4 banned claim; §21, O-5).

### 14.2 Subgroup analysis — per-class, per-island, per-province (verified in this phase)

- **Per-class recall (XGBoost, Wilson 95% CIs):** ST 0.1765 [0.0957,
  0.3025] (n = 51); T 0.3632 [0.3183, 0.4106] (n = 413); B 0.6313
  [0.6139, 0.6484] (n = 3,005); MAJU 0.4575 [0.4389, 0.4761] (n = 2,752);
  MANDIRI 0.4953 [0.4754, 0.5152] (n = 2,423). The ST CI is wide (width
  0.21) but its upper bound (0.30) is still a failure for any targeting
  use. LightGBM ST recall 0.2549 (13/51) — the 4-village difference is
  the whole of its macro-F1 edge.
- **Per-island (test, §12.2):** Java R² 0.0698 vs outer 0.4195 at identical
  MAE — the gap is variance, not error. Java accuracy 0.5045 vs outer
  0.5294.
- **Per-province:** MAE ranges 0.0367 (SUMATERA SELATAN, n = 512) to
  0.0891 (NTB, n = 118); within-province R² ranges −1.9751 (NTB) to
  0.4797 (PAPUA, n = 97). No province with n ≥ 100 has within-province
  R² above 0.35 — the model never explains more than a third of the
  *within-province* variation anywhere.
- **The composition effect, measured.** The second split (seed 123) has
  Java share 35.3% (vs 28.3%), IDM variance 0.01076 (vs 0.00926, +16%),
  ST share 0.94% (vs 0.59%) and MANDIRI share 31.5% (vs 28.0%). Its R²
  is 0.5218 at RMSE 0.0717 — the R² jump (+0.0681) is the variance jump,
  not a better model. R² across splits is not comparable unless the test
  sets' IDM variances are stated beside it; RMSE is the comparable number.

## 15. Calibration (audit-computed — NOT project output)

**Status in the project: missing.** The notebook outputs point predictions
only — no predicted probabilities for the classifier, no prediction
intervals for the regressor, no calibration plot. This phase computes what
the stored predictions support:

### 15.1 Regression calibration

OLS of true IDM on predicted IDM (test set, n = 8,644): **slope 0.8849,
intercept 0.0880** (perfect calibration: slope 1, intercept 0). The
predictions are over-dispersed: too low at the bottom, too high at the top.

| Predicted-IDM decile | n | Mean predicted | Mean true | Gap (pred − true) |
|---|---|---|---|---|
| 1 (lowest) | 865 | 0.5961 | 0.6198 | −0.0237 |
| 2 | 864 | 0.6619 | 0.6598 | +0.0021 |
| 3 | 864 | 0.6909 | 0.6956 | −0.0047 |
| 4 | 865 | 0.7134 | 0.7192 | −0.0059 |
| 5 | 864 | 0.7340 | 0.7409 | −0.0069 |
| 6 | 864 | 0.7525 | 0.7578 | −0.0053 |
| 7 | 865 | 0.7694 | 0.7760 | −0.0066 |
| 8 | 864 | 0.7874 | 0.7942 | −0.0069 |
| 9 | 864 | 0.8110 | 0.8077 | +0.0033 |
| 10 (highest) | 865 | 0.8576 | 0.8348 | **+0.0227** |

Reading: the miscalibration is mild in the middle (gaps −0.005 to −0.007,
i.e. predictions run ~0.006 below truth across deciles 3–8) and largest at
the extremes: the lowest decile is under-predicted by 0.024 and the highest
decile over-predicted by 0.023. A simple linear recalibration (true ≈
0.088 + 0.885 × pred) would shrink the predictions toward the mean and
reduce RMSE slightly — but it would not fix the island failure or the ST
bias, which are not calibration problems. The honest calibration statement
for the final paper is the slope/intercept and this decile table: "the
model's predictions are over-dispersed (slope 0.885); the lowest-predicted
villages are under-predicted by 0.024 and the highest-predicted over-predicted
by 0.023 on average."

### 15.2 Classification calibration — the predicted-status distribution is not honest

| Status | True share | Predicted share (XGBoost) | Predicted count |
|---|---|---|---|
| SANGAT TERTINGGAL | 0.59% | **0.22%** | 19 (true 51) |
| TERTINGGAL | 4.78% | 4.23% | 366 (true 413) |
| BERKEMBANG | 34.76% | 36.36% | 3,143 (true 3,005) |
| MAJU | 31.84% | 35.60% | 3,077 (true 2,752) |
| MANDIRI | 28.03% | **23.59%** | 2,039 (true 2,423) |

Reading: the classifier systematically under-predicts the two extreme
classes (ST by 63% relative, MANDIRI by 16% relative) and over-predicts
the two middle bands (MAJU by 12% relative). The predicted distribution is
compressed toward the centre — the same shrinkage as §15.1, in discrete
form. A deployment that quoted the model's predicted status mix as the
population's status mix would under-count the most left-behind villages by
nearly two thirds and under-count the most developed by a sixth. No
predicted probabilities are saved, so no reliability diagram or
expected-calibration-error can be computed — the distribution table above
*is* the calibration statement the data support, and a future run that
wants a proper one should save `predict_proba` outputs (see §19).

## 16. Test-selection effect — quantified

### 16.1 What happened

The original notebook (cells 28, 30) selects the best model by **test R² /
test accuracy** — the winner is chosen by test, in code, explicitly — and
every downstream analysis (CV best-model choice, island test,
explainability, demo) uses that test-selected model. The corrected notebook
selects by validation R² (0.4913) / validation accuracy (0.5354), with the
same winners and the same numbers (Phase 3, C-01). The report still says
"best model" / "best honest model" without the validation rule (§21,
O-3/O-9/O-10). Phase 5+6 check 1 is a PASS for the corrected notebook and a
FAIL for the original; the 90% gate is also evaluated on test (§17).

### 16.2 What the test-selection cost, in headline points

- Headline under test-selection (XGBoost, test R²): 0.4537.
- Headline under val-selection (XGBoost, val R² 0.4913 — best of five):
  0.4537 (same winner).
- Headline under CV-selection (XGBoost, CV 0.5189 — best of the two CV'd):
  0.4537 (same winner).
- **Cost of the wrong selection rule, as measured: 0.0000 points.**
- Bootstrap resamples where LightGBM beats XGBoost on test R²: **41.8%**
  (Phase 5+6 §5.5) — so the winner's-curse bound is not about the *selection
  rule* being harmless, it is about the *ranking* being a coin flip: the
  val-selection margin (0.0034) is smaller than the seed spread (0.0064,
  §5.7), so a different seed could select LightGBM. The 0.0000-point bound
  says the test-selection *procedure* did not inflate this headline; it does
  not say XGBoost is the better model. Both facts must be stated together:
  a 0.0000-point bound does not excuse test-based selection, it only bounds
  its damage here.
- **But the bound is metric-specific, and on the metric the report itself
  leads with for class balance — macro-F1 — the selection is inverted:**
  LightGBM (0.4536) beats XGBoost (0.4458) on test macro-F1, and on
  validation macro-F1 too (0.4619 vs 0.4555). Had the winner been selected
  by macro-F1 the winner would have been LightGBM, not XGBoost — which is
  why C-04 (§5.1 of Phase 5+6) had to be *decided* rather than *measured*,
  and why the decision (accuracy headline, macro-F1 beside it) must be
  stated as a decision, not as a finding.
- What the bound does *not* cover: the selection among the models is only
  one use of the test set — the 90% gate, the demo's test rows, the
  per-class breakdown, and this audit's own ablation comparisons (including
  §3) also look at test, and each such look spends a little more of the
  holdout.

### 16.3 What the flaw costs the paper

The paper *can* present 0.4537 as an approximately unbiased estimate of the
selected model's test R² — the winner's-curse bound is 0.0000 points and
the val−test gap is small (0.0376). What it cannot present is (a) "XGBoost
is the best model" as an established result (on test R² it leads by 0.0005
with a CI that includes zero; on macro-F1 it loses; on a different seed the
val-selection could flip); or (b) the 0.4537 as the product of a clean
selection procedure (in the original notebook it is the max of the models
on the same set it is reported on — the corrected notebook fixes this, and
the report must say so); or (c) the test set as unspent (the gate, the
demo, the breakdown and this audit all look at it). The fix is the design
in §19, which the corrected notebook already implements for selection.

## 17. The 90% gate — is "not honestly reachable" the right conclusion?

Short answer: **as a statement about these seven models as configured, yes —
and it is established with confidence intervals, not just a point estimate.
As a statement about the dataset, no — it is unproven and probably false
in the unscoped form.** Both sides, with the evidence:

**For "not honestly reachable" (the scoped claim):**

- Best test R² 0.4537; best exact-bootstrap 95% upper bound **0.4714** —
  still 0.43 below 0.90. Best val R² 0.4944 (seed 7); best CV mean 0.5189;
  best seed-refit test R² 0.4561 (seed 7); best second-split test R² 0.5218
  (§13). No model reaches 0.90 on test, validation or CV, at any seed tried.
  Best test accuracy 0.5223 (upper bound 0.5329); best second-split accuracy
  0.5526.
- The gap is 0.43 R² points — ~47 bootstrap SEs (0.0092) and ~134
  training-seed sds (0.0032). No knob tried moves any model by more than
  0.07 (and that 0.07 is a split-composition effect, not a model effect —
  §14.2). To reach R² 0.90 at the test set's IDM sd (0.0962), RMSE would
  have to fall from 0.0711 to **0.0304** — a 57% reduction — and the
  unexplained variance would have to fall from 54.6% of total to 10%, an
  82% reduction. To reach 90% accuracy, +0.3777 points are needed, and the
  classifier would have to stop missing 42 of 51 ST villages.
- The structural facts point the same way: the environmental sub-index is
  barely visible (R² 0.1660); the model explains no within-Java variation
  (0.0698); the train−test gaps (XGBoost 0.2905, RandomForest 0.4982) show
  the tree models memorise training regencies rather than learning
  transferable structure.

**Against (the unscoped claim — an artefact of the untuned setup is possible):**

- **No hyperparameter tuning was performed for any model** (M4): 150 trees,
  depth 6 / 63 leaves, LR 0.1, reg_lambda 5.0, subsample/colsample 0.9 are
  all fixed a priori. The literature warns directly against ceiling claims
  from untuned comparisons (Phase 4, §6.8). This project ran one
  configuration per model with no search, and no FT-Transformer or TabPFN
  arm (no torch in the environment — report §3.3).
- **No tuned, transformer-based or text-augmented model was tested.** The
  report's own §6 concedes "a transformer-based tabular model might do
  better, but it was not tested here" — which is the correct handling, and
  which is exactly why the unscoped sentence in the Abstract ("no model
  tested here comes close to 90% accuracy") must carry its scope with it.
- **The one hard structural bound does not rule out 0.90.** Status is a
  near-deterministic function of the IDM score (1 exception in 67,555), so
  a model that predicted the score perfectly would classify perfectly —
  the ceiling is not structural, it is a matter of satellite visibility
  (§6). Nothing in the data rules out a 0.90 in principle; the data only
  rule it out for these seven configurations.
- **The ablation arms show the signal is not saturated.** Embeddings add
  only +0.0058 R² on top of covariates (§3) — but that is a statement about
  *these* embeddings at *these* settings, not about what a tuned model, a
  different embedding vintage, or additional satellite features (e.g.
  vegetation, water, texture) could add. The 0.1431 R² of village-level
  signal beyond province identity is what the current features extract; it
  is not a measured ceiling on what village-level signal exists.

**Verdict:** the report's sentence must be scoped, in every place it
appears (Abstract, §4.1, §5, §6): "the 0.90 target is not honestly
reachable **on this dataset with these seven models as configured** (best
test R² 0.4537, bootstrap 95% upper bound 0.4714; best test accuracy
0.5223, upper bound 0.5329; no hyperparameter search was run and no tuned
or transformer-based model was tried, so the ceiling for the dataset itself
is unmeasured)". The unscoped "not honestly reachable" (Phase 4 banned
claim) must not survive into the final paper. The tuned-baseline arm
(Phase 4 open item 4) is the experiment that would decide how much of the
gap is setup artefact and how much is data — see §19.

## 18. Generalisation — what is and is not established

- **Established:** the *ordering* (XGBoost ≈ LightGBM > RandomForest > MLP >
  Ridge) is stable across the val/test/CV selection rules, across 3
  training seeds, and across a second split (0.5218, still the same
  ordering by RMSE). The XGBoost-vs-Ridge/MLP gaps are ~10–40 bootstrap
  SEs. The *ordering* generalises within this dataset.
- **Established (negative):** the absolute level does not generalise even
  within this dataset: a second split moves XGBoost test R² by +0.0681
  (0.4537 → 0.5218), seven times the bootstrap SE, at near-identical RMSE.
  The headline's sampling CI [0.4352, 0.4714] understates its split
  uncertainty. Any sentence that quotes 0.4537 without the second-split
  number overstates its precision — and any sentence that quotes R²
  without RMSE overstates it further.
- **Established (negative):** the model does not generalise across the
  Java/outer-island divide (clean held-out R² −0.2739 / −0.3043), and does
  not explain within-Java variation (test R² 0.0698). The headline is a
  statement about villages drawn from the same broad geography as the
  training regencies, not about Indonesian villages in general.
- **Not established:** generalisation beyond this dataset (no second IDM
  year, no second index, no other country — §7); generalisation to unseen
  provinces (the split holds out regencies, not provinces — every test
  province also appears in train, which is exactly what the province-mean
  control exploits); generalisation to the ~10% of villages with no polygon
  (excluded by construction, P2-5); generalisation of the classifier to a
  targeting use (no targeting evaluation exists).
- **The CV is not an independent confirmation of the test numbers** (m6,
  check 4 qualified PASS): its mean (0.5189) sits 0.0652 above test, its
  lowest fold (0.4661) sits above test, and it CVs only the best models
  (m5). The CV validates the *procedure* (grouped CV at fixed settings
  generalises roughly as CV predicts, with CV folds training on ~39k rows
  vs the main model's 49k), not the *selection* and not the test numbers.
  The report discloses the test-below-lowest-fold fact honestly in §6;
  the disclosure must be kept and the CV must never be presented as
  confirming the test numbers.
- **What would establish generalisation:** repeated splits (≥ 3 split seeds
  with CIs on the split-to-split spread — §19), an island-stratified split,
  a held-out-province split by design (not by accident), and a second IDM
  year (blocked: no second year on disk). None exists beyond the two splits
  measured here. The final paper must state the generalisation scope as
  "this dataset, this year, this split, these seven fixed configurations"
  and carry the second-split number (0.5218) beside the headline.

## 19. Validation design (NOT executed — design only)

A design that would fix the "best model" wording (O-3/O-9/O-10, already
fixed in the corrected notebook for selection — the design below is for the
*next* run), the single-split headline, the unmeasured tuned ceiling, the
unmeasured geography share, the unmeasured calibration, and the missing
repeated-split estimate together:

Freeze the current split (seed 42, 48,978 / 9,932 / 8,644) as the *locked*
test set and carve the selection split out of train — fit on a random 80%
of train regencies, selection on the remaining 20% (~59 regencies, large
enough for per-subgroup selection) — then run: (a) a **tuned-baseline arm**
(XGBoost/LightGBM, validation-based hyperparameter search over depth/leaves,
learning rate, n_estimators, reg_lambda, subsample — the Phase 4 open item
4 that decides how much of the 0.90 gap is setup artefact; report the
tuned-vs-fixed delta with a paired bootstrap); (b) a **no-coordinate
ablation** (the §3 arms as a designed experiment: full / no-lonlat /
lon/lat-only / covariates-only / embeddings-only / province-mean control,
reported beside every model with paired bootstrap CIs, so no future headline
can mistake geography for embedding signal); (c) a **repeated-split arm**
(≥ 3 split seeds, XGBoost + LightGBM refit on each, reporting the
split-to-split spread of R² *and* RMSE with CIs — the §13 finding must be
re-won with ≥ 3 splits, not 2, and the split seeds must be pre-registered);
(d) an **island-stratified split arm** (a split that holds Java at its
population share in every fold, plus a designed held-out-province split
holding out whole provinces, scored separately — so the province-mean
control's 0.3106 is tested, not just measured); (e) a **calibration arm**
(save `predict_proba` for both classifiers and the per-row regression
predictions; report the OLS slope/intercept, the decile table, the
predicted-vs-true status distribution, and a reliability diagram on the
classifier probabilities; report the ST recall with its Wilson CI as a
co-primary metric); (f) a **class-weighted classifier arm** (class-weighted
and/or resampled XGBoost/LightGBM, scored on macro-F1 *and* accuracy with
the C-04 conditional stated — the arm that decides whether the ST recall
0.18 is fixable at an acceptable accuracy cost); then refit the selected
model on fit + selection and evaluate *once* on the locked test set,
reporting R² (primary) and RMSE/MAE (co-primary) with bootstrap CIs, the
per-band, per-island and per-province error tables with CIs, the
province-mean control, the second-split number, and the 90% gate evaluated
on the selection set rather than the test set — and what this design does
not fix is the single-year scope itself (needs a second IDM year, not on
disk), the ~10% no-polygon exclusion and the name-based crosswalk (needs
boundary files and a polygon audit, P2-5), and the environmental
invisibility (needs satellite features that measure the environmental
dimension, not just more of the same features).

## 20. Open items (Phases 9+10; D69-* are new, others carried)

| # | Item | Owner phase |
|---|---|---|
| D69-1 | **Major — headline is mostly geography, not embeddings (§3).** Province-mean control R² 0.3106 (68% of headline); coordinates alone 0.2282; covariates alone 0.4479; embeddings add +0.0058 R² on top of covariates. Report the decomposition beside every headline; do not claim the model learned to see development from space. | Phase 12 / 22 |
| D69-2 | **Major — island failure + within-Java blindness (§4).** Clean held-out island R² −0.2739 / −0.3043; within-Java test R² 0.0698 vs within-outer 0.4195. Bound the headline to within-distribution generalisation; cite the clean numbers, not only the notebook's −0.1204 / −0.6971. | Phase 12 / 22 |
| D69-3 | **Major — ST recall 0.18 with systematic over-prediction of the poorest villages (§5).** Wilson CI [0.096, 0.303]; mean error +0.0992 on ST, +0.0624 on T; classifier predicts ST only 19 times. State the CI and the bias beside the per-class table; no targeting claim. | Phase 12 / 22 |
| D69-4 | **Major — headline is split-sensitive (§13/§14).** Second split R² 0.5218 (Δ +0.0681) at RMSE +0.0006; R² is composition-sensitive, RMSE is not. Carry the second-split number and RMSE beside the headline. | Phase 12 / 22 |
| D69-5 | **Major — "best model" unqualified (M1 carried, sharpened).** R² gap CI includes zero (41.8% of resamples ≤ 0); val margin 0.0034 < seed spread 0.0064; macro-F1 selection inverts the winner. Qualify as best by the pre-stated validation rule among statistically tied models; state the C-04 decision as a decision. | Phase 12 / 22 |
| D69-6 | **Major — 90% gate unscoped (Phase 4 narrowing, carried).** Scope to "with these seven models as configured" everywhere; the tuned-baseline arm (§19) is the experiment that decides the dataset ceiling. | Phase 12 / 22 |
| D69-7 | **Major — no hyperparameter tuning for any model (M4 carried).** Disclose as a limitation; "best" means best of the seven fixed configurations only. | Phase 12 / 22 |
| D69-8 | **Major — calibration missing and, where measured, off (§15).** Regression slope 0.8849 / intercept 0.0880; decile gaps −0.024 / +0.023 at the extremes; classifier compresses toward middle bands (ST predicted 0.22% vs true 0.59%). Report the calibration table; save predict_proba in the next run. | Phase 12 / 22 |
| D69-9 | **Major — environmental dimension barely visible (§6).** ikl R² 0.1660 vs ike 0.4165. No environmental-monitoring claim; keep the Phase 4 ban. | Phase 12 / 22 |
| D69-10 | **Major — single year, no temporal claim possible (§7).** No "monitors/tracks/detects change" language; temporal arm is a next step, not a claim. | Phase 12 / 22 |
| D69-11 | Minor — test-set majority baseline is 0.3476, not the report's overall 0.3388 (m4). State the test-set baseline beside test accuracy. | Phase 12 / 22 |
| D69-12 | Minor — CV "± std" is the population std (ddof=0), convention unstated (P2-3/C-02); CV mean overstates test and test sits below the lowest fold (m6). State the convention and keep the disclosure. | Phase 12 / 22 |
| D69-13 | Minor — demo is n=3, all from one regency (Aceh Selatan, 1101), first-3-test-rows convenience sample (C-12/m3). Label it as such; never quote as evidence. | Phase 12 / 22 |
| D69-14 | Minor — licence "CC BY 4.0" unverified (P2-1 carried). Needs a live-browser check of the Kaggle licence badge or a user ruling; rewrite as component licences + attribution. | Phase 12 / 22 |
| D69-15 | Minor — title "Satellite-Embedding-Only" misdescribes the headline (Phase 4 narrowing). Retitle to "satellite-embedding-based" or "embeddings plus geospatial covariates". | Phase 12 / 22 |
| D69-16 | Minor — notebook island magnitudes (−0.1204 / −0.6971) reuse test villages (C-07/m10) and are not held-out estimates; clean held-out are −0.2739 / −0.3043. Cite the clean numbers for generalisation claims. | Phase 12 / 22 |
| D69-17 | Minor — thin polygons (n_px < 1,000): test MAE 0.0707 vs 0.0566 (n = 40). Small-n direction, undisclosed (P2-8). Mention in the data-quality section. | Phase 12 / 22 |
| D69-18 | Minor — "best classifier" is metric-conditional (M2/C-04, settled). Accuracy headline (XGBoost 0.5223) with LightGBM macro-F1 0.4536 beside it; state the conditional (class-balance priority → LightGBM). | Phase 12 / 22 |
| D69-19 | Minor — notebook CVs only the best models (m5); LightGBM's CV (measured in Phase 5+6: R² 0.5189, accuracy 0.5275) ties/confirms XGBoost's. Either CV all models or state the scope. | Phase 12 / 22 |
| D69-20 | Minor — access_min is a 2015 surface on 2024 labels (P2-9), disclosed in report §6. Keep the disclosure wherever access_min is listed as a feature. | Phase 22 |
| D69-21 | Info — overfit verdict: train−test R² gaps XGBoost 0.2905, LightGBM 0.3174, RandomForest 0.4982; no formal overfit rule exists in this notebook (unlike Project 68's 0.15 rule); val−test gaps are small (0.0376 R², 0.0131 accuracy) and are the stronger evidence the test numbers are not a split artefact. | Phase 12 |
| D69-22 | Info — positive findings to keep: the survey-ablation framing (trivial-route disclosure, not a result); the regency-grouped split design (correct and stricter than the IDM literature); the island-failure disclosure in §4.5/§6; the test-below-lowest-CV-fold disclosure; the demo's exact errors. | Phase 22 |
| D69-23 | Info — carried open items (Phase 4): Kaggle Code-tab live check + dataset first-publication date (§7.1, highest priority); licence resolution P2-1; tuned-baseline / transformer arm; CIs, repeated seeds, island-stratified split (now partly measured here, §13–§14); report corrections (title, validation selection, 90-col clean file, CV std convention, component licences, stale "updated 2026-12-01", demo labelling); reference list from the §8 approved set; island-test/demo limit statements; no cross-study R² rankings; read the Al Azies full text; verify the 2025 Indonesia PMT satellite-features study before citing it. | Phase 12 / 22 |

## 21. Overreaching sentences in report.md — quoted verbatim with section numbers

Method: every sentence below was read in the on-disk
`kaggle-original/69-idm-indonesia/report.md` and is quoted exactly; the
"why it overreaches" column cites the phase record that disproves or
qualifies it. **18 sentences.**

**Positive findings first:** the report never claims a new model, never
claims state-of-the-art, never compares 0.4537 with Al Azies's 99.5% as a
ranking, and never gives deployment or targeting advice — the Phase 4
banned claims on those points are absent from the body. The §5 sentence
"four in five of the most left-behind villages would be missed", the §4.5
sentence "any claim of a national satellite-only IDM model must survive
this test, and this one does not", the §6 disclosures (CV/test gap, island
failure, crosswalk limit, 2015 access surface, untested transformers) and
the §5 environmental limitation are all honest and must be kept. The
overreach is concentrated in the title, the Abstract's "only
satellite-derived" and "best model" sentences, the §1 novelty wording, the
licence/date header, the unqualified "best" sentences in §§3.3/4.1/4.2, the
island numbers in §4.5, the "satellite data alone" sentence in §5, and the
CV presentation in §7.

| # | report.md location | Verbatim sentence | Why it overreaches | Corrected wording |
|---|---|---|---|---|
| O-1 | Title | "First Satellite-Embedding-Only Prediction of the Indonesian Village Development Index (IDM) 2024" | "Embedding-Only" misdescribes the headline (Phase 4 narrowing): the headline R² 0.4537 is embeddings + covariates; embeddings-only is 0.3652 (Phase 3, cell 31; §3 here). "First" is verified by search only, Code-tab check pending. | "First Satellite-Embedding-Based Prediction of the Indonesian Village Development Index (IDM) 2024" — with the subtitle stating the headline is embeddings plus geospatial covariates, and "first" qualified as "as far as search can establish (Kaggle Code-tab check pending)". |
| O-2 | Abstract | "We predict the Indonesian Village Development Index (IDM) 2024 and its five-class status for 67,554 villages using only satellite-derived information: the 64-dimensional AlphaEarth satellite embedding means per village polygon plus geospatial covariates (population, built-up surface, elevation, slope, accessibility, night-time lights)." | "Only satellite-derived information" is false as stated (Phase 4 narrowing): longitude/latitude are coordinates, not satellite-derived, and access_min is a 2015 modelled accessibility surface (Weiss et al. 2018), not a satellite observation. | "We predict the Indonesian Village Development Index (IDM) 2024 and its five-class status for 67,554 villages from satellite embeddings plus geospatial covariates: the 64-dimensional AlphaEarth satellite embedding means per village polygon, 11 geospatial covariates, and village coordinates (longitude/latitude)." |
| O-3 | Abstract | "The best model, XGBoost (150 trees), reaches test R2 0.4537 for the IDM score (RMSE 0.0711, MAE 0.0567) and test accuracy 0.5223 for status (macro-F1 0.4458), against a majority-class baseline of 0.3388." | Three faults: "best model" is unqualified (M1 — LightGBM is statistically tied, R² gap +0.0005, CI [−0.0044, +0.0054]; CV means tie exactly); the selection was made on test in the original notebook (C-01, fixed in the corrected notebook, which selects by val R² 0.4913); and the majority baseline is the overall share, not the test-set share (0.3476, m4). | "XGBoost (150 trees), selected by validation R², reaches test R2 0.4537 (bootstrap 95% CI 0.4352–0.4714; RMSE 0.0711, MAE 0.0567) and test accuracy 0.5223 (macro-F1 0.4458), against a test-set majority-class baseline of 0.3476; LightGBM is statistically tied (test R² 0.4532, accuracy 0.5162, macro-F1 0.4536)." |
| O-4 | Abstract | "Five-fold grouped cross-validation on train gives mean R2 0.5189 ± 0.0494 and mean accuracy 0.532 ± 0.0194." | The "± std" is the population std (ddof=0), unstated (P2-3/C-02; sample std would be 0.0553 / 0.0217); and the CV is presented beside the test numbers without the fact that the test R² sits below the lowest CV fold (0.4661, m6). | "Five-fold grouped cross-validation on train gives mean R2 0.5189 ± 0.0494 (population standard deviation) and mean accuracy 0.532 ± 0.0194; the held-out test R² (0.4537) sits below the lowest CV fold (0.4661), so the CV mean overstates held-out performance." |
| O-5 | Abstract | "The honest conclusion is that village development status is only partly visible from space at the village level, and no model tested here comes close to 90% accuracy." | "No model tested here comes close to 90% accuracy" is unscoped (Phase 4 narrowing; §17): true for the seven models as configured (best test accuracy 0.5223, upper bound 0.5329), but no hyperparameter search and no tuned or transformer-based model was tried, so the ceiling for the dataset itself is unmeasured. | "The honest conclusion is that village development status is only partly visible from space at the village level, and no model tested here — seven fixed, untuned configurations — comes close to 90% accuracy (best test accuracy 0.5223); whether a tuned or transformer-based model could do better is unmeasured." |
| O-6 | §1 Introduction | "The novelty claim is narrow and stated exactly: this is the first satellite-embedding-only prediction of the national IDM index and status across the 67,554 villages with complete data (of 67,558 in the release), evaluated with regency-grouped splits." | Same wording defect as the title (O-1): "satellite-embedding-only" misdescribes the headline feature set (embeddings + covariates; embeddings-only R² 0.3652). The scoping sentence that follows ("It is not a claim of the first model on this data in any form") is honest and must be kept. | "The novelty claim is narrow and stated exactly: this is the first satellite-embedding-based prediction of the national IDM index and status across the 67,554 villages with complete data (of 67,558 in the release), evaluated with regency-grouped splits — the headline model uses the 64 embedding dimensions plus 13 geospatial covariates, and the embeddings-only score is R² 0.3652." |
| O-7 | §1 Introduction | "Our contribution is the honest satellite-only number, the grouped evaluation that prevents spatial leakage, the ablation that exposes the trivial route, and the cross-island test that shows the model does not transfer." | "The honest satellite-only number" repeats the wording defect (O-1/O-6): the number (0.4537) is not satellite-only — it is embeddings + covariates including coordinates. | "Our contribution is the honest satellite-plus-covariates number (test R² 0.4537; embeddings-only 0.3652), the grouped evaluation that prevents spatial leakage, the ablation that exposes the trivial route, and the cross-island test that shows the model does not transfer." |
| O-8 | Header / §2.1 | "Dataset: IDM 2024 village-level tabular, Indonesia (Kaggle: yobelyuantomo/idm-2024-village-tabular, CC BY 4.0, updated 2026-12-01)" | Two faults (Phase 2, P2-1/P2-4): the dataset-level "CC BY 4.0" appears in neither the on-disk dictionary nor the fetched Kaggle page text — the page lists component licences only (IDM labels ODC-By, AlphaEarth CC-BY 4.0, rest unstated); and "updated 2026-12-01" is stale — the live page was updated 2026-12-08. | "Dataset: IDM 2024 village-level tabular, Indonesia (Kaggle: yobelyuantomo/idm-2024-village-tabular; component licences: IDM labels ODC-By, AlphaEarth CC-BY 4.0, rest unstated — the dataset-level licence badge was not verified; page updated 2026-12-08)". |
| O-9 | §3.3 Models | "The final notebook keeps the best honest model per task (XGBoost for both) and reports every tried model's scores in results_summary.csv." | "Best honest model" is unqualified (M1/M2): XGBoost is best by the pre-stated validation rule among statistically tied models (R² gap CI includes zero; CV means tie exactly), and on macro-F1 the best classifier is LightGBM (0.4536 vs 0.4458). | "The final notebook keeps the model selected by the pre-stated validation rule per task (XGBoost for both: best by validation R² 0.4913 and validation accuracy 0.5354) and reports every tried model's scores in results_summary.csv; LightGBM is statistically tied on R² and leads on macro-F1." |
| O-10 | §4.1 Regression | "XGBoost is the best model with test R2 0.4537, RMSE 0.0711 and MAE 0.0567." | "Best model" unqualified (M1): the R² lead over LightGBM is +0.0005 with paired 95% CI [−0.0044, +0.0054] (41.8% of resamples ≤ 0), the CV means tie exactly (0.5189), and XGBoost's test MAE (0.0567) is worse than LightGBM's (0.0565). | "XGBoost scores test R2 0.4537, RMSE 0.0711 and MAE 0.0567 — the best by the pre-stated validation rule, statistically tied with LightGBM (test R² 0.4532, RMSE 0.0712, MAE 0.0565; paired R² gap +0.0005, 95% CI [−0.0044, +0.0054])." |
| O-11 | §4.2 Classification | "XGBoost is again best with test accuracy 0.5223 and macro-F1 0.4458." | "Best" is metric-conditional (M2/C-04, settled): accuracy picks XGBoost (0.5223) but macro-F1 picks LightGBM (0.4536); neither lead is significant (accuracy CI [−0.0008, +0.0130]; F1 CI [−0.0288, +0.0105]). | "XGBoost scores test accuracy 0.5223 and macro-F1 0.4458 — best on accuracy under the pre-stated rule; LightGBM leads on macro-F1 (0.4536) and neither lead is statistically significant." |
| O-12 | §4.2 Classification | "Both beat the majority-class baseline of 0.3388 by about 18 points, and both are far from 90%." | The baseline is the overall clean-set share, not the test-set share (m4): the test-set majority is 0.3476 (BERKEMBANG 3,005/8,644), so XGBoost beats the test majority by 0.1747 (17.5 points), not 0.1835. | "Both beat the test-set majority-class baseline of 0.3476 by about 17 points (XGBoost 0.5223, LightGBM 0.5162), and both are far from 90%." |
| O-13 | §4.5 Cross-island generalisation | "Training on Java and testing on the outer islands gives R2 -0.1204 (RMSE 0.1114) and status accuracy 0.3951. Training on the outer islands and testing on Java gives R2 -0.6971 (RMSE 0.1031) and status accuracy 0.4167." | The numbers are correct as the transfer experiment as built, but they are not held-out estimates (Phase 3, C-07; m10): the island test fits on *all* Java / all outer-island villages (train + val + test) and evaluates on the other side, reusing test-set villages in both fit and evaluation. The clean held-out numbers are −0.2739 / −0.3043 (Phase 5+6 §5.6). | "Training on Java and testing on the outer islands gives R2 -0.1204 (RMSE 0.1114) and status accuracy 0.3951 in the transfer experiment as built (which reuses test-set villages in the fit); the clean held-out variant — fit on train-only Java, evaluated on test-only outer villages — gives R² −0.2739, and the reverse gives −0.3043. Both versions agree the transfer fails." |
| O-14 | §4.5 Cross-island generalisation | "The island test is the strongest negative result in this study." | The framing is fine; the fault is that the sentence introduces the §4.5 numbers (O-13) without the reuse caveat, and the section never states the same-side controls (within-Java R² 0.0392 vs within-outer 0.4178, Phase 5+6 §5.6) that show the headline is largely an outer-island result. | "The island test is the strongest negative result in this study — and the same-side controls sharpen it: the model explains outer-island variation (held-out R² 0.4178) but essentially no within-Java variation (0.0392), so the headline is largely an outer-island result." |
| O-15 | §4.6 Multi-task and explainability | "SHAP values computed on 1,000 test rows agree with this ordering: the model reads development mostly through built-up area and lights, then through where the village is, and only then through the embedding dimensions." | An interpretation presented as a finding, and it now cuts against the title (§3): the ablation shows the embeddings add only +0.0058 R² on top of the covariates, while the covariates alone score 0.4479 — so "only then through the embedding dimensions" understates how little the embeddings contribute, and the ordering is a gain-importance ordering, not a measured causal reading. | "SHAP values computed on 1,000 test rows agree with the gain-importance ordering (built_m2 0.2985, ntl_mean 0.0949, lon 0.0662, lat 0.0428; strongest embedding ae_A60 0.0195). The ablation quantifies it: covariates alone score R² 0.4479 and the 64 embedding dimensions add only +0.0058 R² on top of them." |
| O-16 | §5 Discussion | "First, satellite data alone predicts the IDM at R2 0.4537 on unseen regencies." | "Satellite data alone" is false for the 0.4537 (Phase 4 narrowing; §3): the number is embeddings + covariates including coordinates; embeddings-only is 0.3652, and covariates-only (0.4479) is nearly the full number. | "First, satellite embeddings plus geospatial covariates predict the IDM at R2 0.4537 on unseen regencies (embeddings alone: 0.3652; covariates alone: 0.4479)." |
| O-17 | §5 Discussion | "That is a real signal, well above the Ridge baseline (0.3193) and the majority baseline (0.3388 accuracy), and it is the first such number measured with regency-grouped splits on the full national set." | Two faults: the majority baseline is the overall share, not the test-set share (0.3476, m4); and "the first such number" needs its qualifications attached (Phase 4: verified as far as search establishes, Kaggle Code-tab check pending, dataset days old — a first-mover fact over days, not months). | "That is a real signal, well above the Ridge baseline (0.3193) and the test-set majority baseline (0.3476 accuracy), and it is the first such number measured with regency-grouped splits on the full national set as far as search can establish (Kaggle Code-tab check pending)." |
| O-18 | §4.5 Cross-island generalisation | "The relationship between satellite features and development does not transfer across Indonesia's islands: what built-up surface and night lights mean in Java is not what they mean in Papua or Maluku." | The failure is a measured fact; the mechanism sentence is an untested interpretation (§4): an equally consistent reading is a variance effect (Java's IDM range is compressed, so the same slope explains less variance) or a province-identity effect (0.3106 of the headline has no counterpart to transfer). No mechanism experiment was run. | "The relationship between satellite features and development does not transfer across Indonesia's islands (clean held-out R² −0.2739 / −0.3043). Whether that is because built-up surface and night lights mean different things in different regions, or because Java's IDM range is compressed, or because the province-identity component of the signal cannot transfer, is not distinguished by this test." |

## 22. Issue list (Phases 9+10)

### Critical (0)

None. No reported headline number is wrong (every headline number reproduces
exactly under independent refit in Phases 3 and 5+6); no result is fabricated;
the test-based model selection of the original notebook is already fixed by
the Phase 3 corrected notebook; the new findings in this phase (geography
decomposition, ST bias, calibration, split sensitivity) qualify the paper's
interpretation, they do not falsify its numbers.

### Major (10)

| # | Issue | Evidence | Required action (Phase 12 / final paper) |
|---|---|---|---|
| D69-1 | **Headline is mostly geography, not embeddings.** Province-mean control R² 0.3106 (68% of headline); coordinates alone 0.2282; covariates alone 0.4479; embeddings add +0.0058 R² on top of covariates; full − no-lonlat +0.0125 [0.0046, 0.0208]. | §3, §21 O-1/O-2/O-6/O-7/O-15/O-16 | Report the decomposition beside every headline; retitle; do not claim the model learned to see development from space. |
| D69-2 | **Island failure + within-Java blindness.** Clean held-out island R² −0.2739 / −0.3043; within-Java test R² 0.0698 vs within-outer 0.4195 at identical MAE. | §4, §12.2, §21 O-13/O-14/O-18 | Bound the headline to within-distribution generalisation; cite the clean numbers. |
| D69-3 | **ST recall 0.18 with systematic over-prediction of the poorest villages.** Wilson CI [0.096, 0.303]; mean error +0.0992 on ST, +0.0624 on T; classifier predicts ST only 19 times. | §5, §12.2/§12.3, §15.2 | State the CI and the bias beside the per-class table; no targeting claim. |
| D69-4 | **Headline is split-sensitive; R² is composition-sensitive.** Second split R² 0.5218 (Δ +0.0681) at RMSE +0.0006; test-set IDM variance +16% on the second split. | §13, §14.2 | Carry the second-split number and RMSE beside the headline. |
| D69-5 | **"Best model" unqualified (M1 carried, sharpened).** R² gap CI includes zero (41.8% of resamples ≤ 0); val margin 0.0034 < seed spread 0.0064; macro-F1 selection inverts the winner. | §16, §21 O-3/O-9/O-10/O-11 | Qualify as best by the pre-stated validation rule among statistically tied models. |
| D69-6 | **90% gate unscoped (Phase 4 narrowing, carried).** Holds for the seven fixed configurations (R² upper bound 0.4714); no tuning, no transformer arm; structural ceiling is not below 0.90. | §17, §21 O-5 | Scope to "with these seven models as configured" everywhere; run the tuned-baseline arm (§19). |
| D69-7 | **No hyperparameter tuning for any model (M4 carried).** All settings fixed a priori. | Phase 5+6 §5.8; §17 | Disclose as a limitation; "best" means best of the seven fixed configurations only. |
| D69-8 | **Calibration missing and, where measured, off.** Regression slope 0.8849 / intercept 0.0880; decile gaps −0.024 / +0.023; classifier compresses toward middle bands (ST predicted 0.22% vs true 0.59%). | §15 | Report the calibration table; save predict_proba in the next run. |
| D69-9 | **Environmental dimension barely visible.** ikl R² 0.1660 vs ike 0.4165, iks 0.3866. | §6 | No environmental-monitoring claim; keep the Phase 4 ban. |
| D69-10 | **Single year, no temporal claim possible.** All labels/features 2024 (access_min 2015). | §7 | No "monitors/tracks/detects change" language. |

### Minor (10)

| # | Issue | Evidence |
|---|---|---|
| D69-11 | Test-set majority baseline is 0.3476, not the report's overall 0.3388 (m4); XGBoost beats the test majority by 0.1747, not 0.1835. | §21 O-3/O-12/O-17 |
| D69-12 | CV "± std" is the population std (ddof=0), convention unstated (P2-3/C-02); CV mean overstates test, test below the lowest fold (m6). | §21 O-4 |
| D69-13 | Demo is n=3, all from one regency (Aceh Selatan, 1101), first-3-test-rows convenience sample (C-12/m3); 1/3 correct. | §11 |
| D69-14 | Licence "CC BY 4.0" unverified (P2-1 carried); needs a live-browser check or a user ruling. | §21 O-8 |
| D69-15 | Title "Satellite-Embedding-Only" misdescribes the headline (Phase 4 narrowing). | §21 O-1/O-6/O-7 |
| D69-16 | Notebook island magnitudes (−0.1204 / −0.6971) reuse test villages (C-07/m10); clean held-out are −0.2739 / −0.3043. | §4, §21 O-13 |
| D69-17 | Thin polygons (n_px < 1,000): test MAE 0.0707 vs 0.0566 (n = 40 in test). Small-n direction, undisclosed (P2-8). | §11 |
| D69-18 | "Best classifier" is metric-conditional (M2/C-04, settled): accuracy headline (XGBoost 0.5223), LightGBM macro-F1 0.4536 beside it; state the conditional. | §16, §21 O-11 |
| D69-19 | Notebook CVs only the best models (m5); LightGBM's CV (Phase 5+6: R² 0.5189, accuracy 0.5275) ties/confirms XGBoost's. | §9 |
| D69-20 | access_min is a 2015 surface on 2024 labels (P2-9), disclosed in report §6 — keep the disclosure. | §7 |

### Info (3)

| # | Issue | Evidence |
|---|---|---|
| D69-21 | Overfit verdict: train−test R² gaps XGBoost 0.2905, LightGBM 0.3174, RandomForest 0.4982; no formal overfit rule exists in this notebook; val−test gaps are small (0.0376 R², 0.0131 accuracy) and are the stronger evidence the test numbers are not a split artefact. | §11, §18 |
| D69-22 | Positive findings to keep: the survey-ablation framing (trivial-route disclosure, not a result); the regency-grouped split design (correct and stricter than the IDM literature); the island-failure disclosure in §4.5/§6; the test-below-lowest-CV-fold disclosure; the demo's exact errors. | §9 |
| D69-23 | Carried open items (Phase 4, 11 items): Kaggle Code-tab live check + dataset first-publication date (highest priority); licence resolution P2-1; tuned-baseline / transformer arm; CIs, repeated seeds, island-stratified split (now partly measured here); report corrections; reference list from the §8 approved set; island-test/demo limit statements; no cross-study R² rankings; read the Al Azies full text; verify the 2025 Indonesia PMT satellite-features study before citing it. | §20 |

**Issue count (Phases 9+10 only): 0 critical, 10 major, 10 minor, 3 info — 23 total.**

---

# Evidence index

All files under `~/workspace/master-research-audit/working/69/` (originals untouched; nothing in the project folder was written):

| File | Contents |
|---|---|
| `phase9_10_domain_robustness.md` (this file) | Phases 9 + 10 report |
| `phase9_10_analysis.py` + `phase9_10_log.txt` | Error/calibration analysis from the Phase 5+6 stored predictions joined to the replayed test rows; ablation refits (XGBoost + LightGBM, seed 42); province-mean control; paired bootstrap (10,000 resamples); second-split refit (seed 123); runtime 170.9 s — full notebook NOT re-executed |
| `phase9_10_results.json` | Every number computed in this phase in machine-readable form (residuals, error by band/island/province/regency, calibration, confusion matrix, per-class Wilson CIs, ablation table, bootstrap gaps, second-split numbers + composition) |

---
*Phases 9+10 complete. Every number above was computed in this phase from the stored Phase 5+6 predictions joined to the replayed test rows, or from the light refits in `phase9_10_analysis.py`, or quoted from a verified phase document with its source named; the full notebook was not re-executed. The corrected benchmark is an honest first satellite-embedding benchmark on this exact IDM 2024 dataset and a measured partial signal — but its headline is mostly geography and covariates, not embeddings; it does not generalise across the Java/outer-island divide; it misses four in five of the most left-behind villages; and its R² moves by +0.0681 on a second split. Section 18 stays NOT VERIFIED.*
