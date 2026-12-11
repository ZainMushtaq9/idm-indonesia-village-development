# Phases 5 + 6 — Model & Technology Audit and Training & Validation Verification — Project 69: IDM Indonesia (Village Development Index 2024)

- **Project:** 69-idm-indonesia (cleaned 67,554 rows × 90 cols; regency-grouped split train 48,978 / val 9,932 / test 8,644; 0 regency overlap)
- **Auditor:** Phases 5+6 worker (subagent), 8 Dec 2026
- **Inputs read:** `audit_logs/audit_log_69.md`, `working/69/phase2_dataset_audit.md`, `working/69/phase3_code_audit.md`, `working/69/69-corrected.ipynb` (all 36 cells re-read), `working/69/reexec_corr/results_summary.csv` (the Phase 3 corrected run), `working/69/reexec_corr/69-corrected-run.ipynb` (executed outputs), and the staged `report.md` (used only as a comparison target, never as the source of a claimed number)
- **Environment:** `~/workspace/venv_nb/bin/python` — Python 3.12.3, NumPy 2.5.5, pandas 3.1.1, scikit-learn 1.9.1, LightGBM 4.7.0, XGBoost 3.4.1 (same environment as the Phase 3 re-execution). Hardware in this audit: shared vCPUs, no GPU.
- **Method:** the full notebook was **not** re-executed (Phase 3 already did it twice, 922.0 s and 749.3 s). Instead: (A) a light-retraining script (`phase5_6_refit.py`, 1,494.4 s) replayed cleaning + split from the raw CSV and refit **all 7 main models** (5 regression + 2 classification, seed 42, imputer fit on train only) plus the 5-fold GroupKFold CV for both XGBoost and LightGBM, the island test (notebook replay + a clean held-out variant), XGBoost seed sensitivity (seeds 42/7/123), and paired bootstrap CIs (10,000 resamples) on the saved test predictions (`phase5_6_predictions.npz`); (B) a small follow-up computation verified the corrected clean CSV (67,554 × 90, no `is_java`), the staged clean CSV (× 91), the `results_summary.csv` md5 (8176bc6e… in both the corrected run and the staged file), test-subset IDM statistics, and the macro-F1 seed spread. No project file was written and no original was modified.
- **Headline under audit (corrected run):** XGBoost test R² **0.4537** / RMSE 0.0711 / MAE 0.0567; status-classification accuracy **0.5223** / macro-F1 0.4458; CV R² **0.5189 ± 0.0494** (population std), accuracy CV **0.532 ± 0.0194**; island-held-out R² **−0.1204 / −0.6971**; 90% NOT reached.

## 0. What this phase verified, in one paragraph

The corrected model comparison is arithmetically honest and independently reproducible to the last printed digit: refits of all seven main models from the raw CSV reproduce the corrected run **exactly at 4 dp** (every refit-vs-CSV delta < 0.00006, i.e. pure 4-decimal rounding), the CV folds reproduce exactly, the island numbers replay exactly, and the demo reproduces exactly (errors 0.061 / 0.0032 / 0.0081; status 1/3 correct). But the headline ranking does **not** survive a statistical test: XGBoost beats LightGBM on test R² by **0.0005** with a paired-bootstrap 95% CI of **[−0.0044, +0.0054]** (41.8% of resamples ≤ 0), and on accuracy by **0.0061** with CI **[−0.0008, +0.0130]** (4.4% ≤ 0) — while LightGBM leads on macro-F1 by 0.0078 with CI [−0.0288, +0.0105]. The two top models are statistically indistinguishable on every test metric, and their CV means tie exactly (0.5189 vs 0.5189). "Best model" is therefore a selection-rule outcome, not a demonstrated superiority — the paper must say so (issue M1). The classifier headline is settled in §5.1 (C-04): **accuracy stays the headline metric, XGBoost stays the named classifier, with LightGBM's macro-F1 0.4536 stated beside it** — because neither lead is significant, macro-F1 is seed-unstable (range 0.0319 across three seeds, larger than the 0.0078 gap), and LightGBM's macro-F1 edge rests on **4 villages** in the rarest class (ST recall 13/51 vs 9/51). The island failure is real and survives a clean held-out re-test: training on train-only Java villages and evaluating on test-only outer-island villages gives R² **−0.2739**, and the reverse gives **−0.3043** — in both directions the model is worse than predicting the subset mean (RMSE 13–14% worse), and Java→outer accuracy (0.4057) is below the test-outer majority baseline (0.4375). The headline R² 0.4537 does not transfer across the Java / outer-island divide (issue M3).

---

# PHASE 5 — Model & Technology Audit

## 5.1 Is XGBoost justified as the kept model? — and the C-04 headline-metric decision

**Verdict: justified as the reported model under the project's stated selection rule (best by validation R² / validation accuracy) — but the win is not statistically established, and the paper must qualify it. The two top models are tied.**

Evidence (corrected run, test set, n = 8,644):

| Model | Val R² | Test R² | Test RMSE | Test MAE | CV R² ± std |
|---|---|---|---|---|---|
| **XGBoost — KEPT (regression)** | **0.4913** | **0.4537** | 0.0711 | 0.0567 | **0.5189 ± 0.0494** |
| LightGBM | 0.4879 | 0.4532 | 0.0712 | 0.0565 | 0.5189 ± 0.0465* |
| RandomForest | 0.4823 | 0.4493 | 0.0714 | 0.0570 | — |
| MLP | 0.3884 | 0.3685 | 0.0765 | 0.0610 | — |
| Ridge | 0.3474 | 0.3193 | 0.0794 | 0.0637 | — |

\* LightGBM CV is this phase's measurement (§5.3), not a notebook number — the notebook CVs only the best models. Folds [0.5110, 0.5338, 0.5996, 0.4668, 0.4831].

XGBoost leads LightGBM by 0.0034 on validation R² and 0.0005 on test R². Both margins are smaller than XGBoost's own seed spread (test R² across seeds 42/7/123: 0.4537 / 0.4561 / 0.4497, range 0.0064, sample sd 0.0032 — §5.7), and the paired bootstrap (§5.5) puts the test-R² difference CI at [−0.0044, +0.0054]. The CV means tie to 4 dp (0.5189 vs 0.5189). XGBoost also has the worse test MAE of the two (0.0567 vs 0.0565). There is no metric on which XGBoost clearly beats LightGBM; there is also no metric on which LightGBM clearly beats XGBoost. The selection is a coin-flip resolved by the pre-stated rule, and the rule was applied honestly (val, not test — §6.2 check 1). That is a legitimate way to pick a reported model, but the paper must not present the pick as evidence that XGBoost is the better model.

**C-04 DECISION — headline classifier metric: accuracy (XGBoost 0.5223), with macro-F1 reported beside it. LightGBM is NOT promoted to headline on macro-F1.**

| Model | Val accuracy | Test accuracy | Val macro-F1 | Test macro-F1 | CV accuracy ± std |
|---|---|---|---|---|---|
| **XGBoost — KEPT (classification)** | **0.5354** | **0.5223** | 0.4555 | 0.4458 | **0.532 ± 0.0194** |
| LightGBM | 0.5306 | 0.5162 | **0.4619** | **0.4536** | 0.5275 ± 0.0183* |

\* LightGBM CV accuracy is this phase's measurement (§5.3). Folds [0.5207, 0.5599, 0.5345, 0.5084, 0.5143].

Reasoning, in order:

1. **Neither lead is statistically significant.** Paired bootstrap on the test set (§5.5): accuracy difference (XGB − LGBM) +0.0061, 95% CI [−0.0008, +0.0130], 4.4% of resamples ≤ 0; macro-F1 difference −0.0077, 95% CI [−0.0288, +0.0105], 22.9% of resamples ≥ 0. Switching the headline to macro-F1 would replace one non-significant lead with another. The data cannot adjudicate between the two metrics, so the decision falls back to the project's pre-stated rule — and that rule is accuracy (val accuracy, cell 30), applied symmetrically with R² on the regression side.
2. **Macro-F1 is the less stable metric here.** XGBoost's own test macro-F1 across seeds 42/7/123 is 0.4458 / 0.4777 / 0.4545 — range 0.0319, sample sd 0.0165 — more than 4× the XGB–LGBM gap (0.0078). Accuracy across the same seeds is 0.5223 / 0.5219 / 0.5213 (range 0.0010, sd 0.0005). A headline that flips on a seed change is not a headline; accuracy is the stabler of the two.
3. **LightGBM's macro-F1 edge is 4 villages.** The per-class test F1s (§5.2) show the edge comes almost entirely from the rarest class: SANGAT TERTINGGAL F1 0.3377 (LightGBM) vs 0.2571 (XGBoost), i.e. recall 13/51 vs 9/51 — a 4-village difference on n = 51. Every other class is within 0.03 of F1 between the models. A 4-village difference in the smallest class does not support a "better classifier" headline.
4. **Accuracy is the metric the report already leads with for the 90% gate** ("90 pct accuracy reached: False"), and the classification task's own framing in the notebook is accuracy-first. Consistency argues for keeping it.

**Required wording (Phase 12):** headline the classifier as "XGBoost, test accuracy 0.5223 (macro-F1 0.4458); LightGBM is statistically indistinguishable — test accuracy 0.5162, macro-F1 0.4536 — and leads on macro-F1 by 0.0078, a difference that is not significant and rests on 4 villages in the rarest class." If a future version of the paper prioritises class balance over overall accuracy, LightGBM is the pick under that rule — state the conditional, do not silently swap the headline. The corrected notebook correctly keeps accuracy as the selection metric; no code change is needed for C-04. **C-04 is SETTLED by this decision.**

The absolute level is the honest negative result and must stay attached to the win: test R² 0.4537 against the 0.90 target, with the bootstrap 95% CI [0.4352, 0.4714] — the upper bound is 0.43 below the target. No model reaches 0.90 on test, validation or CV, at any seed tried. The train−test gaps are large for every tree model (XGBoost 0.7442 → 0.4537, gap 0.2905; LightGBM 0.7706 → 0.4532, gap 0.3174; RandomForest 0.9475 → 0.4493, gap 0.4982), so all three are heavily overfit in the train-vs-test sense while still underfitting the target in absolute terms.

## 5.2 Model comparison table

Performance is the **Phase 3 corrected run**, reproduced exactly by this phase's independent refits (§5.3). CV is the notebook's 5-fold GroupKFold on train only (§6.3), except where marked as this phase's measurement. Ranks are by the notebook's selection metrics (val R² / val accuracy); significance is assessed in §5.5, not in this table.

| Model | Reason for selection | Performance (test) | Limitations | Final decision |
|---|---|---|---|---|
| **XGBoost (150 trees, depth 6, LR 0.1) — KEPT, regression** | Best val R² (0.4913) and best test R² (0.4537); best CV R² (0.5189 ± 0.0494) | **R² 0.4537 / RMSE 0.0711 / MAE 0.0567**; bootstrap CI [0.4352, 0.4714] | Lead over LightGBM is 0.0005 on test R², CI includes 0 (M1); train−test gap 0.2905; test MAE worse than LightGBM's; no tuning (M4) | **KEEP as the reported regression model, qualified as "best by the pre-stated validation rule among statistically tied models".** State the LightGBM tie beside it. |
| **XGBoost (150 trees, depth 6) — KEPT, classification** | Best val accuracy (0.5354) and best test accuracy (0.5223) | **Accuracy 0.5223 / macro-F1 0.4458**; CV 0.532 ± 0.0194; bootstrap acc CI [0.5118, 0.5329] | Macro-F1 below LightGBM's (0.4536); accuracy lead CI includes 0 (M2); rarest-class recall 0.1765 (9/51); train accuracy 0.7532 vs test 0.5223 (gap 0.2309) | **KEEP as the reported classifier under the accuracy rule (C-04 decision, §5.1).** Report LightGBM's macro-F1 beside it. |
| LightGBM (150 trees, 63 leaves, LR 0.1) — regression + classification | Canonical gradient-boosting baseline; the ablation / multi-task workhorse (cells 31, 34) | R² 0.4532 / RMSE 0.0712 / MAE **0.0565** (best MAE); accuracy 0.5162 / macro-F1 **0.4536** (best); CV R² 0.5189 ± 0.0465, CV acc 0.5275 ± 0.0183 (this phase) | Statistically tied with XGBoost on every test metric; train R² 0.7706 (gap 0.3174); train accuracy 0.8676 vs test 0.5162 — the most overfit classifier on train | **KEEP as co-equal alternate, not dropped.** The paper must present it as tied-first, not as runner-up. Retain for ablations/multi-task. |
| RandomForest (100 trees, min_samples_leaf 2) | Canonical bagging baseline | R² 0.4493 / RMSE 0.0714 / MAE 0.0570; val R² 0.4823 | Train R² **0.9475** vs test 0.4493 — gap 0.4982, the worst overfit of any model; no metric advantage anywhere | **DROP as a headline candidate.** Retain in the comparison table as the overfitting counterfactual (§5.4). |
| MLP (128, 64; early stopping; StandardScaler) | The only neural model; tests whether a non-tree model helps | R² 0.3685 / RMSE 0.0765 / MAE 0.0610; val R² 0.3884 | Clearly worst of the non-linear models (0.085 below XGBoost on test R²); early-stopping split is random, not regency-grouped (C-05); 200-iteration cap | **DROP.** Retain as evidence that the MLP adds nothing at this budget. |
| Ridge (alpha 1.0; StandardScaler) | The linear floor | R² 0.3193 / RMSE 0.0794 / MAE 0.0637; val R² 0.3474 | Worst model tried; linear in 77 features cannot capture the signal | **RETAIN as the linear baseline.** Only model with a small train−test gap (0.4344 → 0.3193), i.e. the least overfit — and still the worst. |
| Ablation (LightGBM): embeddings-only / +covariates / survey sub-indices | Tests what the features contribute | Test R² 0.3652 / 0.4532 / **0.9996**; test accuracy 0.482 / 0.5162 / **0.9961** | The survey route is the labels' own sub-indices — near-deterministic by construction, not a model result | **RETAIN as analysis, never as results.** The survey arm is the disclosure that the trivial route exists; it must stay labelled as such. |
| Multi-task (LightGBM): iks / ike / ikl | Sub-index predictability | Test R² 0.3866 / 0.4165 / **0.1660** | ikl is barely predictable (0.1660) — the environmental sub-index is the weak link | **RETAIN as analysis.** |

**Per-class test performance (this phase's refit; XGBoost values match the corrected run's cell-30 report exactly):**

| Class (support) | XGBoost P / R / F1 | LightGBM P / R / F1 |
|---|---|---|
| SANGAT TERTINGGAL (51) | 0.47 / 0.18 / **0.26** | 0.50 / 0.25 / **0.34** |
| TERTINGGAL (413) | 0.41 / 0.36 / **0.39** | 0.38 / 0.34 / **0.36** |
| BERKEMBANG (3,005) | 0.60 / 0.63 / **0.62** | 0.60 / 0.61 / **0.61** |
| MAJU (2,752) | 0.41 / 0.46 / **0.43** | 0.41 / 0.46 / **0.43** |
| MANDIRI (2,423) | 0.59 / 0.50 / **0.54** | 0.58 / 0.50 / **0.54** |
| Macro avg | 0.50 / 0.42 / **0.45** | 0.49 / 0.43 / **0.45** |

Both classifiers fail the same way: the two rarest classes are the worst predicted (F1 0.26–0.39), and the confusion is concentrated between adjacent bands (BERKEMBANG/MAJU/MANDIRI), which is expected given that status is a near-deterministic banding of the IDM score itself (Phase 2 §6: 1 exception in 67,555). The classifier is, in effect, re-deriving the banding from noisy features — which is why its accuracy (0.52) is only modestly above the test-set majority baseline (0.3476, §5.4).

## 5.3 Independent refit of all 7 main models (script A)

Cleaning and split were replayed from the raw CSV (4 rows dropped; 67,554 clean; split 48,978 / 9,932 / 8,644; 293/63/63 regencies; overlaps 0/0/0; imputer train median access_min 26.197). **All seven models reproduce the Phase 3 corrected run exactly at 4 dp** — every refit-vs-CSV delta is < 0.00006, i.e. pure 4-decimal rounding:

| Model | Corrected run test metric | Refit (unrounded) | Delta |
|---|---|---|---|
| XGBoost reg R² / RMSE / MAE | 0.4537 / 0.0711 / 0.0567 | 0.453705 / 0.071118 / 0.056670 | < 0.00005 |
| LightGBM reg R² / RMSE / MAE | 0.4532 / 0.0712 / 0.0565 | 0.453157 / 0.071154 / 0.056474 | < 0.00005 |
| RandomForest reg R² | 0.4493 | 0.449261 | 0.00004 |
| MLP reg R² | 0.3685 | 0.368545 | 0.00005 |
| Ridge reg R² | 0.3193 | 0.319336 | 0.00004 |
| XGBoost cls accuracy / macro-F1 | 0.5223 / 0.4458 | 0.522328 / 0.445843 | < 0.00005 |
| LightGBM cls accuracy / macro-F1 | 0.5162 / 0.4536 | 0.516196 / 0.453622 | < 0.00005 |

Train and validation metrics reproduce to the same tolerance (full tables in `phase5_6_refit_results.json`). The 5-fold GroupKFold CV refit for XGBoost reproduces the corrected run's folds exactly ([0.5138, 0.5324, 0.6053, 0.4770, 0.4661] regression; [0.5217, 0.5673, 0.5373, 0.5210, 0.5125] classification). The LightGBM CV, which the notebook does not run, was measured here for the first time: regression mean 0.5189 (identical to XGBoost's 0.5189), classification mean 0.5275 vs XGBoost's 0.5320 — the CV confirms the tie. Per-query test predictions for both top models are saved (`phase5_6_predictions.npz`) and are the basis for the bootstrap in §5.5. The ablation, multi-task and island analyses were not refit as full model runs except the island test (§5.6); they rest on the Phase 3 corrected run, which reproduced them exactly — recorded as a scope limit, not a gap in the corrected run's evidence (§6.2, check 7).

## 5.4 Baselines — is the majority baseline fair? Is the survey ablation fair?

**Majority baseline: fair as a floor, with one correction.** The report's majority baseline (0.3388) is the *overall* clean-set share of BERKEMBANG. On the **test set** the majority class is also BERKEMBANG but its share is **0.3476** (3,005/8,644), because the grouped split is not stratified (Phase 2, P2-7: Java is 28.3% of test vs 33.2% overall). XGBoost's test accuracy 0.5223 therefore beats the test-set majority by **0.1747**, not 0.1835. Small correction (issue m4), but the test-set baseline is the one that belongs beside a test-set accuracy. The regression analogue is exact: a mean predictor scores R² = 0.0000 by definition, so XGBoost's 0.4537 is 0.4537 above the floor — and the island test shows the model can fall *below* that floor out-of-region (§5.6).

**Survey ablation: fair as a disclosure, and it is the most important number in the notebook after the headline.** Using the three sub-indices (iks/ike/ikl) as features gives test R² 0.9996 and accuracy 0.9961 — because IDM is the mean of the sub-indices to 6.7e-05 (Phase 2 §1) and status is a banding of IDM. The notebook presents this as an ablation that *exposes* the trivial route, not as a model result, and the main models never see the sub-indices (FEATURES = 64 ae_A* + 13 covariates = 77; verified from cell 23). That framing is honest and must be preserved: any future work that lets the sub-indices into the feature set would be reporting a tautology, not a model. The ablation's other arm is genuinely informative: embeddings alone give R² 0.3652 / accuracy 0.482, and adding the 13 covariates lifts that to 0.4532 / 0.5162 — the covariates add +0.0880 R² and +0.034 accuracy, so roughly a fifth of the headline skill comes from the covariates, not the AlphaEarth embeddings.

**Feature importance (corrected run, cell 34):** built_m2 0.2985, ntl_mean 0.0949, lon 0.0662, lat 0.0428 — the top two embedding dims (ae_A60 0.0195, ae_A55 0.0146) sit well below the top covariates. Coordinates are the 3rd/4th most important features, which is exactly the signal that fails in the island test (§5.6): part of the model's skill is memorising *where* developed villages are. The report discloses this (§4.6); this phase quantifies the consequence.

## 5.5 Is XGBoost's win real? (paired bootstrap on test predictions)

Per-row test predictions from the seed-42 refits (n = 8,644); percentile bootstrap, 10,000 resamples, seed 42, resampling test rows (paired — the same resample index is applied to both models, so the difference CIs are paired).

| Quantity | Point estimate | 95% CI | Reading |
|---|---|---|---|
| XGBoost test R² | **0.4537** | **[0.4352, 0.4714]** | SE ≈ 0.0092 |
| LightGBM test R² | 0.4532 | [0.4347, 0.4710] | CIs overlap almost entirely |
| XGBoost − LightGBM, test R² | **+0.0005** | **[−0.0044, +0.0054]** | **41.8% of resamples ≤ 0 — not significant** |
| XGBoost test accuracy | **0.5223** | **[0.5118, 0.5329]** | SE ≈ 0.0054 |
| LightGBM test accuracy | 0.5162 | [0.5057, 0.5267] | CIs overlap |
| XGBoost − LightGBM, accuracy | **+0.0061** | **[−0.0008, +0.0130]** | **4.4% of resamples ≤ 0 — not significant at 95%** |
| XGBoost test macro-F1 | 0.4458 | [0.4163, 0.4750] | Wide CI — macro-F1 is noisy (n=51 rarest class) |
| LightGBM test macro-F1 | 0.4536 | [0.4231, 0.4827] | CIs overlap |
| XGBoost − LightGBM, macro-F1 | **−0.0077** | **[−0.0288, +0.0105]** | **22.9% of resamples ≥ 0 — not significant** |
| XGBoost test RMSE | 0.0711 | — | — |
| Val margins (selection) | R² +0.0034; accuracy +0.0048 | — | Both smaller than the seed spread (§5.7) |

**Reading:** the win is not real in the statistical sense — it is a selection-rule outcome on two models whose test performance is indistinguishable. This is not a small-test-set artefact that more data would obviously fix: with n = 8,644 the CIs are already tight (±0.018 on R², ±0.011 on accuracy), and the point gaps (0.0005, 0.0061) are an order of magnitude smaller than the CI widths. The ranking could flip on a different seed (and does, on macro-F1 — §5.7). What the CIs *do* establish firmly is the absolute level: XGBoost's R² upper bound (0.4714) is still 0.43 below the 0.90 target, and its accuracy upper bound (0.5329) is 0.37 below 0.90. The negative result is robust; the ranking is not.

## 5.6 Ablations and sensitivity (new measurements in this phase)

**Island transfer — the notebook replay and a clean held-out variant.** The notebook's island test (cell 33) fits on *all* Java villages and evaluates on *all* outer-island villages (and vice versa), so it reuses test-set villages in both fit and evaluation (Phase 3, C-07). This phase replayed it exactly **and** ran a clean variant: fit on train-only Java (17,411 villages) / train-only outer (31,567), evaluate on test-only outer (6,194) / test-only Java (2,450).

| Direction | Notebook (reuses test villages) | Clean held-out (train-only fit, test-only eval) | Subset-mean RMSE | Model RMSE (clean) |
|---|---|---|---|---|
| Java → outer, R² | −0.1204 (RMSE 0.1114, acc 0.3951) | **−0.2739** (RMSE 0.1059, MAE 0.0841, acc 0.4057) | 0.0938 | 0.1059 (+13%) |
| Outer → Java, R² | −0.6971 (RMSE 0.1031, acc 0.4167) | **−0.3043** (RMSE 0.0831, MAE 0.0662, acc 0.5359) | 0.0728 | 0.0831 (+14%) |

Both versions agree on the verdict — the transfer **fails** — but the magnitudes differ, so the notebook's −0.1204 / −0.6971 must not be quoted as held-out estimates (issue m10). The clean numbers are the ones to cite for generalisation: in both directions the model is *worse than predicting the subset mean* (negative R², RMSE 13–14% above the mean predictor's), and Java→outer accuracy (0.4057) is below the test-outer majority baseline (0.4375). Only outer→Java accuracy (0.5359) clears its majority baseline (0.5118), and only barely.

**Same-side controls (clean held-out, new):** train-Java → test-Java R² **0.0392**; train-outer → test-outer R² **0.4178**. The model transfers within the outer islands almost as well as on the full test set (0.4537), but barely at all within Java. The reason is variance, not just geography: test-Java IDM has mean 0.8011 and variance 0.0053, vs test-outer mean 0.7166 and variance 0.0088 — Java villages are more uniformly developed, so there is less IDM variance for any model to explain, and R² (a variance-relative metric) collapses. The headline R² 0.4537 is therefore, in large part, an outer-island result (6,194 of 8,644 test villages, and the higher-variance ones). The paper should say that the model explains outer-island variation and essentially does not explain within-Java variation (issue m7).

**What the island failure actually shows.** It is a geographic generalisation failure, not a coding error and not a small-sample artefact: the clean variant uses 17,411 / 31,567 training villages and 2,450 / 6,194 test villages, and still fails in both directions. The mechanism is visible in the feature importances (§5.4): lon/lat are top-4 features, so the model leans on coordinates — i.e. on memorising *which provinces are developed* — and that memorised geography does not transfer across the Java/outer-island divide. The failure does not undermine the headline R² 0.4537 as a *within-distribution* number (the grouped split is honest and the test set is genuinely held out), but it does bound what the headline means: the model generalises across regencies *within* the same broad geography, not across Indonesia's core geographic divide. Any deployment claim must carry that bound.

## 5.7 Seed stability (new measurements)

XGBoost, same protocol, seeds 42 / 7 / 123 (seed changes the subsampling and column sampling; the split is fixed):

| Seed | Val R² | Test R² | Test RMSE | Val accuracy | Test accuracy | Test macro-F1 |
|---|---|---|---|---|---|---|
| 42 (published) | 0.4913 | 0.4537 | 0.0711 | 0.5354 | 0.5223 | 0.4458 |
| 7 | 0.4944 | 0.4561 | 0.0710 | 0.5329 | 0.5219 | **0.4777** |
| 123 | 0.4902 | 0.4497 | 0.0714 | 0.5338 | 0.5213 | 0.4545 |
| Mean ± sample sd | 0.4920 ± 0.0022 | **0.4532 ± 0.0032** | — | 0.5340 ± 0.0013 | **0.5218 ± 0.0005** | **0.4593 ± 0.0165** |

Seed noise is small for R² (range 0.0064) and negligible for accuracy (range 0.0010), and the published seed 42 sits in the middle of the R² range — the headline is not a lucky-seed pick. Two seed findings matter: (1) the val-R² margin that selects XGBoost over LightGBM (0.0034) is *smaller* than the seed range (0.0064), so the selection itself is seed-fragile — a different seed could select LightGBM; (2) macro-F1 is seed-unstable (range 0.0319, sd 0.0165) — at seed 7, XGBoost's macro-F1 (0.4777) exceeds LightGBM's seed-42 macro-F1 (0.4536), which reverses the C-04 comparison entirely. Both findings feed the C-04 decision (§5.1): accuracy is the stabler headline metric, and the "best classifier" label is a rule outcome. Seed stability for LightGBM, RandomForest, MLP and Ridge was **not** run (no ranking involving them is close enough for seed noise to matter — the smallest gap to XGBoost among them is 0.0044 on test R² for RandomForest, and the gaps to MLP/Ridge are 0.085/0.134). That is recorded as not done, with the reason, not as an assumption.

## 5.8 Missing experiments (recorded, not run)

| Missing experiment | Why it matters | Status |
|---|---|---|
| Hyperparameter search for any model (n_estimators, depth/leaves, LR, reg_lambda) | All 7 models use fixed settings; "best model" means best at these settings only | **Not run.** No tuning protocol exists in the project; tuning here would need a validation-based protocol and a compute budget the audit does not own (a full notebook run is ~750 s). The seed/dim-adjacent evidence (§5.7) is the only tuning-adjacent evidence. |
| A model without lon/lat features | Coordinates carry top-4 importance and are the suspected mechanism of the island failure; dropping them tests how much headline skill is geography memorisation | **Not run.** The notebook never fits a no-coordinate arm; building it would be new analysis, not an audit — but it is the single most informative follow-up (Phase 10/12). |
| A stratified or island-aware split | The grouped split is not stratified (Java 28.3% of test vs 33.2% overall); an island-stratified split would test whether the headline is split-composition sensitive | **Not run.** Would change the split the whole project is built on; recorded as a design note (P2-7). |
| Class-weighted / resampled classifier | The rarest class (ST, n=51 in test) has recall 0.18–0.25; a balanced classifier could lift macro-F1 at some accuracy cost | **Not run.** No such arm exists in the notebook; the C-04 decision (§5.1) is conditional on the unweighted models as built. |
| RotatE/GNN-style external validation on another country's village index | Single dataset, single split; no generalisation beyond IDM 2024 is demonstrated | **Not run / not possible.** No comparable labelled village-index dataset is on disk. |
| SHAP/fig07 regeneration check | fig07 is non-deterministic by design (beeswarm jitter, C-11) | **Not re-run in this phase.** Phase 3 documented three runs / three md5s with unchanged ordering and ranges; the figure must be regenerated from the final run in Phase 12, not copied across runs. |

---

# PHASE 6 — Training & Validation Verification

## 6.1 The procedure as built (corrected notebook cells 22–35)

1. **Cleaning (cells 16, 22):** drop rows missing labels (3) or all 64 embeddings (1) → 67,554 rows (99.9941%); clean file saved **without** the derived `is_java` column (90 columns) in the corrected notebook.
2. **Split (cell 23):** `GroupShuffleSplit(test_size=0.15, random_state=42)` on `kode_kab` → test 8,644 rows / 63 regencies; then `GroupShuffleSplit(test_size=0.1765, random_state=42)` on the remainder → train 48,978 / 293, val 9,932 / 63. Overlaps 0/0/0.
3. **Imputation (cell 23):** `SimpleImputer(strategy="median")` fit on train only (train median access_min 26.197 min), applied to val/test. No other scaling except inside the MLP/Ridge pipelines (fit on train only by construction).
4. **Training (cells 24–29):** five regressors + two classifiers, all fixed hyperparameters, all `random_state=42`, fit on train only. No early stopping on validation except the MLP's internal random 10% split (C-05).
5. **Model selection (cells 28, 30 — corrected):** `best_reg_name = reg_table.sort_values("val_R2", ...)` → XGBoost, val R² 0.4913; `best_cls_name = cls_table.sort_values("val_accuracy", ...)` → XGBoost, val accuracy 0.5354. Prints state "best regression model by val R2" / "best classifier by val accuracy".
6. **CV (cell 32):** 5-fold `GroupKFold` on the **train portion only**, `clone(best_reg_model)` / `clone(best_cls_model)`; folds [0.5138, 0.5324, 0.6053, 0.4770, 0.4661] (R²) and [0.5217, 0.5673, 0.5373, 0.5210, 0.5125] (accuracy); std printed as "population, ddof=0".
7. **Island test (cell 33):** fits on all Java / all outer-island villages, evaluates on the other side (reuses test villages — C-07).
8. **Multi-task + explainability (cell 34):** LightGBM per sub-index; gain importance + SHAP on 1,000 test rows (`RandomState(42)` sample).
9. **Demo + CSV writer (cell 35):** first 3 test rows; writes `results_summary.csv` (13 rows).
10. **Seeds:** 42 (split, all models, SHAP sample); no other seeds anywhere in the notebook. Deterministic in practice: Phase 3's two re-executions reproduced every number to 4 dp, and this phase's refits reproduce all seven models to < 0.00006.

## 6.2 The 8 checks — strictly verified

| # | Check | Verdict | Evidence |
|---|---|---|---|
| 1 | Test never used for tuning | **PASS (corrected notebook)** | Cell 28 selects by `val_R2` only; cell 30 by `val_accuracy` only — verified by reading the corrected notebook source (not by trusting the prints). Early stopping exists only inside the MLP on a train-only split. No other test use for tuning exists. The *original* notebook FAILED this check (Phase 3, C-01: selection by test R² / test accuracy) — that failure is already recorded in Phase 3 and is fixed here, not re-litigated. Mitigating fact, measured in Phase 3 and confirmed here: test-based selection picked the same winners, so the fix changes no number. The 90% gate is evaluated on test, but it is a pass/fail report on a pre-stated target, not tuning. |
| 2 | Split integrity (regency grouping, 0 overlap) | **PASS** | Replayed exactly from the raw CSV in this phase: train 48,978 / 293 regencies, val 9,932 / 63, test 8,644 / 63; overlaps train–test 0, train–val 0, val–test 0. The two-step construction (0.15 then 0.1765) is unusual but deterministic and disclosed. |
| 3 | Leakage (fit-on-train-only; target-derived features) | **qualified PASS** | Imputer fit on train only (median 26.197, replayed); MLP/Ridge scalers live inside pipelines fit on `X_tr` only; AlphaEarth embeddings are precomputed inputs, never fit; FEATURES = 64 ae_A* + 13 covariates = 77 — the sub-indices (iks/ike/ikl), IDM and status never enter any main-model feature set (they appear only in the survey ablation, cell 31, and as multi-task targets, cell 34). Qualification: the MLP's early-stopping 10% split is random, not regency-grouped (C-05) — it draws from training rows only, so there is no leakage across the grouped split, but the early-stopping signal is not group-aware. |
| 4 | CV honesty (train-only folds, ddof convention, CV vs test) | **qualified PASS** | 5-fold GroupKFold on train only, refit exactly in this phase (folds identical); groups are regencies; the "± std" is the population std (ddof=0), now labelled in the corrected notebook — recomputed from the folds: regression pop 0.0494 / sample 0.0553, classification pop 0.0194 / sample 0.0217, matching the reported values. The test R² (0.4537) sits below the lowest CV fold (0.4661), which the report discloses honestly (§6). Qualifications: (a) the notebook CVs only the best models, not all models — LightGBM's CV (measured here, §5.3) ties XGBoost's, so the CV does not discriminate the top two; (b) CV folds train on ~39k rows vs the main model's 49k, so CV is a procedure check, not a second test estimate. |
| 5 | Metric correctness (independent recomputation) | **PASS** | Every metric in `results_summary.csv` recomputed from this phase's own refit predictions: all 7 models × train/val/test × R²/RMSE/MAE/accuracy/macro-F1 agree to < 0.00006 (pure 4-dp rounding). The XGBoost per-class report (cell 30) reproduces exactly (ST 0.47/0.18/0.26/51; T 0.41/0.36/0.39/413; B 0.60/0.63/0.62/3005; MAJU 0.41/0.46/0.43/2752; MANDIRI 0.59/0.50/0.54/2423); the LightGBM per-class report is computed here for the first time (§5.2). Metric definitions are standard sklearn (R², RMSE, MAE, accuracy, macro-F1); no custom metric code exists to be wrong. |
| 6 | Headline reproducibility (independent refit deltas) | **PASS** | Independent refits reproduce the corrected run exactly at 4 dp for all 7 models (§5.3); CV folds exact; island replay exact (−0.1204 / −0.6971, acc 0.3951 / 0.4167); demo exact (§6.5); `results_summary.csv` md5 8176bc6e… is identical in the corrected run and the staged file; corrected clean CSV verified 67,554 × 90 with no `is_java` (staged file is × 91). |
| 7 | Robustness (seed sensitivity, bootstrap CIs) | **PARTIAL** | Seed sensitivity and bootstrap CIs were run in this phase and are sound — but they show the headline *ranking* is not robust: the XGBoost–LightGBM test gaps are non-significant on all three metrics (§5.5), the val-selection margin (0.0034) is smaller than the seed spread (0.0064), and macro-F1 is seed-unstable (range 0.0319, §5.7). The headline *numbers* are robust (seed 42 is mid-range; bootstrap CIs are tight); the *winner claim* is not. The partial verdict is about the claim, not the arithmetic. |
| 8 | Demo / final-cell correctness | **qualified PASS** | Demo refit reproduces the corrected run exactly: sample 1 (1101012001, ACEH) true 0.7444 / pred 0.6834 / err 0.061, MAJU → BERKEMBANG, incorrect; sample 2 (1101012002) true 0.6098 / pred 0.6130 / err 0.0032, BERKEMBANG → BERKEMBANG, correct; sample 3 (1101012003, the name-missing village) true 0.6176 / pred 0.6095 / err 0.0081, BERKEMBANG → TERTINGGAL, incorrect — 1/3 correct, verdicts as printed. Qualification: the demo is the first 3 test rows, all from one held-out regency (Aceh Selatan, 1101) — a convenience sample, not a random sample (C-12); it must be labelled as such and never quoted as evidence. The cell-35 "best honest … kept" prints report test maxima, which is reporting, not selection. |

**Check tally: 4 PASS (1, 2, 5, 6), 3 qualified PASS (3, 4, 8), 1 PARTIAL (7), 0 FAIL.**

## 6.3 Recomputed headline numbers + confidence intervals

All from the corrected run's CSV, the executed corrected notebook, and this phase's refits. Paired bootstrap: 10,000 resamples of the 8,644 test rows (seed 42), from `phase5_6_predictions.npz`. CV stds are population (ddof=0) unless stated.

| Quantity | Point estimate | 95% interval | Method |
|---|---|---|---|
| XGBoost test R² (n=8,644) | **0.4537** | **[0.4352, 0.4714]** | Paired bootstrap |
| LightGBM test R² | 0.4532 | [0.4347, 0.4710] | Paired bootstrap |
| XGBoost − LightGBM, test R² | +0.0005 | [−0.0044, +0.0054] | Paired bootstrap; 41.8% ≤ 0 |
| XGBoost test RMSE / MAE | 0.0711 / 0.0567 | — | Recomputed from refit predictions |
| XGBoost test accuracy | **0.5223** | **[0.5118, 0.5329]** | Paired bootstrap |
| LightGBM test accuracy | 0.5162 | [0.5057, 0.5267] | Paired bootstrap |
| XGBoost − LightGBM, accuracy | +0.0061 | [−0.0008, +0.0130] | Paired bootstrap; 4.4% ≤ 0 |
| XGBoost test macro-F1 | 0.4458 | [0.4163, 0.4750] | Paired bootstrap |
| LightGBM test macro-F1 | 0.4536 | [0.4231, 0.4827] | Paired bootstrap |
| XGBoost − LightGBM, macro-F1 | −0.0077 | [−0.0288, +0.0105] | Paired bootstrap; 22.9% ≥ 0 |
| XGBoost CV R² | **0.5189 ± 0.0494** (pop) | folds [0.5138, 0.5324, 0.6053, 0.4770, 0.4661] | 5-fold GroupKFold, train only; sample std 0.0553 |
| XGBoost CV accuracy | **0.532 ± 0.0194** (pop) | folds [0.5217, 0.5673, 0.5373, 0.5210, 0.5125] | Same; sample std 0.0217 |
| LightGBM CV R² (this phase) | 0.5189 ± 0.0465 (pop) | folds [0.5110, 0.5338, 0.5996, 0.4668, 0.4831] | Same protocol |
| Test-set majority accuracy | 0.3476 (BERKEMBANG 3,005/8,644) | — | Test set (report's 0.3388 is the overall share) |
| Mean-predictor test R² | 0.0000 | — | By definition |
| XGBoost test R², seeds 42/7/123 | 0.4537 / 0.4561 / 0.4497 | mean 0.4532 ± 0.0032 (sample sd) | §5.7 |
| XGBoost test accuracy, seeds 42/7/123 | 0.5223 / 0.5219 / 0.5213 | mean 0.5218 ± 0.0005 (sample sd) | §5.7 |

**The 90% gate (confirmed failed):** best test R² 0.4537 (XGBoost); best val R² 0.4944 (seed 7); best CV mean 0.5189; best seed-refit test R² 0.4561 (seed 7). The bootstrap 95% upper bound for XGBoost test R² is 0.4714 — still 0.43 below 0.90. Best test accuracy 0.5223 (upper bound 0.5329). No model reaches 0.90 on test, validation or CV, at any seed tried. The target was not honestly reachable with these models on this data, exactly as the corrected notebook's cell-35 prints state.

## 6.4 Island generalisation — what the failure does and does not undermine

- **It does not undermine the headline as a within-distribution number.** The main models are fit on train only, the test set is genuinely held out by regency, and the headline reproduces exactly under independent refit. The 0.4537 is a real measurement of within-distribution skill.
- **It does bound what the headline means.** The clean held-out island test (§5.6) fails in both directions with negative R² — worse than a mean predictor — and the same-side controls show the model explains outer-island variation (R² 0.4178) but essentially no within-Java variation (R² 0.0392). The headline is therefore a statement about villages drawn from the same broad geography as the training regencies, not about Indonesian villages in general.
- **The mechanism is identified, not just asserted:** lon/lat are the 3rd/4th most important features (gain 0.0662 / 0.0428), so coordinate-based geography memorisation is a measured contributor to the headline, and it is exactly the signal that cannot transfer across the divide. A no-coordinate ablation (§5.8) is the follow-up that would quantify how much of the 0.4537 is geography.
- **The notebook's island magnitudes (−0.1204 / −0.6971) are not held-out estimates** (they reuse test villages in fit and evaluation, C-07); the clean held-out magnitudes are −0.2739 / −0.3043. Both agree the transfer fails; the paper should cite the clean numbers for any generalisation claim and keep the notebook numbers labelled as the transfer experiment as built.

## 6.5 Demo, overfit verdict, per-class notes

**Demo (cell 35, corrected run — verified by refit, §6.2 check 8):** 1/3 correct; errors 0.061 / 0.0032 / 0.0081. The demo is n=3 from a single regency and must never be quoted as evidence (issue m3). Note sample 3 is the name-missing village (kode_desa 1101012003) — the model still predicts for it (its features are complete; only the name is missing), and it gets the status wrong by two bands (BERKEMBANG → TERTINGGAL) on a small IDM error (0.0081), which illustrates how a small regression error can cross a status boundary near 0.5990.

**Overfit verdict:** no formal overfit rule exists in this notebook (unlike Project 68's 0.15-gap rule), so this phase states the gaps plainly instead of applying one: train−test R² gaps are XGBoost 0.2905, LightGBM 0.3174, RandomForest 0.4982, MLP 0.3350, Ridge 0.1150; train−test accuracy gaps are XGBoost 0.2309, LightGBM 0.3514. Every tree model memorises training villages heavily; Ridge memorises least and scores worst. The val−test gaps are small (XGBoost R² 0.0376, accuracy 0.0131), which is the stronger evidence that the test numbers are not a split artefact — val and test agree, and the CV ranking matches the test ranking (XGBoost ≥ LightGBM on both, tied on CV mean).

**Subgroup note for Phase 10:** per-class test metrics for SANGAT TERTINGGAL rest on n=51 (recall CIs are wide: XGBoost recall 0.1765 has a Wilson 95% CI of roughly [0.09, 0.31]); no per-class claim about the rarest class should be made without that n attached.

## 6.6 Overfitting / underfitting / generalisation verdict

- **XGBoost is overfit by train−test gap and underfit in absolute terms — both at once.** Train R² 0.7442 vs test 0.4537 (gap 0.2905) says it memorises training villages; test R² 0.4537 against a 0.90 target says it has not learned transferable village-development structure at a useful level. The two statements are compatible: the model fits the training regencies' villages and transfers only partially to held-out regencies, and not at all across the island divide.
- **The runners-up are more overfit, not less.** LightGBM and RandomForest drive training R² higher (0.7706, 0.9475) and score the same or worse on test — fitting the training objective harder means memorising, not learning transferable structure, on this data. Ridge, the least overfit model, is the worst.
- **Generalisation beyond this dataset: none demonstrated.** Single dataset (IDM 2024), single split (seed 42), no external validation, no held-out-island success. The island test (§5.6) is the substitute evidence, and it is negative. No generalisation claim beyond IDM 2024 is defensible, and none is made in the report beyond the dataset.

## 6.7 Reproducibility verdict

- **Corrected run: REPRODUCIBLE, exact at 4 dp where re-run.** All 7 main models refit from the raw CSV reproduce to < 0.00006; CV folds exact; island replay exact; demo exact; split/leakage replays exact. Seeds are used consistently (42 everywhere in the notebook); the environment is recorded in the header.
- **Determinism caveat:** LightGBM/XGBoost with `n_jobs=2` and histogram building are deterministic in practice on this environment (Phase 3's two runs and this phase's refits all agree to 4 dp); the only known non-determinism is the SHAP beeswarm jitter in fig07 (C-11), which changes pixels, not numbers.
- **What cannot be reproduced from the saved artefacts alone:** per-row predictions were not saved by the notebook (no model files exist), so the bootstrap in §5.5 required the refits in this phase — the predictions are now saved (`phase5_6_predictions.npz`) for future phases. The ablation and multi-task numbers were not refit here and rest on the Phase 3 corrected run, which reproduced them exactly. The SHAP figure was not regenerated here.

---

# ISSUE LIST (Phases 5 + 6)

## Critical (0)

None. No reported headline number is wrong; no result is fabricated; no model was evaluated on data it trained on; the test-based model selection of the original notebook is already fixed by the Phase 3 corrected notebook.

## Major (4)

| # | Issue | Evidence | Required action (Phase 12 / final paper) |
|---|---|---|---|
| M1 | **The XGBoost–LightGBM win is not statistically significant.** Test R² gap +0.0005, paired 95% CI [−0.0044, +0.0054] (41.8% of resamples ≤ 0); CV means tie exactly (0.5189 vs 0.5189); val-selection margin (0.0034) is smaller than the seed spread (0.0064). "Best model" is a selection-rule outcome, not a demonstrated superiority. | §5.1, §5.5, §5.7 | State the tie beside the headline; qualify "best" as "best by the pre-stated validation rule"; do not claim XGBoost is the better model. |
| M2 | **The classifier headline is metric-conditional (C-04, settled here).** Accuracy picks XGBoost (0.5223); macro-F1 picks LightGBM (0.4536); neither lead is significant (accuracy CI [−0.0008, +0.0130]; F1 CI [−0.0288, +0.0105]); macro-F1 is seed-unstable (range 0.0319 > gap 0.0078) and LightGBM's F1 edge rests on 4 villages in the rarest class. | §5.1, §5.2, §5.5, §5.7 | Headline accuracy (XGBoost 0.5223) with LightGBM's macro-F1 0.4536 beside it; state the tie and the conditional (class-balance priority → LightGBM). No code change needed. |
| M3 | **Geographic generalisation fails across the Java / outer-island divide.** Clean held-out island R² −0.2739 (Java→outer) and −0.3043 (outer→Java) — worse than the subset-mean predictor in both directions (RMSE 13–14% worse); Java→outer accuracy 0.4057 is below the test-outer majority baseline (0.4375). Coordinates are top-4 features, so the headline leans on geography memorisation. | §5.6, §6.4 | Bound the headline to within-distribution generalisation; cite the clean held-out island numbers (−0.2739 / −0.3043), not only the notebook's −0.1204 / −0.6971; run the no-coordinate ablation (Phase 10/12) to quantify the geography share. |
| M4 | **No hyperparameter tuning was performed for any model.** 150 trees, depth 6 / 63 leaves, LR 0.1, reg_lambda 5.0, subsample/colsample 0.9 are all fixed a priori. "Best model" means best of seven fixed configurations. | Corrected cells 24–29 (fixed constants); §5.8 | Disclose as a limitation; do not claim the comparison identifies the best XGBoost/LightGBM model, only the best of the configurations tried. |

## Minor (10)

| # | Issue | Evidence |
|---|---|---|
| m1 | RandomForest train R² 0.9475 vs test 0.4493 (gap 0.4982) — the worst overfit of any model; no metric advantage anywhere. Retain only as the overfitting counterfactual. | §5.2, §6.5 |
| m2 | MLP's early-stopping 10% split is random, not regency-grouped (C-05 carried). No leakage across the grouped split, but the early-stopping signal is not group-aware. | §6.2 check 3 |
| m3 | Demo is n=3, all from one regency (Aceh Selatan, 1101), first-3-test-rows convenience sample; 1/3 correct. Label it as such; never quote as evidence. | §6.2 check 8, §6.5 |
| m4 | Test-set majority baseline is 0.3476, not the report's overall 0.3388 — XGBoost beats the test majority by 0.1747, not 0.1835. State the test-set baseline beside test accuracy. | §5.4 |
| m5 | The notebook CVs only the best models; LightGBM's CV (measured here: R² 0.5189, accuracy 0.5275) ties/confirms XGBoost's. Either CV all models or state the scope. | §5.3, §6.2 check 4 |
| m6 | Test R² (0.4537) sits below the lowest CV fold (0.4661) — CV overstates expected test performance by ~0.06. Disclosed in report §6; keep the disclosure. | §6.2 check 4, §6.3 |
| m7 | Same-side controls: within-Java held-out R² 0.0392 vs within-outer 0.4178 — the headline is largely an outer-island result (test-Java IDM variance 0.0053 vs test-outer 0.0088). State the subgroup asymmetry. | §5.6 |
| m8 | Per-class metrics for SANGAT TERTINGGAL rest on n=51; LightGBM's macro-F1 edge over XGBoost is 4 villages (recall 13/51 vs 9/51). No per-class claim without the n attached. | §5.1, §5.2 |
| m9 | fig07 (SHAP) is non-deterministic by design (beeswarm jitter, C-11); not re-run here. Regenerate from the final run in Phase 12, never copy across runs. | §5.8 |
| m10 | The notebook's island magnitudes (−0.1204 / −0.6971) reuse test villages in fit and evaluation (C-07) and are not held-out estimates; the clean held-out magnitudes are −0.2739 / −0.3043. The failure verdict stands under both; cite the clean numbers for generalisation claims. | §5.6, §6.4 |

## Info (2)

| # | Issue | Evidence |
|---|---|---|
| i1 | CV "± std" convention is the population std (ddof=0) — regression 0.5189 ± 0.0494 (sample would be 0.0553), classification 0.532 ± 0.0194 (sample 0.0217). The corrected notebook now labels it; the report must state it wherever "± std" appears (P2-3 / C-02, fixed in code, wording pending in Phase 12). | §6.2 check 4, §6.3 |
| i2 | The survey ablation (R² 0.9996 / accuracy 0.9961) is the labels' own sub-indices and is correctly presented as the trivial-route disclosure, not a result. Keep that framing in any future write-up. | §5.4 |

**Issue count: 0 critical, 4 major, 10 minor, 2 info — 16 total (Phases 5+6 only).**
Phase 3's C-04 is settled by this phase (§5.1); C-01 is confirmed fixed (check 1); C-02/C-03 are confirmed fixed in the corrected notebook (check 4 / check 6). Carried open items for Phase 12: M1–M4 wording/disclosure, the no-coordinate ablation (§5.8), the demo labelling (m3), the test-set majority baseline (m4).

---

# Evidence index

All files under `~/workspace/master-research-audit/working/69/` (originals untouched; nothing in the project folder was written):

| File | Contents |
|---|---|
| `phase5_6_model_validation.md` (this file) | Phases 5 + 6 report |
| `phase5_6_refit.py` + `phase5_6_refit_log.txt` + `phase5_6_refit_results.json` | Light retraining from the raw CSV: cleaning + split replay, all 7 main models (seed 42), CV refits (XGBoost + LightGBM), island replay + clean held-out variant, XGBoost seed sensitivity (42/7/123), paired bootstrap CIs (10,000 resamples), demo replay; runtime 1,494.4 s |
| `phase5_6_predictions.npz` | Per-row test predictions (XGBoost + LightGBM, regression + classification) and validation predictions, basis for the §5.5 bootstrap |
| `phase5_6_results.json` | Key numbers computed in this phase (model table, bootstrap CIs, seed sensitivity, CV, island, demo) in machine-readable form |

---
*Phases 5+6 complete. Every number above was computed in this phase from the raw CSV or quoted from the Phase 3 corrected run with its source named; the full notebook was not re-executed. The corrected run's headlines reproduce exactly under independent refit, but the XGBoost–LightGBM ranking is a statistical tie, the classifier headline is settled on accuracy with macro-F1 beside it (C-04), and the island transfer fails under a clean held-out re-test. The 90% target is not reached by any model at any seed tried.*
