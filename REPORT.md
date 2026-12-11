# First Satellite-Embedding-Based Benchmark of the Indonesian Village Development Index (IDM) 2024: A Measured Partial Signal That Is Mostly Geography

## A regency-grouped benchmark across 67,554 villages, with validation arms

**Dataset:** IDM 2024 village-level tabular, Indonesia (Kaggle: yobelyuantomo/idm-2024-village-tabular; component licences: IDM labels ODC-By, AlphaEarth CC-BY 4.0, rest unstated — the dataset-level licence badge was not verified; page updated 2026-12-08)
**Notebook:** 69-final.ipynb (44 code cells, 0 markdown cells, 0 comments, 0 docstrings, 14 figures at 300 dpi), executed cleanly in 6,538.5 s with 0 errors (69-final-executed.ipynb, execution counts 1–44)
**Results:** results_summary.csv (13 rows: 5 regression models, 2 classifiers, 3 ablations, 3 multi-task targets) plus Phase 12 arm files phase12_s1.csv, phase12_s2.csv, phase12_s3.csv, phase12_s4.csv, phase12_s5_deciles.csv, phase12_s6.csv and phase12_s6_per_class_recall.csv, each with a provenance column
**Status: NOT SUBMITTED.** Target venue: PLOS ONE. Fallback: Remote Sensing (MDPI). Stretch: Nature Communications (only after the S1, S2 and S3 arms exist — they now do; see §4.8). No impact factors are stated (not verified). This report is a corrected revision of the original report.md; every number below is either reproduced exactly by the final notebook run or produced by a Phase 12 validation arm in that same run.

# Abstract

We predict the Indonesian Village Development Index (IDM) 2024 and its five-class status for 67,554 villages from satellite embeddings plus geospatial covariates: the 64-dimensional AlphaEarth satellite embedding means per village polygon, 11 geospatial covariates, and village coordinates (longitude/latitude). No survey sub-index is used as a feature. Evaluation is grouped by regency (kode_kab): 293 regencies train, 63 validation, 63 test, with zero regency overlap. XGBoost (150 trees), selected by validation R², reaches test R2 0.4537 (bootstrap 95% CI 0.4352–0.4714; RMSE 0.0711, MAE 0.0567) and test accuracy 0.5223 (macro-F1 0.4458), against a test-set majority-class baseline of 0.3476; LightGBM is statistically tied (test R² 0.4532, accuracy 0.5162, macro-F1 0.4536). Five-fold grouped cross-validation on train gives mean R2 0.5189 ± 0.0494 (population standard deviation) and mean accuracy 0.532 ± 0.0194; the held-out test R² (0.4537) sits below the lowest CV fold (0.4661), so the CV mean overstates held-out performance.

On the IDM 2024 village-level tabular release (Kaggle `yobelyuantomo/idm-2024-village-tabular`; 67,558 villages, cleaned 67,554), XGBoost (150 trees, depth 6, fixed configuration, selected by validation R² 0.4913) scores test R² 0.4537 (bootstrap 95% CI 0.4352–0.4714, n = 8,644), RMSE 0.0711, MAE 0.0567, and status accuracy 0.5223 (macro-F1 0.4458), with grouped cross-validation R² 0.5189 ± 0.0494 (population std) and a second split scoring R² 0.5218 at RMSE 0.0717 — but LightGBM is statistically tied (R² 0.4532, accuracy 0.5162, macro-F1 0.4536); a model that knows only a village's province scores R² 0.3106, coordinates alone score 0.2282, the covariates alone score 0.4479, and the 64 AlphaEarth embedding dimensions add only +0.0058 R² on top of the covariates; the model explains essentially no within-Java variation (test R² 0.0698 vs 0.4195 outer-island) and fails outright across the Java/outer-island divide (clean held-out R² −0.2739 / −0.3043); it misses four in five of the most left-behind villages (SANGAT TERTINGGAL recall 0.18, n = 51) and systematically over-predicts the poorest villages by +0.099 IDM points; and the environmental sub-index is barely visible from space (R² 0.1660) — so this is a first satellite-embedding benchmark on this exact dataset and a measured partial signal, not a substitute for the IDM survey, not a village-targeting or certification tool, not evidence the model generalises nationally, and not a causal analysis of development.

A model that knows nothing about a village except its province scores test R² 0.3106 — 68% of the headline 0.4537; coordinates alone score 0.2282; the 13 covariates alone score 0.4479; and the 64 AlphaEarth embedding dimensions add only +0.0058 R² on top of the covariates (XGBoost; +0.0119 for LightGBM). Dropping longitude/latitude costs only 0.0125 R² (paired 95% CI 0.0046–0.0208), because the covariates already encode geography. The village-level signal beyond province identity is 0.1431 R² points — so this is a geography-aware covariate model with an embedding garnish, not an embedding model. The same models trained on the survey sub-indices alone reach R2 0.9996 and accuracy 0.9961, which reproduces the near-deterministic route reported by an earlier study and shows that the 99.5% figure in that literature is a property of the labels, not of satellite predictability. Cross-island generalisation fails outright: training on Java and testing on the outer islands gives R² −0.2739, and the reverse gives R² −0.3043 (clean held-out variant: fit on train-only villages, evaluated on test-only villages; in both directions the model is worse than predicting the subset mean). The transfer experiment as built in the notebook gives −0.1204 / −0.6971, but it reuses test-set villages in the fit and is not a held-out estimate. Of the three sub-indices, the economic dimension is the most visible from space (R2 0.4165), the social dimension next (R2 0.3866), and the environmental dimension least (R2 0.1660). A validation-based hyperparameter search (52 configurations, §4.8) lifts the best tuned test R² only to 0.4678 (LightGBM), so the gap to the 90% target is not a setup artefact of the fixed configurations. The honest conclusion is that village development status is only partly visible from space at the village level, and no model tested here — seven fixed, untuned configurations, plus the tuned arm — comes close to 90% accuracy (best test accuracy 0.5223); whether a transformer-based model could do better is unmeasured (no torch in the environment). No targeting, certification or survey-replacement use is supported: a model that misses four in five of the most left-behind villages and systematically over-rates them cannot support any operational use.

# 1. Introduction

The Indeks Desa Membangun (IDM, Village Development Index) is the Indonesian government's official score of village development, published by the Ministry of Villages (Kementerian Desa PDT). It combines three sub-indices: social resilience (iks), economic resilience (ike) and environmental resilience (ikl). The IDM score is the mean of the three sub-indices, and the five-class status (SANGAT TERTINGGAL, TERTINGGAL, BERKEMBANG, MAJU, MANDIRI) follows bands of that score. The scores come from village surveys, which are slow and expensive to repeat.

This study asks a narrow, falsifiable question: how much of the IDM can be predicted from satellite embeddings plus geospatial covariates, for villages the model has never seen, in regencies the model has never seen? The dataset used here joins the official 2024 IDM labels to Google DeepMind AlphaEarth satellite embeddings (64 dimensions, averaged over each village polygon), WorldPop population, GHSL built-up surface, Copernicus elevation and slope, Malaria Atlas Project accessibility, and VIIRS night-time lights.

The novelty claim is narrow and stated exactly: this is the first satellite-embedding-based prediction of the national IDM index and status across the 67,554 villages with complete data (of 67,558 in the release), evaluated with regency-grouped splits — the headline model uses the 64 embedding dimensions plus 13 geospatial covariates, and the embeddings-only score is R² 0.3652. It is not a claim of the first model on this data in any form. "First" is qualified as "as far as search can establish (Kaggle Code-tab check pending)": the claim is verified by search only, the Kaggle Code tab was never checked in a live browser, and the dataset was days old at the build — a first-mover fact over days, not months. An earlier study (Al Azies 2024, JISDeP 5(3), DOI 10.46456/jisdep.v5i3.611) reported 99.5% classification accuracy with a Decision Tree on 75,261 villages, with the Economic Resilience Index (IKE) the most important feature, followed by the Ecological Resilience Index (IKL) and the Social Resilience Index (IKS) — that is, it used the labels' own sub-indices as features. Because the IDM score is the mean of those sub-indices, that route is near-deterministic, and we reproduce its mechanism directly as an ablation (Section 4.3). Our contribution is the honest satellite-plus-covariates number (test R² 0.4537; embeddings-only 0.3652), the grouped evaluation that prevents spatial leakage, the ablation that exposes the trivial route, and the cross-island test that shows the model does not transfer.

AlphaEarth-embedding prediction of socioeconomic outcomes already exists (Pettersson & Daoud 2025, arXiv:2511.01408, AlphaEarth embeddings predicting DHS wealth); what this project adds is the *target* (a national composite development index with three sub-indices and a five-class status) and the *design* (67,554 villages, administrative-grouped splits, island transfer test). The contribution, stated in full, is: on the IDM 2024 village-level tabular dataset (67,558 villages, 90 columns; 67,554 with complete data), the first satellite-embedding benchmark on this dataset — XGBoost, LightGBM, Random Forest, a multilayer perceptron and Ridge on 64 AlphaEarth satellite-embedding dimensions plus 13 geospatial covariates, evaluated on a regency-grouped split (48,978 train / 9,932 validation / 8,644 test villages, zero regency overlap) with five-fold grouped cross-validation — finds XGBoost best by the pre-stated validation rule at test R² 0.4537 (bootstrap 95% CI 0.4352–0.4714; RMSE 0.0711, MAE 0.0567) and status accuracy 0.5223 (macro-F1 0.4458; LightGBM statistically tied at test R² 0.4532 and leading on macro-F1 at 0.4536), with grouped cross-validation R² 0.5189 ± 0.0494 (population standard deviation) and a second split scoring R² 0.5218 at RMSE 0.0717, no model reaching the 90% target with these seven fixed configurations, cross-island transfer failing outright (clean held-out R² −0.2739 Java→outer islands, −0.3043 outer→Java), the rarest status class nearly invisible (SANGAT TERTINGGAL recall 0.18 on 51 test villages, Wilson 95% CI 0.096–0.303), and the environmental sub-index barely visible from space (R² 0.1660, against 0.4165 economic and 0.3866 social) — while the same study shows, by ablation, that the survey sub-indices alone reproduce near-perfect scores (R² 0.9996, accuracy 0.9961), so the 99.5% figure reported by Al Azies (2024) is a property of the labels, not of satellite predictability; the embeddings alone score R² 0.3652, the covariates alone score 0.4479, a model that knows only a village's province scores R² 0.3106, and the embeddings add only +0.0058 R² on top of the covariates, so the headline 0.4537 is embeddings plus covariates and mostly geography, not embeddings-only; the best model is selected by validation R²/accuracy in the corrected notebook (the published notebook selected it on test R²/accuracy, with the same winners); and the dataset licence is stated as component licences (IDM labels ODC-By, AlphaEarth CC-BY 4.0), not as a single "CC BY 4.0".

# 2. Data

## 2.1 Source and coverage

The dataset is the IDM 2024 village-level tabular release (Kaggle: yobelyuantomo/idm-2024-village-tabular; component licences: IDM labels ODC-By, AlphaEarth CC-BY 4.0, rest unstated — the dataset-level licence badge was not verified; page updated 2026-12-08; the CSV file is 111,523,697 bytes, verified against the Kaggle file listing). Research use with attribution is plainly intended (the dataset page says "attribution required" and lists the credits to give); whether the dataset as a whole may be redistributed, and under which licence, cannot be established from the evidence available — the Kaggle page's licence badge was not verified. One row per Indonesian village (desa), reference year 2024. IDM labels come from Kementerian Desa PDT via Satu Data Kemendes; village boundaries from BPS via HDX COD-AB; AlphaEarth Satellite Embedding V1 from Google DeepMind; WorldPop population; JRC GHSL built-up surface; Copernicus DEM GLO-30; MAP accessibility (Weiss et al. 2018); VIIRS night-time lights (EOG). The dataset documentation states that matching of IDM villages to polygons is by a name-based crosswalk and that about 10% of IDM villages have no polygon and are excluded.

The file has 67,558 rows and 90 columns: 10 identifier columns, 5 target columns (iks, ike, ikl, idm, status), 64 AlphaEarth embedding columns (ae_A00 to ae_A63), and 11 geospatial covariates (n_px, area_km2, pop_sum, pop_dens, built_m2, built_frac, elev_mean, elev_std, slope_mean, access_min, ntl_mean). Column types are float64 81, str 5, int64 4. The staged clean file carries a derived boolean column `is_java`, True 22,424 / False 45,130, verified correct against the province rule; the corrected run's file excludes it, 90 columns.

## 2.2 Targets

The IDM score ranges from 0.2273 to 1.0000 (mean 0.7312, standard deviation 0.1028, median 0.7271). The three sub-indices have means 0.7865 (iks), 0.6452 (ike) and 0.7620 (ikl). Status counts are BERKEMBANG 22,888 (33.88%), MAJU 22,393 (33.15%), MANDIRI 16,899 (25.01%), TERTINGGAL 4,241 (6.28%) and SANGAT TERTINGGAL 1,134 (1.68%), with 3 rows missing a label. The majority-class baseline accuracy is therefore 0.3388 on the full clean set — but the baseline that belongs beside a test-set accuracy is the test-set majority, 0.3476 (BERKEMBANG 3,005/8,644).

We verified from the data that the IDM score is the mean of the three sub-indices: the maximum absolute difference is 0.0000667, the mean absolute difference is 0.0000253, and no row differs by more than 0.001. Correlations with the IDM score are 0.8101 (iks), 0.8489 (ike) and 0.7153 (ikl). Status follows bands of the IDM score: 67,554 of 67,555 labelled rows match the band rule and exactly 1 disagrees (0.0015%), a village at IDM 0.7410 labelled BERKEMBANG where the band says MAJU (KUPANG BERSIH, kode_desa 6213062003, IDM 0.741022).

## 2.3 Data quality audit

The audit found 0 duplicate village codes, 0 duplicate full rows, and 0 duplicate village-code-plus-name pairs, from 67,558 unique village codes and 50,928 unique village names. There are 295 missing cells in 72 columns: access_min 214 (0.3168%), each of iks, ike, ikl, idm and status 3 (0.0044%), n_px 1, desa 1, and each of the 64 embedding columns 1 (0.0015%).

Embedding coverage is 67,557 of 67,558 rows (99.9985%): exactly 1 row has all 64 embeddings missing and 0 rows have partially missing embeddings. The four problem rows are: PENGIKIK (kode_desa 2101092008, Bintan, Kepulauan Riau), which has labels (IDM 0.7043, BERKEMBANG) but no embeddings, no n_px and no access_min; and three rows with embeddings but no labels (BATU JAYA 1105022062, Aceh Barat; PULO BUNTA 1106082013, Aceh Besar; WONOREJO 6311012020, Balangan). No row is missing both. One further row (kode_desa 1101012003, Bakongan, Aceh Selatan) has a missing village name but complete labels and embeddings, and was kept.

Outlier and range checks found: access_min equal to zero in 4,873 rows, above 1,000 minutes in 864 rows, maximum 3,080.84 minutes; n_px below 1,000 pixels in 191 rows, minimum 20 pixels; pop_sum equal to zero in 37 rows; built_frac equal to zero in 1,222 rows; longitude 95.039 to 140.989 and latitude -10.938 to 5.895 with 0 rows outside Indonesia's range; 0 IDM values and 0 sub-index values outside 0 to 1. No embedding dimension is constant: 0 dimensions have zero standard deviation and 0 have standard deviation below 0.01; embedding values range from -0.4328 to 0.4519.

Geography is highly uneven. There are 36 provinces and 419 regencies (kode_kab), with regency sizes from 1 to 789 villages (mean 161.24, median 138); 2 regencies have 1 village, 5 have fewer than 5, and 14 have fewer than 20. Java holds 22,424 villages (33.19%) and the outer islands 45,134. Mean IDM is 0.7780 on Java and 0.7080 elsewhere. The lowest province means are Papua Pegunungan 0.4210 (n=390), Papua Tengah 0.4246 (n=40) and Papua Selatan 0.5027 (n=55); the highest are Bali 0.8691 (n=630), Daerah Istimewa Yogyakarta 0.8569 (n=391) and Riau 0.8105 (n=1,563). Eight provinces average below 0.65 and six above 0.80. On Java only 1 village is SANGAT TERTINGGAL and 68 are TERTINGGAL, against 1,133 and 4,173 on the outer islands.

Cleaning removed exactly 4 rows (3 missing labels, 1 missing embeddings, 0 missing both), leaving a clean set of 67,554 rows (99.9941%). The clean set still has 214 missing cells: access_min 213 and desa 1. The access_min gaps are imputed with the train median (26.197 minutes) inside the training pipeline, fitted on train only.

## 2.4 What the covariates say before modelling

The strongest single-variable correlations with the IDM score are built-up surface (built_m2, 0.4149), travel time to the nearest city (access_min, -0.3563), built-up fraction (0.3382), population density (0.3329), night-time lights (0.3190), slope (-0.3088) and population total (0.3070). Latitude correlates at -0.2303 and longitude at -0.0929. Among the 64 embedding dimensions, the strongest is ae_A25 at 0.3825; 8 dimensions exceed |r| 0.3 and none exceeds 0.5. No single satellite variable explains development on its own.

# 3. Methods

## 3.1 Tasks and feature sets

Two tasks are modelled from the same features. The regression task predicts the IDM score (R2, RMSE, MAE). The classification task predicts the five-class status (accuracy, macro-F1). The main feature set is embeddings plus covariates: 77 features (64 AlphaEarth dimensions, n_px, area_km2, pop_sum, pop_dens, built_m2, built_frac, elev_mean, elev_std, slope_mean, access_min, ntl_mean, lon, lat). The sub-indices iks, ike and ikl are never features in the main models; they appear only in the survey ablation of Section 4.3, where their use is the point being demonstrated.

## 3.2 Splitting and leakage control

All splits are grouped by regency (kode_kab), because villages in the same regency share administration, roads and terrain, and a random split would leak that shared context into the test set. GroupShuffleSplit gives train 48,978 rows in 293 regencies (72.5%), validation 9,932 rows in 63 regencies (14.7%) and test 8,644 rows in 63 regencies (12.8%), with zero regency overlap between train and test and between train and validation. The imputer (median) and any scaler are fitted on train only. Cross-validation is five-fold GroupKFold by regency on the train portion only, with per-fold scores and mean plus standard deviation reported. The standard deviation reported with every CV mean is the population standard deviation (ddof=0); the sample standard deviation would be 0.0553 for R² and 0.0217 for accuracy.

The original notebook selected the best model by test R² / test accuracy; the corrected notebook selects by validation R² / validation accuracy, with the same winners and the same numbers. The winner's-curse bound is 0.0000 points on the selected metrics, but the bound is metric-specific: on macro-F1 the selection inverts (LightGBM 0.4536 > XGBoost 0.4458). The headline classifier metric is accuracy by decision (C-04): accuracy is the stabler metric (seed range 0.0010 vs 0.0319 for macro-F1), and LightGBM's macro-F1 edge rests on 4 villages in the rarest class (ST recall 13/51 vs 9/51). If class balance were the priority, LightGBM would be the pick — state the conditional, do not silently swap the headline.

## 3.3 Models

Five regression models and two classifiers were tried, all with random_state 42: LightGBM (150 trees, learning rate 0.1, 63 leaves, minimum child samples 40, subsample 0.9, column sample 0.9, L2 5.0), XGBoost (150 trees, learning rate 0.1, depth 6, subsample 0.9, column sample 0.9, L2 5.0), RandomForest (100 trees, minimum samples per leaf 2), a multilayer perceptron (hidden layers 128 and 64, L2 0.001, learning rate 0.001, 200 epochs maximum with early stopping), and Ridge regression (alpha 1.0) as a linear baseline. FT-Transformer and TabPFN were not run: the environment has no torch installed, and TabPFN is in any case designed for far smaller tables than 67,554 rows. The final notebook keeps the model selected by the pre-stated validation rule per task (XGBoost for both: best by validation R² 0.4913 and validation accuracy 0.5354) and reports every tried model's scores in results_summary.csv; LightGBM is statistically tied on R² and leads on macro-F1. No model reached 90% on held-out test with these seven models as configured, so the honest fallback applies and the best models are kept with that stated plainly. "Best" throughout this report means best of the seven fixed configurations only — no hyperparameter tuning was run for the headline models (the tuned arm of §4.8 is a separate experiment, reported separately).

The MLP's early-stopping split is random, not regency-grouped (C-05); this is disclosed, not repaired, because the MLP is the 4th of 5 models and does not drive any headline.

## 3.4 Ablations, island transfer and multi-task analysis

Three ablations isolate what carries the signal: embeddings only, embeddings plus covariates, and the survey sub-indices alone. The island test trains on all Java villages (22,424) and tests on all outer-island villages (45,130), and vice versa. The multi-task analysis trains one LightGBM regressor per sub-index (iks, ike, ikl) on the full feature set. Explainability uses XGBoost gain importance and SHAP values from 1,000 test rows.

## 3.5 Validation arms (Phase 12)

Six validation arms were executed in the final notebook, on the same published split unless stated otherwise. S1: a validation-based random hyperparameter search for XGBoost and LightGBM (16 regression and 10 classification configurations per model, including the fixed configuration; RandomState 20261208; selection on validation R² / validation accuracy; tuned-vs-fixed gap with a 2,000-resample paired bootstrap). S2: a no-coordinate ablation — full / no-lonlat / lon-lat-only / covariates-only / embeddings-only feature sets plus a province-mean control, with 10,000-resample paired bootstrap CIs. S3: repeated regency-grouped splits (seeds 7, 123, 2026), XGBoost and LightGBM refit on each. S4: an island-stratified split (Java and outer-island regencies split separately, test 15% each) plus a designed held-out-province split (JAWA TIMUR, BALI, PAPUA PEGUNUNGAN, JAMBI, SULAWESI SELATAN held out), plus the clean held-out island variant (fit on train-only Java, evaluated on test-only outer villages, and the reverse) with same-side controls. S5: a calibration arm — per-row regression predictions and both classifiers' predict_proba saved (phase12_s5_proba.npz), OLS calibration slope/intercept, decile table, predicted-vs-true status distribution, ST recall with Wilson CI. S6: a class-weighted classifier arm (balanced sample weights for XGBoost, class_weight="balanced" for LightGBM), scored on accuracy and macro-F1 with per-class recall and Wilson CIs. Results are in §4.8.

# 4. Results

## 4.1 Regression: IDM score

Table 1 gives the full comparison on the held-out test set (n=8,644). XGBoost test R² 0.4537 (bootstrap 95% CI 0.4352–0.4714, n = 8,644), RMSE 0.0711, MAE 0.0567; status accuracy 0.5223 (CI 0.5118–0.5329), macro-F1 0.4458; LightGBM statistically tied (R² 0.4532, accuracy 0.5162, macro-F1 0.4536); CV R² 0.5189 ± 0.0494 (population std); second split (seed 123) R² 0.5218, RMSE 0.0717; embeddings-only R² 0.3652; province-mean control R² 0.3106; clean held-out island R² −0.2739 / −0.3043. XGBoost scores test R2 0.4537, RMSE 0.0711 and MAE 0.0567 — the best by the pre-stated validation rule, statistically tied with LightGBM (test R² 0.4532, RMSE 0.0712, MAE 0.0565; paired R² gap +0.0005, 95% CI [−0.0044, +0.0054]). RandomForest reaches 0.4493 but its train R2 of 0.9475 against a test R2 of 0.4493 is memorisation, not learning. The MLP reaches 0.3685 and the Ridge baseline 0.3193.

| Model | Train R2 | Val R2 | Test R2 | Test RMSE | Test MAE |
|---|---|---|---|---|---|
| XGBoost | 0.7442 | 0.4913 | 0.4537 | 0.0711 | 0.0567 |
| LightGBM | 0.7706 | 0.4879 | 0.4532 | 0.0712 | 0.0565 |
| RandomForest | 0.9475 | 0.4823 | 0.4493 | 0.0714 | 0.0570 |
| MLP | 0.7235 | 0.3884 | 0.3685 | 0.0765 | 0.0610 |
| Ridge | 0.4344 | 0.3474 | 0.3193 | 0.0794 | 0.0637 |

Bootstrap 95% CIs for the headline test metrics: XGBoost R² [0.4352, 0.4714], accuracy [0.5118, 0.5329], macro-F1 [0.4163, 0.4750]; LightGBM R² [0.4347, 0.4710], accuracy [0.5057, 0.5267], macro-F1 [0.4231, 0.4827]; paired XGBoost−LightGBM gaps R² +0.0005 [−0.0044, +0.0054], accuracy +0.0061 [−0.0008, +0.0130], macro-F1 −0.0077 [−0.0288, +0.0105]. Seed sensitivity (XGBoost seeds 42/7/123): test R² 0.4537/0.4561/0.4497, accuracy 0.5223/0.5219/0.5213, macro-F1 0.4458/0.4777/0.4545.

The train-to-test gap for the best model is 0.2905 in R2, and the validation-to-test gap is 0.0376. The model overfits its training regencies heavily and still explains less than half the variance in unseen regencies. The 90% R2 target was not reached by any model with these seven models as configured (best test R² 0.4537, bootstrap 95% upper bound 0.4714; best test accuracy 0.5223, upper bound 0.5329). RMSE would need to fall 57% (0.0711 → 0.0304) to reach R² 0.90 at the test-set IDM variance.

## 4.2 Classification: IDM status

Table 2 gives the classification comparison on the same test set (n=8,644). XGBoost scores test accuracy 0.5223 and macro-F1 0.4458 — best on accuracy under the pre-stated rule; LightGBM leads on macro-F1 (0.4536) and neither lead is statistically significant. Both beat the test-set majority-class baseline of 0.3476 by about 17 points (XGBoost 0.5223, LightGBM 0.5162), and both are far from 90%. The train-to-test accuracy gap for the best classifier is 0.2309.

| Model | Train accuracy | Val accuracy | Test accuracy | Train macro-F1 | Val macro-F1 | Test macro-F1 |
|---|---|---|---|---|---|---|
| XGBoost | 0.7532 | 0.5354 | 0.5223 | 0.7976 | 0.4555 | 0.4458 |
| LightGBM | 0.8676 | 0.5306 | 0.5162 | 0.9076 | 0.4619 | 0.4536 |

Per-class results for the best classifier (XGBoost, test set) are in Table 3. The middle class is the easiest and the rarest class is nearly invisible: SANGAT TERTINGGAL has recall 0.18 on 51 test villages, TERTINGGAL recall 0.36 on 413, BERKEMBANG recall 0.63 on 3,005, MAJU recall 0.46 on 2,752, and MANDIRI recall 0.50 on 2,423. Overall accuracy is 0.52, macro-average precision 0.50, recall 0.42 and F1 0.45. SANGAT TERTINGGAL recall is 0.1765 (9/51), Wilson 95% CI [0.096, 0.303] — even the upper bound is 0.30. The classifier predicts ST only 19 times in the whole test set (true count 51); of the 51 true ST villages, 29 are predicted one band up (TERTINGGAL) and 13 two bands up (BERKEMBANG). Mean signed error by true band: ST +0.0992, T +0.0624, B +0.0350, MAJU −0.0049, MANDIRI −0.0619 — the predictions are shrunk toward the middle: poor villages are rated too developed, developed villages too poor.

| Status | Precision | Recall | F1 | Support | Recall Wilson 95% CI |
|---|---|---|---|---|---|
| SANGAT TERTINGGAL | 0.47 | 0.18 | 0.26 | 51 | [0.0957, 0.3025] |
| TERTINGGAL | 0.41 | 0.36 | 0.39 | 413 | [0.3183, 0.4106] |
| BERKEMBANG | 0.60 | 0.63 | 0.62 | 3005 | [0.6139, 0.6484] |
| MAJU | 0.41 | 0.46 | 0.43 | 2752 | [0.4389, 0.4761] |
| MANDIRI | 0.59 | 0.50 | 0.54 | 2423 | [0.4754, 0.5152] |

## 4.3 Ablation: what carries the signal

Table 4 shows the ablation (LightGBM). Embeddings alone give test R2 0.3652 and status accuracy 0.482. Adding the covariates lifts both to 0.4532 and 0.5162. The survey sub-indices alone give R2 0.9996 and accuracy 0.9961, which is expected because the IDM score is the mean of those sub-indices and status is a band of that mean. The gap between 0.4532 and 0.9996 is the whole story: the satellite signal is real but partial, and the near-perfect literature number belongs to the labels, not to the sky. The XGBoost arm of the same ablation gives embeddings-only R² 0.3653 (the two values differ by model and are not merged); covariates-only is 0.4479 (XGBoost) and 0.4413 (LightGBM).

| Features | IDM test R2 | Status test accuracy |
|---|---|---|
| Embeddings only | 0.3652 | 0.482 |
| Embeddings plus covariates | 0.4532 | 0.5162 |
| Survey sub-indices | 0.9996 | 0.9961 |

A model that knows nothing about a village except its province scores test R² 0.3106 — 68% of the headline 0.4537; coordinates alone score 0.2282; the 13 covariates alone score 0.4479; and the 64 AlphaEarth embedding dimensions add only +0.0058 R² on top of the covariates (XGBoost; +0.0119 for LightGBM). Dropping longitude/latitude costs only 0.0125 R² (paired 95% CI 0.0046–0.0208), because the covariates already encode geography. The village-level signal beyond province identity is 0.1431 R² points. The Phase 12 re-run of the same paired bootstrap gives +0.0126 [0.0043, 0.0209] for full minus no-lonlat and +0.1432 [0.1262, 0.1600] for full minus province-mean — the same numbers to the third decimal; and the embeddings' marginal contribution, full minus covariates-only, is +0.0058 with a paired 95% CI of [−0.0002, +0.0119], which includes zero: the embeddings' marginal contribution is not significant at 95%.

## 4.4 Cross-validation

Five-fold GroupKFold by regency on the train portion only, for the best model (XGBoost), gives regression fold R2 values 0.5138, 0.5324, 0.6053, 0.4770 and 0.4661, mean 0.5189 ± 0.0494 (population standard deviation, ddof=0; sample std would be 0.0553) and mean accuracy 0.532 ± 0.0194 (population std; sample std 0.0217); the held-out test R² (0.4537) sits below the lowest CV fold (0.4661), so the CV mean overstates held-out performance. Classification fold accuracies are 0.5217, 0.5673, 0.5373, 0.5210 and 0.5125. The test accuracy of 0.5223 sits inside the CV range. The grouped CV is more optimistic than the held-out test set, which is itself a grouped hold-out of 63 unseen regencies. The CV covers only the best models (LightGBM's CV, measured in the audit, ties XGBoost's exactly on R², 0.5189) and its folds train on ~39k rows vs the main model's 49k, so it is a procedure check, not a second test estimate.

Second split (GroupShuffleSplit seed 123): XGBoost test R² 0.5218 (Δ +0.0681, ~7× the bootstrap SE) at RMSE 0.0717 (vs 0.0711). The headline's sampling uncertainty (±0.018 on R²) understates its split uncertainty (~±0.07); R² is composition-sensitive (second-split test IDM variance +16%), RMSE is not — so RMSE must be quoted beside R², not in a caveat three sections later.

## 4.5 Cross-island generalisation

The island test is the strongest negative result in this study — and the same-side controls sharpen it: the model explains outer-island variation (held-out R² 0.4178) but essentially no within-Java variation (0.0392), so the headline is largely an outer-island result. Training on Java and testing on the outer islands gives R2 -0.1204 (RMSE 0.1114) and status accuracy 0.3951 in the transfer experiment as built (which reuses test-set villages in the fit); the clean held-out variant — fit on train-only Java, evaluated on test-only outer villages — gives R² −0.2739, and the reverse gives −0.3043. Both versions agree the transfer fails. A negative R2 means the model predicts worse than the test-set mean. On the published test set the headline model scores R² 0.0698 on Java villages (n = 2,450) vs 0.4195 on outer-island villages (n = 6,194) at identical MAE (0.0567 vs 0.0566) — the R² gap is a variance gap (test-Java IDM variance 0.0053 vs test-outer 0.0088), not an error gap. Java→outer accuracy 0.4057 is below the test-outer majority baseline (0.4375). The relationship between satellite features and development does not transfer across Indonesia's islands (clean held-out R² −0.2739 / −0.3043). Whether that is because built-up surface and night lights mean different things in different regions, or because Java's IDM range is compressed, or because the province-identity component of the signal cannot transfer, is not distinguished by this test. Any claim of a national satellite-only IDM model must survive this test, and this one does not.

## 4.6 Multi-task sub-indices and explainability

Predicting each sub-index separately from the full feature set gives test R2 0.3866 for iks (social), 0.4165 for ike (economic) and 0.1660 for ikl (environmental). The economic dimension is the most visible from space, the social dimension next, and the environmental dimension barely visible at all.

XGBoost gain importance for the IDM model is dominated by built-up surface (built_m2, 0.2985), night-time lights (ntl_mean, 0.0949), longitude (0.0662) and latitude (0.0428). The strongest single embedding dimension, ae_A60, contributes 0.0195, ahead of built-up fraction (0.0173), ae_A55 (0.0146), ae_A58 (0.0140) and ae_A38 (0.0137). Access_min contributes 0.0135 and population density 0.0131. SHAP values computed on 1,000 test rows agree with the gain-importance ordering (built_m2 0.2985, ntl_mean 0.0949, lon 0.0662, lat 0.0428; strongest embedding ae_A60 0.0195). The ablation quantifies it: covariates alone score R² 0.4479 and the 64 embedding dimensions add only +0.0058 R² on top of them. The two orderings agree on the top four features; the gain ordering puts ntl_mean 2nd and lon 3rd, while the mean-|SHAP| ordering puts lon 2nd and ntl_mean 3rd. Longitude and latitude in the top four is a warning as much as a finding: part of the model's skill is memorising which provinces are developed, which is exactly what fails in the island test. The ordering is a gain-importance ordering, not a measured causal reading.

## 4.7 Final prediction cell

The notebook ends with predictions on the first three test villages, all in Aceh Selatan (regency 1101) — a convenience sample, not a random sample; status 1/3 correct; never quoted as evidence. Sample 1 (kode_desa 1101012001): true IDM 0.7444, predicted 0.6834, absolute error 0.061; true status MAJU, predicted BERKEMBANG, incorrect. Sample 2 (kode_desa 1101012002): true IDM 0.6098, predicted 0.6130, absolute error 0.0032; true status BERKEMBANG, predicted BERKEMBANG, correct. Sample 3 (kode_desa 1101012003): true IDM 0.6176, predicted 0.6095, absolute error 0.0081; true status BERKEMBANG, predicted TERTINGGAL, incorrect. Status is 1 of 3 correct; IDM absolute errors are 0.061, 0.0032 and 0.0081.

## 4.8 Validation arms (Phase 12)

**S1 — Tuned baseline.** A validation-based random search (52 configurations: 16 regression and 10 classification per model, including the fixed configuration; selection on validation R² / validation accuracy) gives: tuned LightGBM test R² 0.4678 (validation R² 0.5010, RMSE 0.0702, MAE 0.0558; config: 150 trees, learning rate 0.05, 63 leaves, min_child_samples 40, subsample 1.0, colsample_bytree 0.8, reg_lambda 5.0), tuned XGBoost test R² 0.4603 (validation R² 0.4958, RMSE 0.0707, MAE 0.0564; config: 150 trees, learning rate 0.05, depth 6, subsample 0.9, colsample_bytree 1.0, reg_lambda 10.0, min_child_weight 1). Paired bootstrap (2,000 resamples) tuned-minus-fixed test R²: LightGBM +0.0146 [0.0109, 0.0183], XGBoost +0.0066 [0.0030, 0.0104]. Tuning helps a little and significantly — and closes almost none of the gap: the best tuned R² 0.4678 is still 0.4322 short of 0.90, and its RMSE 0.0702 would still need to fall 57% to reach R² 0.90. The 0.4537-vs-0.90 gap is therefore not a setup artefact of the seven fixed configurations. Tuned classifiers: XGBoost test accuracy 0.5244, macro-F1 0.4615, ST recall 0.2549 (13/51); LightGBM test accuracy 0.5252, macro-F1 0.4765, ST recall 0.3922 (20/51) — tuning lifts the rarest-class recall without an accuracy cost. No transformer arm was run: no torch exists in the environment.

**S2 — No-coordinate ablation.** Full / no-lonlat / lon-lat-only / covariates-only / embeddings-only (XGBoost R²): 0.4537 / 0.4412 / 0.2282 / 0.4479 / 0.3653; LightGBM: 0.4532 / 0.4354 / 0.2381 / 0.4413 / 0.3652. Province-mean control: R² 0.3106, RMSE 0.0799. Paired bootstrap (10,000 resamples, XGBoost): full minus no-lonlat +0.0126 [0.0043, 0.0209]; full minus covariates-only +0.0058 [−0.0002, +0.0119]; full minus province-mean +0.1432 [0.1262, 0.1600]. The geography decomposition is now a paper result, not an audit post-hoc: coordinates are worth ~0.013 R², the embeddings ~0.006 R² on top of the covariates (not significant at 95%), and province identity is 68% of the headline.

**S3 — Repeated splits.** Three further regency-grouped splits (seeds 7, 123, 2026), same two-stage procedure as the published split: XGBoost test R² 0.5548 / 0.5218 / 0.4548 (mean 0.5105, population std 0.0416, range 0.1000); LightGBM 0.5580 / 0.5099 / 0.4514 (mean 0.5064, population std 0.0436, range 0.1066). The seed-123 replay is exact (0.5218, test n = 10,799, RMSE 0.0717). Accuracy is stable across splits (XGBoost 0.5504 / 0.5526 / 0.5494, mean 0.5508, range 0.0032) while R² is not — R² moves with the test set's IDM variance (seed-7 test variance 0.012131, seed-123 0.010760, seed-2026 0.009058) and RMSE does not (0.0735 / 0.0717 / 0.0703, range 0.0032). The headline carries a measured split-to-split spread, not a two-split anecdote: the published 0.4537 is the lowest of the four splits measured (published + 3 new; mean of all four 0.4963).

**S4 — Island-stratified and held-out-province splits.** An island-stratified split (Java and outer-island regencies split separately, test 15% each; test n = 10,677, Java share 0.3371) gives XGBoost test R² 0.5322 and LightGBM 0.5359, accuracy 0.5358 / 0.5414 — holding Java at its population share in every fold does not change the headline. A designed held-out-province split (JAWA TIMUR, BALI, PAPUA PEGUNUNGAN, JAMBI, SULAWESI SELATAN held out; test n = 12,300) gives XGBoost test R² 0.4387, RMSE 0.0785, accuracy 0.4624 — the model generalises to unseen provinces about as well as to unseen regencies, but the classification accuracy drops. The clean held-out island variant (fit on train-only Java, evaluated on test-only outer villages, and the reverse) gives R² −0.2739 (n = 6,194) and −0.3043 (n = 2,450), with same-side controls within-Java 0.0392 and within-outer 0.4178. Generalisation beyond regency holdout is now measured by design, not by accident.

**S5 — Calibration.** The model's predictions are over-dispersed (regression slope 0.8849, intercept 0.0880); the lowest-predicted villages are under-predicted by 0.024 and the highest-predicted over-predicted by 0.023 on average. Decile gaps (predicted minus true): decile 1 −0.0237, deciles 2–8 between −0.0069 and +0.0021, decile 9 +0.0034, decile 10 +0.0226. The classifier's predicted-status distribution is compressed toward the middle bands (ST predicted 0.22% vs true 0.59%; MANDIRI 23.59% vs 28.03%). Per-row regression predictions and both classifiers' predict_proba are now saved (phase12_s5_proba.npz: y_te_r, y_te_c, pred_reg_xgb, pred_cls_xgb, proba_xgb, proba_lgb; n = 8,644), so a reliability diagram and expected calibration error can be computed from the Phase 12 outputs. ST recall is 0.1765 (9/51), Wilson 95% CI [0.0957, 0.3025], reported here as a co-primary metric.

**S6 — Class-weighted classifier.** Class weighting lifts the rarest-class recall at a small accuracy cost: XGBoost ST recall 0.1765 → 0.5098 (26/51, Wilson 95% CI [0.3768, 0.6414]), accuracy 0.5223 → 0.5083, macro-F1 0.4458 → 0.4799; LightGBM ST recall 0.2549 → 0.3333 (17/51), accuracy 0.5162 → 0.5049, macro-F1 0.4536 → 0.4728. The ST-recall question is answered by an experiment, not by a caveat: the 0.18 recall is partly fixable (to 0.51 for XGBoost) at a cost of 0.014 accuracy points — but even the weighted model misses half of the most left-behind villages, so the targeting ban stands.

# 5. Discussion

Three findings matter. First, satellite embeddings plus geospatial covariates predict the IDM at R2 0.4537 on unseen regencies (embeddings alone: 0.3652; covariates alone: 0.4479). That is a real signal, well above the Ridge baseline (0.3193) and the test-set majority baseline (0.3476 accuracy), and it is the first such number measured with regency-grouped splits on the full national set as far as search can establish (Kaggle Code-tab check pending). R² is compared with the Ridge R² (0.3193) and the mean-predictor R² (0.0000), and accuracy with the majority baseline (0.3476), separately — never in one sentence. Second, the signal is geographically brittle: it does not transfer between Java and the outer islands, and the model's reliance on longitude and latitude shows why. Third, the near-perfect numbers in the adjacent literature are an artefact of using the labels' own sub-indices as features, and our ablation reproduces that artefact exactly (R2 0.9996, accuracy 0.9961).

The practical reading is that satellite embeddings plus covariates can rank villages within a region but cannot certify a village's development status nationally, and cannot substitute for the survey in the poorest places: the rarest class, SANGAT TERTINGGAL, has recall 0.18, so four in five of the most left-behind villages would be missed — with the Wilson CI [0.096, 0.303] and the +0.099 mean over-rating of the poorest villages beside that sentence. The environmental sub-index (R2 0.1660) is the least visible from space, which limits any claim that this approach monitors the environmental dimension of development.

The 90% target was not reached by any of the five regression models or two classifiers with these seven models as configured, and it was not forced. The notebook keeps the best models by the pre-stated validation rule (XGBoost, test R2 0.4537 and test accuracy 0.5223) and states the shortfall plainly. The tuned arm (§4.8, S1) shows the shortfall is not a setup artefact: the best tuned configuration reaches R² 0.4678, still 0.4322 short of 0.90. No targeting, certification or survey-replacement use is supported: a model that misses four in five of the most left-behind villages and systematically over-rates them cannot support any operational use.

# 6. Limitations

- Test-based selection in the original notebook: the original notebook selected the best model by test R² / test accuracy. The corrected notebook selects by validation R² / validation accuracy, with the same winners and the same numbers. The test set was already spent on selection, the 90% gate, the demo, the per-class breakdown, and the audit's own ablation comparisons — the published headline's selection bias cannot be undone retroactively.
- No hyperparameter tuning for the headline models: "best" means best of the seven fixed configurations only. The tuned arm (§4.8, S1) is a separate experiment; its best configuration reaches R² 0.4678.
- No confidence interval of any kind was in the report as submitted; all CIs in this revision are computed in the audit or the Phase 12 run and are stated beside the numbers they qualify.
- The geography decomposition (§4.3, §4.8 S2): province identity alone is 68% of the headline; the embeddings add +0.0058 R² on top of the covariates, with a paired 95% CI that includes zero.
- The ST bias and the calibration (§4.2, §4.8 S5/S6): ST recall 0.18 (Wilson 95% CI [0.096, 0.303]), mean over-rating of the poorest villages +0.099, calibration slope 0.8849.
- Split sensitivity (§4.8 S3): the headline R² moves by +0.0681 on a second split and ranges 0.4548–0.5548 across three further splits (population std 0.0416); RMSE is stable (range 0.0032).
- The island failure and the within-Java blindness (§4.5, §4.8 S4): clean held-out island R² −0.2739 / −0.3043; within-Java held-out R² 0.0392 vs within-outer 0.4178.
- Single-year scope: one year, one cross-section. No sentence in this paper claims the model monitors, tracks or detects change in development. access_min is a 2015 accessibility surface applied to 2024 labels, and 213 clean-set rows lack it and were median-imputed.
- About 10% of IDM villages have no polygon and are excluded, and matching is by a name-based crosswalk — both as stated in the dataset documentation, not independently measured here. The single embedding-missing village (PENGIKIK) and the single name-missing village (kode_desa 1101012003) are visible instances of that fragility.
- The 20-pixel minimum polygon: 191 rows are below 1,000 px; test MAE on thin polygons is 0.0707 vs 0.0566 (n = 40).
- Licence: component licences only (IDM labels ODC-By, AlphaEarth CC-BY 4.0, rest unstated); the dataset-level licence badge was not verified.
- The grouped test R2 of 0.4537 is below the lowest grouped-CV fold (0.4661), so the CV mean of 0.5189 overstates held-out performance; the test number is the honest one.
- Cross-island transfer fails (clean held-out R² −0.2739 / −0.3043). Results apply to within-region ranking, not to national deployment.
- The train-to-test R2 gap of 0.2905 for the best model, and 0.4982 for RandomForest, show strong spatial overfitting to training regencies despite grouped splits.
- The status bands are not a pure function of the IDM score: 1 of 67,555 labelled rows disagrees with the band rule, so status carries a small amount of information beyond the score that the band thresholds do not capture.
- FT-Transformer and TabPFN were not run (no torch in the environment; TabPFN is also designed for far smaller tables). A transformer-based tabular model might do better, but it was not tested here.
- The 99.5% figure is from Al Azies (2024), JISDeP 5(3), DOI 10.46456/jisdep.v5i3.611: a Decision Tree at 99.5% accuracy on 75,261 villages, with feature importance IKE, then IKL, then IKS — verified against the journal's published abstract (the full text was not fetchable, so the characterisation of Al Azies rests on the abstract only; its evaluation design beyond accuracy is unverified). Our ablation independently reproduces the mechanism (0.9961 accuracy from the sub-indices alone).
- The embeddings are the dataset publisher's polygon means, not features constructed by this project; no raw imagery was available to this study.
- The environmental sub-index is barely visible from space (R² 0.1660); no environmental-monitoring claim is made.
- The IDM survey is the ground truth the model is scored against; no independent gold standard exists to separate model error from label noise.
- The demo (§4.7) is the first three test rows, all from one held-out regency (Aceh Selatan, 1101) — a convenience sample, not a random sample; status 1/3 correct; never quoted as evidence.
- Build history (not audited numbers): the corrected notebook fixed the test-based selection (C-01), the results-writer column bug (the writer previously broadcast the cross-validation columns to every model row although CV was run only for the best model, and wrote the regression and classification rows shifted by one column), the covariate-correlation cell's wrong "strongest negative" label (it now prints access_min at −0.3563), and the smallest-class-share print (it now excludes the 3 unlabelled rows and prints 1.68% for SANGAT TERTINGGAL). The final notebook (44 code cells) re-executes cleanly from scratch in 6,538.5 s with 0 errors.

# 7. Conclusion

Satellite embeddings plus geospatial covariates predict the Indonesian Village Development Index 2024 at test R2 0.4537 and status accuracy 0.5223 on unseen regencies, with grouped cross-validation of 0.5189 ± 0.0494 (population std) and 0.532 ± 0.0194. The signal is real, partial, and geographically brittle: it fails across islands, misses four in five of the most left-behind villages, and barely sees the environmental dimension. The survey sub-indices reproduce near-perfect scores (R2 0.9996, accuracy 0.9961) because the target is their mean, not because the task is solved. A tuned baseline lifts the best R² only to 0.4678, so the shortfall is not a setup artefact. The next step is not a bigger model on the same features; it is region-specific models, temporal embeddings, and a direct audit of the name-based village-to-polygon crosswalk.

# References

1. yobelyuantomo. 2026. IDM 2024 village tabular. Kaggle dataset `yobelyuantomo/idm-2024-village-tabular`. No paper. https://www.kaggle.com/datasets/yobelyuantomo/idm-2024-village-tabular
2. Al Azies, H. 2024. Classification of village development index status using Decision Tree. *Jurnal Ilmu Sosial dan Ilmu Politik (JISDeP)* 5(3). DOI: 10.46456/jisdep.v5i3.611
3. Kemangi, et al. 2025. Village development index classification in North Sumatra using Support Vector Machine. *Journal of Machine Learning and Artificial Intelligence (JOMLAI)* 4(3). DOI: 10.55123/jomlai.v4i3.6117
4. Nugraha, et al. 2025. Predicting the Village Development Index with an artificial neural network. *Sustainability* 17, 6707. DOI: 10.3390/su17156707
5. Latfalia, A., & Marliana, S. 2024. XGBoost classification of village development status in West Java. *Jurnal Riset Statistika* 4(2). DOI: 10.29313/jrs.v4i2.5011
6. Brown, C. F., et al. 2025. AlphaEarth Foundations: An embedding field model for accurate and efficient global mapping. arXiv:2507.22291
7. Pettersson, A., & Daoud, A. 2025. AlphaEarth embeddings for wealth prediction. arXiv:2511.01408
8. Jean, N., et al. 2016. Combining satellite imagery and machine learning to predict poverty. *Science* 353(6301). DOI: 10.1126/science.aaf7894
9. Yeh, C., et al. 2020. Using publicly available satellite imagery and deep learning to understand economic well-being in Africa. *Nature Communications* 11, 2583. DOI: 10.1038/s41467-020-16185-w
10. Chi, G., et al. 2022. Microestimates of wealth for all low- and middle-income countries. *Proceedings of the National Academy of Sciences* 119(3). DOI: 10.1073/pnas.2113658119
11. Roberts, D. R., et al. 2017. Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure. *Ecography* 40, 913–929. DOI: 10.1111/ecog.02881
12. Ploton, P., et al. 2020. Spatial validation reveals poor predictive performance of large-scale ecological mapping models. *Nature Communications* 11, 4540. DOI: 10.1038/s41467-020-18321-y
13. Chen, T., & Guestrin, C. 2016. XGBoost: A scalable tree boosting system. *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining (KDD 2016)*. DOI: 10.1145/2939672.2939785
14. Ke, G., et al. 2017. LightGBM: A highly efficient gradient boosting decision tree. *Advances in Neural Information Processing Systems 30 (NeurIPS 2017)*. Cited without a DOI; none verified.
15. Weiss, D. J., et al. 2018. A global map of travel time to cities to assess inequalities in accessibility in 2015. *Nature* 553, 333–336. DOI: 10.1038/nature25181
16. Kementerian Desa, Pembangunan Daerah Tertinggal, dan Transmigrasi. 2016. Peraturan Menteri Desa, Pembangunan Daerah Tertinggal, dan Transmigrasi Nomor 2 Tahun 2016 (Permendes No. 2 Tahun 2016). Regulation text not fetched; no DOI/URL verified.
17. Utami, & Wijayanto. 2022. *Jurnal Aplikasi Statistika & Komputasi Statistik*, Special Volume. No DOI retrieved. https://jurnal.stis.ac.id/index.php/jurnalasks/en/article/download/390/115/1499

# Figures

All figures are 300 dpi, regenerated from the final run (69-final-executed.ipynb); fig07 was regenerated from the final run, never copied. Captions state n, set and run.

![IDM score distribution](figures/fig01_idm_hist.png)

Figure 1. Distribution of the IDM score across 67,555 labelled villages (clean set, n = 67,555; final run).

![Sub-index distributions](figures/fig02_subindex_hist.png)

Figure 2. Distributions of the three sub-indices iks, ike and ikl (clean set, n = 67,555 per panel; final run).

![Covariate correlations](figures/fig03_cov_corr.png)

Figure 3. Correlations among the geospatial covariates and the IDM score (clean set, n ≈ 67,555 pairwise; final run).

![Mean IDM by province](figures/fig04_idm_by_province.png)

Figure 4. Mean IDM score by province, lowest to highest (36 provinces; clean set, n = 67,554; final run).

![Confusion matrix](figures/fig05_confusion_matrix.png)

Figure 5. Confusion matrix for the best status classifier (XGBoost) on the test set (n = 8,644; final run).

![Predicted versus true IDM](figures/fig06_pred_vs_true.png)

Figure 6. Predicted versus true IDM for the best regression model (XGBoost) on the test set (n = 8,644; final run).

![SHAP summary](figures/fig07_shap_summary.png)

Figure 7. SHAP summary for the best IDM model on 1,000 test rows (final run; regenerated, never copied).

![Feature importance](figures/fig08_feature_importance.png)

Figure 8. Top 20 features by XGBoost gain importance for the IDM model (train set, n = 48,978; final run).

![Geography decomposition](figures/fig09_geography_decomposition.png)

Figure 9. Geography decomposition: province-mean control R² 0.3106 vs coordinates-only 0.2282 vs embeddings-only 0.3652 vs covariates-only 0.4479 vs full 0.4537 (XGBoost, test set, n = 8,644; final run).

![Island transfer](figures/fig10_island_transfer.png)

Figure 10. Island transfer: notebook transfer experiment as built vs clean held-out magnitudes in both directions, with same-side controls within-Java 0.0392 and within-outer 0.4178 (final run).

![Ablation](figures/fig11_ablation.png)

Figure 11. Ablation: embeddings-only R² 0.3652 → embeddings plus covariates 0.4532 → survey sub-indices 0.9996, the trivial-route disclosure (LightGBM, test set, n = 8,644; final run).

![Per-class recall](figures/fig12_per_class_recall.png)

Figure 12. Per-class recall with Wilson 95% CIs, unweighted vs class-weighted classifiers (XGBoost test set, n = 8,644; ST n = 51; final run).

![CV and second split](figures/fig13_cv_second_split.png)

Figure 13. Cross-validation folds vs published split vs repeated splits: CV mean R² 0.5189, published test R² 0.4537, second split (seed 123) R² 0.5218, repeated splits 0.5548 / 0.5218 / 0.4548 — RMSE beside R² (final run).

![Calibration](figures/fig14_calibration.png)

Figure 14. Calibration: predicted-vs-true decile table (regression slope 0.8849, intercept 0.0880) and predicted-vs-true status distribution (XGBoost, test set, n = 8,644; final run).

# Data availability

Dataset: IDM 2024 village-level tabular, Indonesia, Kaggle yobelyuantomo/idm-2024-village-tabular (public; component licences: IDM labels ODC-By, AlphaEarth CC-BY 4.0, rest unstated — the dataset-level licence badge was not verified). Notebook: 69-final.ipynb (44 code cells, 0 markdown, 0 comments, 0 docstrings, 14 figures at 300 dpi), executed as 69-final-executed.ipynb in 6,538.5 s with 0 errors. Results: results_summary.csv (13 rows: 5 regression models, 2 classifiers, 3 ablations, 3 multi-task targets) plus the Phase 12 arm files (phase12_s1.csv, phase12_s2.csv, phase12_s3.csv, phase12_s4.csv, phase12_s5_deciles.csv, phase12_s6.csv, phase12_s6_per_class_recall.csv, phase12_s1_all_candidates.csv), each with a provenance column. Cleaned data: idm2024_clean.csv (67,554 rows, 90 columns). Calibration outputs: phase12_s5_proba.npz (test-set regression predictions and both classifiers' predict_proba, n = 8,644). Figures: figures/fig01–fig14, all 300 dpi. No model files exist (no saved parameters — the audit had to refit to get them); the final notebook is the reproducible build.

# Submission status

**NOT SUBMITTED.** Nothing has been submitted to any journal, and nothing has been submitted, published or modified on Kaggle or GitHub. Target venue: **PLOS ONE** — a broad-scope, open-access journal that publishes satellite-based poverty and development prediction as its core business, including benchmarks and evaluations rather than new models; verified genre precedents published there include Agyemang et al. 2023 (PLoS ONE 18(4): e0283938, DOI 10.1371/journal.pone.0283938), Goodman et al. 2025 (PLoS ONE 20(9): e0332193, DOI 10.1371/journal.pone.0332193) and Arribas-Bel et al. 2017 (PLoS ONE 12(5): e0176684, DOI 10.1371/journal.pone.0176684). Fallback: **Remote Sensing (MDPI)** — the specialist remote-sensing venue; verified precedent "A Two-Stage Approach to Improve Poverty Mapping Spatial Resolution" (Remote Sens. 2026, 18, 427, DOI 10.3390/rs18030427). Stretch: **Nature Communications** — only after S1, S2 and S3 exist (they now do) and only if the authors accept a likely rejection; verified precedents Yeh et al. 2020 (Nat Commun 11, 2583, DOI 10.1038/s41467-020-16185-w) and Ploton et al. 2020 (Nat Commun 11, 4540, DOI 10.1038/s41467-020-18321-y). No impact factors are stated (not verified); confirm APCs, waivers and impact factors at submission. This simulation does not guarantee acceptance at any venue and does not predict any journal's decision.

*Phase 12 corrected report. All numbers trace to the final notebook run (69-final-executed.ipynb) or to the cited phase record; no number, citation or DOI was fabricated.*
