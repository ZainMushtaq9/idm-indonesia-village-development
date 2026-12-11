# Verification Checklist — Project 69: IDM Indonesia (Indeks Desa Membangun)

- **Project:** 69 — First Satellite-Embedding-Based Benchmark of the Indonesian Village Development Index (IDM) 2024 (`yobelyuantomo/idm-2024-village-tabular`)
- **Phase:** 14 — Final Quality Control (Phases 13/14/15 worker, 9 December 2026)
- **Delivery folder:** `~/workspace/master-research-audit/Project_69_IDM_Indonesia/Alg/`
- **Sources verified against:** `~/workspace/master-research-audit/working/69/final/` (executed final notebook, Phase 22 DOCX/PDF, REPORT-corrected.md, CSVs, JSONs, `phase12_s5_proba.npz`, `phase12_verification_log.md`, `phase22_crosscheck.md`, figures) and `~/workspace/master-research-audit/working/69/` (phase audit docs, `post_run_md5.txt`, `phase12_reexec_final_log.txt`); live project folder `~/workspace/kaggle-original/69-idm-indonesia/` for the originals check.
- **Method:** every check below was run programmatically against the Alg/ copies on 9 December 2026 (nbformat + Python `tokenize`/`ast` for the notebook; PIL for the PNGs; python-docx and `pdftotext`/`pdfinfo`/`pdfimages` for DOCX/PDF; md5/sha256 for byte-identity; CSV parser for row counts). No check result below is asserted from memory.

## 1. Per-deliverable QC results

### Deliverable 1 — Final notebook: `69-final.ipynb` — PASS

| Check | Result |
|---|---|
| Opens (JSON parse) | PASS — parses cleanly, nbformat 4.5 |
| Cell count / types | PASS — **44 cells, all code; 0 markdown cells** |
| Comments (programmatic count) | PASS — **0 comment tokens** (Python `tokenize`, all 44 cells); **0 source lines containing `#`** |
| Docstrings | PASS — **0 docstring-expression statements** (AST check) |
| Execution counts | PASS — **1–44 sequential, 0 error outputs**. This is the **executed** copy (the 66/68 precedent). |
| Inline images | PASS — **14 inline images**, all the 300-dpi saved PNGs (replaced from the lower-resolution headless renders; see §4 reconciliation 15) |
| Byte-identical to the Phase 12 executed notebook | PASS — md5 `6dbb0a5c29f122ec628a8908698b533a`, identical to `working/69/final/69-final-executed.ipynb` and to `working/69/final_run/69-final-run.ipynb`; size 4,482,903 bytes |
| Execution evidence | Phase 12 delivered run (attempt 3): `phase12_reexec_final_log.txt` — "status: SUCCESS / runtime_seconds: 6538.5 / execution_counts: [1..44] / errors: [] / kernel: python3 (venv_nb)". Attempt 1 failed at 2,293.9 s in cell 37 (S2) on a genuine code bug (`RandomState` has no `.integers` method; fixed to `.randint`, notebook rebuilt); attempt 2 killed by a runtime restart at ~2,487.6 s during cell 38 (S1) — discarded, re-run from scratch, no stitching. S1 search slimmed after the kill (25+13 → 16+10 candidates per model, same search space and seed) with a per-candidate checkpoint CSV added. See `phase12_verification_log.md`. |
| Stderr outputs | **1 stderr output, in exec 1** — a `TqdmWarning` (IProgress not found, jupyter/ipywidgets import warning from `tqdm/auto.py`). A warning, not an error; 0 error outputs in the notebook. Recorded, not a failure. |
| Re-execution in this phase | **NOT performed, by design** — the notebook already passed its full clean-kernel delivered run in Phase 12 (6,538.5 s, 0 errors). A re-execution is not required by the Phase 13/14/15 task and was not repeated here. The unexecuted source (`69-final.ipynb` in `working/69/final/`, 80,803 B, md5 `b11eeb68dae5c644bfe365451a0076dc`) was deliberately **not** shipped. |
| Last cell | PASS — final arm cell (S6, exec 44); the headline `results_summary.csv` is built from the in-notebook rows (provenance `phase12_final_run_corrected_base_reproduced`). |

### Deliverable 2 — `Project_Final_Report.docx` — PASS

| Check | Result |
|---|---|
| Opens (python-docx) | PASS — 217 paragraphs, 14 tables, 14 inline shapes |
| Sections | PASS — **14/14** present: Title block + 13 Heading 1s (Abstract, Keywords, 1. Introduction, 2. Related Work, 3. Research Gap and Contributions, 4. Materials and Methodology, 5. Experimental Setup, 6. Results, 7. Discussion, 8. Limitations and Threats to Validity, 9. Ethical Considerations, 10. Conclusion and Future Work, References). |
| Figures embedded | PASS — **14** inline shapes |
| Figure captions | PASS — **14/14** distinct caption numbers ("Figure 1" … "Figure 14") |
| Table captions | PASS — **14/14** distinct caption numbers ("Table 1" … "Table 14") |
| References | PASS — **17** reference-entry paragraphs ([1]–[17]) |
| Key numbers | PASS — 66-number DOCX↔PDF spot-check, 0 mismatches (see §2). Headline counts in the DOCX (paragraphs + tables): 0.4537 ×33, 0.5223 ×17, 0.4458 ×11, 0.5189 ×11, 0.3106 ×9, 0.4479 ×12, 0.0058 ×10, 0.4678 ×11, −0.2739 ×11, −0.3043 ×11, 0.5218 ×11, 0.9996 ×10, 0.9961 ×9. |
| Licence + status | PASS — "ODC-By" ×7 and "CC-BY 4.0" ×7 (component licences); "CC BY 4.0" ×2, both in negations; "NOT SUBMITTED" ×4 in body text |
| Banned-claim sweep | PASS — see §3 (all non-zero occurrences negated or in a disclosed-correction context) |
| Byte-identical to Phase 22 DOCX | PASS — md5 `669f924d69f9f8b534c73bd8469f9888`; size 2,865,192 bytes |

**Note on word counts:** the Phase 22 record is 12,749 words (content model). This phase's python-docx count is 12,766 words (paragraphs + tables, Python `split()`) — a 17-word counting-method difference (table-cell splitting), not a content difference; the key-number counts above match the Phase 22 record exactly (see §2 for the DOCX↔PDF agreement).

### Deliverable 3 — `Project_Final_Report.pdf` — PASS

| Check | Result |
|---|---|
| Pages | PASS — **39 pages** A4 (WeasyPrint 70.0; `pdfinfo` Page size 595.276 × 841.89 pts) |
| Embedded images | PASS — **14 unique embedded images** (`pdfimages -list`: 14 rows of type `image`, 14 distinct object IDs 151–177 odd; the 14 additional `smask` entries are the images' alpha masks, not figures; rendered at 316–526 ppi) |
| Sections | PASS — **14/14** present in the extracted text (title text, Abstract, Keywords, "1. Introduction" … "10. Conclusion", References) |
| Figure / table captions | PASS — all 14 figure captions and all 14 table captions present in the extracted text |
| Key numbers | PASS — 66-number DOCX↔PDF spot-check, 0 mismatches (see §2); every one of the 66 numbers occurs the same number of times in both outputs |
| Licence + status | PASS — "ODC-By" ×6 in raw extraction + 1 split across a line break = 7 (see §2 artefact note); "CC-BY 4.0" ×7; "CC BY 4.0" ×2, both negated; "NOT SUBMITTED" ×43 in extracted text (4 body + 39 running footers) |
| Banned-claim sweep | PASS — see §3 |
| Byte-identical to Phase 22 PDF | PASS — md5 `9a125496c6a03c40a998eb1eebb7aa1f`; size 3,201,612 bytes |

**Note on word counts:** `pdftotext` on the PDF repeats the running header/footer on every page, so a raw PDF word count exceeds the DOCX count. Counting/extraction artefact only; key-number counts are identical in both outputs. Not a QC failure.

### Deliverable 4 — `graphs/` (14 PNGs) — PASS

| Check | Result |
|---|---|
| Count | PASS — **14 PNGs** (fig01–fig14) |
| Resolution | PASS — **all 300 dpi** (PIL reports 299.9994 dpi for every file; pixel sizes 3,156×2,100 down to 1,898×1,869) |
| Byte-identity | PASS — **all 14 md5-identical** to the Phase 12 verified figures in `working/69/final/figures/` (and to `working/69/final_run/figures/`) |
| Figure list | fig01 IDM histogram; fig02 sub-index histograms; fig03 covariate correlation; fig04 IDM by province; fig05 confusion matrix; fig06 predicted vs true; fig07 SHAP summary; fig08 feature importance; fig09 geography decomposition; fig10 island transfer; fig11 ablation; fig12 per-class recall (Wilson CIs); fig13 CV / second split; fig14 calibration. |

### Deliverable 5 — `REPORT-corrected.md` — PASS

| Check | Result |
|---|---|
| Size / lines | PASS — 57,353 B; 292 lines (matches the Phase 12 record exactly) |
| Byte-identical to source | PASS — md5 `fc4d121d603a0f687e22ef40c1c3fd28`, identical to `working/69/final/REPORT-corrected.md` |
| Placeholders | PASS — 0 placeholders (Phase 12 record; file byte-identical) |
| References | PASS — 17 references (Phase 12 record); "NOT SUBMITTED" present; target PLOS ONE, fallback Remote Sensing (MDPI), stretch Nature Communications |

### Deliverables 6–18 — CSVs + JSONs + NPZ — PASS

| File | Result |
|---|---|
| `results_summary.csv` | PASS — 2,399 B, **13 data rows + header** (5 regression models, 2 classifiers, 3 ablations, 3 sub-index regressions), provenance column present on every row (`phase12_final_run_corrected_base_reproduced`); md5 `87714e2f15d64a3fb943aab05de37b4a`, byte-identical to source |
| `phase12_s1.csv` | PASS — 1,213 B, **4 data rows + header** (tuned XGBoost/LightGBM × regression/classification; best tuned LightGBM test R² 0.4678), provenance `phase12_final_run_arm_S1_tuned_baseline_best`; md5 `52699f616439154d72d18ff93ad9c8dd`, byte-identical |
| `phase12_s1_all_candidates.csv` | PASS — 13,958 B, **52 data rows + header** (16+16 regression, 10+10 classification), provenance `phase12_final_run_arm_S1_all_candidates`; md5 `592af79f1b54bb6921da9833cbd05a20`, byte-identical. Rebuilt from the 52 printed dict rows in cell 38 (see §4 reconciliation 14); the raw misaligned checkpoint file is not shipped. |
| `phase12_s2.csv` | PASS — 997 B, **6 data rows + header** (full / no-lonlat / lon-lat-only / covariates-only / embeddings-only × 2 models), provenance `phase12_final_run_arm_S2_no_coordinate_ablation`; md5 `0ebf0a7513d29f979dbc63c66475ba1c`, byte-identical |
| `phase12_s3.csv` | PASS — 737 B, **3 data rows + header** (seeds 7/123/2026; XGBoost R² 0.5548/0.5218/0.4548), provenance `phase12_final_run_arm_S3_repeated_splits`; md5 `63da35751c3ffd12a62b5492ef5b7c08`, byte-identical |
| `phase12_s4.csv` | PASS — 598 B, **3 data rows + header** (island-stratified, held-out-province, clean held-out island), provenance `phase12_final_run_arm_S4_island_stratified_and_heldout_province`; md5 `2367d365c83a403f7c7e4922be0e244d`, byte-identical |
| `phase12_s5_deciles.csv` | PASS — 706 B, **10 data rows + header** (calibration deciles), provenance `phase12_final_run_arm_S5_calibration`; md5 `0224547cd015ba10ce131d72468b41ff`, byte-identical |
| `phase12_s6.csv` | PASS — 736 B, **4 data rows + header** (class-weighted XGBoost/LightGBM × regression/classification; ST recall 0.1765 → 0.5098), provenance `phase12_final_run_arm_S6_class_weighted_classifier`; md5 `4291d129e6e6f7705726a3f26d88b53e`, byte-identical |
| `phase12_s6_per_class_recall.csv` | PASS — 1,664 B, **15 data rows + header** (per-class recalls, weighted vs unweighted), provenance `phase12_final_run_arm_S6_class_weighted_classifier`; md5 `e45bd9ce2883d555e98a09a086ed7d26`, byte-identical |
| `phase12_s1.json` … `phase12_s6.json` | PASS — all 6 valid JSON; keys checked (`best_rows` / `rows` / paired bootstrap / deciles / calibration / class-weighted); md5s `d3c79175cdac218d3e077f4b9a506a14`, `18dfba4b3ea90b6f60232b12ef30c5c5`, `c0264542d6c67d51e8e81a9b8288e74b`, `ae52fcf00545c0893bb0ad9d1f66edce`, `bfaa5e4743e5c2fd21474dd2244d4eaf`, `82b1af1e36cf9989d360713ac17ab14b`; byte-identical to sources |
| `phase12_arms_summary.json` | PASS — 10,703 B, valid JSON; headline + S1–S6 arms (S1 tuned LightGBM 0.4678; S2 ablation; S3 splits; S4 island; S5 calibration slope 0.8849; S6 ST recall 0.5098); md5 `38f2c6738f8dab5ed6ea8d023f50ac89`, byte-identical |
| `phase12_s5_proba.npz` | PASS — 762,194 B; keys `y_te_r`, `y_te_c`, `pred_reg_xgb`, `pred_cls_xgb` (all n = 8,644), `proba_xgb`, `proba_lgb` (both 8,644 × 5); md5 `ae6b7672a76f83b2b89fac66f724b360`, byte-identical |

### Deliverables 19–27 — Phase audit docs — PASS (all byte-identical to sources)

| File | Size (B) | md5 | Result |
|---|---|---|---|
| `phase2_dataset_audit.md` | 20,741 | `1d83b6cd5054ad62561c8b04a6de3096` | PASS |
| `phase3_code_audit.md` | 21,530 | `b542a4c1229ddb5f0487c352ebed6ca9` | PASS |
| `phase4_novelty.md` | 99,011 | `f86ef1843d3567d60535d4988f70e8d1` | PASS |
| `phase5_6_model_validation.md` | 50,433 | `7d9600518feed95dc370abc687f7f0be` | PASS |
| `phase7_8_graphs_consistency.md` | 68,898 | `9d149dcf1a2f192c7cad4dcfab226879` | PASS |
| `phase9_10_domain_robustness.md` | 100,068 | `a46788eba2504c80c6d94486bdfd583f` | PASS |
| `phase11_reviewer_simulation.md` | 136,588 | `2ca4068f2d52a0996e0bcb7f57f8609f` | PASS |
| `phase12_verification_log.md` | 20,291 | `ef1d6f49a1dd2916353aba13f9b3db4c` | PASS |
| `phase22_crosscheck.md` | 18,429 | `09c96f65b3ee527ae917d7c0213d6822` | PASS |

### Deliverable 28 — `README.md` — PASS

Delivery index: what each file is, headline results with their qualifications (0.4537 [0.4352, 0.4714] / 0.0711 / 0.0567; accuracy 0.5223 / macro-F1 0.4458; CV 0.5189 ± 0.0494 population std; LightGBM tied 0.4532 / 0.4536 macro-F1; geography decomposition province-mean 0.3106, covariates-only 0.4479, embeddings +0.0058; clean held-out island −0.2739/−0.3043; S1 tuned LightGBM 0.4678 as arm result only, headline stays fixed-configuration XGBoost 0.4537), the 17 Phase 12 reconciliations, licences as component licences ONLY (IDM labels ODC-By, AlphaEarth CC-BY 4.0 — dataset-level "CC BY 4.0" NOT verified, never stated as verified), target venue PLOS ONE, NOT SUBMITTED, Phase 11 MAJOR REVISION verdict, how to reproduce, how to verify checksums (`sha256sum -c SHA256SUMS.txt`), the deliverable-filename decision, the figures-folder name (`graphs/` per the 66/68 precedent), the not-shipped files, and the residuals. Headline numbers in the README were checked against the notebook/paper and the audit log. PASS.

### Deliverable 29 — `SHA256SUMS.txt` — PASS

SHA-256 checksums computed after all files were final (including this checklist and the README), covering every file in `Alg/` except `SHA256SUMS.txt` itself (a file cannot contain its own hash — standard practice, stated in the README). Verification: `cd Alg && sha256sum -c SHA256SUMS.txt` — **all files report OK** (see §5).

## 2. Headline numbers DOCX↔PDF (66 numbers, 0 real mismatches)

Counts are occurrences in the DOCX text (paragraphs + tables) vs the PDF extracted text. Minus signs were normalised (U+2212 → hyphen) before counting.

| Number | DOCX | PDF | Verdict |
|---|---|---|---|
| 0.4537 | 33 | 33 | OK |
| 0.4352 | 5 | 5 | OK |
| 0.4714 | 6 | 6 | OK |
| 0.0711 | 9 | 9 | OK |
| 0.0567 | 7 | 7 | OK |
| 0.5223 | 17 | 17 | OK |
| 0.4458 | 11 | 11 | OK |
| 0.5189 | 11 | 11 | OK |
| 0.0494 | 8 | 8 | OK |
| 0.4532 | 12 | 12 | OK |
| 0.4536 | 10 | 10 | OK |
| 0.5162 | 9 | 9 | OK |
| 0.3106 | 9 | 9 | OK |
| 0.4479 | 12 | 12 | OK |
| 0.0058 | 10 | 10 | OK |
| 0.2282 | 7 | 7 | OK |
| 0.3652 | 12 | 12 | OK |
| 0.3653 | 4 | 4 | OK |
| −0.2739 | 11 | 11 | OK |
| −0.3043 | 11 | 11 | OK |
| −0.1204 | 3 | 3 | OK |
| −0.6971 | 2 | 2 | OK |
| 0.4678 | 11 | 11 | OK |
| 0.4603 | 2 | 2 | OK |
| 0.0146 | 5 | 5 | OK |
| 0.0109 | 2 | 2 | OK |
| 0.0183 | 2 | 2 | OK |
| 0.5218 | 11 | 11 | OK |
| 0.0717 | 9 | 9 | OK |
| 0.5322 | 2 | 2 | OK |
| 0.5359 | 2 | 2 | OK |
| 0.4387 | 2 | 2 | OK |
| 0.8849 | 5 | 5 | OK |
| 0.0880 | 3 | 3 | OK |
| 0.1765 | 5 | 5 | OK |
| 0.5098 | 2 | 2 | OK |
| 0.9996 | 10 | 10 | OK |
| 0.9961 | 9 | 9 | OK |
| 0.4165 | 4 | 4 | OK |
| 0.3866 | 4 | 4 | OK |
| 0.1660 | 8 | 8 | OK |
| 0.4913 | 5 | 5 | OK |
| 0.5354 | 4 | 4 | OK |
| 0.4412 | 2 | 2 | OK |
| 0.0392 | 8 | 8 | OK |
| 0.4178 | 8 | 8 | OK |
| 0.0698 | 3 | 3 | OK |
| 0.4195 | 3 | 3 | OK |
| 0.5105 | 2 | 2 | OK |
| 0.0416 | 3 | 3 | OK |
| 0.5548 | 5 | 5 | OK |
| 0.4548 | 5 | 5 | OK |
| 0.5083 | 2 | 2 | OK |
| 0.4799 | 2 | 2 | OK |
| 0.0957 | 2 | 2 | OK |
| 0.3025 | 2 | 2 | OK |
| 0.0992 | 1 | 1 | OK |
| 0.0619 | 1 | 1 | OK |
| 0.532 | 13 | 13 | OK |
| 0.0194 | 5 | 5 | OK |
| 0.0702 | 3 | 3 | OK |
| 0.0558 | 2 | 2 | OK |
| 0.0707 | 3 | 3 | OK |
| 0.0564 | 2 | 2 | OK |
| 0.5010 | 2 | 2 | OK |
| 0.4958 | 2 | 2 | OK |

**66 numbers checked, 0 mismatches.** Two string-count deltas, both proven `pdftotext` line-break artefacts, NOT content drift (same artefacts the Phase 22 record documents): 'IDM labels ODC-By' (DOCX 7, PDF 6 — the 7th PDF occurrence is split across a line break as "ODC-" at the end of one line and "By" at the start of the next, raw extraction line 372) and 'statistically tied' (DOCX 8, PDF 7 — the 8th PDF occurrence is split across lines 750–751 as "statistically / tied"). The phrases are present in the PDF; only the extraction breaks them. 'NOT SUBMITTED': DOCX 4, PDF 43 (39 footers + 4 body) — expected. 'PLOS ONE': 2/2. 'Remote Sensing': 2/2. 'Nature Communications': 6/6.

## 3. Banned-claim sweep (both paper outputs) — PASS

22 banned claims (Phase 4 §6) + 18 corrected O-sentences (Phase 9+10 §21) checked in their banned forms against the DOCX text and the PDF extracted text. Result: no banned form appears as a claim. Counts that are non-zero are all in the disclosed, negated or corrected context, verified by reading each occurrence (matching the Phase 22 record):

- "Satellite-Embedding-Only" / "satellite-embedding-only": 0/0. The title is "Satellite-Embedding-Based" (Phase 11 §4.7 verbatim); "embeddings-only" is used only beside the 0.3652 number.
- "only satellite-derived information" / "satellite data alone predicts": 0/0. The paper says "satellite embeddings plus geospatial covariates" throughout.
- "best model by test": 3/3, ALL in the disclosed-correction context ("The original notebook selected the best model by test R2 / test accuracy; the corrected notebook selects by validation R2 / validation accuracy") — the approved corrected wording from REPORT-corrected.md §3.2. "best by test R": 0/0. "selected on the test set": 0/0.
- "state-of-the-art": 1/1, negated ("claims no state-of-the-art result"). "SOTA": 0/0.
- "90% is not reachable": 0/0. The 90% gate is scoped to "with these seven models as configured" everywhere (4 in DOCX, 2 in PDF extraction — the other 2 split across line breaks in the extraction).
- "CV confirms the test": 0/0. The paper states the CV never confirms the test numbers (test R² below the lowest CV fold).
- "generalises nationally": 3 in DOCX / 2 in PDF extraction (one split across a line break), ALL negated ("not evidence the model generalises nationally", "never claims the model generalises nationally").
- "can substitute for the IDM survey" / "can certify village status" / "can target village funds": 0/0. The bans appear as "not a substitute for the IDM survey" (2) and "not a village-targeting or certification tool" (2).
- "monitors the environmental dimension": 1/1, negated ("limits any claim that this approach monitors the environmental dimension of development").
- "The demo shows the model working": 0/0. The demo is labelled a convenience sample, "never quoted as evidence" (2/2).
- "first ML prediction of IDM" / "first IDM model": 0/0. "FT-Transformer and TabPFN were tested" / "deep models fail on IDM": 0/0 (stated as not run, no torch).
- "The embeddings are the main signal" / "development is visible in the embeddings": 0/0. The paper states the covariates carry most of the signal.
- "first telecom KG": 0/0. "CC BY 4.0, updated 2026-12-01": 0/0 (stale date never used).
- "what built-up surface and night lights mean in Java is not what they mean in Papua": 0/0 (mechanism sentence replaced by the O-18 corrected wording).
- "The model reads development mostly through": 0/0 (replaced by the O-15 corrected gain-importance wording).
- "CC BY 4.0" (space form, dataset licence): 2/2, BOTH in negations ("not as a single \"CC BY 4.0\"", "the dataset-level \"CC BY 4.0\" must never be read into it"). Never stated as the verified dataset licence. "CC-BY 4.0" (hyphen, the AlphaEarth component licence): 7/7.
- "first satellite-embedding benchmark": qualified by "as far as search can establish" (6 in DOCX; PDF extraction lower because of line-break splits) and "Kaggle Code-tab check pending" (2/2).
- "clean held-out": 14/14. "transfer experiment as built": 5/5. The notebook island numbers (−0.1204 / −0.6971) appear only as the test-reusing experiment as built, labelled as such; the clean held-out numbers (−0.2739 / −0.3043) are the headline island result.
- "NOT SUBMITTED": DOCX 4, PDF 43 (39 footers + 4 body).
- "PLOS ONE": 2/2 (target venue). "Remote Sensing": 2/2 (fallback). "Nature Communications": 6/6 (stretch, not attempted; S1–S3 exist as validation arms only). "statistically tied": 8 in DOCX, 7 contiguous in PDF extraction + 1 split across lines 750–751 (see §2). "0.4678" (tuned LightGBM, arm result): 11/11 — never presented as the headline.

## 4. Residuals carried (disclosed in the paper's Section 8, not hidden)

- **S7 Kaggle Code-tab live check NOT done** — no live browser for this subagent; no web search is claimed as a substitute. "First" stays qualified as "as far as search can establish (Code-tab check pending)".
- **S8 licence-badge live check NOT done** — same reason. The paper states component licences and that the dataset-level badge was not verified.
- **S9 Al Azies full text NOT FETCHABLE** — web search returned only the Garuda abstract; `browser.open` on the DOI URL failed with a network/DNS error and was not retried. The paper characterises Al Azies at abstract level only.
- **N1–N6 future work:** N1 transformer/TabPFN (no torch); N2 second IDM year; N3 per-province error figure; N4 thin-polygon sensitivity; N5 CV all models; N6 MLP group-aware early stopping.
- **Tuned LightGBM (0.4678) as arm result, not headline** — the headline stays the fixed-configuration XGBoost 0.4537 by the pre-stated validation rule; a future revision may need to decide whether the tuned configuration becomes the headline.
- **Inline images replaced, not raw:** the headless run stored 14 lower-resolution inline renders; the shipped notebook's 14 inline images are the 300-dpi saved PNGs (aspect-ratio matched per cell, all within 2%).
- **Test set spent on selection in the original notebook — CANNOT-FIX, disclosed.** The original project selected by test R² / test accuracy; the winner's-curse bound is 0.0000 and validation selection picks the same winners, but the procedure cannot be retroactively un-spent.
- **No torch in the ORIGINAL notebook environment** — no transformer arm was run; stated in the paper.
- **CANNOT-FIX X1–X6** (all disclosed in the paper §6, none claimed away): test set already spent; ~10% no-polygon + name-based crosswalk unmeasurable; single year; environmental dimension barely visible; publisher-computed embedding means; survey labels are the ground truth.
- **The 17 Phase 12 reconciliations** (11 from Phase 11 §0.1 + 6 new in Phase 12) are recorded in the README, not silently repaired — notably the embeddings-only 0.3652 (LightGBM) vs 0.3653 (XGBoost) model-labelled pair, the within-Java 0.0392 (same-side control) vs 0.0698 (headline-model subset) pair, the paired-bootstrap audit-vs-Phase-12 values (+0.0125 vs +0.0126; +0.1431 vs +0.1432), the misaligned raw S1 checkpoint file (not shipped; rebuilt candidates file shipped), and the S1 search slimming after the attempt-2 runtime-restart kill.

## 5. Originals integrity — PASS

`md5sum -c working/69/post_run_md5.txt` re-run from the original project folder (`~/workspace/kaggle-original/69-idm-indonesia/`, where the 31 listed files live): **31/31 OK, 0 FAILED.** No original file was modified, overwritten or deleted. Nothing was submitted, published or modified on Kaggle/GitHub.

## 6. Not shipped (recorded, not hidden)

- The `data` symlink in `working/69/final_run/` (points outside the delivery tree to `~/workspace/kaggle-original/69-idm-indonesia/data` — never shipped; the dataset is not part of the delivery).
- The unexecuted source notebook `69-final.ipynb` from `working/69/final/` (80,803 B, md5 `b11eeb68dae5c644bfe365451a0076dc`) — the executed copy is the deliverable.
- Working artefacts `build_paper69.py`, `crosscheck69.py`, `Project_Final_Report.html` and the Phase 12 execution logs (`phase12_reexec_final_log.txt`, `phase12_reexec_final_stdout.txt`) — all remain in `working/69/final/`, unedited.
- The raw misaligned S1 checkpoint `phase12_s1_all.csv` (stays in `final_run/` only; the rebuilt `phase12_s1_all_candidates.csv` is shipped — see §4).
- Nothing was excluded for carrying a wrong number.

## 7. Section 18 label proposal

**Proposed: VERIFIED WITH LIMITATIONS** — proposed by the Phases 13/14/15 worker; the coordinator/parent confirms the final label. The notebook executes clean (44/44, 0 errors, 6,538.5 s), MUST-FIX 12/12 done, S1–S6 executed with numbers, the paper cross-checks 0 mismatches over 676 numbers, and this phase's QC found 0 failures. NOT VERIFIED because (1) S7 Kaggle Code-tab live check not done (needs a live browser), (2) S8 licence-badge live check not done (needs a live browser), (3) S9 Al Azies full text not fetchable, (4) N1–N6 remain future work, (5) the tuned-vs-fixed headline decision (tuned LightGBM 0.4678 as arm result vs fixed-configuration XGBoost 0.4537 as headline) is still open, and (6) the test set was already spent on selection in the original notebook (CANNOT-FIX, disclosed). Full justification in §4 above and in the README.
