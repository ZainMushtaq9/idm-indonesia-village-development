# Phase 22 cross-check record — Project 69 (IDM Indonesia — Indeks Desa Membangun)

- Worker: Phase 22 subagent (depth 2/2), parent orchestrator 0eb536b7
- Date: 9 Dec 2026
- Builder: `working/69/final/build_paper69.py` — ONE content model renders both outputs
  (python-docx for DOCX + WeasyPrint 70.0 at `~/workspace/.venv-weasyprint/bin/weasyprint`
  for PDF from the same HTML). No hand edits to either output after the build.
  The builder lives in `final/` alongside the paper, per the task and the Project 68
  precedent. The first build passed the cross-check, so no rebuild was required.
  Title is the Phase 11 §4.7 retitle verbatim:
  "First Satellite-Embedding-Based Benchmark of the Indonesian Village Development Index
  (IDM) 2024: A Measured Partial Signal That Is Mostly Geography".

## Deliverables (working/69/final/)

| File | Size (bytes) | Pages |
|---|---|---|
| `Project_Final_Report.docx` | 2,865,192 | — (Word pagination, viewer-dependent) |
| `Project_Final_Report.pdf` | 3,201,612 | 39 (A4, pdfinfo) |
| `Project_Final_Report.html` | — | intermediate, same model |
| `build_paper69.py` | — | builder (single content model) |
| `crosscheck69.py` | — | cross-check script (this record's method) |
| `phase22_crosscheck.md` | — | this file |

- Word count (content model): 12,749 words.
- Sections: 14 exactly — Title, Abstract, Keywords, 1 Introduction, 2 Related Work,
  3 Research Gap and Contributions, 4 Materials and Methodology, 5 Experimental Setup,
  6 Results, 7 Discussion, 8 Limitations and Threats to Validity, 9 Ethical Considerations,
  10 Conclusion and Future Work, References. (13 H1 headings + the Title block;
  16 H2 subsections, 6 H3 subsections.)
- Tables: 14 (all 14 captions present in the PDF text; Table 3 has 3 occurrences —
  caption + 2 in-text pointers). Figures: 14 (all 14 captions present in the PDF text;
  all 14 verified 300-dpi PNGs from `final/figures/` embedded in both outputs —
  DOCX 14 inline shapes; PDF 14 image objects + 14 transparency masks via pdfimages).
- References: 17 (approved set only, from REPORT-corrected.md; Ke et al. 2017 cited
  WITHOUT a DOI — none verified, none constructed).

## Number verification before writing (Phase 22)

Every number was checked against `REPORT-corrected.md` (292 lines, zero placeholders,
17 references, §4.8 validation arms) and the executed final notebook
`69-final-executed.ipynb` (44 code cells, exec 1–44, 0 errors, runtime 6,538.5 s)
before the paper was written. Headline, model tables, CV folds, per-class table,
ablation, geography decomposition, island transfer, multi-task, feature importance,
demo, and all six validation arms (S1–S6) reproduce exactly from the corrected report,
the Phase 12 arm files (`phase12_s1–s6` CSVs/JSONs, `phase12_arms_summary.json`,
`phase12_s5_proba.npz`) and the final notebook's executed outputs; `results_summary.csv`
in `final/` was re-read and matches the paper's Tables 1, 2, 4 and 9 cell for cell.
Notebook re-verified in Phase 22: 44 code cells, 0 errors, execution counts 1–44.
All 14 figures re-verified 300 dpi (299.9994 dpi in file metadata, PIL).

A systematic sweep in Phase 22 compared all 666 distinct numeric tokens in the paper
against REPORT-corrected.md (Unicode minus normalised to ASCII hyphen). 100 tokens
were not found verbatim, all resolved below. No token was invented: every result
number traces to REPORT-corrected.md, to a Phase 12 arm file, or to the audit record,
labelled as such where audit-computed.

### Resolutions of the 100 non-verbatim tokens

**A. Tokenizer artefacts of the sweep itself (15 tokens).** The sweep regex's greedy
`[\d,]*` swallows a following comma, so in-text citations tokenize with it attached:
`0,`, `3,`, `4,`, `8,`, `9,`, `336,` (Weiss "333-336,"), `929,` (Roberts "913-929,"),
`6707,` (Nugraha "17, 6707,"), `2016,` (x3), `2017,` (x2), `2018,`, `2020,` (x2),
`2022,` — the bare numbers are all in REPORT-corrected.md. `-0.018` and `-0.07` are
my "+/-0.018" / "+/-0.07" against REPORT's "±0.018" / "~±0.07" — same values,
different sign rendering. `0.7340`, `0.5770`, `0.4920` are trailing-zero renderings
of arm-CSV values 0.734, 0.577, 0.492 (see group C).

**B. Section cross-references (15 tokens).** `4.9`, `5.1`, `5.2`, `5.3`, `5.4`, `5.5`,
`6.1`, `6.2`, `6.3`, `6.4`, `6.5`, `6.6`, `6.7`, `6.8`, `6.9` — "Section x.y" pointers
to this paper's own numbering (REPORT uses different section numbers), not results.

**C. Phase 12 arm-file values (58 tokens).** Values printed in the arm files but not
in REPORT prose; each verified in the named file:
- S2 (`phase12_s2.csv`): `0.4277`, `0.5121`, `0.5212`, `0.4920` (XGBoost accuracies),
  `75` (no-lonlat feature count).
- S1 (`phase12_s1.csv`): `0.5355`, `0.5375` (tuned classifier validation accuracies).
- S3 (`phase12_s3.csv`): `9,455`, `11,823` (test n, seeds 7/2026), `0.5486`, `0.5497`,
  `0.5579` (LightGBM accuracies).
- S4 (`phase12_s4.csv` / `phase12_arms_summary.json`): `0.0709`, `0.0706`
  (island-stratified RMSEs), `0.1059`, `0.0831` (clean held-out island RMSEs),
  `0.0716` (within-outer control RMSE).
- S5 (`phase12_s5_deciles.csv`): decile mean predicted/true IDM `0.5961`, `0.6198`,
  `0.6619`, `0.6598`, `0.6909`, `0.6955`, `0.7133`, `0.7193`, `0.7340`, `0.7408`,
  `0.7524`, `0.7576`, `0.7694`, `0.7762`, `0.7873`, `0.7942`, `0.8075`, `0.8109`,
  `0.8349`, `0.8575`; decile gaps `-0.0046`, `-0.0052`, `-0.0060`, `-0.0068` (x2);
  `868` (decile-10 n). The gaps also sit inside REPORT's stated range (deciles 2–8
  between -0.0069 and +0.0021).
- S6 (`phase12_s6_per_class_recall.csv`): per-class recalls `0.3366`, `0.3632`,
  `0.3874`, `0.4244`, `0.4571`, `0.4575`, `0.4953`, `0.4986`, `0.5012`, `0.5661`,
  `0.5667`, `0.6136`, `0.6313`, `0.5400`, `0.5255`, `0.5770`.
- `0.1031` — outer-to-Java transfer-experiment RMSE: Phase 9+10 §21 O-13 verbatim
  sentence (the original report.md §4.5 sentence); the transfer R² values replay
  exactly in Phase 12. (The companion accuracy 0.4167 from the same O-13 sentence is
  verified in Phase 9+10 §21 but is not used in the paper.)

**D. Audit-record values (7 tokens).**
- `1.9` — scikit-learn 1.9.1 (the sweep tokenizes "1.9.1" into "1.9" + "1");
  environment from `phase12_verification_log.md` §1 (xgboost 3.4.1, lightgbm 4.7.0,
  scikit-learn 1.9.1, 4 CPUs, 7 GB RAM). (`3.4` and `4.7` pass the sweep only
  because they coincide with REPORT section numbers §3.4/§4.7; their source is the
  same environment line, stated here honestly.)
- `109.0` — 109.0 min final-run runtime; `2,293.9`, `2,487.6` — attempt-1/attempt-2
  failure times; all from `phase12_verification_log.md` §1.
- `23` and `70%` — Yeh et al. 2020, "about 70% of spatial variation in village-level
  asset wealth across 23 African countries", Phase 11 §5.3.
- `96.77%` — Kemangi et al. 2025 SVM accuracy, Phase 4 §6 item 7 (Phase 4 table row 5).

**E. Direct derivations and identifiers (5 tokens).**
- `45%` — "explains 45% of IDM variance" (§7), direct derivation from headline R² 0.4537.
- `5439` — author's email local part (zainmushtaq5439@gmail.com).
- `10,677`, `10,799` — bare table-cell renderings of test-n values REPORT states in
  prose ("test n = 10,677, ...", "test n = 10,799, RMSE 0.0717"); confirmed in
  `phase12_s4.csv` / `phase12_s3.csv`. (`11,823`, `9,455` are group C above.)

## DOCX-vs-PDF cross-check (method)

Text extracted from DOCX (python-docx: paragraphs + all table cells) and from PDF
(pdftotext -layout), whitespace/unicode normalised, then the occurrence count of
every distinct numeric token (676 tokens) compared between the two outputs.

- Result: 0 numeric mismatches in content. All 40 flagged deltas are the PDF footer
  ("Project 69 ... | NOT SUBMITTED - Page N of 39", repeated on all 39 pages), proven:
  `39` DOCX=0 PDF=40 (39 x "of 39" + 1 x "Page 39"); `69` DOCX=3 PDF=42 (39 footers
  + 3 body); every small integer 1–38 is +1 in the PDF ("Page N"), and `21`, `24`,
  `27`, `28`, `31`, `32`, `33`, `34`, `35` occur in the PDF only as page numbers.
  "Page N of 39" occurs 39 times in the PDF text. No content number differs.
- 2 flagged string-count deltas, investigated and proven pdftotext line-break
  artefacts, NOT content drift (no rebuild needed):
  1. 'IDM labels ODC-By' (DOCX 7, PDF 6): the 7th PDF occurrence is split across a
     line break as "ODC-" at the end of one line and "By" at the start of the next
     (raw extraction, line 372). The phrase is present in the PDF; only the
     extraction breaks it.
  2. 'first satellite-embedding benchmark' (DOCX 3, PDF 2): the 3rd PDF occurrence
     is split across a line break as "satellite- embedding" (raw extraction, lines
     179-180). The phrase is present in the PDF; only the extraction breaks it.
- 'NOT SUBMITTED': DOCX 4, PDF 43 — expected: the PDF footer repeats on all 39 pages
  (39) + 4 body occurrences. (DOCX paragraph extraction does not include the footer
  text, which also carries NOT SUBMITTED.)
- 'Table 3.': DOCX 3, PDF 3 (caption + two in-text pointers; equal in both).
- All 14 section headings: 1 occurrence each in both outputs (Abstract 3 in both:
  heading + 2 in-text mentions). All 14 table captions and all 14 figure captions:
  1 occurrence each in both outputs.

## Banned-claim sweep (both outputs)

22 banned claims (Phase 4 §6) + 18 corrected O-sentences (Phase 9+10 §21) checked
in their banned forms. Result: no banned form appears as a claim. Counts that are
non-zero are all in the disclosed, negated or corrected context, verified by reading
each occurrence:
- "Satellite-Embedding-Only" / "satellite-embedding-only": 0 in both outputs. The
  title is "Satellite-Embedding-Based" (Phase 11 §4.7 verbatim); "embeddings-only"
  is used only beside the 0.3652 number.
- "only satellite-derived information" / "Using only satellite-derived information":
  0. "satellite data alone predicts": 0. "satellite-only number": 0. The paper says
  "satellite embeddings plus geospatial covariates" throughout.
- "best model by test": 3 in both outputs, ALL in the disclosed-correction context
  ("The original notebook selected the best model by test R2 / test accuracy; the
  corrected notebook selects by validation R2 / validation accuracy") — the approved
  corrected wording from REPORT-corrected.md §3.2. "best by test R": 0. "selected on
  the test set": 0. "best honest model": 0. "XGBoost is the best model with test":
  0. "XGBoost is again best": 0. "Both beat the majority-class baseline of 0.3388": 0.
- "state-of-the-art": 1 in both outputs, negated ("claims no state-of-the-art
  result"). "SOTA": 0.
- "90% is not reachable": 0. The 90% gate is scoped to "with these seven models as
  configured" everywhere (4 occurrences in both outputs).
- "CV confirms the test" / "CV validates the headline" / "cross-validation confirms":
  0. The paper states the CV never confirms the test numbers (test R2 below the
  lowest CV fold).
- "generalises nationally": 3 in both outputs, ALL negated ("not evidence the model
  generalises nationally", "never claims the model generalises nationally").
- "can substitute for the IDM survey" / "can certify village status" / "can target
  village funds": 0. The bans appear as "not a substitute for the IDM survey" (2),
  "not a village-targeting or certification tool" (2), and the §9 targeting ban.
- "monitors the environmental dimension": 1 in both outputs, negated ("limits any
  claim that this approach monitors the environmental dimension of development").
- "The demo shows the model working": 0. The demo is labelled a convenience sample,
  "never quoted as evidence" (2 in both outputs).
- "first model on this data in any form": 1 in both outputs, in the disclaimer
  ("It is not a claim of the first model on this data in any form").
- "first ML prediction of IDM" / "first IDM model": 0. "FT-Transformer and TabPFN
  were tested" / "deep models fail on IDM": 0 (stated as not run, no torch).
- "The embeddings are the main signal" / "development is visible in the embeddings":
  0. The paper states the covariates carry most of the signal.
- "first telecom KG": 0. "CC BY 4.0, updated 2026-12-01": 0 (stale date never used).
- "what built-up surface and night lights mean in Java is not what they mean in
  Papua": 0 (mechanism sentence replaced by the O-18 corrected wording).
- "The model reads development mostly through": 0 (replaced by the O-15 corrected
  gain-importance wording).
- "CC BY 4.0" (space form, dataset licence): 2 in both outputs, BOTH in negations
  ("not as a single \"CC BY 4.0\"", "the dataset-level \"CC BY 4.0\" must never be read
  into it"). Never stated as the verified dataset licence. "CC-BY 4.0" (hyphen, the
  AlphaEarth component licence): 7 in both outputs.
- "first satellite-embedding benchmark": DOCX 3, PDF 2 in extraction (line-break
  artefact — see above); all 3 present in the PDF, each qualified by "as far as search
  can establish" (6 occurrences in both outputs) and "Kaggle Code-tab check pending"
  (2 in both outputs).
- "clean held-out": 14 in both outputs. "transfer experiment as built": 5 in both
  outputs. The notebook island numbers (-0.1204 / -0.6971) appear only as the
  test-reusing experiment as built, labelled as such; the clean held-out numbers
  (-0.2739 / -0.3043) are the headline island result.
- "NOT SUBMITTED": DOCX 4, PDF 43 (39 footers + 4 body).
- "PLOS ONE": 2 in both outputs (target venue). "Remote Sensing": 2 in both (fallback).
  "Nature Communications": 6 in both (stretch, not attempted; S1–S3 exist as validation
  arms only). "statistically tied": 8 in both. "0.4678" (tuned LightGBM, arm result):
  11 in both outputs — never presented as the headline.

## Required statements (Abstract, Limitations, Conclusion)

Present in the Abstract AND in Section 8 (Limitations), and in Section 10
(Conclusion) where the task requires it:
- The geography decomposition beside every headline: province-mean 0.3106 (68% of the
  headline), coordinates-only 0.2282, covariates-only 0.4479, embeddings +0.0058
  (XGBoost; +0.0119 LightGBM; paired 95% CI [-0.0002, +0.0119] includes zero),
  village-level signal beyond province identity 0.1431 R².
- Headline with CIs and the LightGBM tie: XGBoost test R² 0.4537 [0.4352, 0.4714] /
  RMSE 0.0711 / MAE 0.0567; accuracy 0.5223 / macro-F1 0.4458; LightGBM tied
  (R² 0.4532, accuracy 0.5162, macro-F1 0.4536); CV R² 0.5189 ± 0.0494 (population
  std); second split R² 0.5218 at RMSE 0.0717.
- 90% NOT reached — established ONLY for the seven models as configured (best
  bootstrap upper bound 0.4714; best test accuracy 0.5223, upper bound 0.5329);
  tuned arm best 0.4678, still 0.4322 short.
- Test set already spent on selection in the original notebook (CANNOT-FIX) —
  disclosed in Sections 5.1 and 8; the corrected notebook selects by validation
  R² / validation accuracy only.
- CV is NOT an independent confirmation of the test numbers (test R² below the
  lowest CV fold 0.4661); repeated splits mean 0.5105 ± 0.0416 (XGBoost).
- S1–S6 validation arms executed: tuned LightGBM 0.4678 (+0.0146); no-coordinate
  ablation; repeated splits 0.5548/0.5218/0.4548; island-stratified 0.5322/0.5359,
  held-out-province 0.4387, clean held-out island -0.2739/-0.3043; calibration
  (slope 0.8849, intercept 0.0880, decile table); class-weighted ST recall
  0.1765 → 0.5098 at 0.014 accuracy cost.
- ST recall 0.18 (Wilson [0.096, 0.303], n = 51), +0.099 over-rating of the poorest
  villages, calibration slope 0.8849 — with the targeting/certification/
  survey-replacement ban stated in the Abstract, §7, §8 and §9.
- Venue: target PLOS ONE; fallback Remote Sensing (MDPI); stretch Nature
  Communications (only after S1, S2, S3 — all now exist as validation arms, but
  reported as validation experiments, not a new result, so the stretch is not
  attempted).
- Residuals disclosed in Section 8: S7 Kaggle Code-tab live check (not done, needs a
  live browser); S8 licence-badge live check (not done); S9 Al Azies full text not
  fetchable (characterised from the published abstract only); N1–N6 future work;
  tuned LightGBM (0.4678) as arm result, not headline.
- Licence: component licences ONLY (IDM labels ODC-By, AlphaEarth CC-BY 4.0, rest
  unstated); the dataset-level licence badge was not verified; the dataset-level
  "CC BY 4.0" is never stated as verified (P2-1 unresolved).

## Citations that could not be fully verified

- Ke et al. (2017): no DOI was retrieved for this paper; it is cited without one,
  as in the corrected report; flagged inside the reference.
- Kementerian Desa PDT (2016), Permendes No. 2 Tahun 2016: regulation text not
  fetched; no DOI/URL verified; flagged inside the reference.
- Utami & Wijayanto (2022): no DOI retrieved; cited with the verified journal URL,
  as in the corrected report.
- Al Azies (2024): characterised from the journal's published abstract only (full
  text not fetchable, S9); its evaluation design beyond accuracy is unverified.
- All other reference DOIs/URLs are as verified in REPORT-corrected.md / Phase 4.
  No DOI was constructed or invented.
- The bootstrap CIs, paired bootstrap differences, Wilson CIs, winner's-curse bound
  (0.0000), seed ranges and the S3/S4/S5/S6 arm values are audit-computed
  (Phases 5+6 / 9+10 / 12) and are labelled audit-computed wherever they appear.
- Two paired-bootstrap estimates for full-minus-no-lonlat are both carried, with
  their provenance stated: the audit's +0.0125 [0.0046, 0.0208] (Abstract) and the
  Phase 12 re-run +0.0126 [0.0043, 0.0209] (§6.3–6.4); the same for
  full-minus-province-mean (+0.1431 [0.1262, 0.1602] audit vs +0.1432 [0.1262,
  0.1600] Phase 12) — the same numbers to the third decimal, Monte Carlo noise
  from different RNG draws.

## Originals integrity (Phase 22 re-run)

`md5sum -c working/69/post_run_md5.txt` re-run from the original project folder
(`~/workspace/kaggle-original/69-idm-indonesia/`, where the 31 listed files live):
**31/31 OK, 0 FAILED.** (Running it from `working/69/` or `working/69/reexec/`
cannot work: the listed paths are relative to the original project folder; from
`reexec/` only the 12 files mirrored there verify. The 31/31 result above is from
the original folder itself.) No original file was modified, overwritten or deleted.
Nothing was submitted, published or modified on Kaggle/GitHub.
