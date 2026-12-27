# Age-Stratified Audit of Calibration, Conformal Uncertainty, and Explanation Stability in Multi-Label ECG Classification on PTB-XL

Research code for an age-stratified reliability audit of a literature-competitive 12-lead ECG classifier on the PhysioNet **PTB-XL v1.0.3** database.

**Authors:** Harshit Tandon (Chandigarh University), Bhekumuzi M. Mathunjwa (Yuan Ze University), Rachit Ranka (Chandigarh University), Muammar Sadrawi (Universitas Bio Scientia Internasional Indonesia)

**Archived release:** v1.2.0, code and trained checkpoints, Zenodo DOI [10.5281/zenodo.25553024](https://doi.org/10.5281/zenodo.25553024)

> Most ECG deep-learning papers report a single pooled accuracy figure. That number says nothing about whether a model's confidence can be trusted, or whether it serves older patients as well as younger ones. This repository accompanies a manuscript that audits one such classifier along three axes a pooled number leaves untested — **calibration, distribution-free (conformal) uncertainty, and explanation stability** — each measured inside four age bands (`<40`, `40–65`, `65–80`, `80+`) rather than on the population average.

---

> **⚠️ Correction, 2026-12-11**
>
> An external review of this code found three defects, and one of them
> invalidates a headline result of release **v1.0.0**. The **age-conditional
> (Mondrian) conformal result is withdrawn**: the set-size gradient it reported
> (`1.42 → 2.98`) was an artefact of an invalid conformal quantile, and under
> the corrected rule that gradient **reverses sign**. The summary below is the
> corrected version.
>
> **Read [ERRATUM.md](ERRATUM.md) before using any number from this
> repository or from the accompanying manuscript.** It lists each defect, the
> corrected values, and which conclusions survive. Release **v1.1.0**
> (2026-12-16) contains the corrected pipeline (`analysis/15`, `analysis/16`)
> and its results, and the manuscript has been revised to match.

## Summary of findings

The ensemble matches published single-model discrimination, and every
reliability measure below degrades with patient age.

| Metric | Youngest (`<40`) | Oldest (`80+`) | Trend |
|---|---|---|---|
| Macro-AUC (held-out test) | 0.929 | 0.877 | flat until 80+, then drops |
| Exact-match accuracy (fixed 0.5 rule) | 76.4% | 34.1% | monotone decline |
| Expected calibration error (after temperature scaling, 15 bins) | 0.044 | 0.133 | +0.016 / decade |
| Mean conformal prediction-set size (split-conformal, α = 0.10) | 1.30 | 2.68 | +0.236 labels / decade |

Headline discrimination: **macro-AUC 0.9245** (95% CI [0.9176, 0.9315]), macro-AUPRC 0.8150, F-max 0.7467 — on par with published single models and ~0.010 below the published six-model ensembles. (F-max here is the macro F1 maximised over a 0.05 threshold grid on the uncalibrated ensemble; `review_closeout_metrics.json` stores 0.7463 for the temperature-scaled ensemble on a 0.01 grid. Both have been called "F-max" — see [ERRATUM.md](ERRATUM.md).)

Set-size slopes are per-record OLS with PTB-XL's 34 top-coded (`age = 300`)
records excluded (`n = 2164`); including them flattens every slope by about
2.4x. Intervals come from a bootstrap over **patients**, not records.

The age gradient in the split-conformal set size and in calibration error:

- **survives confound control** — adjusting for four signal-quality covariates attenuates the set-size slope by 3.6%, and in-band SNR is not associated with age (Spearman ρ = −0.007, p = 0.74);
- **reproduces on a classical baseline** — a Random Forest on 173 handcrafted features (macro-AUC 0.8837) traces the same monotone decline in exact-match accuracy (73.2% → 31.8%), so the effect lives in the data, not one architecture;
- **holds across four training seeds** with all three ensemble members reseeded.

About **31%** of the surviving set-size gradient is older patients genuinely
carrying more diagnoses (mean label count rises 1.09 → 1.50), not the model
being less certain. The model's own contribution is the false-positive load
`|S\Y|`, which rises **+0.167 labels per decade** [+0.149, +0.185]; that is the
term an age claim about model uncertainty should be stated on. See
[ERRATUM.md](ERRATUM.md#a-caveat-that-was-missing-and-still-applies).

Two results are reported as negative results: per-band ("Mondrian") recalibration **fails** — the **youngest** band's calibration cells are too small to support α = 0.10 (8 positives each for MI, STTC and HYP, against the 9 required), so three of its five cells have no valid 90% threshold — and **explanation stability does not degrade** with age (split-half Integrated-Gradients rank correlation 0.980 vs. 0.955 for confident vs. unconfident elderly cases; Wilcoxon p = 0.125, 5 paired classes, underpowered by construction).

---

## Methodology at a glance

- **Dataset:** PTB-XL v1.0.3 (21,799 records, 18,869 patients, 100 Hz, 10-second 12-lead), five diagnostic superclasses (NORM, MI, STTC, CD, HYP), multi-label.
- **Splits:** patient-disjoint TRAIN / VALIDATION / CONFORMAL_CALIBRATION / TEST from PTB-XL's native 10-fold structure; the calibration split is never used for model selection.
- **Model:** AUC-weighted soft-voting ensemble of a demographic-fused dual-branch CNN, InceptionTime1D, and ResNet1D-101.
- **Uncertainty:** per-class temperature scaling + split-conformal and age-conditional (Mondrian) conformal prediction at α = 0.10.
- **Statistics:** 1,000-resample paired bootstrap on every headline metric; Kruskal–Wallis, Spearman, and HC0-robust OLS slopes for every age-stratified claim.
- **Explainability:** Integrated Gradients and Grad-CAM-1D with a lead-ablation faithfulness test and a model-randomization sanity check.

---

## Repository structure

```text
.
├── notebooks/                 # Numbered, ordered research pipeline (01–14) + run-order README
│   ├── 01_Data_Preparation.ipynb
│   ├── 02_3Model_Heterogeneous_Ensemble.ipynb
│   ├── 03_Optimized_Best_Model.ipynb            # AUC-weighted ensemble + per-class thresholds
│   ├── 03b_hyp_augmentation_ablation.ipynb
│   ├── 04_ResNet18_vs_Transformer_Baseline.ipynb
│   ├── 05_Calibration_and_Uncertainty.ipynb     # Reliability/ECE, temperature scaling, conformal
│   ├── 06_Explainability.ipynb
│   ├── 07_Statistical_Robustness.ipynb
│   ├── 08_Improved_Ensemble.ipynb
│   ├── 09_RandomForest_Baseline.ipynb
│   ├── 10_Final_Hypothesis_and_Rigor.ipynb
│   ├── 11_Confound_Control_and_Trend_Tests.ipynb
│   ├── 12_XAI_Elderly_Confidence_Pairs.ipynb
│   ├── 13_MultiSeed_Replication.ipynb           # Anchor reseeding
│   └── 14_Full_Ensemble_MultiSeed.ipynb         # All three members reseeded
├── analysis/                  # Standalone scripts mirroring notebooks 11–14
│   ├── lib/                   # One implementation per quantity (conformal, decisions, calibration)
│   ├── 15_corrected_pipeline.py   # Corrected pipeline + before/after against the released run
│   └── external/              # Independently written re-run, read-only (see ERRATUM.md)
├── outputs/
│   ├── dataset_validation/    # Archived metric JSONs — the authoritative numbers (see below)
│   ├── cached_probabilities/  # Per-member probabilities for VAL/CAL/TEST, 4 seeds (~2.4 MB)
│   ├── figures/               # Research figures (PNG)
│   └── rf_baseline/           # Random Forest baseline artifacts
├── data/processed/            # Derived metadata (MASTER_RESEARCH_METADATA.csv, manifest, label CSVs)
├── docs/                      # Pipeline reference and engineering log
├── ERRATUM.md                 # Corrections to release v1.0.0 — read this first
└── README.md
```

### Authoritative numbers

Every figure in the manuscript is read from one of the archived metric files under `outputs/dataset_validation/`:

| File | Contents |
|---|---|
| `review_closeout_metrics.json` | Headline discrimination, conformal, per-band temperature |
| `11_confound_and_trend_tests.json` | Signal-quality covariates, confound-adjusted trend tests, calibration-resampling stability |
| `12_xai_pair_cases.json` | Elderly confident/unconfident attribution case pairs |
| `13_multiseed_replication.json` | Anchor reseeding |
| `14_full_ensemble_multiseed.json` | Full three-member reseeding (supersedes the ensemble column of `13`) |
| `15_corrected_pipeline.json` | **Corrected** conformal pipeline, the before/after against the released run, and the agreement check against the independent re-run — the source for every number in [ERRATUM.md](ERRATUM.md) |

Where `15_corrected_pipeline.json` and an earlier file disagree, the corrected
file is authoritative. The conformal numbers in `review_closeout_metrics.json`
and in the `11`/`13`/`14` files were produced by the defective quantile and are
kept only so the correction can be traced.

---

## Reproducing the results

**The corrected conformal results need none of this.** They re-derive from the
tracked probability cache in seconds, on CPU, with no PTB-XL download and no
checkpoints:

```bash
python -I analysis/15_corrected_pipeline.py   # writes 15_corrected_pipeline.json
```

To reproduce the full pipeline from raw data instead:

1. Obtain **PTB-XL v1.0.3** from PhysioNet (see *Data availability*) and place it at the repository root.
2. Create the environment: Python 3.12, PyTorch 2.x, NumPy, SciPy, scikit-learn.
3. Run `notebooks/01_Data_Preparation.ipynb` to build the patient-disjoint splits and cached arrays, then the remaining notebooks in order (see `notebooks/README.md`).
4. The four manuscript analyses (11–14) are also runnable as standalone scripts in `analysis/`. Each re-derives the full calibration and conformal pipeline from the saved checkpoints and asserts agreement with the archived JSON before computing anything new.

Global seed `42` is used throughout; all reported runs are CPU-deterministic given the released checkpoints.

> **Note on large files.** Raw PTB-XL waveforms, cached `.npy` arrays, and model checkpoints (`.pth`) are **not** tracked in this repository (they are large and regenerable). A fresh clone will not contain them; run notebook 01 after downloading PTB-XL to reconstruct the derived data, and the training notebooks to reproduce the checkpoints.
>
> The one exception is `outputs/cached_probabilities/` (~2.4 MB), which **is**
> tracked: the per-member probabilities for the validation, calibration and test
> splits, for seed 42 and the three reseeded runs. They let
> `analysis/15_corrected_pipeline.py` re-derive every corrected number in
> seconds, with no checkpoints and no GPU. `PROVENANCE.json` there records the
> environment and the reproduction receipts.

---

## Data availability and ethics

This study uses **PTB-XL v1.0.3**, publicly available from PhysioNet under a Creative Commons Attribution 4.0 licence (Wagner et al., 2020; Goldberger et al., 2000). No data were collected for this study and no raw PTB-XL data are redistributed here. The record-count difference against the original PTB-XL publication (21,799 vs. 21,837) reflects an upstream de-duplication fix documented in the v1.0.3 changelog.

PTB-XL is fully de-identified and publicly released; no IRB approval or individual consent was required for this secondary analysis, and no attempt was made to re-identify any subject. This work reports subgroup performance disparities for research purposes; **it does not propose a deployable clinical device, and none of the results should be used to guide patient care.**

---

## Citation

If you use this code or its findings, please cite the accompanying manuscript:

```bibtex
@misc{tandon2026agestratified,
  title  = {Age-stratified audit of calibration and conformal uncertainty
            in multi-label {ECG} classification on {PTB-XL}},
  author = {Tandon, Harshit and Mathunjwa, Bhekumuzi M. and Ranka, Rachit
            and Sadrawi, Muammar},
  year   = {2026},
  note   = {Manuscript in preparation}
}
```

To cite the code and trained models themselves:

```bibtex
@software{tandon2026agestratified_code,
  title     = {Age-stratified audit of calibration and conformal uncertainty
               in multi-label {ECG} classification on {PTB-XL}: code and
               trained models},
  author    = {Tandon, Harshit and Mathunjwa, Bhekumuzi M. and Ranka, Rachit
               and Sadrawi, Muammar},
  year      = {2026},
  version   = {v1.2.0},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.25553024}
}
```

Please also cite the PTB-XL dataset: Wagner, P. et al. (2020), *PTB-XL, a Large Publicly Available Electrocardiography Dataset*, Scientific Data 7, 154.

## License and trained models

The code is released under the MIT License (see [LICENSE](LICENSE)). The trained
checkpoints of all ensemble members (seed 42 and seeds 1, 7, 13), plus the HYP
ablation model, are archived together with the v1.2.0 code on Zenodo
([10.5281/zenodo.25553024](https://doi.org/10.5281/zenodo.25553024)) and are also attached to the GitHub releases
[v1.1.0](https://github.com/HArTan9124/Age-Stratified-Audit-of-Calibration/releases/tag/v1.1.0)
and [v1.0.0](https://github.com/HArTan9124/Age-Stratified-Audit-of-Calibration/releases/tag/v1.0.0)
(the same files in all three; the checkpoints did not change between releases, and the
`SHA256SUMS.txt` on Zenodo lists their checksums). Place them in
`outputs/` to rerun the notebooks. PTB-XL itself (CC BY 4.0) is not redistributed here.
