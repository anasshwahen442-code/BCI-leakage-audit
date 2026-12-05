# BCI-leakage-audit

A small, reproducible audit of how evaluation choices and preprocessing leakage
inflate motor-imagery EEG decoding accuracy, plus a simple label-shuffle
"canary" check (`leakcheck.py`).

Author: Anas Shawah'en, Paramedic Department, Prince Hussein Bin Abdullah II
Academy of Civil Protection, Al-Balqa Applied University, Jordan.

Status: research prototype. Public data only, no patients, no online/real-time
system, no clinical claims.

## What this repository does

1. Compares within-session and cross-subject evaluation (CSP+LDA, AUC).
2. Measures the inflation caused by one leakage type: fitting CSP on all data
   (using labels) before cross-validation.
3. Provides `leakcheck.py`, a label-shuffle canary: run your whole evaluation on
   shuffled labels. Without real signal the score should sit at chance (0.5).

## Data

All data are public and downloaded automatically through MOABB (not included here).

| Dataset | MOABB class | Subjects used | Licence / source |
|---|---|---|---|
| BCI Competition IV 2a | BNCI2014_001 | 9 | CC BY-ND 4.0 (as listed on NEMAR) |
| Weibo 2014 | Weibo2014 | 10 | CC0 1.0 (as listed on NEMAR) |
| EEG Motor Movement/Imagery | PhysionetMI | first 20 | Open Data Commons Attribution v1.0 (PhysioNet) |

Task: left vs right hand imagery. Metric: ROC AUC. Original publications:
see References below.

## Main results (AUC, mean over subjects)

Within-session minus cross-subject (paired, per subject):

| Dataset | n | Mean diff | 95% CI | Holm p (Wilcoxon / permutation) |
|---|---|---|---|---|
| BNCI2014-001 | 9 | +0.070 | 0.035 to 0.115 | 0.012 / 0.013 |
| Weibo2014 | 10 | +0.046 | -0.006 to 0.095 | 0.129 / 0.238 |
| PhysionetMI | 20 | -0.024 | -0.107 to 0.051 | 0.729 / 0.573 |

Leakage inflation (CSP fitted before CV, 5-fold x 3 repeats):

| Dataset | Honest | Leaky | Mean inflation (95% CI) |
|---|---|---|---|
| BNCI2014-001 | 0.844 | 0.920 | 0.076 (0.024 to 0.138) |
| Weibo2014 | 0.807 | 0.959 | 0.152 (0.075 to 0.234) |
| PhysionetMI | 0.638 | 0.969 | 0.331 (0.259 to 0.400) |

On BNCI2014-001, inflation shrinks as the number of trials grows:
0.158 (40 trials), 0.106 (80), 0.084 (160), 0.076 (288).
Subjects with weaker signal show larger inflation.

Canary (shuffled labels): honest pipeline 0.500 (BNCI), 0.497 (Weibo);
leaky pipeline 0.685 and 0.783. Across 19 subjects the canary flagged the leaky
pipeline 19/19 times and raised 1 false alarm out of 19 honest runs (BNCI,
subject 3). A second model (Riemannian tangent space + feature selection,
BNCI2014-001) showed a smaller inflation (0.036), with 9/9 detections and
0/9 false alarms.

## Limitations

- Small samples (9, 10 and 20 subjects); one main model (CSP+LDA) plus one more.
- The canary detects label-dependent leakage only. It does not detect duplicated
  trials across folds or other leakage that survives label shuffling.
- Thresholds in `leakcheck.py` are provisional.
- Cross-subject results depend on dataset size and design; no general rule is claimed.

## Reproduce

```
pip install moabb scikit-learn matplotlib
python eval3.py
python eval_multi.py
python stats_tests.py
python leak_multi.py
python leak_subsample.py
python leak_canary.py
python validate_leakcheck.py
python riemann_check.py
```

First runs download data (about 10 GB in total for the three datasets).

## References

- Tangermann, M. et al. (2012). Review of the BCI Competition IV. Frontiers in Neuroscience, 6, 55. https://doi.org/10.3389/fnins.2012.00055
- Yi, W. et al. (2014). Evaluation of EEG oscillatory patterns and cognitive process during simple and compound limb motor imagery. PLoS ONE, 9(12). https://doi.org/10.1371/journal.pone.0114853
- Schalk, G., McFarland, D.J., Hinterberger, T., Birbaumer, N., Wolpaw, J.R. (2004). BCI2000: a general-purpose brain-computer interface (BCI) system. IEEE Transactions on Biomedical Engineering, 51(6), 1034-1043. Dataset: Schalk, G. (2009). EEG Motor Movement/Imagery Dataset (v1.0.0). PhysioNet. https://doi.org/10.13026/C28G6P
- Jayaram, V., Barachant, A. (2018). MOABB: trustworthy algorithm benchmarking for BCIs. arXiv:1805.06427

Dataset licences above are as listed on the NEMAR / PhysioNet pages; check the original source for the binding terms.

## Licence

Code: MIT (see LICENSE.txt). Datasets keep their own licences.