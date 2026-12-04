import warnings
warnings.filterwarnings("ignore")

import mne
mne.set_log_level("ERROR")

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon, spearmanr
from moabb.datasets import BNCI2014_001, Weibo2014, PhysionetMI
from moabb.paradigms import LeftRightImagery
from mne.decoding import CSP
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import LabelEncoder

jobs = [(BNCI2014_001(), 9), (Weibo2014(), 10), (PhysionetMI(), 20)]
paradigm = LeftRightImagery()

rows = []
for dataset, n in jobs:
    for subject in dataset.subject_list[:n]:
        try:
            X, y, meta = paradigm.get_data(dataset=dataset, subjects=[subject])
            y = LabelEncoder().fit_transform(y)
            cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=42)

            honest = make_pipeline(CSP(n_components=8), LDA())
            s_h = cross_val_score(honest, X, y, cv=cv, scoring="roc_auc").mean()

            feats = CSP(n_components=8).fit_transform(X, y)
            s_l = cross_val_score(LDA(), feats, y, cv=cv, scoring="roc_auc").mean()

            rows.append({"dataset": dataset.code, "subject": subject,
                         "n_trials": len(y), "honest": s_h, "leaky": s_l,
                         "inflation": s_l - s_h})
            print(dataset.code, "subject", subject, "done", flush=True)
        except Exception as e:
            print("FAILED:", dataset.code, subject, type(e).__name__, e, flush=True)

df = pd.DataFrame(rows)
df.round(4).to_csv("results_leak_multi.csv", index=False)

rng = np.random.default_rng(0)
summary = []
for name, g in df.groupby("dataset"):
    d = g["inflation"].to_numpy()
    boots = rng.choice(d, size=(10000, len(d)), replace=True).mean(axis=1)
    try:
        p_w = wilcoxon(d).pvalue
    except ValueError:
        p_w = np.nan
    rho, p_rho = spearmanr(g["honest"], g["inflation"])
    summary.append({"dataset": name, "n_subjects": len(g),
                    "mean_trials": g["n_trials"].mean(),
                    "mean_honest": g["honest"].mean(),
                    "mean_leaky": g["leaky"].mean(),
                    "mean_inflation": d.mean(),
                    "ci95_low": np.percentile(boots, 2.5),
                    "ci95_high": np.percentile(boots, 97.5),
                    "p_wilcoxon": p_w,
                    "spearman_honest_vs_inflation": rho,
                    "p_spearman": p_rho})
out = pd.DataFrame(summary).round(4)
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 20)
print()
print(out.to_string(index=False))
out.to_csv("results_leak_summary.csv", index=False)