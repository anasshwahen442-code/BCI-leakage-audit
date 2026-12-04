import warnings
warnings.filterwarnings("ignore")

import mne
mne.set_log_level("ERROR")

import numpy as np
import pandas as pd
from moabb.datasets import BNCI2014_001
from moabb.paradigms import LeftRightImagery
from mne.decoding import CSP
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.model_selection import (RepeatedStratifiedKFold,
                                     cross_val_score, train_test_split)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import LabelEncoder

dataset = BNCI2014_001()
paradigm = LeftRightImagery()
sizes = [40, 80, 160, 288]

rows = []
for subject in dataset.subject_list:
    X, y, meta = paradigm.get_data(dataset=dataset, subjects=[subject])
    y = LabelEncoder().fit_transform(y)
    for n in sizes:
        full = n >= len(y)
        for d in range(1 if full else 3):
            if full:
                Xs, ys = X, y
            else:
                Xs, _, ys, _ = train_test_split(
                    X, y, train_size=n, stratify=y, random_state=d)
            cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=2, random_state=42)

            honest = make_pipeline(CSP(n_components=8), LDA())
            s_h = cross_val_score(honest, Xs, ys, cv=cv, scoring="roc_auc").mean()

            feats = CSP(n_components=8).fit_transform(Xs, ys)
            s_l = cross_val_score(LDA(), feats, ys, cv=cv, scoring="roc_auc").mean()

            rows.append({"subject": subject, "n_trials": len(ys), "draw": d,
                         "honest": s_h, "leaky": s_l, "inflation": s_l - s_h})
    print("subject", subject, "done", flush=True)

df = pd.DataFrame(rows)
df.round(4).to_csv("results_leak_subsample.csv", index=False)

per_subject = df.groupby(["n_trials", "subject"])["inflation"].mean().reset_index()
summary = per_subject.groupby("n_trials")["inflation"].agg(["mean", "std"])
summary["mean_honest"] = df.groupby("n_trials")["honest"].mean()
summary["mean_leaky"] = df.groupby("n_trials")["leaky"].mean()
print()
print(summary.round(3).to_string())