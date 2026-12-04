import warnings
warnings.filterwarnings("ignore")

import mne
mne.set_log_level("ERROR")

import pandas as pd
from moabb.datasets import BNCI2014_001, Weibo2014
from moabb.paradigms import LeftRightImagery
from mne.decoding import CSP
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import LabelEncoder
from leakcheck import canary_check

paradigm = LeftRightImagery()
jobs = [(BNCI2014_001(), 9), (Weibo2014(), 10)]

rows = []
for dataset, n in jobs:
    for subject in dataset.subject_list[:n]:
        try:
            X, y, _ = paradigm.get_data(dataset=dataset, subjects=[subject])
            y = LabelEncoder().fit_transform(y)
            cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)

            def honest(X, y):
                pipe = make_pipeline(CSP(n_components=8), LDA())
                return cross_val_score(pipe, X, y, cv=cv, scoring="roc_auc").mean()

            def leaky(X, y):
                f = CSP(n_components=8).fit_transform(X, y)
                return cross_val_score(LDA(), f, y, cv=cv, scoring="roc_auc").mean()

            h = canary_check(honest, X, y, n_perm=10, seed=subject)
            l = canary_check(leaky, X, y, n_perm=10, seed=subject)
            rows.append({"dataset": dataset.code, "subject": subject,
                         "honest_mean": h["mean_shuffled"], "honest_flagged": h["flagged"],
                         "leaky_mean": l["mean_shuffled"], "leaky_flagged": l["flagged"]})
            print(dataset.code, "subject", subject, "done", flush=True)
        except Exception as e:
            print("FAILED:", dataset.code, subject, type(e).__name__, e, flush=True)

df = pd.DataFrame(rows)
df.round(4).to_csv("results_validate_leakcheck.csv", index=False)
summary = df.groupby("dataset").agg(
    n=("subject", "count"),
    false_alarm_rate=("honest_flagged", "mean"),
    detection_rate=("leaky_flagged", "mean"),
    honest_mean=("honest_mean", "mean"),
    leaky_mean=("leaky_mean", "mean"))
print()
print(summary.round(3).to_string())