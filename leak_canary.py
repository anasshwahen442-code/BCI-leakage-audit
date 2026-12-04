import warnings
warnings.filterwarnings("ignore")

import mne
mne.set_log_level("ERROR")

import numpy as np
import pandas as pd
from moabb.datasets import BNCI2014_001, Weibo2014
from moabb.paradigms import LeftRightImagery
from mne.decoding import CSP
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import LabelEncoder

N_PERM = 10
paradigm = LeftRightImagery()
jobs = [(BNCI2014_001(), 9), (Weibo2014(), 10)]

rows = []
for dataset, n in jobs:
    for subject in dataset.subject_list[:n]:
        try:
            X, y, meta = paradigm.get_data(dataset=dataset, subjects=[subject])
            y = LabelEncoder().fit_transform(y)
            rng = np.random.default_rng(subject)
            sh, sl = [], []
            for i in range(N_PERM):
                yp = rng.permutation(y)
                cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=i)
                honest = make_pipeline(CSP(n_components=8), LDA())
                sh.append(cross_val_score(honest, X, yp, cv=cv,
                                          scoring="roc_auc").mean())
                feats = CSP(n_components=8).fit_transform(X, yp)
                sl.append(cross_val_score(LDA(), feats, yp, cv=cv,
                                          scoring="roc_auc").mean())
            rows.append({"dataset": dataset.code, "subject": subject,
                         "n_trials": len(y),
                         "honest_shuffled": np.mean(sh),
                         "leaky_shuffled": np.mean(sl)})
            print(dataset.code, "subject", subject, "done", flush=True)
        except Exception as e:
            print("FAILED:", dataset.code, subject, type(e).__name__, e, flush=True)

df = pd.DataFrame(rows)
df.round(4).to_csv("results_canary.csv", index=False)
summary = df.groupby("dataset")[["honest_shuffled", "leaky_shuffled"]].agg(["mean", "std"])
print()
print(summary.round(3).to_string())