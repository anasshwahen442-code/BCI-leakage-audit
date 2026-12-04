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
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import LabelEncoder

dataset = BNCI2014_001()
paradigm = LeftRightImagery()

rows = []
for subject in dataset.subject_list:
    X, y, meta = paradigm.get_data(dataset=dataset, subjects=[subject])
    y = LabelEncoder().fit_transform(y)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    # Honest: CSP is fitted inside each training fold
    honest = make_pipeline(CSP(n_components=8), LDA())
    s_honest = cross_val_score(honest, X, y, cv=cv, scoring="roc_auc").mean()

    # Leaky: CSP is fitted on ALL data (labels included), then CV on LDA only
    feats = CSP(n_components=8).fit_transform(X, y)
    s_leaky = cross_val_score(LDA(), feats, y, cv=cv, scoring="roc_auc").mean()

    rows.append({"subject": subject, "n_trials": len(y),
                 "honest": s_honest, "leaky": s_leaky,
                 "inflation": s_leaky - s_honest})
    print("subject", subject, "done", flush=True)

out = pd.DataFrame(rows).round(3)
print()
print(out.to_string(index=False))
print()
print("mean inflation:", round(out["inflation"].mean(), 4))
out.to_csv("results_leak.csv", index=False)