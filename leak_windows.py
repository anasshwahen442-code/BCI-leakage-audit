import warnings
warnings.filterwarnings("ignore")

import mne
mne.set_log_level("ERROR")

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from moabb.datasets import BNCI2014_001
from moabb.paradigms import LeftRightImagery
from mne.decoding import CSP
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.model_selection import StratifiedKFold, GroupKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import LabelEncoder
from groupcheck import group_overlap_check


def make_windows(X, y):
    n_tr, n_ch, n_t = X.shape
    win = n_t // 4
    step = win // 2          # 50% overlap
    Xw, yw, gw = [], [], []
    for i in range(n_tr):
        for s in range(0, n_t - win + 1, step):
            Xw.append(X[i, :, s:s + win])
            yw.append(y[i])
            gw.append(i)     # group = original trial
    return np.stack(Xw), np.array(yw), np.array(gw)


dataset = BNCI2014_001()
paradigm = LeftRightImagery()
rows = []
for subject in dataset.subject_list:
    X, y, _ = paradigm.get_data(dataset=dataset, subjects=[subject])
    y = LabelEncoder().fit_transform(y)
    Xw, yw, gw = make_windows(X, y)

    pipe = make_pipeline(CSP(n_components=8), LDA())
    cv_leaky = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    cv_honest = GroupKFold(n_splits=5)

    s_leaky = cross_val_score(pipe, Xw, yw, cv=cv_leaky, scoring="roc_auc").mean()
    s_honest = cross_val_score(pipe, Xw, yw, cv=cv_honest, groups=gw,
                               scoring="roc_auc").mean()
    o_leaky = group_overlap_check(cv_leaky, Xw, yw, gw)
    o_honest = group_overlap_check(cv_honest, Xw, yw, gw)

    rows.append({"subject": subject, "n_windows": len(yw),
                 "honest_group_split": s_honest, "leaky_window_split": s_leaky,
                 "inflation": s_leaky - s_honest,
                 "overlap_leaky": o_leaky["overlap_fraction"],
                 "flag_leaky": o_leaky["flagged"],
                 "overlap_honest": o_honest["overlap_fraction"],
                 "flag_honest": o_honest["flagged"]})
    print("subject", subject, "done", flush=True)

df = pd.DataFrame(rows)
df.round(4).to_csv("results_windows.csv", index=False)
print()
print(df.round(3).to_string(index=False))

d = df["inflation"].to_numpy()
rng = np.random.default_rng(0)
boots = rng.choice(d, size=(10000, len(d)), replace=True).mean(axis=1)
print()
print("mean honest:", round(df["honest_group_split"].mean(), 3),
      "| mean leaky:", round(df["leaky_window_split"].mean(), 3))
print("mean inflation:", round(d.mean(), 3),
      "| 95% CI:", np.percentile(boots, [2.5, 97.5]).round(3),
      "| Wilcoxon p:", round(wilcoxon(d).pvalue, 4))
print("group check flags: leaky", int(df["flag_leaky"].sum()), "/", len(df),
      "| honest", int(df["flag_honest"].sum()), "/", len(df))