import warnings
warnings.filterwarnings("ignore")

import mne
mne.set_log_level("ERROR")

import pandas as pd
from moabb.datasets import BNCI2014_001
from moabb.paradigms import LeftRightImagery
from pyriemann.estimation import Covariances
from pyriemann.tangentspace import TangentSpace
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import LabelEncoder
from leakcheck import canary_check

dataset = BNCI2014_001()
paradigm = LeftRightImagery()
K = 20

rows = []
for subject in dataset.subject_list:
    X, y, _ = paradigm.get_data(dataset=dataset, subjects=[subject])
    y = LabelEncoder().fit_transform(y)
    # label-free features (no leakage source): covariance -> tangent space
    F = TangentSpace().fit_transform(Covariances(estimator="oas").fit_transform(X))
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)

    def honest(F, y):
        pipe = make_pipeline(SelectKBest(f_classif, k=K),
                             LogisticRegression(max_iter=2000))
        return cross_val_score(pipe, F, y, cv=cv, scoring="roc_auc").mean()

    def leaky(F, y):
        Fk = SelectKBest(f_classif, k=K).fit_transform(F, y)
        return cross_val_score(LogisticRegression(max_iter=2000), Fk, y,
                               cv=cv, scoring="roc_auc").mean()

    h_true, l_true = honest(F, y), leaky(F, y)
    h_can = canary_check(honest, F, y, n_perm=10, seed=subject)
    l_can = canary_check(leaky, F, y, n_perm=10, seed=subject)
    rows.append({"subject": subject, "honest": h_true, "leaky": l_true,
                 "inflation": l_true - h_true,
                 "honest_shuffled": h_can["mean_shuffled"],
                 "honest_flagged": h_can["flagged"],
                 "leaky_shuffled": l_can["mean_shuffled"],
                 "leaky_flagged": l_can["flagged"]})
    print("subject", subject, "done", flush=True)

df = pd.DataFrame(rows)
df.round(4).to_csv("results_riemann.csv", index=False)
print()
print(df.round(3).to_string(index=False))
print()
print("mean honest:", round(df["honest"].mean(), 3),
      "| mean leaky:", round(df["leaky"].mean(), 3),
      "| mean inflation:", round(df["inflation"].mean(), 3))
print("false alarm rate:", round(df["honest_flagged"].mean(), 3),
      "| detection rate:", round(df["leaky_flagged"].mean(), 3))