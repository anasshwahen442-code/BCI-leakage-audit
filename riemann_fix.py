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

K = 20
dataset = BNCI2014_001()
paradigm = LeftRightImagery()


def clf():
    return make_pipeline(SelectKBest(f_classif, k=K), LogisticRegression(max_iter=2000))


rows = []
for subject in dataset.subject_list:
    X, y, _ = paradigm.get_data(dataset=dataset, subjects=[subject])
    y = LabelEncoder().fit_transform(y)
    C = Covariances(estimator="oas").fit_transform(X)      # per-trial, stateless
    F_all = TangentSpace().fit_transform(C)                # reference fitted on ALL trials, no labels
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)

    def honest(C, y):      # everything fitted inside each training fold
        p = make_pipeline(TangentSpace(), SelectKBest(f_classif, k=K),
                          LogisticRegression(max_iter=2000))
        return cross_val_score(p, C, y, cv=cv, scoring="roc_auc").mean()

    def unsup(F, y):       # tangent space fitted on all data (no labels); selection inside
        return cross_val_score(clf(), F, y, cv=cv, scoring="roc_auc").mean()

    def sup(F, y):         # tangent space AND feature selection (labels) fitted on all data
        Fk = SelectKBest(f_classif, k=K).fit_transform(F, y)
        return cross_val_score(LogisticRegression(max_iter=2000), Fk, y,
                               cv=cv, scoring="roc_auc").mean()

    r = {"subject": subject,
         "honest": honest(C, y), "unsup_leak": unsup(F_all, y), "sup_leak": sup(F_all, y)}
    for name, fn, data in [("honest", honest, C), ("unsup", unsup, F_all), ("sup", sup, F_all)]:
        c = canary_check(fn, data, y, n_perm=10, seed=subject)
        r[name + "_shuffled"] = c["mean_shuffled"]
        r[name + "_flagged"] = c["flagged"]
    rows.append(r)
    print("subject", subject, "done", flush=True)

df = pd.DataFrame(rows)
df.round(4).to_csv("results_riemann_fixed.csv", index=False)
print()
print(df[["subject", "honest", "unsup_leak", "sup_leak",
          "honest_shuffled", "unsup_shuffled", "sup_shuffled"]].round(3).to_string(index=False))
print()
print("mean AUC  honest:", round(df["honest"].mean(), 3),
      "| unsupervised leak:", round(df["unsup_leak"].mean(), 3),
      "| supervised leak:", round(df["sup_leak"].mean(), 3))
print("mean inflation  unsup-honest:", round((df["unsup_leak"] - df["honest"]).mean(), 4),
      "| sup-honest:", round((df["sup_leak"] - df["honest"]).mean(), 4))
print("canary flags (of %d)  honest: %d | unsup: %d | sup: %d" % (
    len(df), df["honest_flagged"].sum(), df["unsup_flagged"].sum(), df["sup_flagged"].sum()))