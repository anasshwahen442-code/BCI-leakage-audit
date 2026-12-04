import warnings
warnings.filterwarnings("ignore")

import mne
mne.set_log_level("ERROR")

import pandas as pd
from moabb.datasets import Weibo2014, PhysionetMI
from moabb.paradigms import LeftRightImagery
from moabb.evaluations import WithinSessionEvaluation, CrossSubjectEvaluation
from mne.decoding import CSP
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.pipeline import make_pipeline

jobs = [(Weibo2014(), 10), (PhysionetMI(), 20)]
paradigm = LeftRightImagery()
pipelines = {"CSP+LDA": make_pipeline(CSP(n_components=8), LDA())}
evals = [
    ("within-session", WithinSessionEvaluation),
    ("cross-subject", CrossSubjectEvaluation),
]

rows = []
for dataset, n in jobs:
    dataset.subject_list = dataset.subject_list[:n]
    for name, EvalClass in evals:
        print("Running:", dataset.code, name, flush=True)
        try:
            ev = EvalClass(paradigm=paradigm, datasets=[dataset], overwrite=True)
            res = ev.process(pipelines)
            res["evaluation"] = name
            rows.append(res)
        except Exception as e:
            print("FAILED:", dataset.code, name, type(e).__name__, e)

if rows:
    final = pd.concat(rows, ignore_index=True)
    final.to_csv("results_multi.csv", index=False)
    print()
    print(final.pivot_table(index="dataset", columns="evaluation",
                            values="score", aggfunc="mean").round(3))
else:
    print("No results")