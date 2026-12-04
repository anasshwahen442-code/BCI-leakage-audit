import warnings
warnings.filterwarnings("ignore")

import mne
mne.set_log_level("ERROR")

import pandas as pd
from moabb.datasets import BNCI2014_001
from moabb.paradigms import LeftRightImagery
from moabb.evaluations import (
    WithinSessionEvaluation,
    CrossSessionEvaluation,
    CrossSubjectEvaluation,
)
from mne.decoding import CSP
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.pipeline import make_pipeline

dataset = BNCI2014_001()
dataset.subject_list = dataset.subject_list[:2]  # 2 subjects for a quick test

paradigm = LeftRightImagery()
pipelines = {"CSP+LDA": make_pipeline(CSP(n_components=8), LDA())}

evals = [
    ("within-session", WithinSessionEvaluation),
    ("cross-session", CrossSessionEvaluation),
    ("cross-subject", CrossSubjectEvaluation),
]

all_results = []
for name, EvalClass in evals:
    print("Running:", name)
    ev = EvalClass(paradigm=paradigm, datasets=[dataset], overwrite=True)
    res = ev.process(pipelines)
    res["evaluation"] = name
    all_results.append(res)

final = pd.concat(all_results, ignore_index=True)
table = final.pivot_table(
    index="subject", columns="evaluation", values="score", aggfunc="mean"
)
print()
print(table.round(3))
final.to_csv("results_eval3.csv", index=False)