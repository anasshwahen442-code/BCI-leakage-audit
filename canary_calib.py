import warnings
warnings.filterwarnings("ignore")

import time
import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import beta

N_PERM = 50
OLD_MARGIN, OLD_ALPHA, OLD_NPERM = 0.02, 0.01, 10


def cp(k, n, a=0.05):
    lo = 0.0 if k == 0 else beta.ppf(a / 2, k, n - k + 1)
    hi = 1.0 if k == n else beta.ppf(1 - a / 2, k + 1, n - k)
    return lo, hi


def summarize(scores):
    scores = np.asarray(scores, float)
    t = stats.ttest_1samp(scores, 0.5, alternative="greater")
    s10 = scores[:OLD_NPERM]
    t10 = stats.ttest_1samp(s10, 0.5, alternative="greater")
    return {"mean50": scores.mean(), "sd50": scores.std(ddof=1), "p50": t.pvalue,
            "mean10": s10.mean(), "p10": t10.pvalue}


def report(df):
    dev = df[(df["role"] == "dev") & (df["pipeline"] == "honest")]
    margin = max(0.0, float((dev["mean50"] - 0.5).max()))
    print()
    print("DEVELOPMENT set (honest only, %d subjects): max (mean shuffled AUC - 0.5) = %.4f"
          % (len(dev), margin))
    print("Calibrated margin = %.4f (rule: mean - 0.5 > margin AND one-sided p < 0.01)" % margin)
    test = df[df["role"] == "test"].copy()
    test["flag_new"] = ((test["mean50"] - 0.5) > margin) & (test["p50"] < 0.01)
    test["flag_old"] = (test["mean10"] > 0.5 + OLD_MARGIN) & (test["p10"] < OLD_ALPHA)
    out = []
    for rule in ["flag_old", "flag_new"]:
        for pipe in ["honest", "leaky"]:
            g = test[test["pipeline"] == pipe]
            k, n = int(g[rule].sum()), len(g)
            lo, hi = cp(k, n)
            out.append({"rule": rule, "pipeline": pipe, "flagged": "%d/%d" % (k, n),
                        "rate": round(k / n, 3), "ci95": "%.3f-%.3f" % (lo, hi)})
    print()
    print("TEST sets (%d subjects):" % test["subject_key"].nunique())
    print(pd.DataFrame(out).to_string(index=False))
    print()
    for ds, g in test.groupby("dataset"):
        h = g[g["pipeline"] == "honest"]["mean50"]
        l = g[g["pipeline"] == "leaky"]["mean50"]
        print("%s: honest mean-shuffled AUC range %.3f to %.3f | leaky range %.3f to %.3f"
              % (ds, h.min(), h.max(), l.min(), l.max()))
    return test


if __name__ == "__main__":
    import mne
    mne.set_log_level("ERROR")
    from moabb.datasets import BNCI2014_001, Weibo2014, PhysionetMI
    from moabb.paradigms import LeftRightImagery
    from mne.decoding import CSP
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
    from sklearn.model_selection import StratifiedKFold, cross_val_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import LabelEncoder

    paradigm = LeftRightImagery()
    jobs = [("dev", BNCI2014_001(), 9, ["honest"]),
            ("test", Weibo2014(), 10, ["honest", "leaky"]),
            ("test", PhysionetMI(), 10, ["honest", "leaky"])]
    t0 = time.time()
    rows = []
    for role, dataset, n, pipes in jobs:
        for subject in dataset.subject_list[:n]:
            try:
                X, y, _ = paradigm.get_data(dataset=dataset, subjects=[subject])
                y = LabelEncoder().fit_transform(y)
                cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)

                def honest(X, y):
                    p = make_pipeline(CSP(n_components=8), LDA())
                    return cross_val_score(p, X, y, cv=cv, scoring="roc_auc").mean()

                def leaky(X, y):
                    f = CSP(n_components=8).fit_transform(X, y)
                    return cross_val_score(LDA(), f, y, cv=cv, scoring="roc_auc").mean()

                fns = {"honest": honest, "leaky": leaky}
                for pipe in pipes:
                    rng = np.random.default_rng(1000 + subject)
                    scores = np.array([fns[pipe](X, rng.permutation(y))
                                       for _ in range(N_PERM)])
                    r = {"role": role, "dataset": dataset.code, "subject": subject,
                         "subject_key": dataset.code + "-" + str(subject),
                         "pipeline": pipe, "n_trials": len(y)}
                    r.update(summarize(scores))
                    rows.append(r)
                print(dataset.code, "subject", subject, "done | %.0f min elapsed"
                      % ((time.time() - t0) / 60), flush=True)
            except Exception as e:
                print("FAILED:", dataset.code, subject, type(e).__name__, e, flush=True)
    df = pd.DataFrame(rows)
    df.round(4).to_csv("results_canary_calibration.csv", index=False)
    report(df)