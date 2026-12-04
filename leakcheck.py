"""leakcheck: a label-shuffle canary for label-dependent leakage.

Usage: pass your WHOLE evaluation (preprocessing + CV + scoring) as a
function evaluate(X, y) -> score. We run it on shuffled labels. With no
real signal, the expected score is the chance level (0.5 for AUC).
A clearly higher score suggests that your pipeline uses the labels
before the train/test split.

Limits: it detects label-dependent leakage only. It does not detect
duplicated trials across folds or other leakage that survives shuffling.
Thresholds are provisional.
"""
import numpy as np
from scipy import stats


def canary_check(evaluate, X, y, n_perm=10, chance=0.5, margin=0.02,
                 alpha=0.01, seed=0):
    rng = np.random.default_rng(seed)
    scores = np.array([evaluate(X, rng.permutation(y)) for _ in range(n_perm)])
    mean, sd = scores.mean(), scores.std(ddof=1)
    p = stats.ttest_1samp(scores, chance, alternative="greater").pvalue
    flagged = bool(mean > chance + margin and p < alpha)
    return {"mean_shuffled": float(mean), "sd": float(sd),
            "p_above_chance": float(p), "flagged": flagged}


if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore")
    import mne
    mne.set_log_level("ERROR")
    from moabb.datasets import BNCI2014_001
    from moabb.paradigms import LeftRightImagery
    from mne.decoding import CSP
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
    from sklearn.model_selection import StratifiedKFold, cross_val_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import LabelEncoder

    X, y, _ = LeftRightImagery().get_data(dataset=BNCI2014_001(), subjects=[1])
    y = LabelEncoder().fit_transform(y)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)

    def honest(X, y):
        pipe = make_pipeline(CSP(n_components=8), LDA())
        return cross_val_score(pipe, X, y, cv=cv, scoring="roc_auc").mean()

    def leaky(X, y):
        feats = CSP(n_components=8).fit_transform(X, y)
        return cross_val_score(LDA(), feats, y, cv=cv, scoring="roc_auc").mean()

    print("honest:", canary_check(honest, X, y))
    print("leaky: ", canary_check(leaky, X, y))