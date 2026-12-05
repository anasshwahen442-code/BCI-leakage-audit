import numpy as np


def group_overlap_check(cv, X, y, groups):
    """Fraction of test samples whose group (trial, session or subject id)
    also appears in the training set, averaged over folds.
    0 means no overlap. Anything above 0 is flagged."""
    groups = np.asarray(groups)
    fracs = []
    for train, test in cv.split(X, y, groups):
        shared = np.intersect1d(groups[train], groups[test])
        fracs.append(np.isin(groups[test], shared).mean())
    frac = float(np.mean(fracs))
    return {"overlap_fraction": frac, "flagged": frac > 0.0}