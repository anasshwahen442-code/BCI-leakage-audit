import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * p[idx])
        adj[idx] = min(1.0, running)
    return adj

frames = [pd.read_csv(f) for f in ["results_eval3.csv", "results_multi.csv"]]
df = pd.concat(frames, ignore_index=True)
df = df[df["evaluation"].isin(["within-session", "cross-subject"])]

per = (df.groupby(["dataset", "subject", "evaluation"])["score"]
         .mean().unstack("evaluation").dropna())

rng = np.random.default_rng(0)
rows = []
for name, g in per.groupby(level="dataset"):
    diff = (g["within-session"] - g["cross-subject"]).to_numpy()
    n = len(diff)
    obs = diff.mean()

    signs = rng.choice([-1, 1], size=(20000, n))
    perm_means = (signs * diff).mean(axis=1)
    p_perm = (np.sum(np.abs(perm_means) >= abs(obs)) + 1) / (20000 + 1)

    try:
        p_w = wilcoxon(diff).pvalue
    except ValueError:
        p_w = np.nan

    boots = rng.choice(diff, size=(10000, n), replace=True).mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])

    rows.append({
        "dataset": name, "n_subjects": n,
        "mean_within": g["within-session"].mean(),
        "mean_cross_subject": g["cross-subject"].mean(),
        "mean_diff": obs, "ci95_low": lo, "ci95_high": hi,
        "p_wilcoxon": p_w, "p_permutation": p_perm,
    })

out = pd.DataFrame(rows)
out["p_wilcoxon_holm"] = holm(out["p_wilcoxon"].fillna(1.0))
out["p_permutation_holm"] = holm(out["p_permutation"])
out = out.round(4)
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 20)
print(out.to_string(index=False))
out.to_csv("results_stats.csv", index=False)