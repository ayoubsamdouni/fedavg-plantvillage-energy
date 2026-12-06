"""Reliability of every run whose test-set probabilities exist: accuracy with bootstrap CI, macro-F1,
calibration (ECE/NLL/Brier, before and after cross-fitted temperature scaling), confidence of correct and
wrong predictions, misclassification detection (AUROC of max-softmax), selective prediction (AURC,
coverage at 95% / 99% accuracy). Also McNemar tests between seeds and between scenarios."""
import json
import numpy as np
import pandas as pd
from scipy import stats
from common import *  # noqa: F401,F403

rows, P = [], {}
for r in ALL:
    p = probs_clean(r)
    if p is None:
        continue
    P[r] = p
    ok = p.argmax(1) == Y
    lo, hi = bootstrap_ci(ok)
    rows.append(dict(run=r, group=group(r), seed=seed(r), ci_lo=100 * lo, ci_hi=100 * hi, **reliability(p, Y)))
R = pd.DataFrame(rows)
R.to_csv(f"{OUT}/rel_runs.csv", index=False)
cols = ["acc", "macro_f1", "ece", "nll", "brier", "mean_conf", "conf_correct", "conf_wrong", "overconf_err_pct",
        "auroc_err", "aurc", "cov95", "cov99", "T", "ece_ts", "nll_ts"]
G = R.groupby("group")[cols].agg(["mean", "std", "count"])
G.to_csv(f"{OUT}/rel_groups.csv")
pd.set_option("display.width", 250)
print(R[["run"] + cols].round(4).to_string(index=False))
print(R.groupby("group")[cols].mean().round(4).to_string())

# share of errors made with confidence above thresholds
thr = []
for r, p in P.items():
    c, ok = p.max(1), p.argmax(1) == Y
    thr.append(dict(run=r, group=group(r), err_pct=100 * (~ok).mean(),
                    err_conf_gt50_pct_of_errors=100 * (c[~ok] > 0.5).mean(),
                    err_conf_gt90_pct_of_errors=100 * (c[~ok] > 0.9).mean(),
                    acc_conf_gt90=ok[c > 0.9].mean(), frac_conf_gt90=(c > 0.9).mean(),
                    acc_conf_lt50=ok[c < 0.5].mean() if (c < 0.5).any() else np.nan, frac_conf_lt50=(c < 0.5).mean()))
TH = pd.DataFrame(thr); TH.to_csv(f"{OUT}/rel_thresholds.csv", index=False)
print(TH.groupby("group").mean(numeric_only=True).round(3).to_string())

# Spearman correlation between accuracy and the reliability metrics across the FedAvg runs
fa = R[R.group.isin(SCEN)]
corr = {k: stats.spearmanr(fa.acc, fa[k]) for k in ["ece", "auroc_err", "ece_ts", "aurc", "cov99"]}
corr = {k: dict(rho=float(v.correlation), p=float(v.pvalue), n=int(len(fa))) for k, v in corr.items()}
# Welch tests of ECE and AUROC between scenario groups (3 seeds each when available)
def welch(a, b, k):
    x, y = R[R.group == a][k], R[R.group == b][k]
    if len(x) < 2 or len(y) < 2:
        return None
    t = stats.ttest_ind(x, y, equal_var=False)
    return dict(diff=float(x.mean() - y.mean()), p=float(t.pvalue))
tests = {f"{k}:{a}-{b}": welch(a, b, k) for k in ["ece", "auroc_err", "ece_ts", "cov99"]
         for a, b in [("S2", "S3"), ("S3", "S4"), ("S2", "S5"), ("S1", "S2"), ("S1", "S3")]}


def mcnemar(a, b):
    from statsmodels.stats.contingency_tables import mcnemar as mc
    oa, ob = P[a].argmax(1) == Y, P[b].argmax(1) == Y
    t = [[int((oa & ob).sum()), int((oa & ~ob).sum())], [int((~oa & ob).sum()), int((~oa & ~ob).sum())]]
    return dict(b=t[0][1], c=t[1][0], p=float(mc(t, exact=True).pvalue))


mc_pairs = {}
for g in SCEN + ALGOS:
    rs = [r for r in P if group(r) == g]
    for i in range(len(rs)):
        for j in range(i + 1, len(rs)):
            mc_pairs[f"{rs[i]} vs {rs[j]}"] = mcnemar(rs[i], rs[j])
for a in ALGOS:
    for d in SEEDS:
        if f"{a}_s{d}" in P and f"S3_s{d}" in P:
            mc_pairs[f"{a}_s{d} vs S3_s{d}"] = mcnemar(f"{a}_s{d}", f"S3_s{d}")
json.dump(dict(spearman_acc_vs=corr, welch=tests, mcnemar=mc_pairs), open(f"{OUT}/rel_stats.json", "w"), indent=1)
print(json.dumps(corr, indent=1))
print({k: v for k, v in tests.items() if v})
