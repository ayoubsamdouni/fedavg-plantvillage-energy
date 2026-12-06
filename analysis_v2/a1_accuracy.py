"""Accuracy, convergence and communication of all 21 runs; scenario statistics; baselines vs FedAvg."""
import json
import numpy as np
import pandas as pd
from scipy import stats
from common import *  # noqa: F401,F403

rows = []
for r in ALL:
    d = load_log(r).set_index("round")
    acc = d["accuracy"] * 100
    first80 = next((int(k) for k, v in acc.items() if k > 0 and v >= 80), None)
    first90 = next((int(k) for k, v in acc.items() if k > 0 and v >= 90), None)
    stay80 = None
    for k in sorted(acc.index):
        if k > 0 and all(acc.loc[j] >= 80 for j in acc.index if j >= k):
            stay80 = int(k); break
    row = dict(run=r, group=group(r), seed=seed(r), r10=acc.loc[10], r30=acc.loc[30],
               last5=acc.loc[26:30].mean(), best=acc.loc[1:30].max(), first80=first80, stay80=stay80,
               first90=first90, comm80_MB=first80 * MB_PER_ROUND if first80 else None)
    if "pers_acc_mean" in d.columns:
        row["pers_r30"] = d.loc[30, "pers_acc_mean"] * 100
    rows.append(row)
A = pd.DataFrame(rows)
A.to_csv(f"{OUT}/acc_runs.csv", index=False)

g = A.groupby("group")
summ = pd.DataFrame({"r30_mean": g.r30.mean(), "r30_sd": g.r30.std(ddof=1), "last5_mean": g.last5.mean(),
                     "n": g.r30.size(), "first80_list": g.first80.apply(list)})
summ.to_csv(f"{OUT}/acc_groups.csv")
print(summ.round(2).to_string())


def welch(a, b, col="r30"):
    x, y = A[A.group == a][col], A[A.group == b][col]
    t = stats.ttest_ind(x, y, equal_var=False)
    return dict(diff=float(x.mean() - y.mean()), t=float(t.statistic), p=float(t.pvalue))


def paired(a, b, col_a="r30", col_b="r30"):
    x = A[A.group == a].sort_values("seed")[col_a].values
    y = A[A.group == b].sort_values("seed")[col_b].values
    dlt = x - y
    t = stats.ttest_rel(x, y)
    ci = stats.t.interval(0.95, len(dlt) - 1, loc=dlt.mean(), scale=stats.sem(dlt))
    return dict(diffs=dlt.round(2).tolist(), mean=float(dlt.mean()), ci95=[float(ci[0]), float(ci[1])],
                t=float(t.statistic), p=float(t.pvalue))


res = {
    "S1_vs_S2": welch("S1", "S2"), "S2_vs_S3": welch("S2", "S3"), "S1_vs_S3": welch("S1", "S3"),
    "S2_vs_S3_last5": welch("S2", "S3", "last5"), "S1_vs_S2_last5": welch("S1", "S2", "last5"),
    "S3_minus_S4_comm": paired("S3", "S4"), "S2_minus_S5_comm": paired("S2", "S5"),
    "S3r10_minus_S4r30_comp": paired("S3", "S4", "r10", "r30"),
    "S2r10_minus_S5r30_comp": paired("S2", "S5", "r10", "r30"),
    "FedProx_minus_FedAvg": paired("FedProx", "S3"), "FedBN_minus_FedAvg": paired("FedBN", "S3"),
    "FedProx_minus_FedAvg_last5": paired("FedProx", "S3", "last5", "last5"),
    "FedBN_minus_FedAvg_last5": paired("FedBN", "S3", "last5", "last5"),
}
# two-way ANOVA (alpha x E) on the 12 non-IID FedAvg runs
import statsmodels.formula.api as smf
from statsmodels.stats.anova import anova_lm
B = A[A.group.isin(["S2", "S3", "S4", "S5"])].copy()
B["alpha"] = B.group.map({"S2": "0.5", "S3": "0.1", "S4": "0.1", "S5": "0.5"})
B["E"] = B.group.map({"S2": "3", "S3": "3", "S4": "1", "S5": "1"})
an = anova_lm(smf.ols("r30 ~ C(alpha) * C(E)", data=B).fit(), typ=2)
res["anova"] = {k: dict(F=float(an.loc[k, "F"]), p=float(an.loc[k, "PR(>F)"])) for k in an.index if k != "Residual"}
inter = (B[B.group == "S3"].r30.mean() - B[B.group == "S4"].r30.mean()) - (B[B.group == "S2"].r30.mean() - B[B.group == "S5"].r30.mean())
res["anova"]["interaction_size_pp"] = float(inter)
# seed spread
res["sd_by_group"] = {k: float(v) for k, v in g.r30.std(ddof=1).items()}
json.dump(res, open(f"{OUT}/acc_stats.json", "w"), indent=1)
print(json.dumps(res, indent=1))
print(A[["run", "r10", "r30", "last5", "best", "first80", "stay80", "first90", "comm80_MB"]].round(2).to_string(index=False))
if "pers_r30" in A:
    print(A[A.group == "FedBN"][["run", "r30", "pers_r30"]].round(2))
