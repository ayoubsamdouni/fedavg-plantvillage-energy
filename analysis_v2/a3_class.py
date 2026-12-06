"""Class-level failure patterns: per-class F1 against how the partition spread each class over the clients
(number of clients holding >= 10 training images of the class), complete class collapse, and the most
frequent confusions. Partitions are reproduced exactly from the partition code (simulate_clients)."""
import json
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import f1_score
from common import *  # noqa: F401,F403

N_TOTAL = [630, 621, 275, 1645, 1502, 1052, 854, 513, 1192, 985, 1162, 1180, 1383, 1076, 423, 5507, 2297, 360, 997, 1478,
           1000, 1000, 152, 371, 5090, 1835, 1109, 456, 2127, 1000, 1909, 952, 1771, 1676, 1404, 5357, 373, 1591]
n_test = np.bincount(Y, minlength=NC)
n_train = np.array(N_TOTAL) - n_test
assert np.abs(np.round(np.array(N_TOTAL) * 0.15).astype(int) - n_test).max() <= 1


def simulate_clients(alpha, seed_, K=5, cap=3000):
    lbl = np.repeat(np.arange(NC), n_train)
    rng = np.random.default_rng(seed_); ci = [[] for _ in range(K)]
    for c in range(NC):
        idxs = np.where(lbl == c)[0]; rng.shuffle(idxs)
        pr = rng.dirichlet(np.repeat(alpha, K)); cut = (np.cumsum(pr) * len(idxs)).astype(int)[:-1]
        for i, sp in enumerate(np.split(idxs, cut)):
            ci[i].extend(sp.tolist())
    counts = np.zeros((K, NC), int)
    for k in range(K):
        idxs = np.array(ci[k]); rng.shuffle(idxs); l = lbl[idxs]
        if len(l) > cap:
            l = l[np.random.default_rng(seed_ + k).choice(len(l), size=cap, replace=False)]
        counts[k] = np.bincount(l, minlength=NC)
    return counts


ALPHA = {"S2": 0.5, "S3": 0.1, "S4": 0.1, "S5": 0.5, "FedProx": 0.1, "FedBN": 0.1}
COUNTS = {(a, d): simulate_clients(a, d) for a in (0.5, 0.1) for d in SEEDS}
np.savez(f"{OUT}/client_counts.npz", **{f"a{a}_s{d}": v for (a, d), v in COUNTS.items()})
rows = []
avail = [r for r in ALL if probs_clean(r) is not None]
for r in avail:
    g, d = group(r), seed(r)
    pred = probs_clean(r).argmax(1)
    f1 = f1_score(Y, pred, average=None, labels=range(NC), zero_division=0)
    cnt = COUNTS[(ALPHA[g], d)] if g in ALPHA else None
    for c in range(NC):
        row = dict(run=r, group=g, seed=d, cls=CLASSES[c], cid=c, f1=f1[c], n_test=int(n_test[c]),
                   recall=float((pred[Y == c] == c).mean()))
        if cnt is not None:
            col = cnt[:, c]
            row.update(train_used=int(col.sum()), n_hold=int((col >= 10).sum()),
                       max_share=float(col.max() / col.sum()) if col.sum() else np.nan)
        rows.append(row)
C = pd.DataFrame(rows)
C.to_csv(f"{OUT}/class_level.csv", index=False)

res = {}
fed = C[C.group.isin(["S2", "S3", "S4", "S5"])]
for k in ["n_hold", "train_used", "max_share"]:
    t = stats.spearmanr(fed[k], fed.f1); res[f"spearman_f1_vs_{k}"] = [float(t.correlation), float(t.pvalue), int(len(fed))]
res["f1_by_n_hold_FedAvg_nonIID"] = fed.groupby("n_hold").f1.agg(["mean", "median", "count"]).round(3).reset_index().values.tolist()
for g in ["S3", "S4", "FedProx", "FedBN"]:
    d = C[C.group == g]
    if len(d):
        res[f"f1_by_n_hold_{g}"] = d.groupby("n_hold").f1.agg(["mean", "count"]).round(3).reset_index().values.tolist()
# classes that collapse (F1 < 0.2, and F1 == 0)
res["collapse_f1_lt_0.2_by_group"] = C[C.f1 < 0.2].groupby("group").size().to_dict()
res["collapse_f1_eq_0_by_group"] = C[C.f1 == 0].groupby("group").size().to_dict()
res["runs_per_group"] = C.groupby("group").run.nunique().to_dict()
res["median_train_used_collapsed_vs_others"] = [float(fed[fed.f1 < 0.2].train_used.median()),
                                                float(fed[fed.f1 >= 0.2].train_used.median())]
# share of single-client classes among (class, run) pairs at alpha = 0.1 vs 0.5
res["share_single_client_pairs"] = {g: float((C[C.group == g].n_hold == 1).mean()) for g in ALPHA if (C.group == g).any()}
# paired comparison on the same partition: baselines vs FedAvg S3, class by class, single-client classes
pair = {}
for a in ALGOS:
    for d in SEEDS:
        ra, rb = f"{a}_s{d}", f"S3_s{d}"
        if ra in avail and rb in avail:
            x = C[C.run == ra].set_index("cid"); z = C[C.run == rb].set_index("cid")
            one = x.n_hold == 1
            pair[ra] = dict(f1_single_client_baseline=float(x.f1[one].mean()), f1_single_client_fedavg=float(z.f1[one].mean()),
                            f1_multi_client_baseline=float(x.f1[~one].mean()), f1_multi_client_fedavg=float(z.f1[~one].mean()),
                            n_single=int(one.sum()))
res["baseline_vs_fedavg_by_class_type"] = pair
# top confusions pooled over S3 and S4
conf = {}
for r in avail:
    if group(r) in ("S3", "S4"):
        pr = probs_clean(r).argmax(1)
        for t, p in zip(Y[pr != Y], pr[pr != Y]):
            conf[(CLASSES[t], CLASSES[p])] = conf.get((CLASSES[t], CLASSES[p]), 0) + 1
res["top_confusions_S3_S4"] = sorted([[a, b, n] for (a, b), n in conf.items()], key=lambda v: -v[2])[:12]
res["n_errors_S3_S4"] = int(sum(conf.values()))
# are the two big confused classes ever on the same client? (alpha = 0.1)
yl, hl = CLASSES.index("Tomato___Tomato_Yellow_Leaf_Curl_Virus"), CLASSES.index("Orange___Haunglongbing_(Citrus_greening)")
res["YLCV_HLB_client_counts_a0.1"] = {d: [COUNTS[(0.1, d)][:, yl].tolist(), COUNTS[(0.1, d)][:, hl].tolist()] for d in SEEDS}
# Potato healthy (smallest class)
ph = CLASSES.index("Potato___healthy")
res["potato_healthy_f1"] = C[C.cid == ph].set_index("run").f1.round(3).to_dict()
json.dump(res, open(f"{OUT}/class_stats.json", "w"), indent=1, default=float)
print(json.dumps({k: v for k, v in res.items() if k not in ("top_confusions_S3_S4",)}, indent=1, default=float)[:4000])
print(res["top_confusions_S3_S4"][:6], res["n_errors_S3_S4"])
