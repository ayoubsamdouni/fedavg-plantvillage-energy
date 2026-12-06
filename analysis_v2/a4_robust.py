"""Robustness: synthetic corruptions of the PlantVillage test set (13 FedAvg runs) and the laboratory-to-field
shift measured on PlantDoc images of the same classes (all runs with probabilities)."""
import json
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import f1_score, roc_auc_score
from common import *  # noqa: F401,F403

CORR = ["gaussian_noise", "gaussian_blur", "brightness", "contrast", "jpeg"]
SEV = {"gaussian_noise": "σ = 0.04 / 0.08 / 0.12", "gaussian_blur": "σ = 1 / 2 / 3 px",
       "brightness": "+0.1 / +0.2 / +0.3", "contrast": "×0.7 / ×0.5 / ×0.3", "jpeg": "quality 30 / 15 / 8"}
clean = {r: probs_clean(r) for r in RUNS13}
clean_acc = {r: (p.argmax(1) == Y).mean() for r, p in clean.items()}
rows = []
for c in CORR:
    for s in (1, 2, 3):
        d = np.load(f"{P1}/probs_{c}_{s}.npz")
        for r in RUNS13:
            p = d[r].astype(np.float64); p /= p.sum(1, keepdims=True)
            ok = p.argmax(1) == Y
            rows.append(dict(corruption=c, severity=s, run=r, group=group(r), acc=ok.mean(), rel=ok.mean() / clean_acc[r],
                             ece=ece(p, Y), mean_conf=p.max(1).mean(),
                             auroc_err=roc_auc_score(~ok, -p.max(1)) if 0 < ok.mean() < 1 else np.nan,
                             pred_majority=np.bincount(p.argmax(1), minlength=NC).max() / len(Y)))
CR = pd.DataFrame(rows)
CR.to_csv(f"{OUT}/corr_runs.csv", index=False)
sev_tab = CR.groupby(["group", "severity"])[["acc", "rel", "ece", "auroc_err"]].mean().round(4)
sev_tab.to_csv(f"{OUT}/corr_by_severity.csv")
type_tab = CR.groupby(["corruption", "severity", "group"]).acc.mean().unstack().round(4)
type_tab.to_csv(f"{OUT}/corr_by_type.csv")
# mean relative accuracy per run over the 15 conditions (mCE-like summary) and at severity 1
per_run = CR.groupby("run").agg(rel_all=("rel", "mean"), acc_all=("acc", "mean")).join(
    CR[CR.severity == 1].groupby("run").agg(rel_s1=("rel", "mean"), acc_s1=("acc", "mean")))
per_run["clean"] = pd.Series(clean_acc)
per_run["group"] = [group(r) for r in per_run.index]
per_run.to_csv(f"{OUT}/corr_per_run.csv")
res = dict(by_group=per_run.groupby("group").mean(numeric_only=True).round(4).to_dict(),
           spearman_clean_vs_rel_s1=list(map(float, stats.spearmanr(per_run.clean, per_run.rel_s1))),
           spearman_clean_vs_rel_all=list(map(float, stats.spearmanr(per_run.clean, per_run.rel_all))))
# noise: collapse onto one class?
noise = CR[(CR.corruption == "gaussian_noise")].groupby(["severity", "group"])[["acc", "pred_majority"]].mean().round(3)
res["noise_collapse"] = noise.reset_index().values.tolist()

# ---------------------------------------------------------------- PlantDoc
pdz = np.load(f"{P1}/probs_plantdoc.npz")
yp = pdz["y"]; present = np.unique(yp)
res["plantdoc_n"] = int(len(yp)); res["plantdoc_classes"] = int(len(present))
res["plantdoc_majority_rate"] = float(np.bincount(yp).max() / len(yp))
prow = []
for r in ALL:
    P = probs_plantdoc(r); Pc = probs_clean(r)
    if P is None:
        continue
    ok = P.argmax(1) == yp
    Pr = P[:, present] / P[:, present].sum(1, keepdims=True)
    ok_r = present[Pr.argmax(1)] == yp
    pred_crop = np.array([CLASSES[i].split("___")[0] for i in P.argmax(1)])
    true_crop = np.array([CLASSES[i].split("___")[0] for i in yp])
    row = dict(run=r, group=group(r), acc=ok.mean(), acc_shared=ok_r.mean(), crop_acc=(pred_crop == true_crop).mean(),
               macro_f1=f1_score(yp, P.argmax(1), average="macro", labels=present, zero_division=0),
               conf_field=P.max(1).mean(), ece_field=ece(P, yp),
               top5=np.mean([yp[i] in np.argsort(-P[i])[:5] for i in range(len(yp))]))
    if Pc is not None:
        lc, fc = Pc.max(1), P.max(1)
        row.update(conf_lab=lc.mean(), auroc_lab_vs_field=roc_auc_score(np.r_[np.ones(len(lc)), np.zeros(len(fc))], np.r_[lc, fc]))
        # fraction of field images that a threshold keeping 95% of lab images would accept
        t = np.quantile(lc, 0.05); row["field_accepted_at_lab95"] = (fc >= t).mean()
    prow.append(row)
PD = pd.DataFrame(prow)
PD.to_csv(f"{OUT}/plantdoc_runs.csv", index=False)
res["plantdoc_by_group"] = {f"{a}|{b}": v for (a, b), v in PD.drop(columns="run").groupby("group").agg(["mean", "std"]).round(4).to_dict().items()}
json.dump(res, open(f"{OUT}/robust_stats.json", "w"), indent=1, default=str)
pd.set_option("display.width", 250)
print(per_run.groupby("group").mean(numeric_only=True).round(4))
print(sev_tab)
print(type_tab)
print(PD.round(4).to_string(index=False))
print(PD.groupby("group").mean(numeric_only=True).round(4).to_string())
print(res["noise_collapse"])
