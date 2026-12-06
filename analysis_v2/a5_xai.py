"""Quantitative evaluation of the explanations of the 13 FedAvg models on the 380-image sample (10 per class):
Grad-CAM (last 4-D layer, 14x14) and occlusion (32-px patch, stride 16, blurred baseline, 13x13).
Faithfulness: deletion / insertion curves against a random pixel order (normalised by the initial probability).
Localisation: share of saliency inside the leaf mask (GrabCut, masks with 10-90% leaf area), pointing game.
Stability: Spearman correlation with the IID model's map, between seeds, and (Grad-CAM, 76 images) under noise.
Sanity: cascading randomisation of the weights (S1_s42, S3_s42)."""
import json
import os
import numpy as np
import pandas as pd
from scipy import ndimage, stats
from common import *  # noqa: F401,F403

trap = getattr(np, "trapezoid", None) or np.trapz
S = np.load(f"{P1B}/xai_sample.npz")
ys, M, area = S["y"], S["masks"].astype(bool), S["area"]
valid = (area > 0.1) & (area < 0.9)
N = len(ys)


def up_cam(c):            # 14x14 -> 224x224 (bilinear)
    return np.array([ndimage.zoom(ci.astype(float), 16, order=1) for ci in c])


def up_occ(o):            # 13x13 patch scores -> 224x224, averaging overlapping 32-px patches
    out = []
    for d in o.astype(float):
        acc = np.zeros((224, 224)); cnt = np.zeros((224, 224))
        for a, yy in enumerate(range(0, 193, 16)):
            for b, xx in enumerate(range(0, 193, 16)):
                acc[yy:yy + 32, xx:xx + 32] += d[a, b]; cnt[yy:yy + 32, xx:xx + 32] += 1
        out.append(acc / np.maximum(cnt, 1))
    return np.array(out)


def sp(a, b):
    a, b = np.asarray(a, float).ravel(), np.asarray(b, float).ravel()
    return stats.spearmanr(a, b).correlation if a.std() > 0 and b.std() > 0 else np.nan


def to28(m):              # common 28x28 grid for comparing maps
    return ndimage.zoom(m, 28 / m.shape[0], order=1)


P1C = "/home/claude/p1c"   # explanations of the two later IID runs (same sample, same code)


def xai_path(r):
    return f"{P1B}/xai_{r}.npz" if os.path.exists(f"{P1B}/xai_{r}.npz") else f"{P1C}/xai_{r}.npz"


RUNSX = RUNS13 + [r for r in ("S1_s43", "S1_s44") if os.path.exists(f"{P1C}/xai_{r}.npz")]
X, maps28 = {}, {}
rows = []
for r in RUNSX:
    d = np.load(xai_path(r)); st = d["steps"]
    pr = d["probs"].astype(float); ok = pr.argmax(1) == ys
    gc = up_cam(d["cam"]); oc = np.clip(up_occ(d["occ"]), 0, None)
    maps28[r] = (np.array([to28(m) for m in gc]), np.array([to28(m) for m in oc]))
    p0 = np.maximum(d["random_deletion"][:, 0], 1e-6)
    auc = {k: trap(d[k], st, axis=1) for k in ["gradcam_deletion", "occlusion_deletion", "random_deletion",
                                                 "gradcam_insertion", "occlusion_insertion", "random_insertion"]}
    nauc = {k: trap(d[k] / p0[:, None], st, axis=1) for k in ["gradcam_deletion", "occlusion_deletion", "random_deletion"]}
    leaf = lambda s: ((s * M).sum((1, 2)) / np.maximum(s.sum((1, 2)), 1e-9))  # noqa: E731
    pg = lambda s: np.array([M[j].ravel()[np.argmax(s[j])] for j in range(N)])  # noqa: E731
    gl, ol, gp, op = leaf(gc), leaf(oc), pg(gc), pg(oc)
    row = dict(run=r, group=group(r), sample_acc=ok.mean(), p0=p0.mean())
    for m in ("gradcam", "occlusion"):
        D, R_ = auc[f"{m}_deletion"], auc["random_deletion"]
        row[f"{m}_del"] = D.mean(); row[f"{m}_ins"] = auc[f"{m}_insertion"].mean()
        row[f"{m}_beats_rand"] = (D < R_).mean()
        row[f"{m}_p_vs_rand"] = stats.wilcoxon(D, R_).pvalue
        row[f"{m}_ndel"] = nauc[f"{m}_deletion"].mean()
        row[f"{m}_ins_minus_del"] = (auc[f"{m}_insertion"] - D).mean()
    row["rand_del"] = auc["random_deletion"].mean(); row["rand_ins"] = auc["random_insertion"].mean()
    row["rand_ndel"] = nauc["random_deletion"].mean()
    row.update(gradcam_leaf=gl[valid].mean(), occlusion_leaf=ol[valid].mean(), leaf_area=area[valid].mean(),
               gradcam_pg=gp[valid].mean(), occlusion_pg=op[valid].mean(),
               gc_vs_occ_rho=np.nanmean([sp(a, b) for a, b in zip(maps28[r][0], maps28[r][1])]),
               occlusion_leaf_correct=ol[valid & ok].mean(), occlusion_leaf_wrong=ol[valid & ~ok].mean() if (valid & ~ok).any() else np.nan,
               gradcam_leaf_correct=gl[valid & ok].mean(), gradcam_leaf_wrong=gl[valid & ~ok].mean() if (valid & ~ok).any() else np.nan,
               n_wrong=int((~ok).sum()))
    rows.append(row)
XR = pd.DataFrame(rows)

# stability against the IID model and between seeds of the same scenario
ref = maps28["S1_s42"]
for k, m in ((0, "gradcam"), (1, "occlusion")):
    XR[f"{m}_rho_vs_IID"] = [np.nanmean([sp(a, b) for a, b in zip(ref[k], maps28[r][k])]) if r != "S1_s42" else np.nan for r in XR.run]
seedstab = {}
for g in SCEN:
    rs = runs_of(g, RUNSX)
    if len(rs) < 2:
        continue
    for k, m in ((0, "gradcam"), (1, "occlusion")):
        v = [np.nanmean([sp(a, b) for a, b in zip(maps28[rs[i]][k], maps28[rs[j]][k])]) for i in range(len(rs)) for j in range(i + 1, len(rs))]
        seedstab[f"{g}_{m}"] = [float(np.mean(v)), float(np.min(v)), float(np.max(v))]
# Grad-CAM stability under input noise (Phase-1 sample of 76 images, noise sigma = 0.02)
noise = {}
for r in RUNS13:   # the 76-image noise test exists for the 13 original runs
    d = np.load(f"{P1}/gradcam_{r}.npz")
    noise[r] = dict(rho=float(np.nanmean([sp(a, b) for a, b in zip(d["cam_true"].astype(float), d["cam_noisy"].astype(float))])),
                    pred_same=float((d["probs"].argmax(1) == d["probs_noisy"].argmax(1)).mean()))
XR["gradcam_noise_rho"] = XR.run.map(lambda r: noise[r]["rho"] if r in noise else np.nan)
XR["pred_same_noise"] = XR.run.map(lambda r: noise[r]["pred_same"] if r in noise else np.nan)
# sanity check: cascading randomisation
san = {}
for r in ("S1_s42", "S3_s42"):
    s = np.load(f"{P1B}/sanity_{r}.npz"); o = s["original"].astype(float)
    san[r] = {k: float(np.nanmean([sp(a, b) for a, b in zip(o, s[k].astype(float))])) for k in s.files if k != "original"}
XR.to_csv(f"{OUT}/xai_runs.csv", index=False)
cols = [c for c in XR.columns if c not in ("run", "group")]
XG = XR.groupby("group")[cols].agg(["mean", "std"])
XG.to_csv(f"{OUT}/xai_groups.csv")
# does explanation quality relate to accuracy across runs?
corr = {k: [float(v) for v in stats.spearmanr(XR.sample_acc, XR[k])] for k in
        ["gradcam_beats_rand", "occlusion_beats_rand", "occlusion_leaf", "gradcam_leaf", "gc_vs_occ_rho", "occlusion_ndel", "gradcam_ndel"]}
nz = XR[XR.run != "S1_s42"]
corr_iid = {k: [float(v) for v in stats.spearmanr(nz.sample_acc, nz[k])] for k in ["gradcam_rho_vs_IID", "occlusion_rho_vs_IID"]}
json.dump(dict(seed_stability=seedstab, noise=noise, sanity=san, spearman_vs_acc=corr, spearman_vs_acc_iidref=corr_iid,
               n_images=int(N), n_valid_masks=int(valid.sum()), leaf_area_mean=float(area[valid].mean())),
          open(f"{OUT}/xai_stats.json", "w"), indent=1)
pd.set_option("display.width", 300); pd.set_option("display.max_columns", 60)
print(XR.round(3).to_string(index=False))
print(XR.groupby("group")[cols].mean().round(3).T.to_string())
print(json.dumps(dict(seed_stability=seedstab, sanity=san, spearman_vs_acc=corr, iid=corr_iid), indent=1))
