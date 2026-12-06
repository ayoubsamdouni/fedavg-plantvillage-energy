"""Figures of the revised manuscript (300 dpi PNG). Usage: python figs.py [fig2 fig3 ...]"""
import json
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from common import *  # noqa: F401,F403

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
                     "ytick.major.width": 0.6, "grid.color": "#e6e6e6", "grid.linewidth": 0.5,
                     "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.03})
INK, INK2, GREY = "#191919", "#666666", "#9a9a9a"
LS = {42: "-", 43: "--", 44: ":"}


def save(fig, name):
    fig.savefig(f"{FIG}/{name}.png"); plt.close(fig); print("saved", name)


def panel_label(ax, s, x=-0.14, y=1.04):
    ax.text(x, y, s, transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom", ha="left", color=INK)


# ------------------------------------------------------------------ Figure 2: accuracy curves
def fig2():
    A = pd.read_csv(f"{OUT}/acc_runs.csv").set_index("run")
    fig, axs = plt.subplots(2, 3, figsize=(7.2, 4.4), sharex=True, sharey=True)
    iid = np.mean([load_log(r).set_index("round").accuracy.values * 100 for r in runs_of("S1")], axis=0)
    for ax, g, lab in zip(axs.ravel()[:5], SCEN, "abcde"):
        for r in runs_of(g):
            d = load_log(r)
            ax.plot(d["round"], d.accuracy * 100, color=COL[g], lw=1.3, ls=LS[seed(r)])
        if g != "S1":
            ax.plot(np.arange(len(iid)), iid, color=GREY, lw=1.0, ls=(0, (4, 2)), zorder=0)
        v = A[A.index.isin(runs_of(g))].r30
        ax.set_title(f"{LABEL[g]}\nround 30: {v.mean():.2f} ± {v.std(ddof=1):.2f}%", color=INK)
        panel_label(ax, f"({lab})")
    ax = axs[1, 2]
    for g in ["S3", "FedProx", "FedBN"]:
        M = np.array([load_log(r).accuracy.values * 100 for r in runs_of(g)])
        x = load_log(runs_of(g)[0])["round"].values
        ax.fill_between(x, M.min(0), M.max(0), color=COL[g], alpha=0.15, lw=0)
        ax.plot(x, M.mean(0), color=COL[g], lw=1.5, label={"S3": "FedAvg (S3)"}.get(g, g))
    pers = [load_log(r).set_index("round").pers_acc_mean for r in runs_of("FedBN")]
    pr = pd.concat(pers, axis=1).dropna()
    pr = pr[pr.index > 0] * 100
    ax.plot(pr.index, pr.mean(1), "D", ms=3.5, color=COL["FedBN"], mfc="white", mew=1.1, label="FedBN, personalised")
    ax.plot(np.arange(len(iid)), iid, color=GREY, lw=1.0, ls=(0, (4, 2)), zorder=0)
    ax.set_title("α = 0.1, E = 3: FedAvg vs. baselines\n(mean of 3 seeds, band = range)", color=INK)
    ax.legend(loc="lower right", frameon=False, handlelength=1.6)
    panel_label(ax, "(f)")
    for ax in axs.ravel():
        ax.set_ylim(0, 100); ax.set_xlim(0, 30); ax.grid(True, axis="y"); ax.set_xticks([0, 10, 20, 30])
    for ax in axs[1]:
        ax.set_xlabel("Communication round")
    for ax in axs[:, 0]:
        ax.set_ylabel("Test accuracy (%)")
    hs = [Line2D([], [], color=INK2, ls=LS[s], lw=1.2, label=f"seed {s}") for s in SEEDS]
    hs.append(Line2D([], [], color=GREY, ls=(0, (4, 2)), lw=1.0, label="IID mean (S1)"))
    fig.legend(handles=hs, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.035))
    fig.tight_layout(rect=(0, 0.03, 1, 1), h_pad=1.2, w_pad=0.6)
    save(fig, "fig2_accuracy")


# ------------------------------------------------------------------ Figure 3: reliability
def fig3():
    R = pd.read_csv(f"{OUT}/rel_runs.csv")
    have = R.run.tolist()
    fig = plt.figure(figsize=(7.2, 2.75))
    gs = fig.add_gridspec(1, 3, width_ratios=[0.95, 1.0, 1.65], wspace=0.40)
    ax = fig.add_subplot(gs[0])
    bins = np.linspace(0, 1, 11)
    for g in SCEN:
        rs = [r for r in runs_of(g) if r in have]
        c = np.concatenate([probs_clean(r).max(1) for r in rs]); ok = np.concatenate([probs_clean(r).argmax(1) == Y for r in rs])
        xs, ys = [], []
        for lo, hi in zip(bins[:-1], bins[1:]):
            m = (c > lo) & (c <= hi)
            if m.sum() >= 100 * len(rs):
                xs.append(c[m].mean()); ys.append(ok[m].mean())
        ax.plot(xs, ys, "o-", color=COL[g], lw=1.3, ms=3.2, label=SHORT[g])
    ax.plot([0, 1], [0, 1], color=GREY, lw=0.8, ls="--")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.02); ax.set_aspect("equal")
    ax.set_xlabel("Mean confidence (max softmax)"); ax.set_ylabel("Observed accuracy")
    ax.set_title("(a) Reliability diagram", color=INK, loc="left")
    ax.legend(frameon=False, loc="lower right", fontsize=6.3, handlelength=1.4)
    ax = fig.add_subplot(gs[1])
    cov = np.arange(1, N_TEST + 1) / N_TEST
    for r in have:
        if group(r) not in SCEN:
            continue
        ax.plot(cov * 100, risk_coverage(probs_clean(r), Y) * 100, color=COL[group(r)], lw=1.0, ls=LS[seed(r)])
    ax.axhline(1, color=GREY, lw=0.7, ls="--"); ax.text(1, 1.7, "1% error", fontsize=6.3, color=INK2)
    ax.set_ylim(0, 35); ax.set_xlim(0, 100)
    ax.set_xlabel("Coverage: images accepted (%)"); ax.set_ylabel("Error on accepted images (%)")
    ax.set_title("(b) Risk–coverage curves", color=INK, loc="left"); ax.grid(True, axis="y")
    ax = fig.add_subplot(gs[2])
    order = [g for g in SCEN + ALGOS if (R.group == g).any()]
    x0, xt, xl, centers = 0, [], [], []
    for g in order:
        d = R[R.group == g].sort_values("seed")
        xs = []
        for _, row in d.iterrows():
            ax.plot([x0, x0], [row.ece_ts, row.ece], color="#cfcfcf", lw=1.6, zorder=1)
            ax.plot(x0, row.ece, "o", color=COL[g], ms=4.5, zorder=2)
            ax.plot(x0, row.ece_ts, "o", mfc="white", mec=COL[g], mew=1.2, ms=4.5, zorder=2)
            xt.append(x0); xl.append(str(row.seed)); xs.append(x0)
            x0 += 1
        centers.append((np.mean(xs), {"S1": "IID", "S2": "α=0.5", "S3": "α=0.1", "S4": "α=0.1, E=1", "S5": "α=0.5, E=1", "FedProx": "FedProx", "FedBN": "FedBN"}[g]))
        x0 += 1.0
    ax.set_xticks([]); ax.spines["bottom"].set_visible(True)
    for cx, name in centers:
        ax.text(cx + 0.6, -0.03, name, ha="right", va="top", rotation=35, rotation_mode="anchor", fontsize=6.2, color=INK, transform=ax.get_xaxis_transform())
    ax.set_ylabel("Expected calibration error"); ax.set_ylim(0, 0.28); ax.grid(True, axis="y")
    hs = [Line2D([], [], marker="o", ls="", color=INK2, ms=4.5, label="as trained"),
          Line2D([], [], marker="o", ls="", mfc="white", mec=INK2, ms=4.5, label="after scaling")]
    ax.legend(handles=hs, frameon=False, loc="upper left", fontsize=6.0, bbox_to_anchor=(-0.02, 1.02), handletextpad=0.2)
    ax.set_title("(c) Calibration error per run", color=INK, loc="left")
    save(fig, "fig3_reliability")


# ------------------------------------------------------------------ Figure 4: class-level failure
def fig4():
    C = pd.read_csv(f"{OUT}/class_level.csv")
    fed = C[C.group.isin(["S2", "S3", "S4", "S5"])]
    fig = plt.figure(figsize=(7.2, 3.1))
    gs = fig.add_gridspec(2, 2, width_ratios=[1, 1.75], height_ratios=[1, 0.5], wspace=0.3, hspace=0.1)
    ax = fig.add_subplot(gs[:, 0])
    rng = np.random.default_rng(0)
    for k in range(1, 6):
        d = fed[fed.n_hold == k]
        ax.boxplot([d.f1], positions=[k], widths=0.55, showfliers=False, patch_artist=True,
                   boxprops=dict(facecolor="#f2f2f2", edgecolor=INK2, lw=0.7), medianprops=dict(color=INK, lw=1.2),
                   whiskerprops=dict(color=INK2, lw=0.7), capprops=dict(color=INK2, lw=0.7))
        for g in ["S2", "S3", "S4", "S5"]:
            e = d[d.group == g]
            ax.scatter(k + rng.uniform(-0.22, 0.22, len(e)), e.f1, s=5, color=COL[g], alpha=0.75, lw=0, zorder=3)
        ax.text(k, 1.04, f"n={len(d)}", ha="center", fontsize=6, color=INK2)
    ax.set_xticks(range(1, 6)); ax.set_ylim(-0.03, 1.09)
    ax.set_xlabel("Clients holding ≥ 10 training images of the class"); ax.set_ylabel("Per-class F1 (round 30)")
    hs = [Line2D([], [], marker="o", ls="", color=COL[g], ms=3.5, label=SHORT[g]) for g in ["S2", "S3", "S4", "S5"]]
    ax.legend(handles=hs, frameon=False, loc="lower right", fontsize=6.2, handletextpad=0.2)
    ax.set_title("(a) Class F1 vs. spread over clients", loc="left", color=INK)
    # (b) partition of seed 43, alpha = 0.1, and the F1 of the two models trained on it
    cnt = np.load(f"{OUT}/client_counts.npz")["a0.1_s43"]
    owner = cnt.argmax(0); order = np.lexsort((-cnt.max(0), owner))
    axh = fig.add_subplot(gs[0, 1])
    frac = cnt[:, order] / np.maximum(cnt[:, order].sum(0, keepdims=True), 1)
    axh.imshow(frac, aspect="auto", cmap="Blues", vmin=0, vmax=1, interpolation="nearest")
    axh.set_yticks(range(5)); axh.set_yticklabels([f"client {k + 1}" for k in range(5)], fontsize=6)
    axh.set_xticks([]); axh.tick_params(length=0)
    for sp_ in axh.spines.values():
        sp_.set_visible(False)
    yl, hl = CLASSES.index("Tomato___Tomato_Yellow_Leaf_Curl_Virus"), CLASSES.index("Orange___Haunglongbing_(Citrus_greening)")
    for c, name in ((yl, "YLCV"), (hl, "HLB")):
        j = int(np.where(order == c)[0][0])
        axh.add_patch(plt.Rectangle((j - 0.5, -0.5), 1, 5, fill=False, ec="#d62728", lw=1.0))
        axh.text(j, -0.6, name, ha="center", va="bottom", fontsize=5.8, color="#d62728")
    axh.set_title("(b) Partition at α = 0.1, seed 43: share of each class per client", loc="left", color=INK, pad=11)
    axf = fig.add_subplot(gs[1, 1], sharex=axh)
    w = 0.38
    for off, r in ((-w / 2, "S3_s43"), (w / 2, "S4_s43")):
        f = C[C.run == r].set_index("cid").f1.reindex(order).values
        axf.bar(np.arange(len(order)) + off, f, width=w, color=COL[group(r)], lw=0, label=f"{SHORT[group(r)]} (seed 43)")
    single = (cnt[:, order] >= 10).sum(0) == 1
    for j in np.where(single)[0]:
        axf.text(j, 1.02, "•", ha="center", va="bottom", fontsize=6, color=INK)
    axf.set_ylim(0, 1.15); axf.set_yticks([0, 0.5, 1]); axf.set_ylabel("F1", fontsize=7)
    axf.set_xlabel("Classes, grouped by majority client (• = class held by one client)", fontsize=7)
    axf.set_xticks([]); axf.legend(frameon=False, ncol=2, fontsize=6, loc="upper center", bbox_to_anchor=(0.5, -0.32))
    save(fig, "fig4_class_failure")


# ------------------------------------------------------------------ Figure 5: robustness
def fig5():
    CR = pd.read_csv(f"{OUT}/corr_runs.csv")
    PD = pd.read_csv(f"{OUT}/plantdoc_runs.csv")
    rel = pd.read_csv(f"{OUT}/rel_runs.csv").set_index("run")
    names = {"gaussian_noise": "Gaussian noise", "gaussian_blur": "Gaussian blur", "brightness": "Brightness",
             "contrast": "Contrast", "jpeg": "JPEG compression"}
    fig = plt.figure(figsize=(7.2, 4.8))
    gs = fig.add_gridspec(2, 5, height_ratios=[1, 1.15], hspace=0.55, wspace=0.35)
    gb = gs[1, :].subgridspec(1, 3, width_ratios=[1, 1, 1.9], wspace=0.38)
    for i, (c, nm) in enumerate(names.items()):
        ax = fig.add_subplot(gs[0, i])
        for g in SCEN:
            rs = runs_of(g, RUNS13)
            base = rel.loc[rs].acc.mean() * 100
            d = CR[(CR.corruption == c) & (CR.group == g)].groupby("severity").acc.mean() * 100
            ax.plot([0, 1, 2, 3], [base] + d.tolist(), "o-", color=COL[g], lw=1.1, ms=2.6, label=SHORT[g])
        ax.set_title(f"({'abcde'[i]}) {nm}", loc="left", color=INK, fontsize=7.4)
        ax.set_xticks([0, 1, 2, 3]); ax.set_ylim(0, 100); ax.grid(True, axis="y")
        ax.set_xlabel("severity (0 = clean)", fontsize=6.8)
        if i == 0:
            ax.set_ylabel("Accuracy (%)")
        else:
            ax.set_yticklabels([])
    hs = [Line2D([], [], color=COL[g], marker="o", ms=3, lw=1.1, label=SHORT[g]) for g in SCEN]
    fig.legend(handles=hs, loc="upper center", ncol=5, frameon=False, bbox_to_anchor=(0.5, 1.0))
    # PlantDoc: confidence on lab vs field images for an IID and a heterogeneous model
    pdz = np.load(f"{P1}/probs_plantdoc.npz")
    bins = np.linspace(0, 1, 26)
    for k, r in enumerate(["S1_s42", "S4_s42"]):
        ax = fig.add_subplot(gb[0, k])
        lab_c = probs_clean(r).max(1); fld_c = probs_plantdoc(r).max(1)
        ax.hist(lab_c, bins=bins, density=True, color=COL[group(r)], alpha=0.85, label="PlantVillage test (lab)")
        ax.hist(fld_c, bins=bins, density=True, histtype="step", color=INK, lw=1.1, label="PlantDoc (field)")
        a = PD.set_index("run").loc[r, "auroc_lab_vs_field"]
        ax.set_title(f"({'fg'[k]}) {SHORT[group(r)]}, seed {seed(r)}\nAUROC = {a:.2f}", loc="left", color=INK, fontsize=7.4)
        ax.set_xlabel("Max-softmax confidence", fontsize=6.8)
        if k == 0:
            ax.set_ylabel("Density")
            ax.legend(frameon=False, fontsize=5.6, loc="upper left", bbox_to_anchor=(-0.02, 1.0))
    ax = fig.add_subplot(gb[0, 2])
    d = PD.dropna(subset=["auroc_lab_vs_field"]).set_index("run")
    for g in SCEN + ALGOS:
        e = d[(d.group == g) & d.index.isin(rel.index)]
        if len(e):
            ax.scatter(rel.loc[e.index].acc * 100, e.auroc_lab_vs_field, s=22, color=COL[g], label=SHORT[g], zorder=3,
                       ec="white", lw=0.6, marker="o" if g in SCEN else "D")
    if any(g in set(d.group) for g in ALGOS):
        hs = [Line2D([], [], marker="D", ls="", color=COL[g], ms=4, label=g) for g in ALGOS]
        ax.legend(handles=hs, frameon=False, fontsize=6.2, loc="upper left")
    ax.set_xlabel("Clean accuracy on PlantVillage test set (%)"); ax.set_ylabel("AUROC: lab vs. field images")
    ax.set_title("(h) Can confidence flag field images?", loc="left", color=INK, fontsize=7.4)
    ax.axhline(0.5, color=GREY, lw=0.7, ls="--"); ax.text(91, 0.51, "chance level", fontsize=6.2, color=INK2)
    ax.set_ylim(0.45, 1.0); ax.grid(True)
    save(fig, "fig5_robustness")


# ------------------------------------------------------------------ Figure 6: explanation examples
def fig6():
    from scipy import ndimage
    S = np.load(f"{P1B}/xai_sample.npz"); imgs = S["images_u8"]; ys = S["y"]; M = S["masks"]; area = S["area"]
    runs = ["S1_s42", "S4_s42"]
    X = {r: np.load(f"{P1B}/xai_{r}.npz") for r in runs}
    want = ["Apple___Apple_scab", "Corn_(maize)___Northern_Leaf_Blight", "Grape___Black_rot",
            "Pepper,_bell___Bacterial_spot", "Potato___Early_blight", "Tomato___Late_blight", "Strawberry___Leaf_scorch"]
    pick = []
    for w in want:
        c = CLASSES.index(w)
        cand = [j for j in np.where(ys == c)[0] if 0.2 < area[j] < 0.7]
        wrong = [j for j in cand if X["S4_s42"]["probs"][j].astype(float).argmax() != c]
        pick.append((wrong or cand)[0] if w in ("Grape___Black_rot", "Pepper,_bell___Bacterial_spot") else cand[0])
    def occ_up(o):
        acc = np.zeros((224, 224)); cnt = np.zeros((224, 224))
        for a, yy in enumerate(range(0, 193, 16)):
            for b, xx in enumerate(range(0, 193, 16)):
                acc[yy:yy + 32, xx:xx + 32] += o[a, b]; cnt[yy:yy + 32, xx:xx + 32] += 1
        return np.clip(acc / np.maximum(cnt, 1), 0, None)
    rows = [("Image and\nleaf mask", None, None)] + [(f"{SHORT[group(r)]}\n{m}", r, m) for r in runs for m in ("Grad-CAM", "Occlusion")]
    fig, axs = plt.subplots(len(rows), len(pick), figsize=(7.2, 5.6))
    for j, idx in enumerate(pick):
        for i, (title, r, m) in enumerate(rows):
            ax = axs[i, j]; ax.imshow(imgs[idx]); ax.set_xticks([]); ax.set_yticks([])
            for sp_ in ax.spines.values():
                sp_.set_visible(False)
            if r is None:
                ax.contour(M[idx].astype(float), [0.5], colors="white", linewidths=0.9)
                ax.set_title(CLASSES[ys[idx]].replace("___", "\n").replace("_", " ").replace(",", "")[:34], fontsize=5.8, color=INK)
            else:
                sal = ndimage.zoom(X[r]["cam"][idx].astype(float), 16, order=1) if m == "Grad-CAM" else occ_up(X[r]["occ"][idx].astype(float))
                sal = sal / (sal.max() + 1e-9)
                ax.imshow(sal, cmap="inferno", alpha=0.55, vmin=0, vmax=1)
                p = X[r]["probs"][idx].astype(float); ok = p.argmax() == ys[idx]
                if m == "Grad-CAM":
                    ax.text(3, 218, f"{'✓' if ok else '✗'} p={p[ys[idx]]:.2f}", fontsize=5.6, color="white",
                            bbox=dict(fc="#2e7d32" if ok else "#c62828", ec="none", pad=0.6))
            if j == 0:
                ax.set_ylabel(title, fontsize=6.2, color=INK, rotation=90, labelpad=3)
    fig.subplots_adjust(wspace=0.03, hspace=0.08)
    save(fig, "fig6_xai_examples")


# ------------------------------------------------------------------ Figure 7: explanation metrics
def fig7():
    XR = pd.read_csv(f"{OUT}/xai_runs.csv")
    XS = json.load(open(f"{OUT}/xai_stats.json"))
    S = np.load(f"{P1B}/xai_sample.npz")
    fig, axs = plt.subplots(2, 3, figsize=(7.2, 4.7))
    MC = {"gradcam": COL["S1"], "occlusion": COL["S2"], "random": GREY}
    for ax, g, lab in ((axs[0, 0], "S1", "a"), (axs[0, 1], "S4", "b")):
        rs = runs_of(g, RUNS13)
        for m in ("gradcam", "occlusion", "random"):
            cur = []
            for r in rs:
                d = np.load(f"{P1B}/xai_{r}.npz"); p0 = np.maximum(d["random_deletion"][:, 0], 1e-6)
                cur.append(d[f"{m}_deletion"] / p0[:, None])
            cur = np.concatenate(cur); st = d["steps"]
            ax.plot(st * 100, cur.mean(0), "o-", ms=2.5, lw=1.3, color=MC[m], label={"gradcam": "Grad-CAM order", "occlusion": "Occlusion order", "random": "Random order"}[m])
        ax.set_ylim(0, 1.05); ax.set_xlabel("Pixels deleted (%)"); ax.grid(True, axis="y")
        ax.set_title(f"({lab}) Deletion, {SHORT[g]}", loc="left", color=INK)
    axs[0, 0].set_ylabel("p(true class) / p at 0%"); axs[0, 0].legend(frameon=False, fontsize=6.2)
    ax = axs[0, 2]
    x0, centers = 0, []
    for g in SCEN:
        d = XR[XR.group == g]
        xs = np.arange(len(d)) * 0.28 + x0
        ax.scatter(xs, d.gradcam_beats_rand * 100, marker="o", s=16, color=MC["gradcam"], zorder=3)
        ax.scatter(xs, d.occlusion_beats_rand * 100, marker="s", s=16, color=MC["occlusion"], zorder=3)
        centers.append((xs.mean(), SHORT[g].replace(", ", "\n"))); x0 += 1.3
    ax.axhline(50, color=GREY, lw=0.8, ls="--"); ax.text(5.6, 44, "= random", fontsize=6, color=INK2, ha="right")
    ax.set_xticks([c for c, _ in centers]); ax.set_xticklabels([n for _, n in centers], fontsize=6)
    ax.set_ylim(40, 100); ax.set_ylabel("Maps beating random (% of images)"); ax.grid(True, axis="y")
    hs = [Line2D([], [], marker="o", ls="", color=MC["gradcam"], label="Grad-CAM"), Line2D([], [], marker="s", ls="", color=MC["occlusion"], label="Occlusion")]
    ax.legend(handles=hs, frameon=False, fontsize=6.2, loc="upper left")
    ax.set_title("(c) Faithfulness", loc="left", color=INK)
    ax = axs[1, 0]
    G = XR.groupby("group")
    xs = np.arange(len(SCEN))
    for k, (m, mk) in enumerate((("gradcam", "o"), ("occlusion", "s"))):
        mu = G[f"{m}_leaf"].mean().reindex(SCEN) * 100
        for i, g in enumerate(SCEN):
            v = XR[XR.group == g][f"{m}_leaf"] * 100
            ax.scatter(np.full(len(v), i + (k - 0.5) * 0.25), v, marker=mk, s=12, color=MC[m], alpha=0.8, zorder=3)
        ax.plot(xs + (k - 0.5) * 0.25, mu.values, color=MC[m], lw=0.8, alpha=0.6)
    ax.axhline(XS["leaf_area_mean"] * 100, color=GREY, lw=0.8, ls="--")
    ax.text(2.45, XS["leaf_area_mean"] * 100 - 3.4, "leaf area = uniform map", fontsize=6, color=INK2, ha="right")
    ax.set_xticks(xs); ax.set_xticklabels([SHORT[g].replace(", ", "\n") for g in SCEN], fontsize=6)
    ax.set_ylabel("Saliency inside the leaf (%)"); ax.set_ylim(40, 70); ax.grid(True, axis="y")
    ax.set_title("(d) Localization on the leaf", loc="left", color=INK)
    ax = axs[1, 1]
    st = XS["seed_stability"]
    gs_ = [g for g in SCEN if f"{g}_gradcam" in st]
    for k, (m, mk) in enumerate((("gradcam", "o"), ("occlusion", "s"))):
        vi = XR.groupby("group")[f"{m}_rho_vs_IID"].mean().reindex(gs_)
        xs = np.arange(len(gs_)) + (k - 0.5) * 0.2
        ax.plot(xs, vi.values, mk + "-", color=MC[m], lw=1.1, ms=4, label=f"{'Grad-CAM' if m == 'gradcam' else 'Occlusion'}: vs IID seed 42")
        ss = [st[f"{g}_{m}"][0] for g in gs_]
        ax.plot(xs, ss, mk + ":", color=MC[m], lw=1.1, ms=4, mfc="white", label=f"{'Grad-CAM' if m == 'gradcam' else 'Occlusion'}: between seeds")
    ax.set_xticks(range(len(gs_))); ax.set_xticklabels([SHORT[g].replace(", ", "\n") for g in gs_], fontsize=6)
    ax.set_ylim(0, 0.6); ax.set_ylabel("Spearman ρ between maps"); ax.grid(True, axis="y")
    ax.legend(frameon=False, fontsize=5.6, loc="upper right")
    ax.set_title("(e) Stability across models", loc="left", color=INK)
    ax = axs[1, 2]
    for r, mk in (("S1_s42", "o"), ("S3_s42", "s")):
        v = XS["sanity"][r]
        ax.plot([0, 10, 25, 50, 100], [1] + [v[f"rand_{k}"] for k in (10, 25, 50, 100)], mk + "-", color=COL[group(r)], lw=1.2, ms=4, label=f"{SHORT[group(r)]} (seed 42)")
    ax.axhline(0, color=GREY, lw=0.7, ls="--")
    ax.set_xlabel("Weighted layers randomized, from the top (%)"); ax.set_ylabel("ρ with original Grad-CAM")
    ax.set_ylim(-0.1, 1.05); ax.grid(True, axis="y"); ax.legend(frameon=False, fontsize=6.2)
    ax.set_title("(f) Sanity check (cascading)", loc="left", color=INK)
    fig.tight_layout(h_pad=1.4, w_pad=1.0)
    save(fig, "fig7_xai_metrics")


# ------------------------------------------------------------------ Figure 8: background test
def fig8():
    BG = pd.read_csv(f"{OUT}/background_runs.csv")
    fig, ax = plt.subplots(figsize=(7.2, 2.6))
    x0, xt, xl, cen = 0, [], [], []
    for g in SCEN:
        d = BG[BG.group == g].sort_values("run")
        xs = []
        for _, r in d.iterrows():
            ax.plot([x0, x0], [r.bg_null * 100, r.clean * 100], color="#e3e3e3", lw=1.2, zorder=1)
            ax.scatter(x0, r.clean * 100, marker="o", s=20, color=INK, zorder=3)
            ax.scatter(x0, r.leaf_acc * 100, marker="D", s=18, color=COL["S1"], zorder=3)
            ax.scatter(x0, r.bg_acc * 100, marker="s", s=18, color=COL["S2"], zorder=3)
            ax.scatter(x0, r.bg_null * 100, marker="_", s=60, color=INK2, zorder=3, lw=1.4)
            xs.append(x0); x0 += 1
        cen.append((np.mean(xs), LABEL[g])); x0 += 0.8
    ax.set_xticks([c for c, _ in cen]); ax.set_xticklabels([n.replace(" (", "\n(") for _, n in cen], fontsize=6.4)
    ax.set_ylabel("Accuracy (%)"); ax.set_ylim(0, 100); ax.grid(True, axis="y")
    hs = [Line2D([], [], marker="o", ls="", color=INK, label="original image"),
          Line2D([], [], marker="D", ls="", color=COL["S1"], label="leaf only (background grey)"),
          Line2D([], [], marker="s", ls="", color=COL["S2"], label="background only (leaf removed)"),
          Line2D([], [], marker="_", ls="", color=INK2, ms=9, mew=1.4, label="no-information level")]
    ax.legend(handles=hs, frameon=False, ncol=4, fontsize=6.0, loc="upper center", bbox_to_anchor=(0.5, 1.17), columnspacing=1.0, handletextpad=0.3)
    save(fig, "fig8_background")


# ------------------------------------------------------------------ Figure 1: study design
def fig1():
    from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
    fig = plt.figure(figsize=(7.2, 3.9))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 100); ax.set_ylim(0, 54); ax.axis("off")
    EDGE, FILL, HEAD = "#b8b8b8", "#f7f7f7", INK

    def box(x, y, w, h, title=None, fc=FILL, ec=EDGE, lw=0.8):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=1.2", fc=fc, ec=ec, lw=lw))
        if title:
            ax.text(x + 1.0, y + h - 1.2, title, fontsize=7.2, fontweight="bold", color=HEAD, va="top")

    def arrow(x0, y0, x1, y1):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=9, lw=0.9, color=INK2))

    def swatch(x, y, c):
        ax.add_patch(plt.Rectangle((x, y - 0.6), 1.2, 1.2, color=c, lw=0))

    for x, t in ((1, "(a) Data and partitions"), (34, "(b) Federated training"), (67.5, "(c) Evaluation of the final models")):
        ax.text(x, 53, t, fontsize=8.0, fontweight="bold", color=INK, va="top")
    # (a)
    box(1, 40, 30, 10, "PlantVillage (laboratory images)")
    ax.text(2, 46.0, "54,305 images · 38 classes · 14 crops\nstratified split (seed 42):\n46,159 training pool · 8,146 test images", fontsize=6.2, color=INK, va="top", linespacing=1.35)
    box(1, 1, 30, 36, "5 clients, ≤ 3,000 images each")
    ax.text(2, 33.2, "rows: clients · columns: 38 classes · shade: share\nof the class held by each client (seed 42)", fontsize=5.6, color=INK2, va="top", linespacing=1.3)
    cnt = np.load(f"{OUT}/client_counts.npz")
    iid = np.tile(np.bincount(Y, minlength=NC), (5, 1)).astype(float)
    panels = [("IID (S1): 20% of every class per client", iid), ("Dirichlet α = 0.5 (S2, S5)", cnt["a0.5_s42"]),
              ("Dirichlet α = 0.1 (S3, S4, FedProx, FedBN)", cnt["a0.1_s42"])]
    for i, (name, c) in enumerate(panels):
        y0 = 21.6 - i * 9.6
        ax.text(2.2, y0 + 6.3, name, fontsize=6.1, color=INK, va="bottom")
        frac = c / np.maximum(c.sum(0, keepdims=True), 1)
        sub = fig.add_axes([0.035, (y0 + 0.2) / 54, 0.26, 5.7 / 54])
        sub.imshow(frac, aspect="auto", cmap="Blues", vmin=0, vmax=1, interpolation="nearest")
        sub.set_xticks([]); sub.set_yticks([])
        for sp_ in sub.spines.values():
            sp_.set_color(EDGE); sp_.set_linewidth(0.5)
    arrow(31.6, 25, 33.4, 25)
    # (b)
    box(34, 24, 31, 26, "FedAvg: 5 clients, 30 rounds")
    ax.text(35, 46.0, "local Adam, batch 32, label smoothing 0.1\naverage of all weights and BN statistics\none short-lived process per client update", fontsize=6.0, color=INK, va="top", linespacing=1.35)
    rows = [("S1", "IID", "E = 3"), ("S2", "α = 0.5", "E = 3"), ("S3", "α = 0.1", "E = 3"), ("S4", "α = 0.1", "E = 1"), ("S5", "α = 0.5", "E = 1")]
    for k, (n, a, e) in enumerate(rows):
        y = 37.0 - k * 2.4
        swatch(35.2, y, COL[n]); ax.text(37.2, y, f"{n}: {a}, {e}", fontsize=6.2, color=INK, va="center")
    ax.text(63.5, 37.0, "each × 3 seeds\n(42, 43, 44)", fontsize=6.0, color=INK2, va="top", ha="right", linespacing=1.3)
    ax.text(35, 25.6, "E: local epochs per round", fontsize=5.8, color=INK2, va="center")
    box(34, 1, 31, 20, "Baselines at α = 0.1, E = 3, × 3 seeds")
    swatch(35.2, 15.6, COL["FedProx"]); ax.text(37.2, 15.6, "FedProx: proximal term, μ = 0.01", fontsize=6.2, color=INK, va="center")
    swatch(35.2, 12.4, COL["FedBN"]); ax.text(37.2, 12.4, "FedBN: batch-norm layers stay local;", fontsize=6.2, color=INK, va="center")
    ax.text(37.2, 10.4, "global model uses averaged BN", fontsize=6.2, color=INK, va="center")
    ax.text(35, 7.2, "same partitions, client subsets and\nhyperparameters as S3", fontsize=5.9, color=INK2, va="top", linespacing=1.3)
    ax.text(35, 2.6, "15 FedAvg + 6 baseline runs = 21 runs", fontsize=6.3, color=INK, fontweight="bold", va="center")
    arrow(65.6, 25, 67.2, 25)
    # (c)
    items = [("Accuracy and convergence", "round-30 accuracy, macro-F1, seed spread,\nrounds and uploads to reach 80%"),
             ("Reliability and uncertainty", "ECE, NLL, Brier, temperature scaling;\nerror detection (AUROC), risk–coverage"),
             ("Class-level failures", "per-class F1 vs. number of clients\nholding the class; confusions"),
             ("Robustness and lab-to-field shift", "5 corruptions × 3 severities;\n2,578 PlantDoc field images"),
             ("Explanations (380 test images)", "Grad-CAM and occlusion: faithfulness,\nleaf localisation, stability, sanity check;\nbackground-only / leaf-only test")]
    h = [8.6, 8.6, 8.6, 8.6, 10.6]
    y = 50.5
    for (t, d), hh in zip(items, h):
        y -= hh
        box(67.5, y + 0.35, 31.5, hh - 1.2, t, fc="white")
        ax.text(68.5, y + hh - 3.6, d, fontsize=6.0, color=INK, va="top", linespacing=1.3)
    save(fig, "fig1_design")


# ------------------------------------------------------------------ supplementary figures
def figS1():
    fig, ax = plt.subplots(figsize=(7.0, 3.6))
    ax.axvspan(0, 6, color="#eeeeee", lw=0, zorder=0)
    ax.text(0.5, 105, "shaded: first 6 local epochs", ha="left", va="bottom", fontsize=6.0, color=INK2, clip_on=False)
    for g in SCEN:
        E = 1 if g in ("S4", "S5") else 3
        for r in runs_of(g):
            d = load_log(r)
            ax.plot(d["round"] * E, d.accuracy * 100, color=COL[g], lw=1.5 if seed(r) == 42 else 0.8,
                    ls="--" if E == 1 else "-", alpha=1 if seed(r) == 42 else 0.7)
    ax.axvline(30, color=INK2, lw=0.8, ls=":")
    ax.text(31, 4, "equal local computation\n(E = 3: round 10; E = 1: round 30)", fontsize=6.3, color=INK2)
    ax.set_xlim(0, 90); ax.set_ylim(0, 104); ax.grid(True, axis="y")
    ax.set_xlabel("Cumulative local epochs per client (round × E)"); ax.set_ylabel("Test accuracy (%)")
    hs = [Line2D([], [], color=COL[g], lw=1.4, ls="--" if g in ("S4", "S5") else "-", label=LABEL[g]) for g in SCEN]
    ax.legend(handles=hs, frameon=False, fontsize=6.5, loc="lower right")
    save(fig, "figS1_cumulative_epochs")


def figS2():
    A = pd.read_csv(f"{OUT}/acc_runs.csv").set_index("run")
    fig, axs = plt.subplots(1, 2, figsize=(6.4, 2.8), sharey=True)
    for ax, (title, ka, kb) in zip(axs, (("(a) Equal communication (both at round 30)", "r30", "r30"),
                                         ("(b) Equal local computation (30 epochs each)", "r10", "r30"))):
        for i, (e3, e1, name) in enumerate((("S3", "S4", "α = 0.1"), ("S2", "S5", "α = 0.5"))):
            diffs = [A.loc[f"{e3}_s{d}", ka] - A.loc[f"{e1}_s{d}", kb] for d in SEEDS]
            ax.bar(i, np.mean(diffs), width=0.55, color=COL[e1], alpha=0.85)
            for d, v in zip(SEEDS, diffs):
                ax.plot(i + {42: -0.12, 43: 0, 44: 0.12}[d], v, "o", ms=4, color=INK, mfc="white")
        ax.axhline(0, color=INK2, lw=0.7)
        ax.set_xticks([0, 1]); ax.set_xticklabels(["α = 0.1\n(S3 vs. S4)", "α = 0.5\n(S2 vs. S5)"])
        ax.set_title(title, loc="left", color=INK, fontsize=7.6); ax.grid(True, axis="y")
    axs[0].set_ylabel("Accuracy of E = 3 minus E = 1 (pp)")
    save(fig, "figS2_epoch_cost")


def figS3():
    cnt = np.load(f"{OUT}/client_counts.npz")
    fig, axs = plt.subplots(2, 3, figsize=(7.2, 3.6), gridspec_kw={"hspace": 0.45})
    for i, a in enumerate((0.5, 0.1)):
        for j, d in enumerate(SEEDS):
            c = cnt[f"a{a}_s{d}"]; frac = c / np.maximum(c.sum(0, keepdims=True), 1)
            ax = axs[i, j]; ax.imshow(frac, aspect="auto", cmap="Blues", vmin=0, vmax=1, interpolation="nearest")
            ax.set_yticks(range(5)); ax.set_yticklabels([f"client {k + 1}" for k in range(5)] if j == 0 else [], fontsize=5.6)
            ax.set_xticks([0, 9, 19, 29, 37]); ax.set_xticklabels([1, 10, 20, 30, 38], fontsize=5.6)
            ax.set_title(f"α = {a}, seed {d} ({int(c.sum()):,} images)", loc="left", fontsize=6.8, color=INK)
            if i == 1:
                ax.set_xlabel("class index", fontsize=6.5)
    save(fig, "figS3_partitions")


def figS4():
    S = np.load(f"{P1B}/xai_sample.npz"); imgs = S["images_u8"]; M = S["masks"]; area = S["area"]; ys = S["y"]
    rng = np.random.default_rng(3)
    bad = list(np.where((area <= 0.1) | (area >= 0.9))[0])
    good = list(rng.choice(np.where((area > 0.1) & (area < 0.9))[0], 40 - len(bad), replace=False))
    sel = sorted(good) + bad
    fig, axs = plt.subplots(5, 8, figsize=(7.2, 4.8))
    for a_, j in zip(axs.ravel(), sel):
        a_.imshow(imgs[j]); a_.contour(M[j].astype(float), [0.5], colors="#d62728" if j in bad else "white", linewidths=0.7)
        a_.set_title(f"{area[j] * 100:.0f}%" + (" (excluded)" if j in bad else ""), fontsize=5.5, color=INK)
        a_.set_xticks([]); a_.set_yticks([])
        for sp_ in a_.spines.values():
            sp_.set_visible(False)
    fig.subplots_adjust(wspace=0.05, hspace=0.25)
    save(fig, "figS4_mask_qc")


if __name__ == "__main__":
    todo = sys.argv[1:] or [k for k in dir() if k.startswith("fig")]
    for k in todo:
        globals()[k]()
