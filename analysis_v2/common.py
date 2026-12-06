"""Shared definitions for the final analysis: runs, file locations and metric functions."""
import os
import numpy as np
import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
P1 = os.path.join(REPO, "results", "trust", "phase1")           # Phase 1: probabilities, corruptions, PlantDoc, Grad-CAM (76 images)
P1B = os.path.join(REPO, "results", "trust", "explanations")            # Phase 1b: Grad-CAM + occlusion (380 images), sanity, background test
P2 = os.path.join(REPO, "results", "logs_v2")  # Phase 2 logs
NEWP = os.path.join(REPO, "results", "trust", "probabilities_new")   # probabilities of the new models (computed locally)
OUT = os.path.join(REPO, "results", "summary_v2")
FIG = os.path.join(REPO, "figures_v2")
os.makedirs(OUT, exist_ok=True); os.makedirs(FIG, exist_ok=True)

SEEDS = (42, 43, 44)
SCEN = ["S1", "S2", "S3", "S4", "S5"]
ALGOS = ["FedProx", "FedBN"]
LABEL = {"S1": "S1 (IID, E = 3)", "S2": "S2 (α = 0.5, E = 3)", "S3": "S3 (α = 0.1, E = 3)",
         "S4": "S4 (α = 0.1, E = 1)", "S5": "S5 (α = 0.5, E = 1)",
         "FedProx": "FedProx (α = 0.1, E = 3)", "FedBN": "FedBN (α = 0.1, E = 3)"}
SHORT = {"S1": "IID", "S2": "α=0.5", "S3": "α=0.1", "S4": "α=0.1, E=1", "S5": "α=0.5, E=1",
         "FedProx": "FedProx", "FedBN": "FedBN"}
# validated categorical order (CVD-safe on white; lighter slots always carry a legend or direct label)
COL = {"S1": "#257de0", "S2": "#f47230", "S3": "#00b894", "S4": "#f2a600", "S5": "#ee7fac",
       "FedProx": "#008a17", "FedBN": "#6a4ce2"}
STEM13 = {("S1", 42): "", ("S2", 42): "_dirichlet_a05", ("S2", 43): "_dirichlet_a05_seed43",
          ("S2", 44): "_dirichlet_a05_seed44", ("S3", 42): "_dirichlet_a01", ("S3", 43): "_dirichlet_a01_seed43",
          ("S3", 44): "_dirichlet_a01_seed44", ("S4", 42): "_dirichlet_a01_epoch1",
          ("S4", 43): "_dirichlet_a01_epoch1_seed43", ("S4", 44): "_dirichlet_a01_epoch1_seed44",
          ("S5", 42): "_dirichlet_a05_e1", ("S5", 43): "_dirichlet_a05_e1_seed43", ("S5", 44): "_dirichlet_a05_e1_seed44"}
RUNS13 = [f"{s}_s{d}" for (s, d) in STEM13]
NEW = ["S1_s43", "S1_s44"] + [f"{a}_s{d}" for a in ALGOS for d in SEEDS]
ALL = RUNS13 + NEW
BYTES_PER_ROUND = 21_689_440
MB_PER_ROUND = BYTES_PER_ROUND / 2 ** 20
N_TEST = 8146


def group(run):
    return run.split("_s")[0]


def seed(run):
    return int(run.split("_s")[1])


def runs_of(g, pool=None):
    pool = pool or [r for r in ALL]
    return [r for r in pool if group(r) == g]


def log_path(run):
    g, d = group(run), seed(run)
    if (g, d) in STEM13:
        return f"{REPO}/results/logs/fl_results{STEM13[(g, d)]}.csv"
    if g == "S1":
        return f"{P2}/fl_results_iid_seed{d}.csv"
    tag = {"FedProx": "fedprox", "FedBN": "fedbn"}[g]
    return f"{P2}/fl_results_{tag}_a01_seed{d}.csv"


def load_log(run):
    return pd.read_csv(log_path(run))


def probs_clean(run):
    f = f"{P1}/probs_clean_{run}.npy" if run in RUNS13 else f"{NEWP}/probs_clean_{run}.npy"
    if not os.path.exists(f):
        return None
    P = np.load(f).astype(np.float64)
    return P / P.sum(1, keepdims=True)


def probs_plantdoc(run):
    if run in RUNS13:
        P = np.load(f"{P1}/probs_plantdoc.npz")[run].astype(np.float64)
    else:
        f = f"{NEWP}/probs_plantdoc_{run}.npy"
        if not os.path.exists(f):
            return None
        P = np.load(f).astype(np.float64)
    return P / P.sum(1, keepdims=True)


_lab = np.load(f"{P1}/test_labels.npz")
Y = _lab["y"]
CLASSES = [str(c) for c in _lab["classes"]]
NC = len(CLASSES)


# ------------------------------------------------------------------ metrics
def ece(P, y, nb=15):
    c, ok = P.max(1), P.argmax(1) == y
    e = 0.0
    edges = np.linspace(0, 1, nb + 1)
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (c > lo) & (c <= hi)
        if m.any():
            e += m.mean() * abs(ok[m].mean() - c[m].mean())
    return e


def risk_coverage(P, y):
    c = P.max(1)
    err = (P.argmax(1) != y)[np.argsort(-c, kind="stable")]
    return np.cumsum(err) / np.arange(1, len(err) + 1)


def coverage_at(P, y, target_acc):
    acc = 1 - risk_coverage(P, y)
    ok = np.where(acc >= target_acc)[0]
    return (ok.max() + 1) / len(y) if len(ok) else 0.0


def temp_scale(P, T):
    L = np.log(np.clip(P, 1e-12, 1)) / T
    L -= L.max(1, keepdims=True)
    Q = np.exp(L)
    return Q / Q.sum(1, keepdims=True)


def fit_T(P, y):
    from scipy.optimize import minimize_scalar
    f = lambda t: -np.log(np.clip(temp_scale(P, t)[np.arange(len(y)), y], 1e-12, 1)).mean()  # noqa: E731
    return minimize_scalar(f, bounds=(0.05, 5.0), method="bounded").x


def ts_crossfit(P, y, seed_=0):
    """Temperature scaling fitted on one half of the test set and evaluated on the other, both ways."""
    idx = np.random.default_rng(seed_).permutation(len(y))
    A, B = idx[: len(y) // 2], idx[len(y) // 2:]
    Ts, eces, nlls = [], [], []
    for fit, ev in ((A, B), (B, A)):
        T = fit_T(P[fit], y[fit]); Q = temp_scale(P[ev], T)
        Ts.append(T); eces.append(ece(Q, y[ev]))
        nlls.append(-np.log(np.clip(Q[np.arange(len(ev)), y[ev]], 1e-12, 1)).mean())
    return float(np.mean(Ts)), float(np.mean(eces)), float(np.mean(nlls))


def reliability(P, y):
    from sklearn.metrics import f1_score, roc_auc_score
    ok = P.argmax(1) == y; c = P.max(1)
    T, ece_ts, nll_ts = ts_crossfit(P, y)
    return dict(acc=ok.mean(), macro_f1=f1_score(y, P.argmax(1), average="macro", labels=range(NC)),
                ece=ece(P, y), nll=-np.log(np.clip(P[np.arange(len(y)), y], 1e-12, 1)).mean(),
                brier=((P - np.eye(NC)[y]) ** 2).sum(1).mean(), mean_conf=c.mean(),
                conf_correct=c[ok].mean(), conf_wrong=c[~ok].mean(),
                overconf_err_pct=100 * ((~ok) & (c > 0.9)).mean(),
                auroc_err=roc_auc_score(~ok, -c), aurc=risk_coverage(P, y).mean(),
                cov95=coverage_at(P, y, 0.95), cov99=coverage_at(P, y, 0.99),
                T=T, ece_ts=ece_ts, nll_ts=nll_ts)


def bootstrap_ci(ok, n=10000, seed_=0):
    rng = np.random.default_rng(seed_)
    m = np.array([ok[rng.integers(0, len(ok), len(ok))].mean() for _ in range(n)])
    return np.percentile(m, [2.5, 97.5])


def mean_sd(v):
    v = np.asarray(v, float)
    return v.mean(), (v.std(ddof=1) if len(v) > 1 else 0.0)


def fmt(m, s, d=2):
    return f"{m:.{d}f} ± {s:.{d}f}"
