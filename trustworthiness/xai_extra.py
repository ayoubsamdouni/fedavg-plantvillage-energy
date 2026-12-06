#!/usr/bin/env python3
"""
xai_extra.py - additional checks of the explanations and of background shortcuts on the
13 saved FedAvg models (no retraining). Uses the same test split and cached test images as
trust_xai.py.

Steps (run in this order):
  masks       : leaf/background segmentation (GrabCut) of all 8,146 test images
  background  : accuracy on background-only images (leaf removed) and leaf-only images
                (background replaced by uniform grey), for every model
  xai         : Grad-CAM and occlusion sensitivity on 10 test images per class (380 images),
                with deletion / insertion curves for both methods and a random-order baseline
  sanity      : model-randomisation test (Adebayo et al., 2018): Grad-CAM after progressively
                randomising the layers of the S1 and S3 (seed 42) models
"""
import argparse, json, os, sys, time
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import trust_xai as T  # noqa: E402
from legacy_tools import IMG_SIZE  # noqa: E402


# --------------------------------------------------------------------------- masks
def leafmask_gc(im):
    """GrabCut initialised with plant-coloured pixels as probable foreground and the
    non-plant pixels of a 4-pixel border as background. im: uint8 RGB."""
    import cv2
    from scipy import ndimage
    img = cv2.cvtColor(im, cv2.COLOR_RGB2BGR)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0].astype(int), hsv[..., 1].astype(int), hsv[..., 2].astype(int)
    mask = np.full(im.shape[:2], cv2.GC_PR_BGD, np.uint8)
    plant = (h >= 10) & (h <= 95) & (s > 60) & (v > 25)
    mask[plant] = cv2.GC_PR_FGD
    edge = np.zeros(mask.shape, bool); edge[:4] = edge[-4:] = True; edge[:, :4] = edge[:, -4:] = True
    mask[edge & ~plant] = cv2.GC_BGD
    try:
        cv2.grabCut(img, mask, None, np.zeros((1, 65)), np.zeros((1, 65)), 5, cv2.GC_INIT_WITH_MASK)
    except cv2.error:
        pass
    m = (mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD)
    m = ndimage.binary_opening(m, iterations=2); m = ndimage.binary_fill_holes(m)
    lab, n = ndimage.label(m)
    if n > 1:
        m = lab == (np.argmax(ndimage.sum(m, lab, range(1, n + 1))) + 1)
    return m


def _mask_chunk(args):
    path, lo, hi = args
    X = np.load(path, mmap_mode="r")
    return np.array([leafmask_gc(np.round(np.asarray(X[i], np.float32) * 255).astype(np.uint8)) for i in range(lo, hi)])


def cmd_masks(a):
    X, y, classes, _ = T.test_images(a)
    f = os.path.join(a.out, "test_masks.npz")
    if os.path.exists(f):
        print("masks already done"); return
    os.makedirs(a.out, exist_ok=True)
    cache = os.path.join(a.cache, "test_images_f16.npy")
    n = len(y); step = 200
    t0 = time.time(); parts = []
    with Pool(max(1, os.cpu_count())) as pool:
        for k, m in enumerate(pool.imap(_mask_chunk, [(cache, i, min(n, i + step)) for i in range(0, n, step)])):
            parts.append(m)
            print(f"\r  masks {min(n, (k + 1) * step)}/{n} ({time.time() - t0:.0f}s)", end="", flush=True)
    print()
    M = np.concatenate(parts)
    area = M.mean((1, 2))
    np.savez_compressed(f, packed=np.packbits(M, axis=-1), shape=np.array(M.shape), area=area)
    print(f"mask area: median {np.median(area):.2f}; outside 0.10-0.90: {((area < .1) | (area > .9)).sum()} images")


def load_masks(a):
    d = np.load(os.path.join(a.out, "test_masks.npz"))
    M = np.unpackbits(d["packed"], axis=-1)[..., :int(d["shape"][2])].astype(bool)
    return M, d["area"]


# ---------------------------------------------------------------------- background
def cmd_background(a):
    import tensorflow as tf
    from scipy import ndimage
    T.gpu_setup()
    X, y, classes, _ = T.test_images(a)
    M, area = load_masks(a)
    valid = (area > 0.10) & (area < 0.90)
    nc = len(classes)
    models = {r: T.load_model(a.models, r, nc) for r in T.selected_runs(a)}
    probs = {f"{k}_{r}": [] for k in ("bg", "leaf") for r in models}
    t0 = time.time()
    for i in range(0, len(y), T.BATCH):
        xb = np.asarray(X[i:i + T.BATCH], np.float32); mb = M[i:i + T.BATCH]
        bg, lf = xb.copy(), xb.copy()
        for j in range(len(xb)):
            dil = ndimage.binary_dilation(mb[j], iterations=6)            # remove leaf edges and shadow rim
            back = xb[j][~dil] if (~dil).sum() > 50 else xb[j].reshape(-1, 3)
            bg[j][dil] = back.mean(0)                                     # leaf replaced by mean background colour
            lf[j][~mb[j]] = 0.5                                           # background replaced by uniform grey
        tb, tl = tf.convert_to_tensor(bg), tf.convert_to_tensor(lf)
        for r, m in models.items():
            probs[f"bg_{r}"].append(m(tb, training=False).numpy().astype(np.float16))
            probs[f"leaf_{r}"].append(m(tl, training=False).numpy().astype(np.float16))
        print(f"\r  {min(len(y), i + T.BATCH)}/{len(y)} ({time.time() - t0:.0f}s)", end="", flush=True)
    print()
    probs = {k: np.concatenate(v) for k, v in probs.items()}
    np.savez_compressed(os.path.join(a.out, "probs_background_leaf.npz"), valid=valid, **probs)
    res = {}
    for r in models:
        res[r] = dict(bg_only_acc=float((probs[f"bg_{r}"].argmax(1) == y)[valid].mean()),
                      leaf_only_acc=float((probs[f"leaf_{r}"].argmax(1) == y)[valid].mean()))
        print(r, res[r], flush=True)
    res["_n_valid"] = int(valid.sum()); res["_chance_uniform"] = 1 / nc
    res["_majority_class_rate"] = float(np.bincount(y[valid]).max() / valid.sum()) if valid.any() else None
    T.save_json(res, os.path.join(a.out, "background_summary.json"))


# ----------------------------------------------------------------------------- xai
def occlusion_map(model, img, cls, base, patch=32, stride=16, batch=None):
    batch = batch or T.BATCH
    import tensorflow as tf
    H = IMG_SIZE[0]; pos = list(range(0, H - patch + 1, stride)); n = len(pos)
    ims = []
    for yy in pos:
        for xx in pos:
            im = img.copy(); im[yy:yy + patch, xx:xx + patch] = base[yy:yy + patch, xx:xx + patch]; ims.append(im)
    ims = np.stack(ims).astype(np.float32)
    p0 = float(model(tf.convert_to_tensor(img[None]), training=False).numpy()[0, cls])
    ps = np.concatenate([model(tf.convert_to_tensor(ims[i:i + batch]), training=False).numpy()[:, cls]
                         for i in range(0, len(ims), batch)])
    drop = (p0 - ps).reshape(n, n)
    # spread each patch's drop over the pixels it covers (average over overlapping patches)
    acc = np.zeros(IMG_SIZE, np.float32); cnt = np.zeros(IMG_SIZE, np.float32)
    for a_, yy in enumerate(pos):
        for b_, xx in enumerate(pos):
            acc[yy:yy + patch, xx:xx + patch] += drop[a_, b_]; cnt[yy:yy + patch, xx:xx + patch] += 1
    return drop.astype(np.float32), acc / np.maximum(cnt, 1)


def cmd_xai(a):
    T.gpu_setup()
    X, y, classes, Xte = T.test_images(a)
    M, area = load_masks(a)
    nc = len(classes)
    rng = np.random.default_rng(1)
    idx = np.sort(np.concatenate([rng.choice(np.where(y == c)[0], size=min(a.per_class, (y == c).sum()), replace=False)
                                  for c in range(nc)]))
    imgs = np.asarray(X[idx], np.float32); labels = y[idx]
    np.savez_compressed(os.path.join(a.out, "xai_sample.npz"), idx=idx, y=labels, masks=M[idx], area=area[idx],
                        images_u8=np.round(imgs * 255).astype(np.uint8))
    steps = np.linspace(0, 1, 11)
    base = T.blur_baseline(imgs)
    rand_orders = [np.random.default_rng(100 + i).permutation(IMG_SIZE[0] * IMG_SIZE[1]) for i in range(len(idx))]
    for r in T.selected_runs(a):
        f = os.path.join(a.out, f"xai_{r}.npz")
        if os.path.exists(f):
            print(f"skip {r} (already done)"); continue
        t0 = time.time()
        m = T.load_model(a.models, r, nc)
        cam_fn, lname = T.make_cam_fn(m)
        cams, preds = [], []
        for i in range(0, len(idx), 16):
            c, p = cam_fn(imgs[i:i + 16], labels[i:i + 16]); cams.append(c); preds.append(p)
        cams, preds = np.concatenate(cams), np.concatenate(preds)
        cam_up = T.upsample(cams)
        occ, occ_up = zip(*[occlusion_map(m, imgs[j], labels[j], base[j]) for j in range(len(idx))])
        occ, occ_up = np.array(occ), np.array(occ_up)
        out = {}
        for name, sal in (("gradcam", cam_up), ("occlusion", occ_up)):
            D, I = zip(*[T.del_ins_curves(m, imgs[j], sal[j], labels[j], steps, base[j]) for j in range(len(idx))])
            out[f"{name}_deletion"] = np.array(D, np.float32); out[f"{name}_insertion"] = np.array(I, np.float32)
        RD, RI = zip(*[T.del_ins_curves(m, imgs[j], cam_up[j], labels[j], steps, base[j], order=rand_orders[j])
                       for j in range(len(idx))])
        np.savez_compressed(f, cam=cams.astype(np.float16), occ=occ.astype(np.float16), probs=preds.astype(np.float16),
                            random_deletion=np.array(RD, np.float32), random_insertion=np.array(RI, np.float32),
                            steps=steps, layer=np.array(lname), **out)
        trap = getattr(np, "trapezoid", None) or np.trapz
        au = lambda k: float(trap(out[k], steps, axis=1).mean())  # noqa: E731
        print(f"{r}: del gradcam {au('gradcam_deletion'):.3f} occlusion {au('occlusion_deletion'):.3f} "
              f"random {float(trap(np.array(RD), steps, axis=1).mean()):.3f} | {time.time() - t0:.0f}s", flush=True)
        del m


# -------------------------------------------------------------------------- sanity
def cmd_sanity(a):
    import tensorflow as tf
    T.gpu_setup()
    X, y, classes, _ = T.test_images(a)
    nc = len(classes)
    smp = np.load(os.path.join(a.out, "xai_sample.npz"))
    idx, labels = smp["idx"], smp["y"]
    imgs = np.asarray(X[idx], np.float32)
    res = {}
    for r in a.sanity_runs.split(","):
        m = T.load_model(a.models, r, nc)
        weighted = [l for l in m.layers if l.get_weights()]
        orig = [l.get_weights() for l in weighted]
        cam_fn, _ = T.make_cam_fn(m)
        ref = np.concatenate([cam_fn(imgs[i:i + 16], labels[i:i + 16])[0] for i in range(0, len(idx), 16)])
        levels, out = [], {"original": ref.astype(np.float16)}
        rng = np.random.default_rng(0)
        n = len(weighted)
        # cascading randomisation from the output layer downwards: 10%, 25%, 50%, 100% of the weighted layers
        for frac in (0.10, 0.25, 0.50, 1.00):
            k = max(1, int(round(frac * n)))
            for l, w0 in zip(weighted[::-1][:k], orig[::-1][:k]):
                l.set_weights([rng.permutation(w.ravel()).reshape(w.shape) for w in w0])
            cam_fn, _ = T.make_cam_fn(m)
            c = np.concatenate([cam_fn(imgs[i:i + 16], labels[i:i + 16])[0] for i in range(0, len(idx), 16)])
            out[f"rand_{int(frac * 100)}"] = c.astype(np.float16); levels.append(frac)
            for l, w0 in zip(weighted, orig):
                l.set_weights(w0)
        np.savez_compressed(os.path.join(a.out, f"sanity_{r}.npz"), **out)
        res[r] = dict(n_weighted_layers=n, levels=levels)
        print(r, "done", flush=True)
        del m
    T.save_json(res, os.path.join(a.out, "sanity_info.json"))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--models", required=True); p.add_argument("--out", required=True)
        p.add_argument("--runs", default=""); p.add_argument("--paths", default="")
        p.add_argument("--data", required=True); p.add_argument("--order", default="")
        p.add_argument("--cache", default="/content/cache")
    for c in ("masks", "background", "xai", "sanity"):
        p = sub.add_parser(c); common(p)
        if c == "xai":
            p.add_argument("--per_class", type=int, default=10)
        if c == "sanity":
            p.add_argument("--sanity_runs", default="S1_s42,S3_s42")
    a = ap.parse_args()
    if a.order == "":
        a.order = None
    if a.paths:
        T.PATH_OVERRIDES.update(json.load(open(a.paths)))
    {"masks": cmd_masks, "background": cmd_background, "xai": cmd_xai, "sanity": cmd_sanity}[a.cmd](a)


if __name__ == "__main__":
    main()
