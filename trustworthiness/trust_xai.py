#!/usr/bin/env python3
"""
trust_xai.py - reliability, robustness and explainability measurements on the 13 saved
final FedAvg models. No model is retrained. The script reuses the original data pipeline
(legacy_tools.py: same image listing, same test split, same model, same preprocessing),
so every number is computed on exactly the 8,146 test images used in the paper.

Steps (run in this order; each one saves its results and can be re-run on its own):
  check     : list the 13 model files and stop if any is missing
  probs     : softmax probabilities of every model on the clean test set
  corrupt   : probabilities under 5 image corruptions x 3 severities
  gradcam   : Grad-CAM maps, deletion/insertion curves and noise stability
              on a fixed stratified sample of test images (2 per class)
  plantdoc  : probabilities on PlantDoc field images for the classes shared with PlantVillage

Example (Colab):
  python trust_xai.py check    --models /content/gdrive/MyDrive --out /content/gdrive/MyDrive/phase1
  python trust_xai.py probs    --data /content/gdrive/MyDrive/color \
         --order /content/gdrive/MyDrive/legacy/listing_order.npz \
         --models /content/gdrive/MyDrive --out /content/gdrive/MyDrive/phase1
"""
import argparse
import json
import os
import subprocess
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from legacy_tools import build_model, get_split, load_into, IMG_SIZE  # noqa: E402

# run name -> (checkpoint folder, accuracy logged at round 30)
RUNS = {
    "S1_s42": ("fl_ckpt", 0.9704),
    "S2_s42": ("fl_ckpt_dirichlet_a05", 0.9497),
    "S2_s43": ("fl_ckpt_dirichlet_a05_seed43", 0.9343),
    "S2_s44": ("fl_ckpt_dirichlet_a05_seed44", 0.9437),
    "S3_s42": ("fl_ckpt_dirichlet_a01", 0.8434),
    "S3_s43": ("fl_ckpt_dirichlet_a01_seed43", 0.8268),
    "S3_s44": ("fl_ckpt_dirichlet_a01_seed44", 0.7817),
    "S4_s42": ("fl_ckpt_dirichlet_a01_epoch1", 0.7639),
    "S4_s43": ("fl_ckpt_dirichlet_a01_epoch1_seed43", 0.6992),
    "S4_s44": ("fl_ckpt_dirichlet_a01_epoch1_seed44", 0.6628),
    "S5_s42": ("fl_ckpt_dirichlet_a05_e1", 0.8049),
    "S5_s43": ("fl_ckpt_dirichlet_a05_e1_seed43", 0.8123),
    "S5_s44": ("fl_ckpt_dirichlet_a05_e1_seed44", 0.8101),
}
WEIGHTS_FILE = "global_weights.npz"
BATCH = int(os.environ.get("TXAI_BATCH", "64"))

CORRUPTIONS = {               # name -> three severities
    "gaussian_noise": [0.04, 0.08, 0.12],     # std of added noise (images in [0, 1])
    "gaussian_blur": [1.0, 2.0, 3.0],         # sigma in pixels
    "brightness": [0.10, 0.20, 0.30],         # added to every pixel
    "contrast": [0.70, 0.50, 0.30],           # contrast factor
    "jpeg": [30, 15, 8],                      # JPEG quality
}

# PlantDoc folder name (lower case, spaces/underscores removed) -> PlantVillage class name
PLANTDOC_MAP = {
    "applescableaf": "Apple___Apple_scab",
    "appleleaf": "Apple___healthy",
    "applerustleaf": "Apple___Cedar_apple_rust",
    "bellpepperleaf": "Pepper,_bell___healthy",
    "bellpepperleafspot": "Pepper,_bell___Bacterial_spot",
    "blueberryleaf": "Blueberry___healthy",
    "cherryleaf": "Cherry_(including_sour)___healthy",
    "corngrayleafspot": "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot",
    "cornleafblight": "Corn_(maize)___Northern_Leaf_Blight",
    "cornrustleaf": "Corn_(maize)___Common_rust_",
    "peachleaf": "Peach___healthy",
    "potatoleafearlyblight": "Potato___Early_blight",
    "potatoleaflateblight": "Potato___Late_blight",
    "raspberryleaf": "Raspberry___healthy",
    "soyabeanleaf": "Soybean___healthy",
    "squashpowderymildewleaf": "Squash___Powdery_mildew",
    "strawberryleaf": "Strawberry___healthy",
    "tomatoearlyblightleaf": "Tomato___Early_blight",
    "tomatoseptorialeafspot": "Tomato___Septoria_leaf_spot",
    "tomatoleaf": "Tomato___healthy",
    "tomatoleafbacterialspot": "Tomato___Bacterial_spot",
    "tomatoleaflateblight": "Tomato___Late_blight",
    "tomatoleafmosaicvirus": "Tomato___Tomato_mosaic_virus",
    "tomatoleafyellowvirus": "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
    "tomatomoldleaf": "Tomato___Leaf_Mold",
    "tomatotwospottedspidermitesleaf": "Tomato___Spider_mites Two-spotted_spider_mite",
    "grapeleaf": "Grape___healthy",
    "grapeleafblackrot": "Grape___Black_rot",
}


# --------------------------------------------------------------------------- helpers
def gpu_setup():
    import tensorflow as tf
    for g in tf.config.list_physical_devices("GPU"):
        try:
            tf.config.experimental.set_memory_growth(g, True)
        except Exception:
            pass
    print("GPUs:", tf.config.list_physical_devices("GPU"), flush=True)


PATH_OVERRIDES = {}


def model_path(models_root, run):
    if run in PATH_OVERRIDES:
        return PATH_OVERRIDES[run]
    return os.path.join(models_root, RUNS[run][0], WEIGHTS_FILE)


def selected_runs(a):
    return [r.strip() for r in a.runs.split(",")] if a.runs else list(RUNS)


def load_model(models_root, run, nc):
    m = build_model(nc)
    load_into(m, model_path(models_root, run))
    return m


def decode_images(paths, desc):
    """Decode and resize exactly as legacy_tools.make_dataset does; returns float16 in [0, 1]."""
    import tensorflow as tf

    def dec(p):
        img = tf.image.decode_jpeg(tf.io.read_file(p), channels=3)
        img = tf.image.resize(img, IMG_SIZE)
        return tf.cast(img, tf.float32) / 255.0

    ds = tf.data.Dataset.from_tensor_slices(paths).map(dec, num_parallel_calls=tf.data.AUTOTUNE).batch(256)
    out, t0, n = [], time.time(), 0
    for b in ds:
        out.append(b.numpy().astype(np.float16))
        n += len(out[-1])
        print(f"\r  decoding {desc}: {n}/{len(paths)} ({time.time() - t0:.0f}s)", end="", flush=True)
    print(flush=True)
    return np.concatenate(out)


def test_images(a):
    """Decoded test images, cached on local disk (not Drive) for the rest of the session."""
    Xtr, Xte, ytr, yte, classes, *_ = get_split(a.data, a.order)
    cache = os.path.join(a.cache, "test_images_f16.npy")
    if os.path.exists(cache):
        X = np.load(cache, mmap_mode="r")
        if len(X) == len(yte):
            print(f"  using cached test images {cache}", flush=True)
            return X, yte, list(classes), Xte
    os.makedirs(a.cache, exist_ok=True)
    X = decode_images(Xte, "test set")
    np.save(cache, X)
    return np.load(cache, mmap_mode="r"), yte, list(classes), Xte


def predict(model, X, batch=None):
    batch = batch or BATCH
    import tensorflow as tf
    out = []
    for i in range(0, len(X), batch):
        xb = tf.convert_to_tensor(np.asarray(X[i:i + batch], dtype=np.float32))
        out.append(model(xb, training=False).numpy())
    return np.concatenate(out)


def save_json(obj, path):
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)


# ----------------------------------------------------------------------------- check
def cmd_check(a):
    missing = []
    for r in selected_runs(a):
        p = model_path(a.models, r)
        ok = os.path.exists(p)
        print(f"{'OK     ' if ok else 'MISSING'} {r:8s} {p}")
        if not ok:
            missing.append(p)
    if missing:
        print("\nSome model files were not found. Fix --models (or the folder names) before going on.")
        sys.exit(1)
    print("\nAll model files found.")


# ----------------------------------------------------------------------------- probs
def cmd_probs(a):
    gpu_setup()
    X, y, classes, _ = test_images(a)
    nc = len(classes)
    os.makedirs(a.out, exist_ok=True)
    np.savez(os.path.join(a.out, "test_labels.npz"), y=y, classes=np.array(classes))
    rows = []
    for r in selected_runs(a):
        t0 = time.time()
        m = load_model(a.models, r, nc)
        P = predict(m, X)
        np.save(os.path.join(a.out, f"probs_clean_{r}.npy"), P.astype(np.float16))
        acc = float((P.argmax(1) == y).mean())
        logged = RUNS[r][1]
        diff_imgs = int(round(abs(acc - logged) * len(y)))
        rows.append(dict(run=r, logged_acc=logged, recomputed_acc=acc, diff_images=diff_imgs))
        print(f"{r}: acc={acc:.4f} logged={logged:.4f} (diff {diff_imgs} images) {time.time() - t0:.0f}s",
              flush=True)
        del m
    save_json(rows, os.path.join(a.out, "probs_check.json"))
    if max(rw["diff_images"] for rw in rows) > 3:
        print("WARNING: some models differ from the logged accuracy by more than 3 images.")


# --------------------------------------------------------------------------- corrupt
def apply_corruption(xb, name, s, rng):
    """xb: float32 batch in [0, 1]. Returns the corrupted batch, clipped to [0, 1]."""
    import tensorflow as tf
    if name == "gaussian_noise":
        out = xb + rng.normal(0.0, s, size=xb.shape).astype(np.float32)
    elif name == "gaussian_blur":
        k = int(2 * np.ceil(3 * s) + 1)
        ax = np.arange(k) - k // 2
        g = np.exp(-ax ** 2 / (2 * s ** 2)); g /= g.sum()
        kern = np.outer(g, g).astype(np.float32)[:, :, None, None]
        kern = np.repeat(kern, 3, axis=2)
        x = tf.pad(xb, [[0, 0], [k // 2, k // 2], [k // 2, k // 2], [0, 0]], mode="REFLECT")
        out = tf.nn.depthwise_conv2d(x, kern, strides=[1, 1, 1, 1], padding="VALID").numpy()
    elif name == "brightness":
        out = xb + s
    elif name == "contrast":
        mean = xb.mean(axis=(1, 2, 3), keepdims=True)
        out = (xb - mean) * s + mean
    elif name == "jpeg":
        u8 = tf.image.convert_image_dtype(np.clip(xb, 0, 1), tf.uint8, saturate=True)
        out = np.stack([tf.image.convert_image_dtype(
            tf.image.decode_jpeg(tf.image.encode_jpeg(im, quality=int(s))), tf.float32).numpy() for im in u8])
    else:
        raise ValueError(name)
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def cmd_corrupt(a):
    import tensorflow as tf
    gpu_setup()
    X, y, classes, _ = test_images(a)
    nc = len(classes)
    os.makedirs(a.out, exist_ok=True)
    runs = selected_runs(a)
    models = {}
    for r in runs:
        models[r] = load_model(a.models, r, nc)
    summary = []
    for name, sevs in CORRUPTIONS.items():
        for si, s in enumerate(sevs, start=1):
            f = os.path.join(a.out, f"probs_{name}_{si}.npz")
            if os.path.exists(f):
                print(f"skip {name} severity {si} (already done)")
                continue
            t0 = time.time()
            rng = np.random.default_rng(1000 + si)          # same corrupted images for every model
            probs = {r: [] for r in runs}
            for i in range(0, len(X), BATCH):
                xb = apply_corruption(np.asarray(X[i:i + BATCH], dtype=np.float32), name, s, rng)
                xt = tf.convert_to_tensor(xb)
                for r in runs:
                    probs[r].append(models[r](xt, training=False).numpy().astype(np.float16))
            probs = {r: np.concatenate(v) for r, v in probs.items()}
            np.savez_compressed(f, **probs)
            accs = {r: float((probs[r].argmax(1) == y).mean()) for r in runs}
            summary.append(dict(corruption=name, severity=si, param=s, acc=accs))
            print(f"{name} sev{si} ({s}): " + " ".join(f"{r}={v:.3f}" for r, v in accs.items())
                  + f"  {time.time() - t0:.0f}s", flush=True)
            save_json(summary, os.path.join(a.out, "corrupt_summary.json"))


# --------------------------------------------------------------------------- gradcam
def last_conv_layer(model):
    """Last layer with a 4-D output before global pooling (Grad-CAM target)."""
    import tensorflow as tf
    seen_gap = False
    for layer in reversed(model.layers):
        if isinstance(layer, tf.keras.layers.GlobalAveragePooling2D):
            seen_gap = True
            continue
        if seen_gap and len(layer.output.shape) == 4:
            return layer
    raise RuntimeError("no 4-D layer found")


def make_cam_fn(model):
    import tensorflow as tf
    layer = last_conv_layer(model)
    gm = tf.keras.Model(model.inputs, [layer.output, model.output])

    def cam(xb, cls):
        xb = tf.convert_to_tensor(xb, tf.float32)
        with tf.GradientTape() as tape:
            fmap, pred = gm(xb, training=False)
            score = tf.gather(pred, cls, axis=1, batch_dims=1)
        grads = tape.gradient(score, fmap)
        w = tf.reduce_mean(grads, axis=(1, 2), keepdims=True)
        c = tf.nn.relu(tf.reduce_sum(w * fmap, axis=-1)).numpy()
        mx = c.reshape(len(c), -1).max(1).reshape(-1, 1, 1)
        return np.where(mx > 0, c / np.maximum(mx, 1e-12), 0.0).astype(np.float32), pred.numpy()
    return cam, layer.name


def upsample(cams):
    import tensorflow as tf
    return tf.image.resize(cams[..., None], IMG_SIZE, method="bilinear").numpy()[..., 0]


def blur_baseline(xb):
    return apply_corruption(xb, "gaussian_blur", 10.0, None)


def del_ins_curves(model, img, cam_up, cls, steps, base, order=None):
    """Deletion and insertion curves: probability of `cls` while the most salient pixels
    are replaced by a blurred copy (deletion) or revealed on the blurred copy (insertion)."""
    import tensorflow as tf
    n = cam_up.size
    order = np.argsort(-cam_up.ravel(), kind="stable") if order is None else order
    dels, inss = [], []
    for f in steps:
        k = int(round(f * n))
        mask = np.zeros(n, bool); mask[order[:k]] = True
        mask = mask.reshape(cam_up.shape)[..., None]
        dels.append(np.where(mask, base, img))
        inss.append(np.where(mask, img, base))
    batch = np.stack(dels + inss).astype(np.float32)
    p = np.concatenate([model(tf.convert_to_tensor(batch[i:i + BATCH]), training=False).numpy()[:, cls]
                        for i in range(0, len(batch), BATCH)])
    return p[:len(steps)], p[len(steps):]


def cmd_gradcam(a):
    gpu_setup()
    X, y, classes, Xte = test_images(a)
    nc = len(classes)
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(0)
    idx = np.sort(np.concatenate([rng.choice(np.where(y == c)[0], size=min(a.per_class, (y == c).sum()),
                                             replace=False) for c in range(nc)]))
    imgs = np.asarray(X[idx], dtype=np.float32)
    labels = y[idx]
    np.savez_compressed(os.path.join(a.out, "gradcam_sample.npz"), idx=idx, y=labels,
                        images_u8=np.round(imgs * 255).astype(np.uint8),
                        paths=np.array([os.path.relpath(p, a.data) for p in Xte[idx]]))
    steps = np.linspace(0, 1, 11)
    base = blur_baseline(imgs)
    noise_rng = np.random.default_rng(7)
    noisy = np.clip(imgs + noise_rng.normal(0, a.noise, size=imgs.shape), 0, 1).astype(np.float32)
    rand_orders = [np.random.default_rng(100 + i).permutation(IMG_SIZE[0] * IMG_SIZE[1]) for i in range(len(idx))]
    for r in selected_runs(a):
        f = os.path.join(a.out, f"gradcam_{r}.npz")
        if os.path.exists(f):
            print(f"skip {r} (already done)")
            continue
        t0 = time.time()
        m = load_model(a.models, r, nc)
        cam_fn, lname = make_cam_fn(m)
        cams, preds, cams_noisy, preds_noisy, cams_pred = [], [], [], [], []
        gb = max(1, BATCH // 2)
        for i in range(0, len(idx), gb):
            c, p = cam_fn(imgs[i:i + gb], labels[i:i + gb])
            cn, pn = cam_fn(noisy[i:i + gb], labels[i:i + gb])
            cp, _ = cam_fn(imgs[i:i + gb], p.argmax(1))
            cams.append(c); preds.append(p); cams_noisy.append(cn); preds_noisy.append(pn); cams_pred.append(cp)
        cams, preds = np.concatenate(cams), np.concatenate(preds)
        cams_noisy, preds_noisy = np.concatenate(cams_noisy), np.concatenate(preds_noisy)
        cams_pred = np.concatenate(cams_pred)
        up = upsample(cams)
        D, I, R = [], [], []
        for j in range(len(idx)):
            d, ins = del_ins_curves(m, imgs[j], up[j], labels[j], steps, base[j])
            dr, _ = del_ins_curves(m, imgs[j], up[j], labels[j], steps, base[j], order=rand_orders[j])
            D.append(d); I.append(ins); R.append(dr)
        np.savez_compressed(f, cam_true=cams.astype(np.float16), cam_pred=cams_pred.astype(np.float16),
                            cam_noisy=cams_noisy.astype(np.float16), probs=preds.astype(np.float16),
                            probs_noisy=preds_noisy.astype(np.float16), deletion=np.array(D, np.float32),
                            insertion=np.array(I, np.float32), deletion_random=np.array(R, np.float32),
                            steps=steps, layer=np.array(lname))
        acc = float((preds.argmax(1) == labels).mean())
        trap = getattr(np, "trapezoid", None) or np.trapz
        auc = lambda c: float(trap(np.array(c), steps, axis=1).mean())   # noqa: E731
        print(f"{r}: layer={lname} sample_acc={acc:.3f} deletionAUC={auc(D):.3f} "
              f"randomDeletionAUC={auc(R):.3f} insertionAUC={auc(I):.3f} {time.time() - t0:.0f}s", flush=True)
        del m


# -------------------------------------------------------------------------- plantdoc
def norm(s):
    return "".join(ch for ch in s.lower() if ch.isalnum())


def cmd_plantdoc(a):
    gpu_setup()
    Xtr, Xte, ytr, yte, classes, *_ = get_split(a.data, a.order)
    classes = list(classes)
    nc = len(classes)
    root = a.plantdoc
    if not os.path.isdir(root):
        print(f"cloning PlantDoc into {root} ...", flush=True)
        subprocess.run(["git", "clone", "--depth", "1",
                        "https://github.com/pratikkayal/PlantDoc-Dataset.git", root], check=True)
    paths, labels, unmatched = [], [], set()
    for split in ("train", "test"):
        sd = os.path.join(root, split)
        if not os.path.isdir(sd):
            continue
        for folder in sorted(os.listdir(sd)):
            fd = os.path.join(sd, folder)
            if not os.path.isdir(fd):
                continue
            pv = PLANTDOC_MAP.get(norm(folder))
            if pv is None or pv not in classes:
                unmatched.add(folder)
                continue
            for fn in sorted(os.listdir(fd)):
                if fn.lower().endswith((".jpg", ".jpeg", ".png")):
                    paths.append(os.path.join(fd, fn)); labels.append(classes.index(pv))
    print(f"PlantDoc images mapped: {len(paths)} in {len(set(labels))} PlantVillage classes")
    print("PlantDoc folders not used:", sorted(unmatched))
    import tensorflow as tf

    def dec(p):
        raw = tf.io.read_file(p)
        img = tf.image.decode_image(raw, channels=3, expand_animations=False)
        img = tf.image.resize(img, IMG_SIZE)
        return tf.cast(img, tf.float32) / 255.0

    ok_paths = []
    for p in paths:              # some PlantDoc files are broken or not real images
        try:
            dec(p); ok_paths.append(True)
        except Exception:
            ok_paths.append(False)
    paths = [p for p, k in zip(paths, ok_paths) if k]
    labels = np.array([l for l, k in zip(labels, ok_paths) if k])
    print(f"readable images: {len(paths)}")
    Xp = np.stack([dec(p).numpy().astype(np.float16) for p in paths])
    os.makedirs(a.out, exist_ok=True)
    out = dict(y=labels, paths=np.array([os.path.relpath(p, root) for p in paths]), classes=np.array(classes))
    for r in selected_runs(a):
        m = load_model(a.models, r, nc)
        P = predict(m, Xp)
        out[r] = P.astype(np.float16)
        print(f"{r}: PlantDoc acc={(P.argmax(1) == labels).mean():.3f}", flush=True)
        del m
    np.savez_compressed(os.path.join(a.out, "probs_plantdoc.npz"), **out)


# ------------------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p, data=True):
        p.add_argument("--models", required=True, help="folder that contains the fl_ckpt* folders")
        p.add_argument("--out", required=True)
        p.add_argument("--runs", default="", help="comma-separated subset, e.g. S1_s42,S3_s42")
        p.add_argument("--paths", default="", help="optional JSON file {run: weights path} for models "
                       "that are not in <models>/<folder>/global_weights.npz")
        if data:
            p.add_argument("--data", required=True, help="PlantVillage 'color' folder")
            p.add_argument("--order", default="", help="listing_order.npz from legacy_tools freeze")
            p.add_argument("--cache", default="/content/cache")

    common(sub.add_parser("check"), data=False)
    common(sub.add_parser("probs"))
    common(sub.add_parser("corrupt"))
    p = sub.add_parser("gradcam"); common(p)
    p.add_argument("--per_class", type=int, default=2)
    p.add_argument("--noise", type=float, default=0.02)
    p = sub.add_parser("plantdoc"); common(p)
    p.add_argument("--plantdoc", default="/content/PlantDoc-Dataset")
    a = ap.parse_args()
    if getattr(a, "order", None) == "":
        a.order = None
    if a.paths:
        PATH_OVERRIDES.update(json.load(open(a.paths)))
    {"check": cmd_check, "probs": cmd_probs, "corrupt": cmd_corrupt,
     "gradcam": cmd_gradcam, "plantdoc": cmd_plantdoc}[a.cmd](a)


if __name__ == "__main__":
    main()
