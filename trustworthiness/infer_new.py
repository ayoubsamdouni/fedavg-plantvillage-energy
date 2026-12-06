#!/usr/bin/env python3
"""Softmax probabilities of the new Phase-2 models (S1 seeds 43/44, FedBN, FedProx) on
(1) the 8,146 PlantVillage test images of the paper and (2) the same PlantDoc field images
used for the 13 original models. Same split (frozen listing order + seed 42), same model,
same preprocessing as trust_xai.py.

usage: infer_new.py --order listing_order.npz --pv_color <.../raw/color> --plantdoc <PlantDoc root>
                    --pd_ref probs_plantdoc.npz --weights weights.json --out <dir>
weights.json: {"S1_s43": ".../global_weights.npz", ...}
"""
import argparse, json, os, sys, time
import numpy as np

sys.path.insert(0, "/home/claude/phase1")
from legacy_tools import build_model, get_split, load_into, IMG_SIZE  # noqa: E402

BATCH = int(os.environ.get("TXAI_BATCH", "32"))


def decode_jpeg_paths(paths):
    import tensorflow as tf

    def dec(p):
        img = tf.image.decode_jpeg(tf.io.read_file(p), channels=3)
        img = tf.image.resize(img, IMG_SIZE)
        return tf.cast(img, tf.float32) / 255.0
    ds = tf.data.Dataset.from_tensor_slices(paths).map(dec, num_parallel_calls=tf.data.AUTOTUNE).batch(256)
    return np.concatenate([b.numpy().astype(np.float16) for b in ds])


def decode_any(paths):
    import tensorflow as tf
    out = []
    for p in paths:
        img = tf.image.decode_image(tf.io.read_file(p), channels=3, expand_animations=False)
        img = tf.image.resize(img, IMG_SIZE)
        out.append((tf.cast(img, tf.float32) / 255.0).numpy().astype(np.float16))
    return np.stack(out)


def predict(m, X):
    import tensorflow as tf
    return np.concatenate([m(tf.convert_to_tensor(np.asarray(X[i:i + BATCH], np.float32)), training=False).numpy()
                           for i in range(0, len(X), BATCH)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--order", default=""); ap.add_argument("--pv_color", default="")
    ap.add_argument("--plantdoc", required=True); ap.add_argument("--pd_ref", required=True)
    ap.add_argument("--weights", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--logged", default="", help="JSON {run: logged round-30 accuracy}")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    W = json.load(open(a.weights)); logged = json.load(open(a.logged)) if a.logged else {}
    X = None
    if a.order:   # PlantVillage test set (needs the frozen listing order of the paper)
        Xtr, Xte, ytr, yte, classes, *_ = get_split(a.pv_color, a.order)
        cache = os.path.join(a.out, "test_images_f16.npy")
        if not os.path.exists(cache):
            import tensorflow as tf
            t0 = time.time()
            mm = np.lib.format.open_memmap(cache + ".tmp.npy", mode="w+", dtype=np.float16, shape=(len(Xte),) + IMG_SIZE + (3,))

            def dec(p):
                img = tf.image.decode_jpeg(tf.io.read_file(p), channels=3)
                return tf.cast(tf.image.resize(img, IMG_SIZE), tf.float32) / 255.0
            i = 0
            for b in tf.data.Dataset.from_tensor_slices(Xte).map(dec, num_parallel_calls=tf.data.AUTOTUNE).batch(128):
                b = b.numpy().astype(np.float16); mm[i:i + len(b)] = b; i += len(b)
            mm.flush(); del mm; os.replace(cache + ".tmp.npy", cache)
            print(f"decoded {i} test images in {time.time() - t0:.0f}s", flush=True)
        X = np.load(cache, mmap_mode="r")
    else:
        classes = [str(c) for c in np.load("/home/claude/p1res/test_labels.npz")["classes"]]
    ref = np.load(a.pd_ref)
    pd_paths = [os.path.join(a.plantdoc, str(p)) for p in ref["paths"]]
    pd_cache = os.path.join(a.out, "plantdoc_images_f16.npy")
    if os.path.exists(pd_cache):
        Xp = np.load(pd_cache, mmap_mode="r")
    else:
        Xp = decode_any(pd_paths); np.save(pd_cache, Xp)
    rows = []
    for r, wp in W.items():
        f = os.path.join(a.out, f"probs_clean_{r}.npy")
        fp = os.path.join(a.out, f"probs_plantdoc_{r}.npy")
        need_pv = X is not None and not os.path.exists(f)
        if not need_pv and os.path.exists(fp):
            print("skip", r); continue
        t0 = time.time()
        m = build_model(len(classes)); load_into(m, wp)
        row = dict(run=r)
        if not os.path.exists(fp):
            Pp = predict(m, Xp); np.save(fp, Pp.astype(np.float16))
            row["plantdoc_acc"] = float((Pp.argmax(1) == ref["y"]).mean())
        if need_pv:
            P = predict(m, X); np.save(f, P.astype(np.float16))
            acc = float((P.argmax(1) == yte).mean()); row["recomputed_acc"] = acc
            if r in logged:
                row.update(logged_acc=logged[r], diff_images=int(round(abs(acc - logged[r]) * len(yte))))
        rows.append(row); print(row, f"{time.time() - t0:.0f}s", flush=True)
        prev = json.load(open(os.path.join(a.out, "infer_check.json"))) if os.path.exists(os.path.join(a.out, "infer_check.json")) else []
        json.dump(prev + [row], open(os.path.join(a.out, "infer_check.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
