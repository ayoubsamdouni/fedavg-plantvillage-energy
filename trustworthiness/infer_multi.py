#!/usr/bin/env python3
"""Same predictions as infer_new.py, but all models are loaded at once and the cached test images are
read chunk by chunk, so the 2.4 GB image cache is read from disk only once."""
import json, os, sys, time
import numpy as np

sys.path.insert(0, "/home/claude/phase1")
from legacy_tools import build_model, load_into  # noqa: E402

OUT = "/home/claude/phase2_results/infer"
W = json.load(open(sys.argv[1]))
logged = json.load(open(f"{OUT}/logged.json"))
y = np.load("/home/claude/p1res/test_labels.npz")["y"]
todo = {r: p for r, p in W.items() if not os.path.exists(f"{OUT}/probs_clean_{r}.npy")}
print("models:", list(todo), flush=True)
import tensorflow as tf  # noqa: E402
models = {}
for r, p in todo.items():
    m = build_model(38); load_into(m, p); models[r] = m
X = np.load(f"{OUT}/test_images_f16.npy", mmap_mode="r")
out = {r: [] for r in models}
t0 = time.time(); CH, B = 512, 32
for i in range(0, len(X), CH):
    xc = np.asarray(X[i:i + CH], np.float32)
    for r, m in models.items():
        out[r].append(np.concatenate([m(tf.convert_to_tensor(xc[j:j + B]), training=False).numpy() for j in range(0, len(xc), B)]))
    print(f"{i + len(xc)}/{len(X)} images, {time.time() - t0:.0f}s", flush=True)
rows = json.load(open(f"{OUT}/infer_check.json")) if os.path.exists(f"{OUT}/infer_check.json") else []
for r in models:
    P = np.concatenate(out[r]); np.save(f"{OUT}/probs_clean_{r}.npy", P.astype(np.float16))
    acc = float((P.argmax(1) == y).mean())
    row = dict(run=r, recomputed_acc=acc, logged_acc=logged.get(r), diff_images=int(round(abs(acc - logged[r]) * len(y))) if r in logged else None)
    rows.append(row); print(row, flush=True)
json.dump(rows, open(f"{OUT}/infer_check.json", "w"), indent=1)
