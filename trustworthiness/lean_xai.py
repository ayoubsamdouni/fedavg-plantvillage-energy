"""Memory-lean version of `xai_extra.py xai` for CPU: same sample, same Grad-CAM, occlusion and deletion/insertion
code, but only the 380 sample images are loaded and the model runs through one traced tf.function.
usage: lean_xai.py RUN WEIGHTS OUTDIR"""
import gc, os, sys, time
import numpy as np
sys.path.insert(0, "/home/claude/phase1")
import trust_xai as T  # noqa: E402
import xai_extra as XE  # noqa: E402
from legacy_tools import build_model, load_into, IMG_SIZE  # noqa: E402
import tensorflow as tf  # noqa: E402

run, wpath, out = sys.argv[1:4]
smp = np.load("/home/claude/p1b/xai_sample.npz")
idx, labels = smp["idx"], smp["y"]
X = np.load("/home/claude/phase2_results/infer/test_images_f16.npy", mmap_mode="r")
imgs = np.asarray(X[idx], np.float32); del X
y_all = np.load("/home/claude/p1res/test_labels.npz")["y"]
assert np.array_equal(y_all[idx], labels)
steps = np.linspace(0, 1, 11)
base = T.blur_baseline(imgs)
rand_orders = [np.random.default_rng(100 + i).permutation(IMG_SIZE[0] * IMG_SIZE[1]) for i in range(len(idx))]
m = build_model(38); load_into(m, wpath)
fm = tf.function(lambda x: m(x, training=False), input_signature=[tf.TensorSpec([None, *IMG_SIZE, 3], tf.float32)])


class Wrapped:
    def __call__(self, x, training=False):
        return fm(tf.cast(x, tf.float32))


W = Wrapped()
t0 = time.time()
cam_fn, lname = T.make_cam_fn(m)
cams, preds = [], []
for i in range(0, len(idx), 16):
    c, p = cam_fn(imgs[i:i + 16], labels[i:i + 16]); cams.append(c); preds.append(p)
cams, preds = np.concatenate(cams), np.concatenate(preds)
cam_up = T.upsample(cams)
occ, occ_up = [], []
for j in range(len(idx)):
    a_, b_ = XE.occlusion_map(W, imgs[j], labels[j], base[j]); occ.append(a_); occ_up.append(b_)
    if j % 50 == 0:
        gc.collect(); print("occlusion", j, f"{time.time() - t0:.0f}s", flush=True)
occ, occ_up = np.array(occ), np.array(occ_up)
res = {}
for name, sal in (("gradcam", cam_up), ("occlusion", occ_up)):
    D, I = zip(*[T.del_ins_curves(W, imgs[j], sal[j], labels[j], steps, base[j]) for j in range(len(idx))])
    res[f"{name}_deletion"] = np.array(D, np.float32); res[f"{name}_insertion"] = np.array(I, np.float32)
    gc.collect(); print(name, "curves done", f"{time.time() - t0:.0f}s", flush=True)
RD, RI = zip(*[T.del_ins_curves(W, imgs[j], cam_up[j], labels[j], steps, base[j], order=rand_orders[j]) for j in range(len(idx))])
np.savez_compressed(os.path.join(out, f"xai_{run}.npz"), cam=cams.astype(np.float16), occ=occ.astype(np.float16),
                    probs=preds.astype(np.float16), random_deletion=np.array(RD, np.float32),
                    random_insertion=np.array(RI, np.float32), steps=steps, layer=np.array(lname), **res)
print(run, "done", f"{time.time() - t0:.0f}s", flush=True)
