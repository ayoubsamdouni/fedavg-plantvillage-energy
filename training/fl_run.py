"""Phase-2 federated runs (additional seeds and baselines).

One script for all new runs. It is the replicate script used for the paper (same model, same
frozen image order, same train/test split, same Dirichlet partition code, same client subsets,
same augmentation, same optimiser and loss, same process isolation and resume logic); only the
following are configurable, through environment variables set in the notebook:

  FL_PART   iid | dirichlet
  FL_ALPHA  Dirichlet concentration (ignored for iid)
  FL_E      local epochs
  FL_SEED   partition / client-subset / initialisation seed
  FL_ALGO   fedavg | fedprox | fedbn
  FL_MU     FedProx proximal coefficient (default 0.01)
  FL_TAG    name used for the checkpoint folder and the results file
  FL_DRIVE  output folder (Colab: /content/gdrive/MyDrive, Kaggle: /kaggle/working)
  FL_ORDER  listing_order.npz (default <FL_DRIVE>/legacy/listing_order.npz)
  FL_DATA_ROOT  folder that contains the 38 PlantVillage class folders (paths in the order file are remapped to it)
  FL_GPUS   number of GPUs used to train clients in parallel (Kaggle "GPU T4 x2": 2). Clients of a round are
            independent of each other, so training them in parallel gives the same result as one after another.
  FL_TIME_BUDGET_H  stop cleanly after the round in progress once this many hours have passed (Kaggle sessions
            end at 12 h); the run is then resumed in a new session from the saved checkpoint

fedavg  : identical to the paper's runs (Keras model.fit on each client, sample-weighted averaging).
fedprox : Li et al. (2020). Each client minimises loss + mu/2 * ||w - w_global||^2 (custom training loop
          with the same optimiser, loss, batch size, augmentation and number of epochs).
fedbn   : Li et al. (2021). BatchNorm parameters and statistics stay local to each client; all other
          weights are averaged. The 'global' accuracy column evaluates the server model whose BN
          parameters are the sample-weighted average of the clients' BN parameters; the personalised
          accuracy (each client's own BN on the shared weights, evaluated on the full test set) is
          logged every PERS_EVAL_EVERY rounds.
"""
import os
import gc
import time
import json
import psutil
import numpy as np
import multiprocessing as mp

DRIVE = os.environ.get("FL_DRIVE", "/content/gdrive/MyDrive")
PART = os.environ.get("FL_PART", "dirichlet")
ALPHA = float(os.environ.get("FL_ALPHA", "0.1"))
LOCAL_EPOCHS = int(os.environ.get("FL_E", "3"))
RUN_SEED = int(os.environ.get("FL_SEED", "42"))
ALGO = os.environ.get("FL_ALGO", "fedavg")
MU = float(os.environ.get("FL_MU", "0.01"))
TAG = os.environ.get("FL_TAG", f"{ALGO}_{PART}_a{ALPHA}_e{LOCAL_EPOCHS}_seed{RUN_SEED}")
assert PART in ("iid", "dirichlet") and ALGO in ("fedavg", "fedprox", "fedbn")

CKPT_DIR = os.path.join(DRIVE, f"fl_ckpt_{TAG}")
RESULTS_CSV = os.path.join(DRIVE, f"fl_results_{TAG}.csv")
MODELS_DIR = os.path.join(DRIVE, f"fl_models_{TAG}")
ORDER_FILE = os.environ.get("FL_ORDER", os.path.join(DRIVE, "legacy", "listing_order.npz"))
DATA_ROOT = os.environ.get("FL_DATA_ROOT", "")
N_GPUS = int(os.environ.get("FL_GPUS", "1"))
TIME_BUDGET_H = float(os.environ.get("FL_TIME_BUDGET_H", "0"))

IMG_SIZE = (224, 224)
BATCH_SIZE = 32
SEED = 42                      # train/test split: never changes
NUM_CLIENTS = 5
TARGET_ROUNDS = int(os.environ.get("FL_ROUNDS", "30"))
MAX_IMAGES_PER_CLIENT = 3000
SNAPSHOT_EVERY = 5
PERS_EVAL_EVERY = 10

os.makedirs(CKPT_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)


def partition_iid(paths, labels, num_clients, seed=42):
    rng = np.random.default_rng(seed)
    indices_by_class = {c: np.where(labels == c)[0] for c in np.unique(labels)}
    client_indices = [[] for _ in range(num_clients)]
    for c, idxs in indices_by_class.items():
        idxs = idxs.copy()
        rng.shuffle(idxs)
        for i, split in enumerate(np.array_split(idxs, num_clients)):
            client_indices[i].extend(split.tolist())
    client_data = []
    for idxs in client_indices:
        idxs = np.array(idxs)
        rng.shuffle(idxs)
        client_data.append((paths[idxs], labels[idxs]))
    return client_data


def partition_dirichlet(paths, labels, num_clients, alpha=0.5, seed=42):
    rng = np.random.default_rng(seed)
    classes = np.unique(labels)
    client_indices = [[] for _ in range(num_clients)]
    for c in classes:
        idxs = np.where(labels == c)[0]
        rng.shuffle(idxs)
        proportions = rng.dirichlet(alpha=np.repeat(alpha, num_clients))
        cutoffs = (np.cumsum(proportions) * len(idxs)).astype(int)[:-1]
        for i, split in enumerate(np.split(idxs, cutoffs)):
            client_indices[i].extend(split.tolist())
    client_data = []
    for idxs in client_indices:
        idxs = np.array(idxs)
        rng.shuffle(idxs)
        client_data.append((paths[idxs], labels[idxs]))
    return client_data


_ord = np.load(ORDER_FILE)
image_paths, labels_raw = _ord["paths"], _ord["labels"]
def _remap(paths, new_root):
    """Keep '<class folder>/<file name>' of every path and put it under new_root."""
    return np.array([os.path.join(new_root, *str(p).replace("\\", "/").split("/")[-2:]) for p in paths])


LOCAL_DATA = "/content/color"
if DATA_ROOT:
    image_paths = _remap(image_paths, DATA_ROOT)
elif os.path.isdir(LOCAL_DATA):
    image_paths = np.array([p.replace(os.path.join(DRIVE, "color"), LOCAL_DATA, 1) for p in image_paths])

from sklearn.model_selection import train_test_split  # noqa: E402
from sklearn.preprocessing import LabelEncoder  # noqa: E402

le = LabelEncoder()
labels_encoded = le.fit_transform(labels_raw)
num_classes = len(le.classes_)
X_trainval, X_test, y_trainval, y_test = train_test_split(
    image_paths, labels_encoded, test_size=0.15, random_state=SEED, stratify=labels_encoded)
if PART == "iid":
    client_partitions = partition_iid(X_trainval, y_trainval, NUM_CLIENTS, seed=RUN_SEED)
else:
    client_partitions = partition_dirichlet(X_trainval, y_trainval, NUM_CLIENTS, alpha=ALPHA, seed=RUN_SEED)


def _build_model():
    import tensorflow as tf
    from tensorflow.keras import layers, models, Input
    from tensorflow.keras.optimizers import Adam

    def CBAMLiteBlock(x, ratio=8):
        filters = x.shape[-1]
        avg_pool = layers.GlobalAveragePooling2D()(x)
        dense = layers.Dense(filters // ratio, activation='relu')(avg_pool)
        dense = layers.Dense(filters, activation='sigmoid')(dense)
        channel_att = layers.Multiply()([x, layers.Reshape([1, 1, filters])(dense)])
        spatial_avg = layers.Lambda(lambda t: tf.reduce_mean(t, axis=-1, keepdims=True))(channel_att)
        spatial = layers.Conv2D(1, 7, padding='same', activation='sigmoid')(spatial_avg)
        return layers.Multiply()([channel_att, spatial])

    def InvertedResidualBlock(x, filters, expansion=4, strides=1, use_cbam=True):
        in_channels = x.shape[-1]
        expanded = layers.Conv2D(in_channels * expansion, 1, padding='same', use_bias=False)(x)
        expanded = layers.BatchNormalization()(expanded)
        expanded = layers.Activation('swish')(expanded)
        dw = layers.DepthwiseConv2D(3, strides=strides, padding='same', use_bias=False)(expanded)
        projected = layers.Conv2D(filters, 1, padding='same', use_bias=False)(dw)
        projected = layers.BatchNormalization()(projected)
        if use_cbam:
            projected = CBAMLiteBlock(projected)
        if strides == 1 and in_channels == filters:
            return layers.Add()([x, projected])
        return projected

    inputs = Input(shape=(224, 224, 3))
    x = layers.Conv2D(32, 3, strides=2, padding='same', use_bias=False)(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('swish')(x)
    x = InvertedResidualBlock(x, 32)
    x = InvertedResidualBlock(x, 64, strides=2)
    x = InvertedResidualBlock(x, 64)
    x = InvertedResidualBlock(x, 128, strides=2)
    x = InvertedResidualBlock(x, 128)
    x = InvertedResidualBlock(x, 256, strides=2)
    x = InvertedResidualBlock(x, 256)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.LayerNormalization()(x)
    x = layers.Dense(128, activation='swish')(x)
    x = layers.Dropout(0.5)(x)
    x = layers.Dense(64, activation='swish')(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(num_classes, activation='softmax')(x)
    m = models.Model(inputs, outputs)
    m.compile(optimizer=Adam(learning_rate=1e-4),
              loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.1),
              metrics=['accuracy'])
    return m


def bn_indices(model):
    """Positions of the BatchNormalization weights (gamma, beta, moving mean/variance) in get_weights()."""
    import tensorflow as tf
    bn_vars = set()
    for layer in model.layers:
        if isinstance(layer, tf.keras.layers.BatchNormalization):
            bn_vars.update(id(v) for v in layer.weights)
    return [i for i, v in enumerate(model.weights) if id(v) in bn_vars]


def _make_dataset(paths, labels, batch_size, shuffle=False, augment=False):
    import tensorflow as tf

    def decode_and_preprocess(img_path, label):
        img = tf.io.read_file(img_path)
        img = tf.image.decode_jpeg(img, channels=3)
        img = tf.image.resize(img, IMG_SIZE)
        img = tf.cast(img, tf.float32) / 255.0
        if augment:
            img = tf.image.random_flip_left_right(img)
            img = tf.image.random_flip_up_down(img)
            img = tf.image.random_brightness(img, max_delta=0.1)
            img = tf.image.random_contrast(img, 0.8, 1.2)
        return img, tf.one_hot(label, num_classes)

    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    if shuffle:
        ds = ds.shuffle(buffer_size=min(1000, len(paths)), seed=RUN_SEED)
    ds = ds.map(decode_and_preprocess, num_parallel_calls=tf.data.AUTOTUNE)
    return ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)


def _save_weights(path, weights):
    tmp = path[:-4] + ".tmp.npz"
    np.savez(tmp, **{f"w{i}": w for i, w in enumerate(weights)})
    os.replace(tmp, path)


def _load_weights(path):
    data = np.load(path)
    keys = sorted(data.files, key=lambda k: int(k[1:]))
    return [data[k] for k in keys]


def _gpu():
    import tensorflow as tf
    for g in tf.config.list_physical_devices('GPU'):
        try:
            tf.config.experimental.set_memory_growth(g, True)
        except Exception:
            pass


def _save_full_keras_model_target(weights_path, out_model_path):
    model = _build_model()
    model.set_weights(_load_weights(weights_path))
    model.save(out_model_path)


def _init_weights_target(out_weights_path, out_bn_info):
    import tensorflow as tf
    tf.random.set_seed(RUN_SEED)
    m = _build_model()
    _save_weights(out_weights_path, m.get_weights())
    with open(out_bn_info, "w") as f:
        json.dump({"bn_indices": bn_indices(m), "n_weights": len(m.get_weights())}, f)


def client_bn_path(cid):
    return os.path.join(CKPT_DIR, f"client_{cid}_bn.npz")


def _client_target(cid, global_weights_path, out_weights_path, out_info_path):
    import tensorflow as tf
    tf.random.set_seed(RUN_SEED + cid)
    _gpu()
    weights = _load_weights(global_weights_path)
    paths, labels_c = client_partitions[cid]
    if MAX_IMAGES_PER_CLIENT is not None and len(paths) > MAX_IMAGES_PER_CLIENT:
        rng = np.random.default_rng(RUN_SEED + cid)
        idx = rng.choice(len(paths), size=MAX_IMAGES_PER_CLIENT, replace=False)
        paths, labels_c = paths[idx], labels_c[idx]

    model = _build_model()
    if ALGO == "fedbn" and os.path.exists(client_bn_path(cid)):
        own_bn = _load_weights(client_bn_path(cid))
        for j, i in enumerate(bn_indices(model)):
            weights[i] = own_bn[j]
    model.set_weights(weights)
    ds = _make_dataset(paths, labels_c, BATCH_SIZE, shuffle=True, augment=True)

    t0 = time.time()
    if ALGO == "fedprox":
        opt = tf.keras.optimizers.Adam(learning_rate=1e-4)
        loss_fn = tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.1)
        anchors = [tf.constant(v.numpy()) for v in model.trainable_variables]

        @tf.function
        def step(x, y):
            with tf.GradientTape() as tape:
                p = model(x, training=True)
                prox = tf.add_n([tf.reduce_sum(tf.square(v - a)) for v, a in zip(model.trainable_variables, anchors)])
                loss = loss_fn(y, p) + 0.5 * MU * prox
            grads = tape.gradient(loss, model.trainable_variables)
            opt.apply_gradients(zip(grads, model.trainable_variables))
            return loss

        for _ in range(LOCAL_EPOCHS):
            for xb, yb in ds:
                step(xb, yb)
    else:
        model.fit(ds, epochs=LOCAL_EPOCHS, verbose=0)
    train_time = time.time() - t0

    updated = model.get_weights()
    _save_weights(out_weights_path, updated)
    with open(out_info_path + ".tmp", "w") as f:
        json.dump({"num_examples": int(len(paths)), "train_time_sec": train_time,
                   "comm_bytes_upload": int(sum(w.nbytes for w in updated)),
                   "ram_gb": psutil.Process(os.getpid()).memory_info().rss / (1024 ** 3)}, f)
    os.replace(out_info_path + ".tmp", out_info_path)


def _eval_target(weights_path, out_info_path, round_num, bn_paths=None):
    """Evaluates the model in weights_path; if bn_paths is given (FedBN), also evaluates the
    personalised model of every client (shared weights + that client's BN) on the full test set."""
    _gpu()
    weights = _load_weights(weights_path)
    model = _build_model()
    model.set_weights(weights)
    test_ds = _make_dataset(X_test, y_test, BATCH_SIZE)
    t0 = time.time()
    loss, acc = model.evaluate(test_ds, verbose=0)
    eval_time = time.time() - t0
    xb, _ = next(iter(test_ds.take(1)))
    t1 = time.time()
    model.predict(xb, verbose=0)
    infer = (time.time() - t1) / xb.shape[0]
    info = {"loss": float(loss), "accuracy": float(acc), "eval_time_sec": eval_time,
            "infer_time_per_image_ms": infer * 1000,
            "ram_gb": psutil.Process(os.getpid()).memory_info().rss / (1024 ** 3)}
    if bn_paths:
        idx = bn_indices(model)
        accs = []
        for p in bn_paths:
            w, own = list(weights), _load_weights(p)
            for j, i in enumerate(idx):
                w[i] = own[j]
            model.set_weights(w)
            accs.append(float(model.evaluate(test_ds, verbose=0)[1]))
        info["pers_acc"] = accs
    print(f"[round {round_num}] global accuracy = {acc:.4f}"
          + (f" | personalised (mean of clients) = {np.mean(info['pers_acc']):.4f}" if bn_paths else ""), flush=True)
    with open(out_info_path, "w") as f:
        json.dump(info, f)


def _error_capturing_wrapper(target, error_path, args):
    try:
        target(*args)
    except Exception:
        import traceback
        with open(error_path, "w") as f:
            f.write(traceback.format_exc())
        raise


def run_isolated(target, args):
    run_parallel(target, [args], gpus=[None])


def run_parallel(target, list_of_args, gpus):
    """Runs target(*args) for every args in its own spawned process, at most len(gpus) at a time;
    process k sees only GPU gpus[k] (None = keep the default visibility)."""
    ctx = mp.get_context("spawn")
    pending = list(enumerate(list_of_args))
    while pending:
        wave, pending = pending[:len(gpus)], pending[len(gpus):]
        procs = []
        for slot, (k, args) in enumerate(wave):
            err = os.path.join(CKPT_DIR, f"_last_error_{k}.txt")
            if os.path.exists(err):
                os.remove(err)
            old = os.environ.get("CUDA_VISIBLE_DEVICES")
            if gpus[slot] is not None:
                os.environ["CUDA_VISIBLE_DEVICES"] = str(gpus[slot])
            p = ctx.Process(target=_error_capturing_wrapper, args=(target, err, args))
            p.start()
            if gpus[slot] is not None:
                if old is None:
                    os.environ.pop("CUDA_VISIBLE_DEVICES", None)
                else:
                    os.environ["CUDA_VISIBLE_DEVICES"] = old
            procs.append((p, err))
        for p, err in procs:
            p.join()
        for p, err in procs:
            if p.exitcode != 0:
                detail = open(err).read() if os.path.exists(err) else ""
                raise RuntimeError(f"subprocess {target.__name__} failed with exit code {p.exitcode}\n{detail}")


def average_weights(list_of_weights, list_of_sizes):
    total = sum(list_of_sizes)
    return [sum(w * (n / total) for w, n in zip(layer_w, list_of_sizes)) for layer_w in zip(*list_of_weights)]


def _atomic_csv(rows, path):
    import pandas as pd
    tmp = path + ".tmp"
    pd.DataFrame(rows).to_csv(tmp, index=False)
    os.replace(tmp, path)


if __name__ == "__main__":
    global_weights_path = os.path.join(CKPT_DIR, "global_weights.npz")
    eval_info_path = os.path.join(CKPT_DIR, "eval_info.json")
    bn_info_path = os.path.join(CKPT_DIR, "bn_info.json")
    with open(os.path.join(CKPT_DIR, "config.json"), "w") as f:
        json.dump(dict(tag=TAG, part=PART, alpha=ALPHA, local_epochs=LOCAL_EPOCHS, seed=RUN_SEED, algo=ALGO,
                       mu=MU, rounds=TARGET_ROUNDS, clients=NUM_CLIENTS, max_images=MAX_IMAGES_PER_CLIENT), f, indent=1)
    print(f"run {TAG}: {ALGO}, {PART}" + (f" alpha={ALPHA}" if PART == "dirichlet" else "")
          + f", E={LOCAL_EPOCHS}, seed={RUN_SEED}" + (f", mu={MU}" if ALGO == "fedprox" else ""))
    for i, (p, l) in enumerate(client_partitions):
        print(f"  client {i}: {len(p)} images, {len(np.unique(l))} classes, "
              f"dominant class {np.bincount(l).max() / len(l) * 100:.1f}%")

    missing = [p for p in image_paths if not os.path.exists(p)]
    if missing:
        raise SystemExit(f"{len(missing)} of {len(image_paths)} images not found, e.g. {missing[:3]}. "
                         f"Check FL_DATA_ROOT.")
    print(f"all {len(image_paths)} images found")
    t_start = time.time()
    results_rows, start_round = [], 1
    if os.path.exists(RESULTS_CSV) and os.path.exists(global_weights_path):
        import pandas as pd
        prev = pd.read_csv(RESULTS_CSV)
        results_rows = prev.to_dict("records")
        last_round = int(prev["round"].max())
        pending = os.path.join(CKPT_DIR, f"global_weights_r{last_round}.npz")
        if os.path.exists(pending):
            os.replace(pending, global_weights_path)
        for cid in range(NUM_CLIENTS):          # FedBN: interrupted between steps 1 and 3 below
            bn_pending = os.path.join(CKPT_DIR, f"client_{cid}_bn_r{last_round}.npz")
            if os.path.exists(bn_pending):
                os.replace(bn_pending, client_bn_path(cid))
        start_round = last_round + 1
        print(f"resuming: last completed round = {last_round}")
    else:
        run_isolated(_init_weights_target, (global_weights_path, bn_info_path))
        run_isolated(_eval_target, (global_weights_path, eval_info_path, 0))
        ev = json.load(open(eval_info_path))
        results_rows.append({"round": 0, "accuracy": ev["accuracy"], "loss": ev["loss"],
                             "eval_time_sec": ev["eval_time_sec"], "infer_time_per_image_ms": ev["infer_time_per_image_ms"],
                             "total_train_time_sec": 0.0, "total_comm_bytes": 0,
                             "parent_ram_gb": psutil.Process(os.getpid()).memory_info().rss / (1024 ** 3)})
        _atomic_csv(results_rows, RESULTS_CSV)
    bn_idx = json.load(open(bn_info_path))["bn_indices"]

    for round_num in range(start_round, TARGET_ROUNDS + 1):
        print(f"\n--- round {round_num} ---", flush=True)
        client_weight_paths, client_sizes = [], []
        total_train_time, total_comm_bytes = 0.0, 0
        todo = []
        for cid in range(NUM_CLIENTS):
            out_w = os.path.join(CKPT_DIR, f"client_{cid}_r{round_num}_weights.npz")
            out_i = os.path.join(CKPT_DIR, f"client_{cid}_r{round_num}_info.json")
            if not (os.path.exists(out_w) and os.path.exists(out_i)):
                todo.append((cid, global_weights_path, out_w, out_i))
        if todo:
            run_parallel(_client_target, todo, gpus=list(range(N_GPUS)) if N_GPUS > 1 else [None])
        for cid in range(NUM_CLIENTS):
            out_w = os.path.join(CKPT_DIR, f"client_{cid}_r{round_num}_weights.npz")
            out_i = os.path.join(CKPT_DIR, f"client_{cid}_r{round_num}_info.json")
            info = json.load(open(out_i))
            client_weight_paths.append(out_w)
            client_sizes.append(info["num_examples"])
            total_train_time += info["train_time_sec"]
            total_comm_bytes += info["comm_bytes_upload"]
            print(f"  client {cid}: {info['num_examples']} images, {info['train_time_sec']:.1f}s", flush=True)

        round_w = os.path.join(CKPT_DIR, f"global_weights_r{round_num}.npz")
        cw = [_load_weights(p) for p in client_weight_paths]
        new_global = average_weights(cw, client_sizes)
        _save_weights(round_w, new_global)
        bn_round_paths = None
        if ALGO == "fedbn":
            bn_round_paths = []
            for cid, w in enumerate(cw):
                p = os.path.join(CKPT_DIR, f"client_{cid}_bn_r{round_num}.npz")
                _save_weights(p, [w[i] for i in bn_idx])
                bn_round_paths.append(p)
        del cw, new_global
        gc.collect()

        pers = bn_round_paths if (ALGO == "fedbn" and (round_num % PERS_EVAL_EVERY == 0 or round_num == TARGET_ROUNDS)) else None
        run_isolated(_eval_target, (round_w, eval_info_path, round_num, pers))
        ev = json.load(open(eval_info_path))
        run_isolated(_save_full_keras_model_target, (round_w, os.path.join(MODELS_DIR, "latest_global_model.keras")))
        if round_num % SNAPSHOT_EVERY == 0 or round_num == TARGET_ROUNDS:
            run_isolated(_save_full_keras_model_target, (round_w, os.path.join(MODELS_DIR, f"global_model_round_{round_num}.keras")))

        row = {"round": round_num, "accuracy": ev["accuracy"], "loss": ev["loss"], "eval_time_sec": ev["eval_time_sec"],
               "infer_time_per_image_ms": ev["infer_time_per_image_ms"], "total_train_time_sec": total_train_time,
               "total_comm_bytes": total_comm_bytes,
               "parent_ram_gb": psutil.Process(os.getpid()).memory_info().rss / (1024 ** 3)}
        if "pers_acc" in ev:
            row["pers_acc_mean"] = float(np.mean(ev["pers_acc"]))
            row["pers_acc_clients"] = json.dumps(ev["pers_acc"])
        results_rows.append(row)
        _atomic_csv(results_rows, RESULTS_CSV)                     # 1) round recorded
        os.replace(round_w, global_weights_path)                    # 2) new global state
        if ALGO == "fedbn":                                         # 3) clients keep their BN for the next round
            for cid, p in enumerate(bn_round_paths):
                os.replace(p, client_bn_path(cid))
        for p in client_weight_paths:                               # 4) clean per-round client files
            for q in (p, p.replace("_weights.npz", "_info.json")):
                if os.path.exists(q):
                    os.remove(q)
        print(f"[round {round_num}] saved", flush=True)
        if TIME_BUDGET_H and round_num < TARGET_ROUNDS and (time.time() - t_start) / 3600 > TIME_BUDGET_H:
            print(f"\nTIME BUDGET REACHED after round {round_num}: stopping cleanly. "
                  f"Start a new session to resume from round {round_num + 1}.")
            raise SystemExit(0)
    print(f"\nfinished. results: {RESULTS_CSV}")
