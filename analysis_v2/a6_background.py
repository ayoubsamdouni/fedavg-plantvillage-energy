"""Background shortcut test on the full test set (images whose GrabCut leaf mask covers 10-90% of the frame):
background-only images (leaf, dilated by 6 px, filled with the mean background colour) and leaf-only images
(background set to grey). Accuracy is compared with the accuracy expected if the predictions carried no
information about the true class (null = sum_c P(pred = c) P(y = c), computed on the same images)."""
import json
import os
import numpy as np
import pandas as pd
from common import *  # noqa: F401,F403

# split in two files on GitHub (file size); the original run wrote one probs_background_leaf.npz
B = ({k: v for f in ("probs_background", "probs_leaf") for k, v in np.load(f"{P1B}/{f}.npz").items()}
     if os.path.exists(f"{P1B}/probs_background.npz") else np.load(f"{P1B}/probs_background_leaf.npz"))
valid = B["valid"].astype(bool)
yv = Y[valid]
crop = np.array([CLASSES[c].split("___")[0] for c in range(NC)])
corn = np.array([crop[c] == "Corn_(maize)" for c in yv])
rows = []
for r in RUNS13:
    bg = B[f"bg_{r}"][valid].astype(float); lf = B[f"leaf_{r}"][valid].astype(float)
    pc = probs_clean(r)[valid]
    row = dict(run=r, group=group(r), n=int(valid.sum()), clean=(pc.argmax(1) == yv).mean())
    for name, P in (("bg", bg), ("leaf", lf)):
        pred = P.argmax(1)
        acc = (pred == yv).mean()
        null = sum((pred == c).mean() * (yv == c).mean() for c in range(NC))
        row[f"{name}_acc"] = acc; row[f"{name}_null"] = null
        row[f"{name}_crop_acc"] = (crop[pred] == crop[yv]).mean()
        row[f"{name}_crop_null"] = sum((crop[pred] == k).mean() * (crop[yv] == k).mean() for k in np.unique(crop))
        m = ~corn
        row[f"{name}_acc_nocorn"] = (pred[m] == yv[m]).mean()
        row[f"{name}_null_nocorn"] = sum((pred[m] == c).mean() * (yv[m] == c).mean() for c in range(NC))
        row[f"{name}_top_pred_share"] = np.bincount(pred, minlength=NC).max() / len(pred)
        row[f"{name}_top_pred_class"] = CLASSES[np.bincount(pred, minlength=NC).argmax()]
    row["leaf_rel"] = row["leaf_acc"] / row["clean"]
    rows.append(row)
BG = pd.DataFrame(rows)
BG.to_csv(f"{OUT}/background_runs.csv", index=False)
pd.set_option("display.width", 300); pd.set_option("display.max_columns", 40)
print(BG.round(4).to_string(index=False))
num = BG.drop(columns=["run", "bg_top_pred_class", "leaf_top_pred_class"])
print(num.groupby("group").agg(["mean", "min", "max"]).round(4).T.to_string())
json.dump(dict(n_valid=int(valid.sum()), n_corn=int(corn.sum()), majority_rate=float(np.bincount(yv).max() / len(yv)),
               by_group=num.groupby("group").mean().round(4).to_dict()), open(f"{OUT}/background_stats.json", "w"), indent=1)
