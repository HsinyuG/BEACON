"""Draw BEACON predictions: one figure per sample with the model inputs
(four RGB views + instruction) and the output (predicted goal on the
bird's-eye-view map, next to the ground truth).

Inputs
  --pred  predictions.npz written by `xtuner test` (keys: token, pred_xy,
          optional pred_affordance of shape (N, 128, 128)).
  --ann   annotation pkl used for evaluation (e.g. $BEACON_DATA_ROOT/val_unseen.pkl).
  --captures  capture root ($BEACON_DATA_ROOT/captures).

Example
  python tools/visualize_predictions.py \
      --pred $BEACON_WORK_ROOT/work_dir/<config>/predictions.npz \
      --ann $BEACON_DATA_ROOT/val_unseen.pkl \
      --captures $BEACON_DATA_ROOT/captures \
      --num 8 --out vis/
"""
import argparse
import os
import textwrap

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402

from xtuner.dataset.internvl_dataset import SingleFrameLoader  # noqa: E402

HALF, RES = 6.4, 0.1  # BEV covers [-6.4, 6.4] m around the agent at 0.1 m/cell
VIEWS = ["left", "front", "right", "back"]  # left of front, as seen from the agent


def load_masks(ann_file, scene, rel_path):
    path = os.path.join(os.path.dirname(ann_file), "annotations", scene, rel_path)
    m = np.load(path)
    return m["traversable_mask"].astype(bool), m["affordance_mask"].astype(bool)


def draw_bev(ax, trav, gt_region, p_goal, pred_xy, heat=None):
    # Grid rows are x (forward), columns are y (left). Show forward = up and
    # left = left, so the map reads like the agent's own view from above.
    ext = [-HALF, HALF, -HALF, HALF]  # y_min, y_max, x_min, x_max
    ax.imshow(trav, origin="lower", extent=ext,
              cmap=ListedColormap(["#3a3a3a", "#e8e8e8"]), interpolation="nearest")
    if heat is not None:
        h = np.ma.masked_less(heat, 0.05)
        ax.imshow(h, origin="lower", extent=ext, cmap="magma", alpha=0.75,
                  vmin=0, vmax=max(float(heat.max()), 1e-6), interpolation="nearest")
    ax.contour(gt_region.astype(float), levels=[0.5], origin="lower", extent=ext,
               colors="#2ca02c", linewidths=1.2)
    ax.invert_xaxis()  # +y (left) on the left
    ax.plot(0, 0, ls="none", marker=(3, 0, 0), ms=13, color="#1f77b4", mec="white", label="agent (facing up)", zorder=5)
    ax.plot(p_goal[1], p_goal[0], ls="none", marker="*", ms=18, color="#2ca02c", mec="white", label="ground-truth goal", zorder=6)
    ax.plot(pred_xy[1], pred_xy[0], ls="none", marker="X", ms=13, color="#d62728", mec="white", label="predicted goal", zorder=7)
    ax.plot([], [], color="#2ca02c", lw=1.2, label="ground-truth goal region")
    if heat is not None:
        ax.fill_between([], [], color=plt.get_cmap("magma")(0.8), label="predicted affordance")
    ax.fill_between([], [], color="#e8e8e8", label="traversable")
    ax.set_xlabel("left  ←  y (m)  →  right")
    ax.set_ylabel("x (m), forward ↑")
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), fontsize=9, frameon=False)


def render(sample, trav, gt_region, pred_xy, heat, out_path):
    p_goal = sample["p_goal"]
    err = float(np.linalg.norm(pred_xy - p_goal[:2]))

    fig = plt.figure(figsize=(16, 9))
    gs = fig.add_gridspec(2, 4, height_ratios=[1, 1.35], hspace=0.18, wspace=0.08)
    for k, name in enumerate(VIEWS):
        ax = fig.add_subplot(gs[0, k])
        ax.imshow(cv2.cvtColor(sample["images"][name], cv2.COLOR_BGR2RGB))
        ax.set_title(name, fontsize=11)
        ax.axis("off")

    ax_t = fig.add_subplot(gs[1, :2])
    ax_t.axis("off")
    ax_t.text(0.0, 1.0, "Instruction", fontsize=13, weight="bold", va="top")
    ax_t.text(0.0, 0.9, textwrap.fill(sample["instruction"], 70), fontsize=11, va="top", wrap=True)
    ax_t.text(0.0, 0.05, f"error to ground truth: {err:.2f} m\n{sample['token']}",
              fontsize=9, color="#555555", va="bottom")

    draw_bev(fig.add_subplot(gs[1, 2:]), trav, gt_region, p_goal, pred_xy, heat)
    fig.savefig(out_path, dpi=110, bbox_inches="tight")
    plt.close(fig)
    return err


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pred", required=True)
    ap.add_argument("--ann", required=True)
    ap.add_argument("--captures", required=True)
    ap.add_argument("--out", default="vis")
    ap.add_argument("--num", type=int, default=8, help="number of random samples to draw")
    ap.add_argument("--tokens", nargs="*", help="draw these sample tokens instead of random ones")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    pred = np.load(args.pred, allow_pickle=True)
    tokens = [str(t) for t in pred["token"]]
    row_of = {t: i for i, t in enumerate(tokens)}
    heat_all = pred["pred_affordance"] if "pred_affordance" in pred.files else None

    if args.tokens:
        chosen = args.tokens
    else:
        rng = np.random.default_rng(args.seed)
        chosen = [tokens[i] for i in rng.choice(len(tokens), min(args.num, len(tokens)), replace=False)]

    loader = SingleFrameLoader(args.ann, args.captures, use_version="dynamic",
                               split="val", return_imgs=True, out_hw=(448, 448))
    entry_of = {str(e["token"]): e for e in loader.data_list}
    os.makedirs(args.out, exist_ok=True)

    for tok in chosen:
        sample = loader._proc_one(entry_of[tok], capture_version="dynamic")
        if sample is None:
            print(f"skip {tok}: not an evaluation sample")
            continue
        trav, gt_region = load_masks(args.ann, entry_of[tok]["scene_token"], sample["navigable_mask_path"])
        i = row_of[tok]
        heat = None if heat_all is None else heat_all[i].astype(np.float32)
        out_path = os.path.join(args.out, f"{tok}.png")
        err = render(sample, trav, gt_region, np.asarray(pred["pred_xy"][i], dtype=np.float32), heat, out_path)
        print(f"{out_path}  error={err:.2f} m")


if __name__ == "__main__":
    main()
