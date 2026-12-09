"""
[Step 7] Figures and tables for the report.

Usage:  python scripts/p6_report_figures.py --final E4_cnn
Outputs results/figures/
  experiments.csv          LOVO metrics (mean ± std over 3 seeds) for every experiment
  exp_bars.png             per-video accuracy and worst video per experiment
  exp_heatmap.png          accuracy of every training video (LOVO) for every experiment
  dataset_counts.png       videos / windows per class and split
  class_skeletons.png      example pose sequence per class (training data)
"""
import argparse, json, glob
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import DATA, RESULTS, BONES, labels

ORDER = ["E0_baseline", "E1_norm", "E1b_norm_rot", "E2_aug", "E3_motion", "E4_cnn", "E4b_cnn_noaug",
         "E5_win60", "E6_balance", "E7_rot15"]
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 200})
BLUE, GRAY, RED = "#0B5FB3", "#9AA0A6", "#D93025"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--final", default="E4_cnn")
    a = ap.parse_args()
    out = RESULTS / "figures"; out.mkdir(parents=True, exist_ok=True)
    exps = [n for n in ORDER if (RESULTS / "experiments" / f"{n}.json").exists()]
    R = {n: json.load(open(RESULTS / "experiments" / f"{n}.json")) for n in exps}
    rows = []
    for n, r in R.items():
        c = r["config"]
        rows.append({"exp": n, "model": c["model"], "feat": c["feat"], "aug": c["aug"], "rot": c["rot"] if c["aug"] else "",
                     "seq": c.get("seq", 30), "balance": c["balance"],
                     "lovo_window_acc": round(r["lovo_window_acc"], 3), "sd": round(r["lovo_window_acc_std"], 3),
                     "macro_f1": round(r["lovo_macro_f1"], 3), "video_acc": round(r["lovo_video_mean_acc"], 3),
                     "video_sd": round(r["lovo_video_mean_acc_std"], 3), "worst_video": round(r["worst_video_acc"], 2),
                     "train_acc": round(r["train_acc_mean"], 3)})
    df = pd.DataFrame(rows); df.to_csv(out / "experiments.csv", index=False); print(df.to_string(index=False))

    # bars
    fig, ax = plt.subplots(figsize=(9, 3.6)); x = np.arange(len(df))
    col = [BLUE if n == a.final else GRAY for n in df.exp]
    ax.bar(x, df.video_acc, yerr=df.video_sd, color=col, capsize=3, width=0.6, label="mean per-video acc (±sd, 3 seeds)")
    ax.scatter(x, df.worst_video, color=RED, zorder=3, label="worst video", s=25)
    ax.set_xticks(x); ax.set_xticklabels([e.split("_")[0] for e in df.exp]); ax.set_ylim(0, 1.05)
    ax.set_ylabel("LOVO accuracy"); ax.legend(frameon=False, loc="lower left", fontsize=9)
    for i, v in enumerate(df.video_acc):
        ax.text(i, v + 0.03, f"{v:.3f}", ha="center", fontsize=8)
    fig.tight_layout(); fig.savefig(out / "exp_bars.png"); plt.close(fig)

    # heatmap
    vids = sorted(R[exps[0]]["per_video_acc"])
    M = np.array([[R[n]["per_video_acc"][v] for n in exps] for v in vids])
    fig, ax = plt.subplots(figsize=(9, 6.2))
    im = ax.imshow(M, cmap="RdYlGn", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(exps))); ax.set_xticklabels([e.split("_")[0] for e in exps])
    ax.set_yticks(range(len(vids))); ax.set_yticklabels([v.replace("__", " / ") for v in vids], fontsize=8)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=7, color="k")
    fig.colorbar(im, ax=ax, fraction=0.03); ax.set_title("LOVO accuracy per training video")
    fig.tight_layout(); fig.savefig(out / "exp_heatmap.png"); plt.close(fig)

    # dataset counts
    lab = labels(); names = [k for k, _ in sorted(lab.items(), key=lambda kv: kv[1])]
    tr = np.load(DATA / "dataset" / "windows.npz"); te = np.load(DATA / "dataset" / "test_windows.npz")
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.2))
    for ax, key, title in [(axs[0], "videos", "Videos per class"), (axs[1], "windows", "30-frame windows per class")]:
        for j, (d, c, lbl) in enumerate([(tr, BLUE, "train/val"), (te, "#E8710A", "test")]):
            if key == "videos":
                vals = [sum(n.startswith(c_ + "/") for n in d["names"]) for c_ in names]
            else:
                vals = [(d["y"] == lab[c_]).sum() for c_ in names]
            xs = np.arange(len(names)) + (j - 0.5) * 0.38
            ax.bar(xs, vals, 0.36, color=c, label=lbl)
            for xx, v in zip(xs, vals):
                ax.text(xx, v, str(v), ha="center", va="bottom", fontsize=9)
        ax.set_xticks(range(len(names))); ax.set_xticklabels(names); ax.set_title(title)
    axs[0].legend(frameon=False); fig.tight_layout(); fig.savefig(out / "dataset_counts.png"); plt.close(fig)

    # class skeletons
    fig, axs = plt.subplots(1, len(names), figsize=(9, 3.4))
    for ax, c in zip(axs, names):
        f = sorted((DATA / "processed" / "train" / c).glob("*.npy"))[0]
        mo = np.load(f)
        for k, t in enumerate(np.linspace(0, min(len(mo) - 1, 60), 4).astype(int)):
            p = mo[t].copy(); p[:, 0] -= (p[23, 0] + p[24, 0]) / 2
            alpha = 0.25 + 0.25 * k
            for i, j in BONES:
                ax.plot([p[i, 0], p[j, 0]], [p[i, 1], p[j, 1]], color=BLUE, alpha=alpha, lw=2)
        ax.set_title(c); ax.set_aspect("equal"); ax.axis("off")
    fig.suptitle("Pose sequence examples (front view, 4 frames over 2 s)", fontsize=11)
    fig.tight_layout(); fig.savefig(out / "class_skeletons.png"); plt.close(fig)


if __name__ == "__main__":
    main()
