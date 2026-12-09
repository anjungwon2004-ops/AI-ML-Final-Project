"""
[Step 2 & 4] 시각화 · 문제 확인 · 전후 비교

위치: final_project/assignment3/a3_analyze.py
사용법:
    python assignment3/a3_analyze.py --name <name>
결과: assignment3/figs/<name>/
    p_jitter.png      raw 관절 궤적 (떨림/튐/누락)
    p_bone.png        raw 뼈 길이 변화
    p_ground.png      raw 발 높이 (지면 기준 없음)
    r_skeleton.png    같은 프레임 before / provided / final 스켈레톤
    r_trajectory.png  궤적 비교
    r_bone.png        뼈 길이 비교
    r_ground.png      발 높이 비교
    compare.gif       raw / provided / final 나란히 재생
    metrics.json      정량 지표
"""
import os, sys, json, argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from a2_postprocess import BONES  # noqa: E402

GRAY, ORANGE, BLUE = "#9AA0A6", "#E8710A", "#0B5FB3"
STYLE = {"raw": (GRAY, "Raw"), "provided": (ORANGE, "Provided (height corr.)"),
         "final": (BLUE, "Provided + Bonus")}
R_WRIST, L_SH, L_EL, R_KN, R_AN, L_FT, R_FT = 16, 11, 13, 26, 28, 31, 32
plt.rcParams.update({"font.size": 12, "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.dpi": 200})


# ---------------------------------------------------------------- metrics
def jitter(x, fps):
    a = np.diff(x, n=2, axis=0) * fps ** 2
    return float(np.nanmean(np.linalg.norm(a, axis=-1)))


def bone_cv(x):
    v = []
    for p, c in BONES:
        L = np.linalg.norm(x[:, c] - x[:, p], axis=-1)
        v.append(np.nanstd(L) / np.nanmean(L) * 100)
    return float(np.nanmean(v))


def clamped_ratio(x):
    """height correction 전 기준으로 지면 아래(y<0)에 있던 관절 값 비율(%)."""
    foot = np.minimum(x[:, L_FT, 1], x[:, R_FT, 1])
    y = x[:, :, 1] - foot[:, None]
    return float(np.nanmean(y < -1e-6) * 100)


# ---------------------------------------------------------------- drawing
def skel(ax, pose, color, title, ground=True):
    if np.isnan(pose).all():  # 검출 실패 프레임
        ax.set_title(title + " (no detection)", fontsize=12, color=color); ax.set_axis_off(); return
    for p, c in BONES:
        ax.plot([pose[p, 0], pose[c, 0]], [pose[p, 2], pose[c, 2]],
                [pose[p, 1], pose[c, 1]], color=color, lw=2.5)
    ax.scatter(pose[:, 0], pose[:, 2], pose[:, 1], s=5, color=color)
    cx, cz = np.nanmean(pose[:, 0]), np.nanmean(pose[:, 2])
    ax.set_xlim(cx - .7, cx + .7); ax.set_ylim(cz - .7, cz + .7)
    ax.set_zlim(-1.0, 1.0) if not ground else ax.set_zlim(-0.1, 1.9)
    if ground:
        g = np.linspace(-.7, .7, 2)
        X, Z = np.meshgrid(cx + g, cz + g)
        ax.plot_surface(X, Z, np.zeros_like(X), alpha=.15, color="k")
    ax.set_xticklabels([]); ax.set_yticklabels([]); ax.set_zticklabels([])
    ax.view_init(elev=8, azim=-65); ax.set_box_aspect((1, 1, 1.4), zoom=1.25)
    ax.set_title(title, fontsize=13, color=color, pad=0)


def series(ax, t, s, key, j, k=None, length=None):
    c, lab = STYLE[key]
    x = s[key]
    y = np.linalg.norm(x[:, length[1]] - x[:, length[0]], axis=-1) if length else x[:, j, k]
    ax.plot(t, y, color=c, lw=1.2 if key == "raw" else 2, label=lab)


def main(name):
    d = np.load(os.path.join(ROOT, "data", "processed", f"{name}_steps.npz"))
    s = {k: d[k] for k in ["raw", "provided", "clean", "smooth", "bone", "final"]}
    fps = float(d["fps"]); vis = d["vis"]
    T = len(s["raw"]); t = np.arange(T) / fps
    out = os.path.join(HERE, "figs", name); os.makedirs(out, exist_ok=True)
    missing = np.isnan(s["raw"][:, 0, 0])

    def shade(ax):
        for i in np.where(missing)[0]:
            ax.axvspan(i / fps, (i + 1) / fps, color="#D93025", alpha=.15, lw=0)

    # ---------------- Problem figures (raw only)
    fig, axs = plt.subplots(3, 1, figsize=(7, 4.6), sharex=True)
    for k, n in enumerate("XYZ"):
        series(axs[k], t, s, "raw", R_WRIST, k); shade(axs[k]); axs[k].set_ylabel(f"{n} (m)")
    axs[0].set_title("Raw right-wrist position (red = undetected frames)")
    axs[-1].set_xlabel("Time (s)"); fig.tight_layout(); fig.savefig(f"{out}/p_jitter.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 3.2))
    for (p, c, n, col) in [(L_SH, L_EL, "L upper arm", "#5F6368"), (R_KN, R_AN, "R shin", "#B0B3B8")]:
        ax.plot(t, np.linalg.norm(s["raw"][:, c] - s["raw"][:, p], axis=-1), color=col, label=n)
    ax.set_title("Raw bone length over time"); ax.set_xlabel("Time (s)"); ax.set_ylabel("Length (m)")
    ax.legend(frameon=False); fig.tight_layout(); fig.savefig(f"{out}/p_bone.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 3.2))
    ax.plot(t, s["raw"][:, L_FT, 1], color="#5F6368", label="L foot")
    ax.plot(t, s["raw"][:, R_FT, 1], color="#B0B3B8", label="R foot")
    ax.axhline(0, color="k", lw=.8, ls="--")
    ax.set_title("Raw foot height (hip-centered, no ground)"); ax.set_xlabel("Time (s)"); ax.set_ylabel("y (m)")
    ax.legend(frameon=False); fig.tight_layout(); fig.savefig(f"{out}/p_ground.png"); plt.close(fig)

    # ---------------- Result figures
    acc = np.linalg.norm(np.diff(s["raw"], 2, axis=0), axis=-1)
    f = int(np.nanargmax(np.nanmax(acc, axis=1))) + 1
    if np.isnan(s["raw"][f]).any():
        f = int(np.where(~missing)[0][0])
    fig = plt.figure(figsize=(11, 5.2))
    for i, key in enumerate(["raw", "provided", "final"]):
        skel(fig.add_subplot(1, 3, i + 1, projection="3d"), s[key][f], STYLE[key][0],
             STYLE[key][1], ground=key != "raw")
    fig.suptitle(f"Frame {f} (largest raw jump)", fontsize=12)
    fig.subplots_adjust(left=0, right=1, bottom=0, top=.9, wspace=0); fig.savefig(f"{out}/r_skeleton.png"); plt.close(fig)

    fig, axs = plt.subplots(2, 1, figsize=(7, 4.2), sharex=True)
    for k, ax in zip([0, 1], axs):
        for key in ["provided", "final"]:
            series(ax, t, s, key, R_WRIST, k)
        ax.set_ylabel(f"{'XY'[k]} (m)")
    axs[0].set_title("Right-wrist position"); axs[0].legend(frameon=False, ncol=2, fontsize=10)
    axs[-1].set_xlabel("Time (s)"); fig.tight_layout(); fig.savefig(f"{out}/r_trajectory.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 3.2))
    for key in ["provided", "final"]:
        series(ax, t, s, key, None, length=(L_SH, L_EL))
    ax.set_title("Left upper-arm length"); ax.set_xlabel("Time (s)"); ax.set_ylabel("Length (m)")
    ax.legend(frameon=False); fig.tight_layout(); fig.savefig(f"{out}/r_bone.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 3.2))
    for key in ["provided", "final"]:
        c, lab = STYLE[key]
        ax.plot(t, s[key][:, L_FT, 1], color=c, lw=2, label=f"{lab}")
    ax.axhline(0, color="k", lw=.8, ls="--")
    ax.set_title("Left foot height above ground"); ax.set_xlabel("Time (s)"); ax.set_ylabel("y (m)")
    ax.legend(frameon=False); fig.tight_layout(); fig.savefig(f"{out}/r_ground.png"); plt.close(fig)

    # ---------------- Metrics
    m = {"frames": T, "fps": fps, "missing_frames": int(missing.sum()),
         "low_vis_ratio_pct": round(float(np.mean(vis[~missing] < .5) * 100), 2), "worst_frame": f}
    for key in s:
        m[key] = {"jitter_m_s2": round(jitter(s[key], fps), 3),
                  "bone_cv_pct": round(bone_cv(s[key]), 2),
                  "nan_frames": int(np.isnan(s[key][:, 0, 0]).sum())}
    m["clamped_pct_provided"] = round(clamped_ratio(s["raw"]), 2)
    m["clamped_pct_final"] = round(clamped_ratio(s["bone"]), 2)
    json.dump(m, open(f"{out}/metrics.json", "w"), indent=2)
    print(json.dumps(m, indent=2))

    # ---------------- GIF
    step = max(1, T // 240)
    fig = plt.figure(figsize=(10, 3.8))
    axs = [fig.add_subplot(1, 3, i + 1, projection="3d") for i in range(3)]
    def upd(i):
        for ax, key in zip(axs, ["raw", "provided", "final"]):
            ax.cla(); skel(ax, s[key][i], STYLE[key][0], STYLE[key][1], ground=key != "raw")
    FuncAnimation(fig, upd, frames=range(0, T, step)).save(
        f"{out}/compare.gif", writer=PillowWriter(fps=min(20, fps / step)))
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    main(ap.parse_args().name)
