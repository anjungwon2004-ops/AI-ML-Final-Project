"""
[Step 6] Demo video on UNSEEN test data (no raw video needed: the repo keeps keypoints only).

For each test clip (data/processed/test/<class>/*.npy) the final model predicts every frame
from the 30-frame window that ends at that frame. The video shows
  * the 3D skeleton (front view) of the unseen clip
  * predicted label (large) and the true label of the clip
  * confidence bars for every class
  * a red frame + "WRONG" whenever the prediction differs from the true label
  * a timeline strip (green = correct, red = wrong)

Usage:  python scripts/p5_demo_video.py --name E3_final --seed 0 [--clips 2] [--out results/demo.mp4]
"""
import argparse, subprocess, shutil
from pathlib import Path
import numpy as np
import cv2
import torch
from common import ROOT, DATA, RESULTS, CKPT, labels, make_features, build_model, BONES, SEQ_LENGTH

W, H = 1280, 720
COLORS = [(66, 133, 244), (52, 168, 83), (251, 188, 5), (234, 67, 53), (171, 71, 188), (0, 172, 193)]


def load_model(name, seed):
    ck = torch.load(CKPT / f"{name}_seed{seed}.pth", weights_only=False)
    m = build_model(ck["model"], ck["T"], ck["F"], ck["n_cls"]); m.load_state_dict(ck["state"]); m.eval()
    return m, ck


def frame_probs(m, ck, motion):
    """probability for every frame t using window [t-29, t] (first 29 frames use the first window)."""
    T, L = len(motion), ck.get("seq", SEQ_LENGTH)
    starts = np.clip(np.arange(T) - L + 1, 0, max(0, T - L))
    W_ = np.stack([motion[s:s + L] for s in starts]).astype(np.float32)
    F = (make_features(W_, ck["feat"]) - ck["mu"]) / ck["sd"]
    with torch.no_grad():
        return torch.softmax(m(torch.tensor(F, dtype=torch.float32)), 1).numpy()


YAW, PITCH = np.deg2rad(40), np.deg2rad(12)


def project(p, cx, cy, scale):
    """3/4 view (40 deg yaw, 12 deg pitch) so that both upright and horizontal poses are readable"""
    x = p[0] * np.cos(YAW) + p[2] * np.sin(YAW)
    z = -p[0] * np.sin(YAW) + p[2] * np.cos(YAW)
    y = p[1] * np.cos(PITCH) - z * np.sin(PITCH)
    return int(cx + x * scale), int(cy - y * scale)


def draw(frame_pose, probs, names, true_k, t, T, clip_name, hist, global_t, total):
    img = np.full((H, W, 3), 250, np.uint8)
    pred = int(probs.argmax()); wrong = pred != true_k
    # skeleton panel
    px0, py0, pw, ph = 40, 90, 640, 560
    cv2.rectangle(img, (px0, py0), (px0 + pw, py0 + ph), (255, 255, 255), -1)
    cv2.line(img, (px0 + 40, py0 + ph - 60), (px0 + pw - 40, py0 + ph - 60), (190, 190, 190), 2)
    pose = frame_pose.copy(); pose[:, [0, 2]] -= (pose[23, [0, 2]] + pose[24, [0, 2]]) / 2
    sc, cx, cy = 230, px0 + pw // 2, py0 + ph - 60
    col = (40, 40, 220) if wrong else (70, 70, 70)
    for a, b in BONES:
        cv2.line(img, project(pose[a], cx, cy, sc), project(pose[b], cx, cy, sc), col, 6, cv2.LINE_AA)
    head = project(pose[0], cx, cy, sc); cv2.circle(img, head, 16, col, -1, cv2.LINE_AA)
    if wrong:
        cv2.rectangle(img, (px0, py0), (px0 + pw, py0 + ph), (40, 40, 220), 8)
    # header
    cv2.putText(img, "Home-Workout Action Classifier  |  unseen test clip", (40, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (60, 60, 60), 2, cv2.LINE_AA)
    cv2.putText(img, clip_name, (px0 + 15, py0 + 35), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (120, 120, 120), 2, cv2.LINE_AA)
    # right panel
    x0 = 720
    cv2.putText(img, "PREDICTION", (x0, 130), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (120, 120, 120), 2, cv2.LINE_AA)
    cv2.putText(img, names[pred], (x0, 200), cv2.FONT_HERSHEY_SIMPLEX, 2.0, COLORS[pred][::-1], 5, cv2.LINE_AA)
    cv2.putText(img, f"true label: {names[true_k]}", (x0, 245), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (90, 90, 90), 2, cv2.LINE_AA)
    if wrong:
        cv2.putText(img, "WRONG", (x0 + 330, 245), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (40, 40, 220), 3, cv2.LINE_AA)
    cv2.putText(img, "CONFIDENCE", (x0, 310), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (120, 120, 120), 2, cv2.LINE_AA)
    for k, n in enumerate(names):
        y = 345 + k * 62
        cv2.putText(img, n, (x0, y + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (60, 60, 60), 2, cv2.LINE_AA)
        bx = x0 + 170
        cv2.rectangle(img, (bx, y), (bx + 260, y + 30), (225, 225, 225), -1)
        cv2.rectangle(img, (bx, y), (bx + int(260 * probs[k]), y + 30), COLORS[k][::-1], -1)
        cv2.putText(img, f"{probs[k]*100:3.0f}%", (bx + 270, y + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (60, 60, 60), 2, cv2.LINE_AA)
    # timeline of this clip
    ty = 640
    cv2.putText(img, "clip timeline", (x0, ty - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (120, 120, 120), 1, cv2.LINE_AA)
    for i, ok in enumerate(hist):
        xa = x0 + int(480 * i / T); xb = x0 + int(480 * (i + 1) / T) + 1
        cv2.rectangle(img, (xa, ty), (xb, ty + 18), (80, 170, 80) if ok else (60, 60, 220), -1)
    cv2.rectangle(img, (x0, ty), (x0 + 480, ty + 18), (160, 160, 160), 1)
    # global progress
    cv2.rectangle(img, (0, H - 6), (int(W * global_t / total), H), (150, 150, 150), -1)
    return img


def title_card(names, seconds, fps):
    img = np.full((H, W, 3), 250, np.uint8)
    cv2.putText(img, "Home-Workout Action Classifier - Demo", (160, 260), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (60, 60, 60), 3, cv2.LINE_AA)
    cv2.putText(img, "Classes: " + " / ".join(names), (160, 330), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (90, 90, 90), 2, cv2.LINE_AA)
    cv2.putText(img, "Input: 3D pose of test clips never used for training or validation", (160, 390), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (120, 120, 120), 2, cv2.LINE_AA)
    return [img] * int(seconds * fps)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True); ap.add_argument("--seed", default="0")
    ap.add_argument("--clips", type=int, default=2, help="test clips per class")
    ap.add_argument("--max_sec", type=float, default=12, help="max seconds per clip")
    ap.add_argument("--fps", type=float, default=30)
    ap.add_argument("--out", default=str(RESULTS / "demo.mp4"))
    a = ap.parse_args()
    lab = labels(); names = [k for k, _ in sorted(lab.items(), key=lambda kv: kv[1])]
    m, ck = load_model(a.name, a.seed)
    clips = []
    for c in names:
        fs = sorted((DATA / "processed" / "test" / c).glob("*.npy"))[: a.clips]
        clips += [(c, f) for f in fs]
    seqs = []
    for c, f in clips:
        mo = np.load(f)[: int(a.max_sec * a.fps)]
        seqs.append((c, f, mo, frame_probs(m, ck, mo)))
    total = sum(len(s[2]) for s in seqs)
    tmp = Path(a.out).with_suffix(".tmp.mp4")
    vw = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"mp4v"), a.fps, (W, H))
    for img in title_card(names, 3, a.fps):
        vw.write(img)
    g = 0; stats = []
    for c, f, mo, P in seqs:
        k = lab[c]; hist = []
        for t in range(len(mo)):
            hist.append(P[t].argmax() == k)
            vw.write(draw(mo[t], P[t], names, k, t, len(mo), f"{c}/{f.stem}", hist, g, total)); g += 1
        stats.append((f"{c}/{f.stem}", np.mean(hist)))
    vw.release()
    if shutil.which("ffmpeg"):
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(tmp), "-c:v", "libx264", "-preset", "veryfast",
                        "-crf", "23", "-pix_fmt", "yuv420p", a.out], check=True); tmp.unlink()
    else:
        tmp.rename(a.out)
    print(f"demo saved: {a.out}  ({(total + 3 * a.fps) / a.fps:.0f} s)")
    for n, acc in stats:
        print(f"  {n:40s} frame accuracy {acc:.2f}")


if __name__ == "__main__":
    main()
