"""
[Step 1] Extract MediaPipe 3D keypoints for every video, keeping the class folder structure.

  data/raw_videos/<class>/*.mp4   -> data/raw_keypoints/<class>/*.npz    (train / validation)
  data/test_videos/<class>/*.mp4  -> data/test_keypoints/<class>/*.npz   (test, never used in training)
  data/demo_video/*.mp4           -> data/demo_keypoints/*.npz

Same extraction as p1_create_raw_keypoints.py (world landmarks, y flipped), plus
  * every video resampled to TARGET_FPS so a 30-frame window always covers ~1 s
  * large phone frames resized to max 1280 px (speed only; landmarks are in metres)

Usage:  python scripts/p1_batch_extract.py [--complexity 1]
"""
import argparse, csv
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import mediapipe as mp

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
JOBS = [("raw_videos", "raw_keypoints"), ("test_videos", "test_keypoints"), ("demo_video", "demo_keypoints")]
VIDEO_EXT = {".mp4", ".mov", ".avi", ".mkv", ".m4v"}


def extract(video, out_npz, complexity, target_fps):
    pose = mp.solutions.pose.Pose(static_image_mode=False, model_complexity=complexity,
                                  smooth_landmarks=True, min_detection_confidence=0.5,
                                  min_tracking_confidence=0.5)
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, round(fps / target_fps))
    rows, i, f = [], 0, 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i % step == 0:
            h, w = frame.shape[:2]
            if max(h, w) > 1280:
                s = 1280 / max(h, w)
                frame = cv2.resize(frame, (int(w * s), int(h * s)))
            res = pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            if res.pose_world_landmarks:
                for j, lm in enumerate(res.pose_world_landmarks.landmark):
                    rows.append([f, j, lm.x, -lm.y, lm.z, lm.visibility])
            f += 1
        i += 1
    cap.release(); pose.close()
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    arr = np.array(rows, dtype=float) if rows else np.zeros((0, 6))
    np.savez(out_npz, data=arr, fps=fps / step, src_fps=fps)
    detected = len(set(arr[:, 0].astype(int))) if len(arr) else 0
    low_vis = float(np.mean(arr[:, 5] < 0.5)) if len(arr) else 1.0
    return f, detected, fps / step, low_vis


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--complexity", type=int, default=1)
    ap.add_argument("--fps", type=float, default=30.0)
    a = ap.parse_args()
    meta = []
    for src, dst in JOBS:
        for v in sorted((DATA / src).rglob("*")):
            if v.suffix.lower() not in VIDEO_EXT:
                continue
            rel = v.relative_to(DATA / src)
            out = (DATA / dst / rel).with_suffix(".npz")
            if out.exists():
                print("skip", out.relative_to(ROOT)); continue
            n, det, fps, lv = extract(v, out, a.complexity, a.fps)
            cls = rel.parts[0] if len(rel.parts) > 1 else "-"
            meta.append([dst, cls, out.stem, n, det, round(fps, 1), round(lv, 3)])
            print(f"{dst}/{rel}: {det}/{n} frames detected @ {fps:.0f} fps")
    if meta:
        p = DATA / "keypoint_meta.csv"
        new = not p.exists()
        with open(p, "a", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            if new:
                w.writerow(["split", "class", "video", "frames", "detected", "fps", "low_vis_ratio"])
            w.writerows(meta)


if __name__ == "__main__":
    main()
