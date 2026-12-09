"""
[Step 2] Post-process every keypoint file (Assignment 3 pipeline) -> (T,33,3) .npy

  1. gap filling   : undetected frames / visibility < 0.5 joints / velocity spikes -> linear interpolation
  2. smoothing     : Butterworth low-pass, 4th order, 6 Hz, zero-phase
  3. height corr.  : provided method (p1_2_post_processing.create_height_corrected_target)

  data/raw_keypoints/<class>/*.npz  -> data/processed/train/<class>/*.npy
  data/test_keypoints/<class>/*.npz -> data/processed/test/<class>/*.npy
  data/demo_keypoints/*.npz         -> data/processed/demo/*.npy

Usage:  python scripts/p1_2_batch_postprocess.py [--no-smooth]
"""
import argparse
from pathlib import Path
import numpy as np
from scipy.signal import butter, filtfilt
from common import ROOT, DATA, load_raw_npz

JOBS = [("raw_keypoints", "train"), ("test_keypoints", "test"), ("demo_keypoints", "demo")]


def create_height_corrected_target(raw_seq):          # provided method (unchanged)
    seq = raw_seq.copy()
    foot_y = np.minimum(seq[:, 31, 1], seq[:, 32, 1])
    seq[:, :, 1] -= foot_y[:, None]
    seq[:, :, 1] = np.maximum(seq[:, :, 1], 0)
    return seq


def fill_gaps(xyz, vis, vis_th=0.5, z_th=5.0):
    out = xyz.copy()
    out[vis < vis_th] = np.nan
    vel = np.linalg.norm(np.diff(out, axis=0), axis=-1)
    med = np.nanmedian(vel, axis=0); mad = np.nanmedian(np.abs(vel - med), axis=0) + 1e-9
    out[1:][(vel - med) / (1.4826 * mad) > z_th] = np.nan
    t = np.arange(len(out))
    for j in range(33):
        for c in range(3):
            ok = ~np.isnan(out[:, j, c])
            if ok.sum() >= 2:
                out[:, j, c] = np.interp(t, t[ok], out[ok, j, c])
            else:   # joint (almost) never visible -> fall back to raw values, then interpolate
                raw = xyz[:, j, c]; okr = ~np.isnan(raw)
                out[:, j, c] = np.interp(t, t[okr], raw[okr]) if okr.sum() >= 2 else 0.0
    return out


def smooth(x, fps, cutoff=6.0):
    if len(x) < 16:
        return x
    b, a = butter(4, min(cutoff / (fps / 2), 0.99), btype="low")
    return filtfilt(b, a, x, axis=0)


def process(npz, do_smooth=True):
    xyz, vis = load_raw_npz(npz)
    det = ~np.isnan(xyz[:, 0, 0])
    if det.sum() < 2:
        return None
    xyz, vis = xyz[det.argmax(): len(det) - det[::-1].argmax()], vis[det.argmax(): len(det) - det[::-1].argmax()]
    fps = float(np.load(npz).get("fps", 30.0)) if "fps" in np.load(npz).files else 30.0
    x = fill_gaps(xyz, vis)
    if do_smooth:
        x = smooth(x, fps)
    return create_height_corrected_target(x).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-smooth", action="store_true")
    a = ap.parse_args()
    for src, dst in JOBS:
        for f in sorted((DATA / src).rglob("*.npz")):
            rel = f.relative_to(DATA / src)
            out = (DATA / "processed" / dst / rel).with_suffix(".npy")
            m = process(f, not a.no_smooth)
            if m is None:
                print("no person detected:", rel); continue
            out.parent.mkdir(parents=True, exist_ok=True)
            np.save(out, m)
            print(f"{dst}/{rel.with_suffix('.npy')}: {m.shape}")


if __name__ == "__main__":
    main()
