"""
[Step 3] Post-processing
  (A) 수업 제공 방법: Height correction  (scripts/p1_2_post_processing.py)
      - 매 프레임 양 발끝(31, 32) 중 낮은 쪽의 y를 지면(0)으로 맞추고, 지면 아래 값은 0으로 clamp
  (B) Bonus: 데이터 품질 개선
      1. Gap filling & outlier removal  : 검출 실패 프레임 / 저신뢰 관절 / 순간적으로 튀는 값 → 선형 보간
      2. Butterworth low-pass (zero-phase) : 고주파 떨림(jitter) 제거
      3. Bone-length constraint           : 뼈 길이를 시퀀스 중앙값으로 고정
      → 마지막에 (A)의 height correction 적용

위치: final_project/assignment3/a2_postprocess.py
사용법:
    python assignment3/a2_postprocess.py --name <키포인트 파일 이름> --fps 30
결과:
    data/processed/<name>_steps.npz          단계별 결과 (raw / provided / clean / smooth / bone / final)
    data/processed/<name>_target.csv         (A)만 적용 — Unity용
    data/processed/<name>_final.csv          (A)+(B) 적용 — Unity용
"""
import os, sys, argparse
import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
RAW_DIR = os.path.join(ROOT, "data", "raw_keypoints")
OUT_DIR = os.path.join(ROOT, "data", "processed")

# 몸통/팔/다리 뼈 (부모 → 자식). 어깨·골반 중심에서 바깥쪽 순서
CHAIN = [(11, 13), (13, 15), (12, 14), (14, 16),
         (23, 25), (25, 27), (27, 29), (29, 31),
         (24, 26), (26, 28), (28, 30), (30, 32),
         (15, 17), (15, 19), (15, 21), (16, 18), (16, 20), (16, 22)]  # 손
BONES = [(11, 12), (11, 23), (12, 24), (23, 24)] + CHAIN


# ---------------------------------------------------------------- load
def load_raw(npz_path):
    """수업 npz → (T,33,3) xyz, (T,33) visibility.
    검출 실패로 빠진 프레임은 NaN으로 채워 시간축을 유지한다."""
    data = np.load(npz_path, allow_pickle=True)["data"].astype(float)
    df = pd.DataFrame(data, columns=["frame", "landmark", "x", "y", "z", "visibility"])
    T = int(df.frame.max()) + 1
    xyz = np.full((T, 33, 3), np.nan)
    vis = np.zeros((T, 33))
    f, l = df.frame.astype(int).values, df.landmark.astype(int).values
    xyz[f, l] = df[["x", "y", "z"]].values
    vis[f, l] = df.visibility.values
    return xyz, vis


# ---------------------------------------------------------------- (A) provided
def create_height_corrected_target(raw_seq):
    """p1_2_post_processing.py 원본 그대로."""
    seq = raw_seq.copy()
    LEFT_FOOT, RIGHT_FOOT = 31, 32
    foot_y = np.minimum(seq[:, LEFT_FOOT, 1], seq[:, RIGHT_FOOT, 1])
    seq[:, :, 1] -= foot_y[:, None]
    seq[:, :, 1] = np.maximum(seq[:, :, 1], 0)
    return seq


# ---------------------------------------------------------------- (B) bonus
def interpolate_nan(xyz):
    out = xyz.copy()
    t = np.arange(len(out))
    for j in range(out.shape[1]):
        for c in range(3):
            y = out[:, j, c]
            ok = ~np.isnan(y)
            if 2 <= ok.sum() < len(y):
                out[:, j, c] = np.interp(t, t[ok], y[ok])
    return out


def clean(xyz, vis, vis_th=0.5, z_th=5.0):
    """저신뢰 관절 + 속도 이상치(robust z-score) 제거 후 보간."""
    out = xyz.copy()
    out[vis < vis_th] = np.nan
    vel = np.linalg.norm(np.diff(out, axis=0), axis=-1)
    med = np.nanmedian(vel, axis=0)
    mad = np.nanmedian(np.abs(vel - med), axis=0) + 1e-9
    out[1:][(vel - med) / (1.4826 * mad) > z_th] = np.nan
    return interpolate_nan(out)


def butterworth(xyz, fps, cutoff=6.0, order=4):
    b, a = butter(order, cutoff / (fps / 2), btype="low")
    return filtfilt(b, a, xyz, axis=0, padlen=min(15, len(xyz) - 1))


def fix_bone_lengths(xyz):
    def desc(j):
        kids = [c for p, c in CHAIN if p == j]
        return kids + [d for k in kids for d in desc(k)]
    out = xyz.copy()
    for p, c in CHAIN:
        target = np.nanmedian(np.linalg.norm(xyz[:, c] - xyz[:, p], axis=-1))
        d = out[:, c] - out[:, p]
        n = np.linalg.norm(d, axis=-1, keepdims=True) + 1e-9
        shift = out[:, p] + d / n * target - out[:, c]
        for j in [c] + desc(c):
            out[:, j] += shift
    return out


def run(raw, vis, fps, cutoff=6.0):
    s = {"raw": raw}
    s["provided"] = create_height_corrected_target(raw)
    s["clean"] = clean(raw, vis)
    s["smooth"] = butterworth(s["clean"], fps, cutoff)
    s["bone"] = fix_bone_lengths(s["smooth"])
    s["final"] = create_height_corrected_target(s["bone"])
    return s


def export_unity_csv(motion, path):
    """p1_2_post_processing.export_unity_csv 와 같은 형식 (NaN 프레임은 제외)."""
    T = len(motion)
    rows = [[t, j, *motion[t, j], 1.0] for t in range(T) for j in range(33)
            if not np.isnan(motion[t, j]).any()]
    pd.DataFrame(rows, columns=["frame", "landmark", "x", "y", "z", "visibility"]) \
      .to_csv(path, index=False, encoding="utf-8")
    print("Unity CSV saved:", path)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True, help="data/raw_keypoints/<name>.npz")
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--cutoff", type=float, default=6.0)
    a = ap.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)

    raw, vis = load_raw(os.path.join(RAW_DIR, f"{a.name}.npz"))
    steps = run(raw, vis, a.fps, a.cutoff)
    np.savez(os.path.join(OUT_DIR, f"{a.name}_steps.npz"), fps=a.fps, vis=vis, **steps)
    export_unity_csv(steps["provided"], os.path.join(OUT_DIR, f"{a.name}_target.csv"))
    export_unity_csv(steps["final"], os.path.join(OUT_DIR, f"{a.name}_final.csv"))
    print(f"{len(raw)} frames, missing {np.isnan(raw[:, 0, 0]).sum()} frames")
