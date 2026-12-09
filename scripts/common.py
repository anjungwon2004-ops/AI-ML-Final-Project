"""Shared paths, keypoint loading, feature extraction and models."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RESULTS = ROOT / "results"
CKPT = ROOT / "checkpoints"
SEQ_LENGTH, STRIDE = 30, 15

# MediaPipe BlazePose indices
L_SH, R_SH, L_HIP, R_HIP = 11, 12, 23, 24
LR_PAIRS = [(1, 4), (2, 5), (3, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16),
            (17, 18), (19, 20), (21, 22), (23, 24), (25, 26), (27, 28), (29, 30), (31, 32)]
MIRROR = np.arange(33)
for a, b in LR_PAIRS:
    MIRROR[a], MIRROR[b] = b, a
# joint angles (a, vertex, b)
ANGLES = [(11, 13, 15), (12, 14, 16),      # elbows
          (13, 11, 23), (14, 12, 24),      # shoulders
          (11, 23, 25), (12, 24, 26),      # hips
          (23, 25, 27), (24, 26, 28)]      # knees
BONES = [(11, 12), (11, 23), (12, 24), (23, 24), (11, 13), (13, 15), (12, 14), (14, 16),
         (23, 25), (25, 27), (24, 26), (26, 28), (27, 31), (28, 32)]


# ---------------------------------------------------------------- loading
def load_raw_npz(path):
    """Course npz (frame, landmark, x, y, z, visibility) -> xyz (T,33,3) with NaN for
    missing frames, vis (T,33)."""
    data = np.load(path, allow_pickle=True)["data"].astype(float)
    if len(data) == 0:
        return np.zeros((0, 33, 3)), np.zeros((0, 33))
    df = pd.DataFrame(data, columns=["frame", "landmark", "x", "y", "z", "visibility"])
    T = int(df.frame.max()) + 1
    xyz = np.full((T, 33, 3), np.nan); vis = np.zeros((T, 33))
    f, l = df.frame.astype(int).values, df.landmark.astype(int).values
    xyz[f, l] = df[["x", "y", "z"]].values; vis[f, l] = df.visibility.values
    return xyz, vis


def load_motion(path):
    path = Path(path)
    if path.suffix == ".npy":
        return np.load(path)
    xyz, _ = load_raw_npz(path)
    return xyz[~np.isnan(xyz[:, 0, 0])]  # course behaviour: detected frames only


def windows(motion, seq=SEQ_LENGTH, stride=STRIDE):
    """(T,33,3) -> (N,seq,33,3), start indices"""
    starts = list(range(0, len(motion) - seq + 1, stride))
    if not starts:
        return np.zeros((0, seq, 33, 3), np.float32), []
    return np.stack([motion[s:s + seq] for s in starts]).astype(np.float32), starts


def labels():
    return json.load(open(DATA / "dataset" / "labels.json", encoding="utf-8"))


# ---------------------------------------------------------------- features
def normalize(w):
    """Body-centric: origin = hip midpoint of each frame, scale = mean torso length,
    rotate about vertical axis so that the hips face the camera (x axis = right->left hip)."""
    w = w.copy()
    hip = (w[:, :, L_HIP] + w[:, :, R_HIP]) / 2
    w -= hip[:, :, None]
    sh = (w[:, :, L_SH] + w[:, :, R_SH]) / 2
    torso = np.linalg.norm(sh, axis=-1).mean(axis=1)  # (N,)
    w /= (torso[:, None, None, None] + 1e-6)
    return w


def face_forward(w):
    """Rotate each window about the y axis so the mean hip line is along +x."""
    v = (w[:, :, L_HIP] - w[:, :, R_HIP]).mean(axis=1)  # (N,3)
    ang = np.arctan2(v[:, 2], v[:, 0])
    c, s = np.cos(-ang), np.sin(-ang)
    R = np.zeros((len(w), 3, 3)); R[:, 0, 0] = c; R[:, 0, 2] = -s; R[:, 1, 1] = 1; R[:, 2, 0] = s; R[:, 2, 2] = c
    return np.einsum("nij,ntkj->ntki", R, w)


def joint_angles(w):
    out = []
    for a, b, c in ANGLES:
        u, v = w[:, :, a] - w[:, :, b], w[:, :, c] - w[:, :, b]
        cos = (u * v).sum(-1) / (np.linalg.norm(u, axis=-1) * np.linalg.norm(v, axis=-1) + 1e-6)
        out.append(np.arccos(np.clip(cos, -1, 1)) / np.pi)
    return np.stack(out, -1)  # (N,T,8)


def make_features(w, mode):
    """w: (N,T,33,3) world keypoints -> (N,T,F)"""
    N, T = w.shape[:2]
    if mode == "raw":                       # course baseline input
        return w.reshape(N, T, 99)
    x = normalize(w)
    if "rot" in mode:
        x = face_forward(x)
    feats = [x.reshape(N, T, 99)]
    if "vel" in mode:
        v = np.diff(x, axis=1, prepend=x[:, :1])
        feats.append(v.reshape(N, T, 99) * 5)
    if "ang" in mode:
        feats.append(joint_angles(x))
    return np.concatenate(feats, -1).astype(np.float32)


# ---------------------------------------------------------------- augmentation
def augment(w, rng, rot_deg=40, mirror=True, scale=0.1):
    w = w.copy()
    for i in range(len(w)):
        a = np.deg2rad(rng.uniform(-rot_deg, rot_deg))
        c, s = np.cos(a), np.sin(a)
        R = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
        w[i] = w[i] @ R.T * (1 + rng.uniform(-scale, scale))
        if mirror and rng.random() < 0.5:
            w[i] = w[i][:, MIRROR] * np.array([-1, 1, 1])
    return w


# ---------------------------------------------------------------- models
class ActionMLP(nn.Module):
    """Course baseline (p3_train_mlp.py)."""
    def __init__(self, input_size=30 * 99, num_classes=2):
        super().__init__()
        self.network = nn.Sequential(
            nn.Flatten(), nn.Linear(input_size, 128), nn.ReLU(),
            nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, num_classes))

    def forward(self, x):
        return self.network(x)


class TemporalCNN(nn.Module):
    """1D convolution over time: sees local motion patterns regardless of where they occur."""
    def __init__(self, in_ch, num_classes, hidden=64, dropout=0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(in_ch, hidden, 5, padding=2), nn.BatchNorm1d(hidden), nn.ReLU(),
            nn.Conv1d(hidden, hidden, 5, padding=2), nn.BatchNorm1d(hidden), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Dropout(dropout),
            nn.Linear(hidden, num_classes))

    def forward(self, x):          # x: (N,T,F)
        return self.net(x.transpose(1, 2))


class GRUNet(nn.Module):
    def __init__(self, in_ch, num_classes, hidden=64, dropout=0.3):
        super().__init__()
        self.gru = nn.GRU(in_ch, hidden, batch_first=True, bidirectional=True)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(2 * hidden, num_classes))

    def forward(self, x):
        h, _ = self.gru(x)
        return self.head(h.mean(1))


def build_model(name, T, F, num_classes):
    if name == "mlp":
        return ActionMLP(T * F, num_classes)
    if name == "cnn":
        return TemporalCNN(F, num_classes)
    if name == "gru":
        return GRUNet(F, num_classes)
    raise ValueError(name)
