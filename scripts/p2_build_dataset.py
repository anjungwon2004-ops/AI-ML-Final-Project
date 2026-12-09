"""
[Step 3] Cut post-processed motion into 30-frame windows (stride 15) and keep the video id
of every window, so train / validation can be split BY VIDEO (never by window).

  data/processed/train/<class>/*.npy -> data/dataset/windows.npz      (X:(N,30,33,3), y, video)
  data/processed/test/<class>/*.npy  -> data/dataset/test_windows.npz
  labels -> data/dataset/labels.json   (folder name -> id)

Usage:  python scripts/p2_build_dataset.py [--seq 30] [--stride 15]
        (--seq 60 writes windows_seq60.npz / test_windows_seq60.npz)
"""
import argparse, json
import numpy as np
from common import DATA, windows


def collect(split, labels, seq, stride):
    X, y, vid, names = [], [], [], []
    for cls, k in labels.items():
        for f in sorted((DATA / "processed" / split / cls).glob("*.npy")):
            w, _ = windows(np.load(f), seq, stride)
            if len(w) == 0:
                print("  too short:", f.name); continue
            names.append(f"{cls}/{f.stem}")
            X.append(w); y += [k] * len(w); vid += [len(names) - 1] * len(w)
    return np.concatenate(X), np.array(y), np.array(vid), names


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--seq", type=int, default=30); ap.add_argument("--stride", type=int, default=15)
    a = ap.parse_args(); suf = "" if a.seq == 30 else f"_seq{a.seq}"
    out = DATA / "dataset"; out.mkdir(parents=True, exist_ok=True)
    classes = sorted(p.name for p in (DATA / "processed" / "train").iterdir() if p.is_dir())
    labels = {c: i for i, c in enumerate(classes)}
    json.dump(labels, open(out / "labels.json", "w", encoding="utf-8"), indent=2, ensure_ascii=False)

    for split, fn in [("train", f"windows{suf}.npz"), ("test", f"test_windows{suf}.npz")]:
        if not (DATA / "processed" / split).exists():
            continue
        X, y, vid, names = collect(split, labels, a.seq, a.stride)
        np.savez_compressed(out / fn, X=X, y=y, video=vid, names=np.array(names))
        print(f"\n[{split}] windows {X.shape}, videos {len(names)}")
        for c, k in labels.items():
            print(f"  {c:12s} videos {sum(n.startswith(c + '/') for n in names):2d}  windows {(y == k).sum():4d}")


if __name__ == "__main__":
    main()
