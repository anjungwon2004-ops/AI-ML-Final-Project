"""
[Step 4] Train and validate one experiment setting.

Validation = Leave-One-Video-Out (LOVO) over the TRAINING videos, repeated with 3 seeds:
  every training video is held out once, the model is trained on the other videos
  (fixed number of epochs, no early stopping on the held-out video) and predicts the held-out video.
  -> per-video accuracy shows WHICH kind of video fails (diagnosis), without touching the test set.
Final fit = the same setting trained on ALL training videos with 3 seeds -> checkpoints used by p4 / p5.

Examples
  python scripts/p3_experiment.py --name E0_baseline --model mlp --feat raw          # course baseline
  python scripts/p3_experiment.py --name E2_norm     --model mlp --feat norm_rot
Outputs
  results/experiments/<name>.json       config, LOVO metrics, per-video accuracy, predictions
  checkpoints/<name>_seed<k>.pth        final-fit weights (+ feature mean/std)
"""
import argparse, json, time
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from common import DATA, RESULTS, CKPT, make_features, augment, build_model, labels


def train(a, Xw, y, seed, n_cls, Xval=None):
    rng = np.random.default_rng(seed); torch.manual_seed(seed)
    F0 = make_features(Xw, a.feat)
    mu, sd = F0.mean((0, 1)), F0.std((0, 1)) + 1e-6
    model = build_model(a.model, F0.shape[1], F0.shape[2], n_cls)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr, weight_decay=a.wd)
    w = None
    if a.balance:
        cnt = np.bincount(y, minlength=n_cls)
        w = torch.tensor(cnt.sum() / (n_cls * np.maximum(cnt, 1)), dtype=torch.float32)
    crit = nn.CrossEntropyLoss(weight=w); yt = torch.tensor(y)
    for ep in range(a.epochs):
        Xe = augment(Xw, rng, rot_deg=a.rot) if a.aug else Xw
        F = torch.tensor((make_features(Xe, a.feat) - mu) / sd) if a.aug or ep == 0 else F
        model.train(); perm = torch.randperm(len(F)); correct = 0
        for i in range(0, len(F), a.bs):
            idx = perm[i:i + a.bs]
            opt.zero_grad(); out = model(F[idx]); loss = crit(out, yt[idx]); loss.backward(); opt.step()
            correct += (out.argmax(1) == yt[idx]).sum().item()
    model.eval()
    res = {"model": model, "mu": mu, "sd": sd, "train_acc": correct / len(F), "T": F0.shape[1], "F": F0.shape[2]}
    if Xval is not None:
        with torch.no_grad():
            P = torch.softmax(model(torch.tensor((make_features(Xval, a.feat) - mu) / sd)), 1).numpy()
        res["P"] = P
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--model", default="mlp", choices=["mlp", "cnn", "gru"])
    ap.add_argument("--feat", default="raw")
    ap.add_argument("--aug", action="store_true")
    ap.add_argument("--rot", type=float, default=40, help="max random rotation (deg) about the vertical axis")
    ap.add_argument("--balance", action="store_true")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=0.0)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--seq", type=int, default=30, help="window length (frames); 30 = course default")
    a = ap.parse_args()
    CKPT.mkdir(exist_ok=True); (RESULTS / "experiments").mkdir(parents=True, exist_ok=True)
    d = np.load(DATA / "dataset" / ("windows.npz" if a.seq == 30 else f"windows_seq{a.seq}.npz"))
    X, y, vid, names = d["X"], d["y"], d["video"], d["names"].tolist()
    n_cls = len(labels()); t0 = time.time()

    # ---- LOVO validation, repeated for every seed
    per_seed = []; per_video = {n: [] for n in names}; tr_acc = []
    for s in a.seeds:
        pred = np.zeros(len(y), int); conf = np.zeros(len(y))
        for v in np.unique(vid):
            m = vid == v
            r = train(a, X[~m], y[~m], s, n_cls, X[m])
            pred[m] = r["P"].argmax(1); conf[m] = r["P"].max(1); tr_acc.append(r["train_acc"])
            per_video[names[v]].append(float((pred[m] == y[m]).mean()))
        per_seed.append({"window_acc": float((pred == y).mean()), "macro_f1": float(f1_score(y, pred, average="macro")),
                         "video_acc": float(np.mean([per_video[names[v]][-1] for v in np.unique(vid)])),
                         "y_pred": pred.tolist(), "conf": conf.round(3).tolist()})
    agg = lambda k: (float(np.mean([p[k] for p in per_seed])), float(np.std([p[k] for p in per_seed])))
    (acc, acc_sd), (f1, f1_sd), (vacc, vacc_sd) = agg("window_acc"), agg("macro_f1"), agg("video_acc")
    per_video = {k: float(np.mean(v)) for k, v in per_video.items()}

    # ---- final fit on all training videos (3 seeds)
    for s in a.seeds:
        r = train(a, X, y, s, n_cls)
        torch.save({"state": r["model"].state_dict(), "mu": r["mu"], "sd": r["sd"], "model": a.model,
                    "feat": a.feat, "seq": a.seq, "T": r["T"], "F": r["F"], "n_cls": n_cls}, CKPT / f"{a.name}_seed{s}.pth")

    res = {"config": vars(a), "lovo_window_acc": acc, "lovo_window_acc_std": acc_sd, "lovo_macro_f1": f1,
           "lovo_macro_f1_std": f1_sd, "lovo_video_mean_acc": vacc, "lovo_video_mean_acc_std": vacc_sd,
           "worst_video_acc": float(min(per_video.values())),
           "train_acc_mean": float(np.mean(tr_acc)), "per_video_acc": per_video, "per_seed": per_seed,
           "y_true": y.tolist(), "y_pred": per_seed[0]["y_pred"], "conf": per_seed[0]["conf"],
           "video": vid.tolist(), "video_names": names, "seconds": round(time.time() - t0, 1)}
    json.dump(res, open(RESULTS / "experiments" / f"{a.name}.json", "w"))
    print(f"{a.name}: LOVO window acc {acc:.3f}±{acc_sd:.3f} | macro-F1 {f1:.3f}±{f1_sd:.3f} | "
          f"per-video acc {vacc:.3f}±{vacc_sd:.3f} | worst video {min(per_video.values()):.2f} "
          f"| train acc {np.mean(tr_acc):.3f} | {res['seconds']}s")
    worst = sorted(per_video.items(), key=lambda kv: kv[1])[:5]
    print("  worst videos:", ", ".join(f"{k} {v:.2f}" for k, v in worst))


if __name__ == "__main__":
    main()
