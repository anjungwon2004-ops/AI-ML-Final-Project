"""
[Step 5] Evaluate an experiment on the held-out TEST videos (never used for training/validation)
and draw the confusion matrices used in the report.

Usage:  python scripts/p4_evaluate.py --name E3_cnn
Outputs results/<name>/
  confusion_val.png      validation confusion matrix (summed over seeds)
  confusion_test.png     test confusion matrix (summed over seeds)
  test_report.txt        precision / recall / F1 per class
  test_windows.csv       every test window: video, start frame, true, predicted, confidence
  summary.json           window- and video-level test accuracy, mean ± std over seeds
"""
import argparse, json
import numpy as np
import pandas as pd
import torch
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, classification_report, f1_score
from common import DATA, RESULTS, CKPT, make_features, build_model, labels, STRIDE


def load(path):
    ck = torch.load(path, weights_only=False)
    m = build_model(ck["model"], ck["T"], ck["F"], ck["n_cls"]); m.load_state_dict(ck["state"]); m.eval()
    return m, ck


def predict(m, ck, X):
    F = (make_features(X, ck["feat"]) - ck["mu"]) / ck["sd"]
    with torch.no_grad():
        return torch.softmax(m(torch.tensor(F, dtype=torch.float32)), 1).numpy()


def plot_cm(cm, names, title, path):
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    ConfusionMatrixDisplay(cm, display_labels=names).plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(title); plt.xticks(rotation=20); fig.tight_layout(); fig.savefig(path, dpi=200); plt.close(fig)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--name", required=True)
    a = ap.parse_args()
    lab = labels(); names = [k for k, _ in sorted(lab.items(), key=lambda kv: kv[1])]
    exp = json.load(open(RESULTS / "experiments" / f"{a.name}.json"))
    out = RESULTS / a.name; out.mkdir(parents=True, exist_ok=True)

    yt = exp["y_true"] * len(exp["per_seed"]); yp = sum((p["y_pred"] for p in exp["per_seed"]), [])
    plot_cm(confusion_matrix(yt, yp, labels=range(len(names))), names, f"{a.name} – LOVO validation", out / "confusion_val.png")

    seq = exp["config"].get("seq", 30)
    d = np.load(DATA / "dataset" / ("test_windows.npz" if seq == 30 else f"test_windows_seq{seq}.npz"))
    X, y, vid, vnames = d["X"], d["y"], d["video"], d["names"]
    accs, vaccs, f1s, all_t, all_p, rows = [], [], [], [], [], []
    per_video = {str(n): [] for n in vnames}
    for s in [str(k) for k in exp["config"]["seeds"]]:
        m, ck = load(CKPT / f"{a.name}_seed{s}.pth")
        P = predict(m, ck, X); pred = P.argmax(1)
        accs.append(float((pred == y).mean())); f1s.append(float(f1_score(y, pred, average="macro")))
        vp = [np.bincount(pred[vid == v], minlength=len(names)).argmax() for v in np.unique(vid)]
        vt = [y[vid == v][0] for v in np.unique(vid)]
        vaccs.append(float(np.mean(np.array(vp) == np.array(vt))))
        all_t += y.tolist(); all_p += pred.tolist()
        for v in np.unique(vid):
            per_video[str(vnames[v])].append(float((pred[vid == v] == y[vid == v]).mean()))
        if s == "0":
            start = np.zeros(len(vid), int)
            for v in np.unique(vid):
                start[vid == v] = np.arange((vid == v).sum()) * STRIDE
            rows = pd.DataFrame({"video": vnames[vid], "start_frame": start, "true": [names[i] for i in y],
                                 "pred": [names[i] for i in pred], "conf": P.max(1).round(3)})
            for k, n in enumerate(names):
                rows[f"p_{n}"] = P[:, k].round(3)
            rows.to_csv(out / "test_windows.csv", index=False)
    cm = confusion_matrix(all_t, all_p, labels=range(len(names)))
    plot_cm(cm, names, f"{a.name} – test", out / "confusion_test.png")
    (out / "test_report.txt").write_text(classification_report(all_t, all_p, target_names=names, digits=3))
    summ = {"test_acc_mean": np.mean(accs), "test_acc_std": np.std(accs), "test_f1_mean": np.mean(f1s),
            "test_video_acc_mean": np.mean(vaccs), "per_seed": accs, "confusion": cm.tolist(), "classes": names,
            "per_video_acc_per_seed": per_video}
    json.dump(summ, open(out / "summary.json", "w"), indent=1, default=float)
    print(f"{a.name}: TEST window acc {np.mean(accs):.3f} ± {np.std(accs):.3f} | macro-F1 {np.mean(f1s):.3f} "
          f"| video acc {np.mean(vaccs):.3f}")
    print(cm)


if __name__ == "__main__":
    main()
