# Home-Workout Action Classifier (AI & Machine Learning – Final Project)

Classify **squat / push-up / jumping jack** from MediaPipe 3D pose (33 joints, 30-frame windows ≈ 1 s).
Goal: a first step toward automatic exercise recognition and rep counting for home workouts,
robust to **people and camera angles never seen in training**.

| | Baseline MLP (course, raw keypoints) | **Final model (E3)** |
|---|---|---|
| Validation (leave-one-video-out, 3 seeds) – mean per-video acc | 0.913 ± 0.014 | **0.962 ± 0.005** |
| Validation – worst video | 0.00 | **0.76** |
| **Test** window accuracy (7 unseen videos, 3 seeds) | 0.890 ± 0.010 | **0.936 ± 0.007** |
| **Test** macro-F1 | 0.881 | **0.930** |
| **Test** video accuracy (majority vote) | 0.952 | **1.000** |

Final model = course MLP architecture + body-centric normalization + joint-angle & velocity features
+ random rotation / mirror augmentation (`--model mlp --feat norm_vel_ang --aug`).

---

## 1. Setup
```bash
# Python 3.11
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## 2. Repository layout
```
README.md  requirements.txt
scripts/
  common.py                    paths, loading, features, augmentation, models (baseline MLP / CNN / GRU)
  p1_batch_extract.py          video -> MediaPipe keypoints (.npz)          [needs videos, see 6]
  p1_2_batch_postprocess.py    gap filling + Butterworth + height correction -> data/processed
  p2_build_dataset.py          30-frame windows (stride 15) with video ids
  p3_experiment.py             one experiment: leave-one-video-out x 3 seeds + final fit
  run_experiments.sh           the whole experiment chain E0–E7 of the report
  p4_evaluate.py               test-set evaluation, confusion matrices, per-window predictions
  p5_demo_video.py             demo video (skeleton + predicted label + confidence + WRONG marker)
  p6_report_figures.py         figures / tables used in the report
  course_original/             unchanged course code (baseline p1–p4) for reference
data/
  raw_keypoints/<class>/*.npz  training keypoints (18 videos)
  test_keypoints/<class>/*.npz test keypoints (7 videos, never used for training/validation)
  sources.csv                  source repository of every video + split
  keypoint_meta.csv            frames / detection rate / fps per video
checkpoints/                   E0_baseline_seed*.pth, E3_motion_seed*.pth
results/                       experiments/*.json, E*/confusion_*.png, figures/
```
Raw videos are **not** in the repository (only keypoints), as required.

## 3. Reproduce (from keypoints) – run order `p1_2 → p2 → p3 → p4 → p5`
```bash
cd scripts
python p1_2_batch_postprocess.py          # data/raw_keypoints, test_keypoints -> data/processed
python p2_build_dataset.py                # -> data/dataset/windows.npz, test_windows.npz, labels.json
python p2_build_dataset.py --seq 60       # only needed for experiment E5

# training: baseline and final model (each ~3–8 min on CPU)
python p3_experiment.py --name E0_baseline --model mlp --feat raw
python p3_experiment.py --name E3_motion   --model mlp --feat norm_vel_ang --aug
# or the full experiment chain of the report (E0–E7, ~40 min on 2 CPU cores)
bash run_experiments.sh

# test evaluation + confusion matrices
python p4_evaluate.py --name E0_baseline
python p4_evaluate.py --name E3_motion
python p6_report_figures.py --final E3_motion
```

## 4. Demo
```bash
cd scripts
python p5_demo_video.py --name E3_motion --seed 0 --clips 3 --max_sec 12 --out ../results/demo.mp4
```
Plays every test clip as a 3D skeleton (3/4 view) with the predicted label, confidence for each class,
true label, a red frame + `WRONG` when the prediction is wrong, and a correct/wrong timeline.
(The demo MP4 itself is submitted on E-class, not stored here.)

## 5. Results summary
Experiment chain (validation = leave-one-video-out over 18 training videos, mean ± sd over 3 seeds):

| Exp | Change (because of the previous result) | per-video acc | worst video |
|---|---|---|---|
| E0 | course baseline MLP, raw keypoints | 0.913 ± 0.014 | 0.00 |
| E1 | body-centric normalization (hip origin, torso scale) | 0.973 ± 0.009 | 0.59 |
| E1b | + rotate body to face the camera | 0.938 ± 0.011 | 0.67 |
| E2 | E1 + random rotation (±40°) / mirror augmentation | 0.922 ± 0.012 | 0.52 |
| **E3** | **E2 + joint angles + velocity** (final) | **0.962 ± 0.005** | **0.76** |
| E4 | E3 features, temporal 1D-CNN instead of MLP | 0.963 ± 0.014 | 0.59 |
| E4b | E4 without augmentation | 0.938 ± 0.028 | 0.39 |
| E5 | E4 with 60-frame (2 s) windows | 0.949 ± 0.011 | 0.56 |
| E6 | E4 with class-balanced loss | 0.971 ± 0.005 | 0.59 |
| E7 | E4 with weaker rotation (±15°) | 0.947 ± 0.011 | 0.58 |

Selection rule: highest **worst-video** accuracy among settings within ~1 %p of the best mean
(the goal is to work for unseen people / camera angles) → **E3**.
Test confusion matrix and per-class report: `results/E3_motion/`.

Main remaining failures: windows where the person is **not exercising yet** (kneeling and talking
before push-ups) – the video-level label does not hold for every window; and **wide-stance frontal
squats** confused with jumping jacks.

## 6. Data sources
All videos are public videos from GitHub repositories (list with paths in `data/sources.csv`):
TheUnknown550/MediaPipe-Jumping-Jack-Pi-friendly, sebasgc0399/PoseTracker-JumpingJacks,
ahmedlila/jumping-jacks-counter, Pakhi-Singha/Exercise-Assistant, LaCodeXman/Pushup-form-analysis,
Hassibayub/Pushup-Counter-by-Mediapipe, montasim/repstate, NgoQuocBao1010/Exercise-Correction,
gkuarenas/squat-and-deadlift-counter, PALASHSHETE27/Aarogyam, johnson1125/workout_posture_monitoring_system.
Test videos come only from repositories / people that do not appear in the training set.

To re-extract keypoints from videos, put them in `data/raw_videos/<class>/` and
`data/test_videos/<class>/` and run `python scripts/p1_batch_extract.py --complexity 1`
(MediaPipe 0.10.21, `model_complexity=1`, resampled to ≤30 fps, first 40 s of training / 30 s of test videos).
