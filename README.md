# AI & Machine Learning – Final Project
### Human Action Recognition: Home-Workout Action Classifier

Classify home-workout exercises from 3D human pose (MediaPipe BlazePose, 33 joints).

| Class | Description |
|---|---|
| Squat | Hips & knees bend, feet fixed |
| Lunge | One leg forward, back knee down |
| Jumping Jack | Jump while opening/closing arms & legs |
| Idle | Standing / resting between sets |

## Pipeline
| Step | Script |
|---|---|
| 1. Extract 3D keypoints from video | `scripts/p1_create_raw_keypoints.py` |
| 2. Post-processing (height correction) | `scripts/p1_2_post_processing.py` |
| 3. Build dataset (30-frame windows, stride 15) | `scripts/p2_create_dataset.py` |
| 4. Train MLP classifier | `scripts/p3_train_mlp.py` |
| 5. Predict on test video | `scripts/p4_predict.py` |

## Assignments
- **Assignment 3 – 3D Motion Data Post-Processing** → [`assignment3/`](assignment3/)
  outlier removal, Butterworth smoothing, bone-length constraint + height correction
  (jitter −84%, bone-length variation −76%)

## Setup
```bash
conda env create -f environment.yml
conda activate ai_ml_final
```

## Data plan
- ≥ 6 videos per class (5 train + 1 validation), different people / places / camera angles
- Test videos: unseen people, channels and recording sessions, split by video
