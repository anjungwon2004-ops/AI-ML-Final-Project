# Assignment 3 – 3D Motion Data Post-Processing

Built on the course code (`scripts/p1_create_raw_keypoints.py`, `scripts/p1_2_post_processing.py`).
Put the `assignment3/` folder inside `final_project/`.

| Step | Script | Output |
|---|---|---|
| 1. Data Acquisition | `a1_extract.py` | `data/raw_keypoints/<name>.npz` |
| 2. Problem Identification | `a3_analyze.py` | `figs/<name>/p_*.png` |
| 3. Post-processing | `a2_postprocess.py` | `data/processed/<name>_steps.npz`, `<name>_target.csv`, `<name>_final.csv` |
| 4. Results & Analysis | `a3_analyze.py` | `figs/<name>/r_*.png`, `metrics.json`, `compare.gif` |

```bash
conda env create -f environment.yml && conda activate ai_ml_final
python assignment3/a1_extract.py --video data/raw_videos/street_dance.avi
python assignment3/a2_postprocess.py --name street_dance --fps 50
python assignment3/a3_analyze.py --name street_dance
```

## Post-processing
- **(A) Provided – height correction**: per frame, the lower foot (31/32) is set as ground (y = 0); joints below are clamped.
- **(B) Bonus**
  1. Outlier & gap filling – visibility < 0.5 and velocity spikes (robust z > 5) removed, linear interpolation
  2. Butterworth low-pass – 4th order, 6 Hz, zero-phase (`filtfilt`)
  3. Bone-length constraint – each limb bone fixed to its median length
  4. Height correction (A) applied last

## Results (street_dance, 205 frames @ 50 fps)
| | Raw | Provided | Provided + Bonus |
|---|---|---|---|
| Jitter (mean acceleration, m/s²) | 208.7 | 216.5 | 33.6 |
| Bone-length CV (%) | 22.1 | 23.8 | 5.3 |

## Notes
- Video: public street-dance sample clip (OpenPose example video, 4.1 s).
- Keypoints in `data/raw_keypoints/street_dance.npz` were extracted with the same code as
  `p1_create_raw_keypoints.py`, using `model_complexity=1`.
- `data/processed/*_final.csv` uses the course Unity CSV format (frame, landmark, x, y, z, visibility)
  and can be opened with the Unity project's CSV loader.
