"""
[Step 1] Data Acquisition
수업 코드(scripts/p1_create_raw_keypoints.py)의 extract_3d_keypoints()를 그대로 사용해
로컬 영상 또는 YouTube 영상에서 BlazePose 3D 키포인트를 추출합니다.

위치: final_project/assignment3/a1_extract.py
사용법 (conda env: ai_ml_final):
    python assignment3/a1_extract.py --video data/raw_videos/my_video.mp4
    python assignment3/a1_extract.py --url  https://youtube.com/shorts/xxxx
결과: data/raw_keypoints/<name>.npz   (columns: frame, landmark, x, y, z, visibility)
"""
import os, sys, argparse

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from scripts.p1_create_raw_keypoints import (  # noqa: E402
    extract_3d_keypoints, download_youtube, RAW_KEYPOINT_DIR)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--video")
    g.add_argument("--url")
    a = ap.parse_args()

    if a.url:
        path, name = download_youtube(a.url)
    else:
        path = a.video
        name = os.path.splitext(os.path.basename(path))[0]
    extract_3d_keypoints(path, RAW_KEYPOINT_DIR, name)
