import cv2
from pathlib import Path

video_path = Path(r"D:\orchard_farmer_group1\samples\orchard_video.mp4")
out_dir = Path(r"D:\orchard_farmer_group1\samples\extracted_frames")
out_dir.mkdir(parents=True, exist_ok=True)

cap = cv2.VideoCapture(str(video_path))
if not cap.isOpened():
    raise RuntimeError(f"Cannot open video: {video_path}")

frame_id = 0
save_id = 0
interval = 10  # 每10帧取1帧，可自行改大或改小

while True:
    ret, frame = cap.read()
    if not ret:
        break

    if frame_id % interval == 0:
        out_path = out_dir / f"frame_{save_id:05d}.jpg"
        cv2.imwrite(str(out_path), frame)
        save_id += 1

    frame_id += 1

cap.release()
print(f"Done. Saved {save_id} frames to {out_dir}")