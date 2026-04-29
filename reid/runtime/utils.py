import cv2
import numpy as np

def read_frame(video_path, frame_index):
    cap = cv2.VideoCapture(str(video_path))
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_index))
    ok, frame = cap.read()
    cap.release()
    if not ok or frame is None:
        raise RuntimeError(f"cannot read frame {frame_index} from {video_path}")
    return frame

def crop_xyxy(frame_bgr, bbox_xyxy, pad=0.10):
    h, w = frame_bgr.shape[:2]
    x1, y1, x2, y2 = bbox_xyxy
    bw = x2 - x1
    bh = y2 - y1

    x1 = max(0, int(round(x1 - bw * pad)))
    y1 = max(0, int(round(y1 - bh * pad)))
    x2 = min(w, int(round(x2 + bw * pad)))
    y2 = min(h, int(round(y2 + bh * pad)))

    if x2 <= x1 or y2 <= y1:
        return None

    crop = frame_bgr[y1:y2, x1:x2]
    if crop is None or crop.size == 0:
        return None
    return crop

def l2_normalize(x, eps=1e-12):
    x = np.asarray(x, dtype=np.float32)
    denom = np.linalg.norm(x, axis=-1, keepdims=True) + eps
    return x / denom
