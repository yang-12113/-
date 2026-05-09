import logging

logger = logging.getLogger(__name__)
from pathlib import Path
import cv2
import numpy as np

ROOT = Path(r"D:\orchard_farmer_group1")
SRC_ROOT = ROOT / "raw" / "orchard_videos_from_car"
OUT_DIR = ROOT / "raw" / "orchard_mining" / "frames_all"
OUT_DIR.mkdir(parents=True, exist_ok=True)

STEP_SEC = 0.5       # 每 0.5 秒取一帧
BLUR_TH = 50.0       # 太模糊的不要
HASH_TH = 8          # 去重阈值

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

def ahash(img, size=8):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (size, size))
    avg = small.mean()
    bits = (small > avg).astype(np.uint8).flatten()
    return bits

def hdist(a, b):
    return int(np.abs(a.astype(np.int16) - b.astype(np.int16)).sum())

def save_if_good(frame, out_path, last_hash):
    if frame is None or frame.size == 0:
        return False, last_hash

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blur_score = cv2.Laplacian(gray, cv2.CV_64F).var()
    if blur_score < BLUR_TH:
        return False, last_hash

    cur_hash = ahash(frame)
    if last_hash is not None and hdist(cur_hash, last_hash) < HASH_TH:
        return False, last_hash

    cv2.imwrite(str(out_path), frame)
    return True, cur_hash

def decode_ros_image(msg):
    h = int(msg.height)
    w = int(msg.width)
    enc = str(msg.encoding).lower()
    data = bytes(msg.data)

    if enc == "bgr8":
        arr = np.frombuffer(data, dtype=np.uint8).reshape(h, w, 3)
        return arr
    elif enc == "rgb8":
        arr = np.frombuffer(data, dtype=np.uint8).reshape(h, w, 3)
        return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
    elif enc == "mono8":
        arr = np.frombuffer(data, dtype=np.uint8).reshape(h, w)
        return cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
    elif enc == "bgra8":
        arr = np.frombuffer(data, dtype=np.uint8).reshape(h, w, 4)
        return cv2.cvtColor(arr, cv2.COLOR_BGRA2BGR)
    elif enc == "rgba8":
        arr = np.frombuffer(data, dtype=np.uint8).reshape(h, w, 4)
        return cv2.cvtColor(arr, cv2.COLOR_RGBA2BGR)
    else:
        return None

def extract_from_avi(video_path):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        logger.info(f"skip avi open fail: {video_path}")
        return 0

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 1:
        fps = 25.0
    step = max(1, int(fps * STEP_SEC))

    saved = 0
    frame_id = 0
    last_hash = None

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_id % step != 0:
            frame_id += 1
            continue

        out_name = f"{video_path.stem}_f{frame_id:06d}.jpg"
        ok, last_hash = save_if_good(frame, OUT_DIR / out_name, last_hash)
        if ok:
            saved += 1

        frame_id += 1

    cap.release()
    logger.info(f"AVI {video_path.name}: saved={saved}")
    return saved

def extract_from_rosbag():
    try:
        from rosbags.rosbag2 import Reader
        from rosbags.typesys import Stores, get_typestore
    except Exception as e:
        logger.info("rosbags import fail:", e)
        return 0

    typestore = get_typestore(Stores.LATEST)
    saved_total = 0

    bag_dirs = []
    for meta in SRC_ROOT.rglob("metadata.yaml"):
        bag_dirs.append(meta.parent)

    for bag_dir in bag_dirs:
        try:
            with Reader(bag_dir) as reader:
                conns = [c for c in reader.connections if c.topic == "/camera1/image_raw"]
                if not conns:
                    logger.info(f"BAG {bag_dir.name}: no /camera1/image_raw")
                    continue

                last_hash = None
                last_ts = None
                saved = 0

                for conn, ts, rawdata in reader.messages(connections=conns):
                    if last_ts is not None and (ts - last_ts) < STEP_SEC * 1e9:
                        continue

                    msg = typestore.deserialize_cdr(rawdata, conn.msgtype)
                    frame = decode_ros_image(msg)
                    if frame is None:
                        continue

                    out_name = f"{bag_dir.name}_{int(ts):019d}.jpg"
                    ok, last_hash = save_if_good(frame, OUT_DIR / out_name, last_hash)
                    if ok:
                        saved += 1
                        last_ts = ts

                logger.info(f"BAG {bag_dir.name}: saved={saved}")
                saved_total += saved

        except Exception as e:
            logger.info(f"bag read fail: {bag_dir} -> {e}")

    return saved_total

if __name__ == "__main__":
    total = 0

    for avi in SRC_ROOT.rglob("*.avi"):
        total += extract_from_avi(avi)

    total += extract_from_rosbag()

    logger.info(f"TOTAL SAVED = {total}")
    logger.info(f"OUT_DIR = {OUT_DIR}")
