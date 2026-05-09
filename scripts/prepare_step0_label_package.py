import logging

logger = logging.getLogger(__name__)
from pathlib import Path
import shutil
import csv

ROOT = Path(r"D:\orchard_farmer_group1")
SRC = ROOT / "raw" / "orchard_mining" / "to_label_dense"
DST = ROOT / "raw" / "orchard_manual_label_package"
DST_IMG = DST / "images"
MANIFEST = DST / "manifest.csv"
README = DST / "README_label_rules.txt"

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

def reset_dir(p: Path):
    if p.exists():
        shutil.rmtree(p)
    p.mkdir(parents=True, exist_ok=True)

reset_dir(DST_IMG)

rows = []
total = 0

for bucket_dir in sorted(SRC.iterdir()):
    if not bucket_dir.is_dir():
        continue
    bucket = bucket_dir.name

    for img in sorted(bucket_dir.iterdir()):
        if img.suffix.lower() not in IMG_EXTS:
            continue

        new_name = f"{bucket}__{img.name}"
        shutil.copy2(img, DST_IMG / new_name)

        rows.append({
            "new_name": new_name,
            "source_bucket": bucket,
            "original_name": img.name,
            "original_path": str(img)
        })
        total += 1

with MANIFEST.open("w", newline="", encoding="utf-8-sig") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=["new_name", "source_bucket", "original_name", "original_path"]
    )
    writer.writeheader()
    writer.writerows(rows)

README.write_text(
"""果园域 person 标注说明（Step 0）

当前任务：
- 只标 1 个类别：person
- 当前只做 bbox
- 这批图全部都要人工过一遍，不要只看 predicted positive

要标：
- 全身
- 大半身
- 头+躯干
- 躯干+腿
- 贴边但仍有明显人体主体的目标

不要标：
- 只剩一只手 / 只剩脚 / 极窄边缘碎片
- 无法稳定判断是人的极小残片
- 纯背景、树干、枝叶、工具、果筐

额外要求：
- 一个人只标一个框
- 不要套框、嵌套框、重复框
- 框尽量贴可见主体，不要包太多背景

导出要求：
- 导出为 YOLO object detection 格式
- 导出目录建议命名为：
  D:\\orchard_farmer_group1\\raw\\orchard_manual_yolo_dense
""",
    encoding="utf-8"
)

print(f"TOTAL_IMAGES = {total}")
print(f"PACKAGE_DIR  = {DST}")
print(f"IMAGES_DIR   = {DST_IMG}")
print(f"MANIFEST     = {MANIFEST}")
print(f"README       = {README}")
