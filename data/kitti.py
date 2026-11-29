from __future__ import annotations
import glob
import math
import os
import random
import numpy as np
from config.config_base import DatasetConfig
from core.types import Detection
import cv2
import shutil

_IGNORE = {"DontCare"}

def object_distance(loc_x: float, loc_y: float, loc_z: float) -> float:
    return math.sqrt(loc_x * loc_x + loc_y * loc_y + loc_z * loc_z)

# ---------------------------------------------
# Parsing label KITTI
# ---------------------------------------------
def parse_kitti_label(path: str, class_index: dict[str, int]) -> list[Detection]:
    dets: list[Detection] = []
    if not os.path.isfile(path):
        return dets
    
    with open(path) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 15:
                continue
            cls = parts[0]
            if cls in _IGNORE or cls not in class_index:
                continue
            x1, y1, x2, y2 = map(float, parts[4:8])
            loc_x, loc_y, loc_z = map(float, parts[11:14])
            dets.append(Detection(
                bbox=np.array([x1, y1, x2, y2], dtype=np.float32),
                score=1.0,
                class_id=class_index[cls],
                class_name=cls,
                distance=object_distance(loc_x, loc_y, loc_z)
            ))
    return dets

def load_kitti_gt(cfg: DatasetConfig, student_classes: list[str]) -> dict[str, list[Detection]]:
    class_index = {c: i for i, c in enumerate(student_classes)}
    label_dir = os.path.join(cfg.root, cfg.split, cfg.label_subdir)
    gt: dict[str, list[Detection]] = []
    for p in sorted(glob.glob(os.path.join(label_dir, "*.txt"))):
        stem = os.path.splitext(os.path.basename(p))[0]
        gt[stem] = parse_kitti_label(p, class_index)
    return gt

# ------------------------------------------------------------
# Konversi KITTI -> dataset YOLO
# ------------------------------------------------------------
def _read_image_size(path: str) -> tuple[int, int]:
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(path)
    h, w = img.shape[:2]
    return w, h

def _kitti_line_to_yolo(parts: list[str], class_index: dict[str, int], img_w: int, img_h: int) -> str|None:
    cls = parts[0]
    if cls in _IGNORE or cls not in class_index:
        return None
    x1, y1, x2, y2 = map(float, parts[4:8])
    cx = ((x1 + x2) / 2.0) / img_w
    cy = ((y1 + y2) / 2.0) / img_h
    bw = (x2 - x1) / img_w
    bh = (y2 - y1) / img_h
    if bw <= 0 or bh <= 0:
        return None
    return f"{class_index[cls]} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}"

def kitti_to_yolo(cfg: DatasetConfig, student_classes: list[str], copy_images: bool = True) -> str:
    class_index = {c: i for i, c in enumerate(student_classes)}
    img_dir = os.path.join(cfg.root, cfg.split, cfg.image_subdir)
    lbl_dir = os.path.join(cfg.root, cfg.split, cfg.label_subdir)
    images = sorted(glob.glob(os.path.join(img_dir, "*.png")) + glob.glob(os.path.join(img_dir, "*.jpg")))
    
    if not images:
        raise FileNotFoundError(f"Tidak ada gambar di {img_dir}")
    
    rng = random.Random(cfg.seed)
    rng.shuffle(images)
    n_val = int(len(images) * cfg.val_ratio)
    val_set = set(images[:n_val])

    out = cfg.yolo_out
    for split in ("train", "val"):
        os.makedirs(os.path.join(out, "images", split), exist_ok=True)
        os.makedirs(os.path.join(out, "labels", split), exist_ok=True)
    
    n_ok = 0
    for img_path in images:
        stem = os.path.splitext(os.path.basename(img_path))[0]
        split = "val" if img_path in val_set else "train"
        img_w, img_h = _read_image_size(img_path)

        lbl_path = os.path.join(lbl_dir, f"{stem}.txt")
        yolo_lines: list[str] = []
        if os.path.isfile(lbl_path):
            with open(lbl_path) as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) >= 15:
                        conv = _kitti_line_to_yolo(parts, class_index, img_w, img_h)
                        if conv: 
                            yolo_lines.append(conv)
        with open(os.path.join(out, "labels", split, f"{stem}.txt"), "w") as f:
            f.write("\n".join(yolo_lines))
        
        dst_img = os.path.join(out, "images", split, os.path.basename(img_path))
        if copy_images:
            shutil.copy2(img_path, dst_img)
        else:
            if not os.path.exists(dst_img):
                os.symlink(os.path.abspath(img_path), dst_img)
        n_ok += 1
    
    yaml_path = os.path.join(out, "kitti.yaml")
    names_block = "\n".join(f" {i}: {c}" for i, c in enumerate(student_classes))
    with open(yaml_path, "w") as f:
        f.write(
            f"path: {os.path.abspath(out)}\n"
            f"train: images/train\n"
            f"val: images/val\n"
            f"names:\n{names_block}\n"
        )
    print(f"KITTI->YOLO selesai: {n_ok} gambar ({len(val_set)} val) -> {out}")
    return yaml_path
