from __future__ import annotations

import os

import numpy as np
import cv2
from config.config_base import DatasetConfig
from core.types import Detection
from data.kitti import parse_kitti_label
from eval.metrics import evaluate_detections, evaluate_detections_range


def _image_path(cfg: DatasetConfig, stem: str) -> str | None:
    base = os.path.join(cfg.root, cfg.split, cfg.image_subdir)
    for ext in (".png", ".jpg", ".jpeg"):
        p = os.path.join(base, stem + ext)
        if os.path.isfile(p):
            return p
    return None


def collect_student_predictions(student, cfg: DatasetConfig, stems: list[str]):
    class_index = {c: i for i, c in enumerate(student.class_names)}
    label_dir = os.path.join(cfg.root, cfg.split, cfg.label_subdir)

    preds, gts = [], []
    for stem in stems:
        ip = _image_path(cfg, stem)
        if ip is None:
            continue
        bgr = cv2.imread(ip)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        preds.append(student.predict(rgb))
        gts.append(parse_kitti_label(os.path.join(label_dir, stem + ".txt"), class_index))
    return preds, gts


def evaluate_student_on_kitti(student, cfg: DatasetConfig, stems: list[str], iou_range: bool = False) -> dict:
    preds, gts = collect_student_predictions(student, cfg, stems)
    n_classes = len(student.class_names)
    if iou_range:
        return evaluate_detections_range(preds, gts, n_classes, student.class_names)
    return evaluate_detections(preds, gts, n_classes, student.class_names, iou_thresh=0.5)


def evaluate_pairs(preds: list[list[Detection]], gts: list[list[Detection]], class_names: list[str], iou_range: bool = False) -> dict:
    n = len(class_names)
    if iou_range:
        return evaluate_detections_range(preds, gts, n, class_names)
    return evaluate_detections(preds, gts, n, class_names, iou_thresh=0.5)