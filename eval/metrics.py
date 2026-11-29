"""Metrik deteksi: AP, mAP@.5, mAP@.5:.95, dan Precision/Recall.

v2.9 -- DITAMBAHKAN PRECISION DAN RECALL.

Tabel utama paper melaporkan P / R / mAP50 / mAP50-95 agar sebanding dengan
keluaran `yolo val`. Supaya benar-benar sebanding, P dan R di sini diambil di
TITIK KERJA F1-MAKSIMUM sepanjang kurva PR -- persis konvensi Ultralytics --
bukan pada satu ambang keyakinan tetap. Melaporkan P/R pada ambang tetap
(mis. 0.25) sambil melaporkan mAP pada ambang 0.001 akan membuat dua kolom di
baris yang sama diukur pada operating point yang berbeda.

Perbedaan yang tetap ada terhadap `yolo val`, dan harus disebut di naskah:
  * AP di sini memakai interpolasi seluruh titik (VOC-style, `_voc_ap`),
    Ultralytics memakai interpolasi 101 titik gaya COCO. Selisihnya kecil
    (biasanya < 0.01 mAP) tetapi bukan nol.
  * Rata-rata hanya diambil atas kelas dengan n_gt > 0 pada set evaluasi.
Karena SELURUH baris tabel dihitung oleh fungsi yang sama, perbandingan
antar-baris tetap sah; yang tidak boleh dilakukan adalah menaruh angka
`yolo val` dan angka modul ini di kolom yang sama.
"""

from __future__ import annotations

import numpy as np

from core.geometry import iou_matrix_np
from core.types import Detection


def _voc_ap(recall: np.ndarray, precision: np.ndarray) -> float:
    mrec = np.concatenate(([0.0], recall, [1.0]))
    mpre = np.concatenate(([0.0], precision, [0.0]))
    # envelope presisi (monoton menurun dari kanan)
    for i in range(mpre.size - 1, 0, -1):
        mpre[i - 1] = max(mpre[i - 1], mpre[i])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def _class_curve(preds: list[list[Detection]], gts: list[list[Detection]],
                 cls: int, iou_thresh: float) -> dict:
    """Kurva PR satu kelas. Return dict berisi ap, n_gt, precision, recall, f1."""
    empty = {"ap": 0.0, "n_gt": 0, "n_pred": 0,
             "precision": 0.0, "recall": 0.0, "f1": 0.0, "conf": 0.0}

    gt_boxes = []
    n_gt = 0
    for img_gts in gts:
        boxes = np.array([d.bbox for d in img_gts if d.class_id == cls],
                         np.float32).reshape(-1, 4)
        gt_boxes.append(boxes)
        n_gt += len(boxes)
    if n_gt == 0:
        return empty

    matched = [np.zeros(len(b), dtype=bool) for b in gt_boxes]

    entries = []
    for img_idx, img_preds in enumerate(preds):
        for d in img_preds:
            if d.class_id == cls:
                entries.append((img_idx, d.score, d.bbox))
    if not entries:
        return {**empty, "n_gt": n_gt}

    entries.sort(key=lambda e: e[1], reverse=True)
    tp = np.zeros(len(entries), np.float32)
    fp = np.zeros(len(entries), np.float32)
    conf = np.array([e[1] for e in entries], np.float32)

    for k, (img_idx, _, box) in enumerate(entries):
        gb = gt_boxes[img_idx]
        if len(gb) == 0:
            fp[k] = 1
            continue
        ious = iou_matrix_np(box[None], gb)[0]
        j = int(np.argmax(ious))
        if ious[j] >= iou_thresh and not matched[img_idx][j]:
            tp[k] = 1
            matched[img_idx][j] = True
        else:
            fp[k] = 1

    cum_tp = np.cumsum(tp)
    cum_fp = np.cumsum(fp)
    recall = cum_tp / (n_gt + 1e-9)
    precision = cum_tp / np.maximum(cum_tp + cum_fp, 1e-9)

    # TITIK KERJA: F1 maksimum sepanjang kurva (konvensi Ultralytics).
    f1 = 2.0 * precision * recall / np.maximum(precision + recall, 1e-9)
    b = int(np.argmax(f1))

    return {"ap": _voc_ap(recall, precision), "n_gt": n_gt,
            "n_pred": len(entries),
            "precision": float(precision[b]), "recall": float(recall[b]),
            "f1": float(f1[b]), "conf": float(conf[b])}


def evaluate_detections(preds: list[list[Detection]], gts: list[list[Detection]],
                        num_classes: int, class_names: list[str] | None = None,
                        iou_thresh: float = 0.5) -> dict:
    per_class = {}
    aps, ps, rs, f1s = [], [], [], []
    for c in range(num_classes):
        cur = _class_curve(preds, gts, c, iou_thresh)
        name = class_names[c] if class_names and c < len(class_names) else str(c)
        per_class[name] = {
            "ap": round(cur["ap"], 4), "n_gt": cur["n_gt"],
            "n_pred": cur["n_pred"],
            "precision": round(cur["precision"], 4),
            "recall": round(cur["recall"], 4),
            "f1": round(cur["f1"], 4), "conf": round(cur["conf"], 4),
        }
        if cur["n_gt"] > 0:
            aps.append(cur["ap"])
            ps.append(cur["precision"])
            rs.append(cur["recall"])
            f1s.append(cur["f1"])

    mean = lambda v: float(np.mean(v)) if v else 0.0   # noqa: E731
    return {"mAP": round(mean(aps), 4), "iou": iou_thresh,
            "precision": round(mean(ps), 4),
            "recall": round(mean(rs), 4),
            "f1": round(mean(f1s), 4),
            "per_class": per_class}


def evaluate_detections_range(preds, gts, num_classes, class_names=None,
                              iou_start=0.5, iou_end=0.95, step=0.05) -> dict:
    """mAP@.5:.95 + P/R/F1 pada IoU 0.5.

    Ambang IoU dijalankan dari 0.5 sekali saja untuk baris utama supaya
    per-kelas AP, P, dan R konsisten dengan kolom mAP@.5 di sebelahnya.
    """
    thresholds = np.arange(iou_start, iou_end + 1e-9, step)
    out = evaluate_detections(preds, gts, num_classes, class_names, 0.5)
    maps = []
    for t in thresholds:
        if abs(float(t) - 0.5) < 1e-9:
            maps.append(out["mAP"])
            continue
        maps.append(evaluate_detections(preds, gts, num_classes, class_names,
                                        float(t))["mAP"])
    out["mAP_50_95"] = round(float(np.mean(maps)), 4)
    return out
