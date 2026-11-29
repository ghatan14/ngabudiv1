"""Geometri + Weighted Box Fusion.

WBF dipilih menggantikan NMS untuk menggabungkan keluaran multi-view teacher.
NMS membuang kotak duplikat; WBF MERATA-RATAKAN-nya secara berbobot, sehingga
lokalisasi jadi lebih presisi dan jumlah view yang setuju (`votes`) tersedia
sebagai sinyal keandalan pseudo-label.
"""

from __future__ import annotations

import numpy as np


def iou_matrix_np(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU antara dua himpunan kotak xyxy -> matriks (len(a), len(b))."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), np.float32)
    a = a.astype(np.float32)
    b = b.astype(np.float32)
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = np.clip(a[:, 2] - a[:, 0], 0, None) * np.clip(a[:, 3] - a[:, 1], 0, None)
    area_b = np.clip(b[:, 2] - b[:, 0], 0, None) * np.clip(b[:, 3] - b[:, 1], 0, None)
    union = area_a[:, None] + area_b[None, :] - inter
    return (inter / np.maximum(union, 1e-9)).astype(np.float32)


def nms_np(boxes: np.ndarray, scores: np.ndarray, iou_thresh: float) -> np.ndarray:
    """NMS greedy sederhana. Return indeks yang dipertahankan."""
    if len(boxes) == 0:
        return np.zeros((0,), np.int64)
    order = np.argsort(-scores)
    keep: list[int] = []
    while len(order) > 0:
        i = int(order[0])
        keep.append(i)
        if len(order) == 1:
            break
        ious = iou_matrix_np(boxes[i][None], boxes[order[1:]])[0]
        order = order[1:][ious < iou_thresh]
    return np.array(keep, np.int64)


def weighted_box_fusion(boxes: np.ndarray,
                        scores: np.ndarray,
                        class_ids: np.ndarray,
                        iou_thresh: float = 0.55,
                        n_views: int = 1,
                        vote_damping: float = 0.0):
    """
    Weighted Box Fusion per-kelas.

    Return (boxes, scores, class_ids, votes) dengan:
      * boxes  : rata-rata berbobot skor dari seluruh anggota klaster
      * scores : rata-rata skor anggota, opsional diredam oleh fraksi view
      * votes  : jumlah kotak yang bergabung ke klaster tsb

    `vote_damping` (v2.6, default 0.0 = mati)
    -----------------------------------------
    v2.5 memakai `skor * (0.5 + 0.5 * agree)` secara tetap. Untuk 4 view,
    kotak yang hanya terdeteksi di 1 view kehilangan 37.5% skornya, LALU
    dibandingkan dengan `pos_thresh = 0.40` yang tidak ikut disesuaikan.
    Itu hukuman ganda: keandalan multi-view sudah dilaporkan lewat `votes`
    dan disaring oleh `min_view_votes`. Efek terukurnya adalah kelas langka
    (Pedestrian, Truck, Tram) nyaris tidak pernah mencapai status POSITIF.
    """
    if len(boxes) == 0:
        return (np.zeros((0, 4), np.float32), np.zeros((0,), np.float32),
                np.zeros((0,), np.int64), np.zeros((0,), np.int64))

    out_b, out_s, out_c, out_v = [], [], [], []
    for c in np.unique(class_ids):
        m = np.where(class_ids == c)[0]
        cb, cs = boxes[m], scores[m]
        order = np.argsort(-cs)
        cb, cs = cb[order], cs[order]

        clusters: list[list[int]] = []
        cluster_box: list[np.ndarray] = []
        for i in range(len(cb)):
            placed = False
            if cluster_box:
                ious = iou_matrix_np(cb[i][None], np.stack(cluster_box))[0]
                j = int(np.argmax(ious))
                if ious[j] >= iou_thresh:
                    clusters[j].append(i)
                    idx = clusters[j]
                    w = cs[idx]
                    cluster_box[j] = (cb[idx] * w[:, None]).sum(0) / max(w.sum(), 1e-9)
                    placed = True
            if not placed:
                clusters.append([i])
                cluster_box.append(cb[i].copy())

        for j, idx in enumerate(clusters):
            w = cs[idx]
            votes = len(idx)
            # Skor akhir: rata-rata anggota; peredaman opsional (default mati).
            base = float(w.mean())
            agree = min(votes, n_views) / max(n_views, 1)
            d = float(np.clip(vote_damping, 0.0, 1.0))
            out_b.append(cluster_box[j])
            out_s.append(base * ((1.0 - d) + d * agree))
            out_c.append(int(c))
            out_v.append(votes)

    return (np.stack(out_b).astype(np.float32),
            np.array(out_s, np.float32),
            np.array(out_c, np.int64),
            np.array(out_v, np.int64))


def letterbox_square(image: np.ndarray, size: int):
    """
    Letterbox ke kanvas PERSEGI size x size.

    Dipakai IDENTIK di jalur training DAN inferensi. Di v1, training memakai
    letterbox persegi sementara `YOLO.predict(imgsz=640)` memakai letterbox
    rect (~640x192 untuk KITTI) -- student dilatih pada skala fitur yang
    berbeda dari saat dievaluasi.

    Return (canvas, ratio, pad_x, pad_y).
    """
    import cv2
    h, w = image.shape[:2]
    r = min(size / h, size / w)
    nh, nw = max(1, int(round(h * r))), max(1, int(round(w * r)))
    resized = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((size, size, 3), 114, dtype=image.dtype)
    top, left = (size - nh) // 2, (size - nw) // 2
    canvas[top:top + nh, left:left + nw] = resized
    return canvas, r, float(left), float(top)


def boxes_to_canvas(boxes: np.ndarray, r: float, pad_x: float, pad_y: float) -> np.ndarray:
    if len(boxes) == 0:
        return boxes.reshape(-1, 4)
    b = boxes.astype(np.float32).copy()
    b[:, [0, 2]] = b[:, [0, 2]] * r + pad_x
    b[:, [1, 3]] = b[:, [1, 3]] * r + pad_y
    return b


def boxes_from_canvas(boxes: np.ndarray, r: float, pad_x: float, pad_y: float,
                      orig_shape: tuple[int, int]) -> np.ndarray:
    if len(boxes) == 0:
        return boxes.reshape(-1, 4)
    h, w = orig_shape
    b = boxes.astype(np.float32).copy()
    b[:, [0, 2]] = (b[:, [0, 2]] - pad_x) / max(r, 1e-9)
    b[:, [1, 3]] = (b[:, [1, 3]] - pad_y) / max(r, 1e-9)
    b[:, [0, 2]] = np.clip(b[:, [0, 2]], 0, w - 1)
    b[:, [1, 3]] = np.clip(b[:, [1, 3]], 0, h - 1)
    return b


def to_predictor_input(img_rgb: np.ndarray) -> np.ndarray:
    """RGB -> BGR untuk `YOLO.predict()`.

    =====================================================================
    KENAPA INI ADA -- BACA SEBELUM MENGHAPUSNYA
    =====================================================================
    Seluruh NGABUDI memakai konvensi RGB (`Frame.image`: "HxWx3, RGB, uint8").
    Ultralytics memakai konvensi sebaliknya untuk masukan NUMPY. Di
    `BasePredictor.preprocess`:

        if im.shape[-1] == 3:
            im = im[..., ::-1]      # BGR to RGB

    Array numpy yang diserahkan ke `predict()` DIANGGAP BGR dan dibalik. Jadi
    menyerahkan RGB berarti model menerima gambar yang kanalnya tertukar.

    Yang membuatnya sulit terlihat: jalur PELATIHAN tidak melewati predictor.
    `build_batch()` membangun tensor sendiri dari kanvas RGB, dan
    `preprocess` melewati pembalikan untuk masukan tensor. Jadi student
    DILATIH pada RGB yang benar tetapi DIEVALUASI pada BGR. Model tetap
    mendeteksi -- bentuk lebih dominan daripada warna -- hanya dengan
    keyakinan dan recall yang lebih rendah, sehingga gejalanya cuma "mAP kami
    agak di bawah `yolo val`", bukan kegagalan yang mencolok.

    Terukur pada KITTI val (1496 gambar, GT sama persis):

        yolo val            P 0.905  R 0.857  mAP50 0.919  mAP50-95 0.710
        harness (RGB->flip) P 0.829  R 0.715  mAP50 0.785  mAP50-95 0.549

    Hal yang sama juga membuat teacher tidak konsisten dengan dirinya sendiri:
    `VLODTeacher.forward_logits` (jalur gradien TTA) membangun tensor sendiri
    dan memakai RGB yang benar, sementara `_predict_once` (jalur deteksi)
    melewati predictor dan menerima BGR.
    """
    return np.ascontiguousarray(img_rgb[..., ::-1])
