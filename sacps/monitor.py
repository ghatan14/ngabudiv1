from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from core.geometry import iou_matrix_np
from core.types import Detection


def teacher_student_agreement(teacher: list[Detection], student: list[Detection], iou_thresh: float) -> float:
    if not teacher and not student:
        return 1.0
    if not teacher or not student:
        return 0.0
    tb = np.array([d.bbox for d in teacher], np.float32)
    sb = np.array([d.bbox for d in student], np.float32)
    iou = iou_matrix_np(tb, sb)
    # nol-kan pasangan beda kelas
    for i, td in enumerate(teacher):
        for j, sd in enumerate(student):
            if td.class_id != sd.class_id:
                iou[i, j] = 0.0
    matches, used = 0, set()
    for i in range(len(teacher)):
        j = int(np.argmax(iou[i]))
        if iou[i, j] >= iou_thresh and j not in used:
            matches += 1
            used.add(j)
    return 2.0 * matches / (len(teacher) + len(student))


@dataclass
class Signals:
    frame_id: int
    n_teacher: int
    n_student: int
    agreement: float
    disagreement: float
    mean_conf: float
    conf_drop: float          # relatif terhadap baseline EWMA
    det_rate: float
    rate_change: float        # |rate - baseline| / baseline
    tta_loss: float | None
    # --- statistik fotometrik frame (Monitoring v2.9) ---
    # Ini yang membuat Cognition bisa menilai KONTEKS, bukan sekadar titik-ubah.
    # Pada aliran yang gelap sejak frame pertama, sinyal berbasis deviasi
    # (conf_drop, rate_change, Page-Hinkley) semuanya nol -- baseline EWMA
    # terbentuk di atas frame gelap itu sendiri. Statistik absolut di bawah ini
    # tetap informatif dalam kondisi tersebut.
    luma_mean: float = 0.0
    rms_contrast: float = 0.0
    noise_sigma: float = 0.0
    dynamic_range: float = 0.0
    extra: dict = field(default_factory=dict)


class Monitor:
    def __init__(self, cfg):
        self.cfg = cfg
        self._conf_baseline: float | None = None
        self._rate_baseline: float | None = None
        self._n = 0

    def _ewma(self, base: float | None, x: float) -> float:
        a = self.cfg.ewma_alpha
        return x if base is None else (1 - a) * base + a * x

    def observe(self, frame, pseudo_labels, student_dets, alerts=None,
                photo: dict | None = None) -> Signals:
        """`photo` boleh diisi statistik fotometrik yang sudah dihitung
        pemanggil (teacher menghitungnya untuk memutuskan restorasi), supaya
        tidak dihitung dua kali per frame."""
        teacher_dets = pseudo_labels.detections
        agree = teacher_student_agreement(teacher_dets, student_dets, self.cfg.match_iou)

        confs = [d.score for d in student_dets]
        mean_conf = float(np.mean(confs)) if confs else 0.0
        det_rate = float(len(student_dets))

        conf_drop = 0.0
        rate_change = 0.0
        if self._conf_baseline is not None and self._conf_baseline > 1e-6:
            conf_drop = max(0.0, (self._conf_baseline - mean_conf) / self._conf_baseline)
        if self._rate_baseline is not None and self._rate_baseline > 1e-6:
            rate_change = abs(det_rate - self._rate_baseline) / self._rate_baseline

        # perbarui baseline (setelah menghitung deviasi)
        self._conf_baseline = self._ewma(self._conf_baseline, mean_conf)
        self._rate_baseline = self._ewma(self._rate_baseline, det_rate)
        self._n += 1

        if photo is None:
            from data.restore import analyze
            photo = analyze(frame.image)

        return Signals(
            frame_id=frame.frame_id,
            n_teacher=len(teacher_dets),
            n_student=len(student_dets),
            agreement=agree,
            disagreement=1.0 - agree,
            mean_conf=mean_conf,
            conf_drop=conf_drop,
            det_rate=det_rate,
            rate_change=rate_change,
            tta_loss=pseudo_labels.context.get("tta_loss"),
            luma_mean=float(photo.get("luma_mean", 0.0)),
            rms_contrast=float(photo.get("rms_contrast", 0.0)),
            noise_sigma=float(photo.get("noise_sigma", 0.0)),
            dynamic_range=float(photo.get("dynamic_range", 0.0)),
            extra={"n_alerts": len(alerts) if alerts else 0},
        )