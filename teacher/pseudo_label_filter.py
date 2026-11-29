"""Filter pseudo-label NGABUDI v2.

Ini modul yang paling menentukan kualitas belajar student. Di v1 filter hanya
melakukan `score >= 0.35` + NMS, yang menghasilkan label dengan presisi lumayan
tapi RECALL sangat bocor. Pada loss YOLO, objek yang tidak dilabeli =
background, sehingga setiap pejalan kaki yang terlewat secara aktif menghapus
kelas Pedestrian dari student. Itulah asal mAP 0.0000 di simulasi Anda.

Tujuh mekanisme yang ditambahkan:
  1. Ambang ADAPTIF per-kelas (kuantil skor historis) -- kelas langka tidak
     kelaparan label hanya karena skor absolutnya lebih rendah.
  2. Tiga tingkat: POSITIF / IGNORE / background. Kotak ragu-ragu masuk IGNORE
     dan loss-nya diredam, bukan diperlakukan sebagai background.
  3. Vote multi-view dari WBF sebagai syarat keandalan.
  4. Prior geometri adegan berkendara (rasio aspek, ukuran minimum, langit).
  5. Konsistensi temporal: deteksi harus bertahan lintas frame.
  6. Gerbang kualitas frame: frame anomali ditolak seluruhnya.
  7. Kalibrasi skor lewat statistik berjalan per-kelas.

BUG v1 yang diperbaiki di sini:
    areas = (boxes[: 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
             ^^^^^^^^^ slice BARIS, bukan kolom -> filter area salah total.
"""

from __future__ import annotations

from collections import deque
from typing import TYPE_CHECKING

import numpy as np

from config.config_base import PseudoLabelFilterConfig
from core.fusion import iou_matrix_np, nms_np
from core.types import Detection, PseudoLabelSet

if TYPE_CHECKING:                       # hindari menarik torch lewat vlod
    from teacher.vlod import Proposal


class _ClassScoreStats:
    """Statistik skor berjalan per-kelas untuk ambang adaptif."""

    def __init__(self, num_classes: int, maxlen: int = 512):
        self.hist = [deque(maxlen=maxlen) for _ in range(num_classes)]

    def observe(self, class_id: int, score: float):
        if 0 <= class_id < len(self.hist):
            self.hist[class_id].append(float(score))

    def quantile(self, class_id: int, q: float, warmup: int) -> float | None:
        if not (0 <= class_id < len(self.hist)):
            return None
        h = self.hist[class_id]
        if len(h) < warmup:
            return None
        return float(np.quantile(np.asarray(h), q))


class _TemporalTracker:
    """Pelacak IoU ringan untuk konsistensi antar-frame."""

    def __init__(self, window: int, iou_thresh: float):
        self.window = window
        self.iou_thresh = iou_thresh
        self.frames: deque[tuple[np.ndarray, np.ndarray]] = deque(maxlen=window)

    def hits(self, boxes: np.ndarray, class_ids: np.ndarray) -> np.ndarray:
        """Berapa frame sebelumnya yang memuat kotak serupa (kelas sama)."""
        n = len(boxes)
        counts = np.zeros(n, np.int64)
        if n == 0:
            return counts
        for prev_b, prev_c in self.frames:
            if len(prev_b) == 0:
                continue
            iou = iou_matrix_np(boxes, prev_b)
            same = (class_ids[:, None] == prev_c[None, :])
            counts += ((iou >= self.iou_thresh) & same).any(axis=1).astype(np.int64)
        return counts

    def push(self, boxes: np.ndarray, class_ids: np.ndarray):
        self.frames.append((boxes.copy(), class_ids.copy()))


class PseudoLabelFilter:
    def __init__(self,
                 cfg: PseudoLabelFilterConfig,
                 prompt_to_class: dict[int, int],
                 student_classes: list[str]):
        self.cfg = cfg
        self.prompt_to_class = dict(prompt_to_class)
        self.student_classes = list(student_classes)
        self._excluded = {student_classes.index(c)
                          for c in cfg.excluded_classes if c in student_classes}
        self._sky_exempt = {student_classes.index(c)
                            for c in cfg.sky_exempt_classes if c in student_classes}
        self.stats = _ClassScoreStats(len(student_classes))
        self.tracker = _TemporalTracker(cfg.temporal_window, cfg.temporal_iou)

    # ------------------------------------------------------------------ #
    def set_prompt_table(self, prompt_to_class: dict[int, int]):
        self.prompt_to_class = dict(prompt_to_class)

    def _pos_thresh(self, class_id: int) -> float:
        base = self.cfg.pos_thresh
        if not self.cfg.adaptive_thresh:
            return base
        q = self.stats.quantile(class_id, self.cfg.adaptive_quantile,
                                self.cfg.adaptive_warmup)
        if q is None:
            return base
        # Ambang adaptif tidak boleh lebih longgar dari lantai keamanan, dan
        # tidak boleh lebih ketat dari ambang dasar.
        return float(np.clip(min(base, q), self.cfg.adaptive_min, base))

    # ------------------------------------------------------------------ #
    def __call__(self, proposal: "Proposal", frame_id: int, image: np.ndarray,
                 context: dict | None = None) -> PseudoLabelSet:
        ctx = dict(context or {})
        h, w = image.shape[:2]

        boxes = np.asarray(proposal.boxes, np.float32).reshape(-1, 4)
        scores = np.asarray(proposal.scores, np.float32).reshape(-1)
        prompt_ids = np.asarray(proposal.class_ids, np.int64).reshape(-1)
        votes = (np.asarray(proposal.votes, np.int64).reshape(-1)
                 if len(proposal.votes) == len(boxes) else np.ones(len(boxes), np.int64))
        n_raw = len(boxes)

        # -- 1) petakan prompt -> class_id student, buang yang tak terpetakan --
        keep, class_ids = [], []
        for i, pid in enumerate(prompt_ids):
            cid = self.prompt_to_class.get(int(pid))
            if cid is None or cid in self._excluded:
                continue
            keep.append(i)
            class_ids.append(cid)
        if keep:
            k = np.array(keep, np.int64)
            boxes, scores, votes = boxes[k], scores[k], votes[k]
            class_ids = np.array(class_ids, np.int64)
        else:
            boxes = np.zeros((0, 4), np.float32)
            scores = np.zeros((0,), np.float32)
            votes = np.zeros((0,), np.int64)
            class_ids = np.zeros((0,), np.int64)

        # -- 2) buang kandidat di bawah lantai IGNORE --
        m = scores >= self.cfg.ignore_thresh
        boxes, scores, class_ids, votes = boxes[m], scores[m], class_ids[m], votes[m]

        # -- 3) prior geometri (BUG v1 diperbaiki: slicing kolom) --
        if len(boxes):
            bw = boxes[:, 2] - boxes[:, 0]
            bh = boxes[:, 3] - boxes[:, 1]
            area = bw * bh
            ar = np.maximum(bw, 1e-6) / np.maximum(bh, 1e-6)
            ok = (
                (area >= self.cfg.min_box_area)
                & (bw >= self.cfg.min_box_side)
                & (bh >= self.cfg.min_box_side)
                & (ar <= self.cfg.max_aspect_ratio)
                & (ar >= 1.0 / self.cfg.max_aspect_ratio)
            )
            if self.cfg.sky_prior:
                below_sky = boxes[:, 3] >= self.cfg.sky_frac * h
                exempt = np.isin(class_ids, list(self._sky_exempt)) if self._sky_exempt \
                    else np.zeros(len(boxes), bool)
                ok &= (below_sky | exempt)
            boxes, scores, class_ids, votes = boxes[ok], scores[ok], class_ids[ok], votes[ok]

        # -- 4) NMS per-kelas sebagai jaring pengaman setelah WBF --
        if len(boxes):
            idx = []
            for c in np.unique(class_ids):
                cm = np.where(class_ids == c)[0]
                idx.extend(cm[nms_np(boxes[cm], scores[cm], self.cfg.nms_iou)].tolist())
            idx = np.array(sorted(idx), np.int64)
            boxes, scores, class_ids, votes = boxes[idx], scores[idx], class_ids[idx], votes[idx]

        # -- 5) konsistensi temporal --
        if self.cfg.temporal_enabled and len(boxes):
            hits = self.tracker.hits(boxes, class_ids)
            self.tracker.push(boxes, class_ids)
        else:
            hits = np.zeros(len(boxes), np.int64)
            if self.cfg.temporal_enabled:
                self.tracker.push(boxes, class_ids)

        # -- 6) pisahkan POSITIF vs IGNORE --
        positives: list[Detection] = []
        ignores: list[Detection] = []
        for i in range(len(boxes)):
            cid = int(class_ids[i])
            sc = float(scores[i])
            self.stats.observe(cid, sc)

            thr = self._pos_thresh(cid)
            enough_votes = int(votes[i]) >= self.cfg.min_view_votes
            margin = getattr(self.cfg, "temporal_bypass_margin", 0.25)
            temporal_ok = (not self.cfg.temporal_enabled
                           or int(hits[i]) >= self.cfg.temporal_min_hits
                           or sc >= min(0.75, thr + margin))

            det = Detection(bbox=boxes[i].astype(np.float32), score=sc,
                            class_id=cid, class_name=self.student_classes[cid],
                            origin="teacher", votes=int(votes[i]))

            if sc >= thr and enough_votes and temporal_ok:
                positives.append(det)
            else:
                # Ragu-ragu: JANGAN jadikan background. Masuk region ignore.
                ignores.append(det)

        positives.sort(key=lambda d: d.score, reverse=True)
        overflow = positives[self.cfg.max_per_frame:]
        positives = positives[: self.cfg.max_per_frame]
        ignores.extend(overflow)

        # -- 7) gerbang kualitas frame --
        mean_score = float(np.mean([d.score for d in positives])) if positives else 0.0
        accepted = True
        reason = ""
        if self.cfg.frame_gate_enabled:
            if len(positives) > self.cfg.frame_gate_max_boxes:
                accepted, reason = False, "too_many_boxes"
            elif positives and mean_score < self.cfg.frame_gate_min_mean_score:
                accepted, reason = False, "low_mean_score"

        quality = 0.0
        if positives:
            vote_frac = np.mean([min(d.votes, proposal.n_views) / max(proposal.n_views, 1)
                                 for d in positives])
            quality = float(np.clip(0.5 * mean_score + 0.5 * vote_frac, 0.0, 1.0))

        # Histogram kelas per frame. Tanpa ini tidak ada cara membedakan
        # "teacher tidak pernah mengusulkan Pedestrian" dari "diusulkan tapi
        # student gagal mempelajarinya" -- dua kegagalan dengan obat berbeda.
        pos_hist: dict[int, int] = {}
        ign_hist: dict[int, int] = {}
        for d in positives:
            pos_hist[d.class_id] = pos_hist.get(d.class_id, 0) + 1
        for d in ignores:
            ign_hist[d.class_id] = ign_hist.get(d.class_id, 0) + 1

        ctx.update({
            "n_proposals_raw": n_raw,
            "n_pseudo_labels": len(positives),
            "n_ignore": len(ignores),
            "mean_score": round(mean_score, 4),
            "quality": round(quality, 4),
            "accepted": accepted,
            "gate_reason": reason,
            "pos_class_hist": pos_hist,
            "ignore_class_hist": ign_hist,
        })

        return PseudoLabelSet(frame_id=frame_id, image=image,
                              detections=positives, ignore_regions=ignores,
                              quality=quality, accepted=accepted, context=ctx)
