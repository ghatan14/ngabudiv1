"""Metrik stabilitas temporal -- BEBAS LABEL.

Garis bukti kedua untuk eksperimen video, dan satu-satunya yang sama sekali
tidak bergantung pada label acuan.

Idenya sederhana: pada video sungguhan, objek nyata bertahan lintas frame.
Detektor yang cocok dengan domainnya menghasilkan deteksi yang stabil; detektor
yang terpaksa menebak menghasilkan deteksi yang berkedip -- muncul satu frame,
hilang di frame berikutnya, muncul lagi. Kedipan itu bisa dihitung tanpa satu
pun anotasi.

DIUKUR SECARA PREQUENTIAL (uji-lalu-latih). Setiap frame dinilai memakai bobot
SEBELUM frame itu ikut memperbarui model, jadi tidak ada kebocoran sama sekali
dan tidak perlu menyisihkan data. Ini protokol baku untuk pembelajaran online,
dan pada kasus ini ia gratis: prediksi student memang sudah dihitung di setiap
frame oleh controller.

Tiga besaran yang dilaporkan:

  * flicker_rate  -- porsi deteksi yang TIDAK punya padanan di frame tetangga.
                     Turun = lebih stabil. Ini metrik utamanya.
  * frag_per_track-- rata-rata jumlah potongan track per objek yang dilacak.
                     Turun = objek yang sama tidak terus-menerus terputus.
  * agreement     -- kesesuaian student dengan teacher pada frame yang sama.
                     Naik berarti student mendekati teacher; berguna, tapi
                     JANGAN dipakai sebagai bukti akurasi -- teacher juga bisa
                     salah, dan student yang meniru galat teacher akan tampak
                     "membaik" di metrik ini.

BATAS. Stabilitas bukan akurasi. Detektor yang berhenti mendeteksi apa pun
punya flicker_rate sempurna. Karena itu `det_per_frame` dan `mean_conf` selalu
dilaporkan bersamanya: stabilitas yang naik sementara jumlah deteksi runtuh
adalah tanda model kolaps, bukan membaik.
"""

from __future__ import annotations

from collections import deque

import numpy as np

from core.geometry import iou_matrix_np


def _match(a, b, iou_thresh: float) -> np.ndarray:
    """Untuk tiap kotak di `a`, apakah ada padanan sekelas di `b`?"""
    n = len(a)
    hit = np.zeros(n, bool)
    if n == 0 or len(b) == 0:
        return hit
    ab = np.array([d.bbox for d in a], np.float32).reshape(-1, 4)
    bb = np.array([d.bbox for d in b], np.float32).reshape(-1, 4)
    iou = iou_matrix_np(ab, bb)
    ac = np.array([d.class_id for d in a], np.int64)
    bc = np.array([d.class_id for d in b], np.int64)
    same = ac[:, None] == bc[None, :]
    return ((iou >= iou_thresh) & same).any(axis=1)


class _Tracker:
    """Pelacak IoU greedy seminimal mungkin -- hanya untuk menghitung fragmen."""

    def __init__(self, iou_thresh: float = 0.4, max_gap: int = 2):
        self.iou_thresh = iou_thresh
        self.max_gap = max_gap
        self.tracks: list[dict] = []      # {box, cls, last_seen, n_seen}
        self.t = 0
        self.n_tracks = 0
        self.n_obs = 0

    def step(self, dets):
        self.t += 1
        self.n_obs += len(dets)
        alive = [tr for tr in self.tracks if self.t - tr["last_seen"] <= self.max_gap]
        if dets:
            db = np.array([d.bbox for d in dets], np.float32).reshape(-1, 4)
            dc = np.array([d.class_id for d in dets], np.int64)
            if alive:
                tb = np.array([tr["box"] for tr in alive], np.float32).reshape(-1, 4)
                tc = np.array([tr["cls"] for tr in alive], np.int64)
                iou = iou_matrix_np(db, tb)
                iou[dc[:, None] != tc[None, :]] = 0.0
            else:
                iou = np.zeros((len(dets), 0), np.float32)
            taken = set()
            for i in range(len(dets)):
                j = int(np.argmax(iou[i])) if iou.shape[1] else -1
                if j >= 0 and iou[i, j] >= self.iou_thresh and j not in taken:
                    alive[j]["box"] = db[i]
                    alive[j]["last_seen"] = self.t
                    alive[j]["n_seen"] += 1
                    taken.add(j)
                else:
                    alive.append({"box": db[i], "cls": int(dc[i]),
                                  "last_seen": self.t, "n_seen": 1})
                    self.n_tracks += 1
        self.tracks = alive

    def stats(self) -> dict:
        if self.n_tracks == 0:
            return {"n_tracks": 0, "obs_per_track": 0.0}
        return {"n_tracks": self.n_tracks,
                "obs_per_track": round(self.n_obs / self.n_tracks, 3)}


class TemporalStability:
    """Akumulator prequential. Diberi makan satu frame pada satu waktu."""

    def __init__(self, iou_thresh: float = 0.5, window: int = 2):
        self.iou_thresh = iou_thresh
        self.window = window
        self.prev: deque = deque(maxlen=window)
        self.n_det = 0
        self.n_flicker = 0
        self.confs: list[float] = []
        self.per_frame: list[int] = []
        self.agree: list[float] = []
        self.tracker = _Tracker()

    def observe(self, student_dets, teacher_dets=None):
        self.per_frame.append(len(student_dets))
        self.confs.extend(float(d.score) for d in student_dets)

        if self.prev:
            hit = np.zeros(len(student_dets), bool)
            for p in self.prev:
                hit |= _match(student_dets, p, self.iou_thresh)
            self.n_det += len(student_dets)
            self.n_flicker += int((~hit).sum())
        self.prev.append(list(student_dets))
        self.tracker.step(student_dets)

        if teacher_dets is not None:
            t, s = len(teacher_dets), len(student_dets)
            if t == 0 and s == 0:
                self.agree.append(1.0)
            elif t == 0 or s == 0:
                self.agree.append(0.0)
            else:
                m = _match(teacher_dets, student_dets, self.iou_thresh)
                self.agree.append(2.0 * float(m.sum()) / (t + s))

    def summary(self) -> dict:
        out = {
            "flicker_rate": round(self.n_flicker / self.n_det, 4) if self.n_det else None,
            "det_per_frame": round(float(np.mean(self.per_frame)), 3) if self.per_frame else 0.0,
            "mean_conf": round(float(np.mean(self.confs)), 4) if self.confs else 0.0,
            "n_det": self.n_det,
        }
        out.update(self.tracker.stats())
        if self.agree:
            out["agreement"] = round(float(np.mean(self.agree)), 4)
        return out


def interpret(first: dict, last: dict) -> list[str]:
    """Terjemahkan perubahan antar-segmen menjadi kalimat yang bisa dipakai."""
    msg = []
    f0, f1 = first.get("flicker_rate"), last.get("flicker_rate")
    d0, d1 = first.get("det_per_frame", 0), last.get("det_per_frame", 0)
    if f0 is not None and f1 is not None:
        if f1 < f0 * 0.9 and d1 >= d0 * 0.8:
            msg.append("Kedipan TURUN tanpa kehilangan jumlah deteksi -> "
                       "deteksi menjadi lebih stabil secara temporal.")
        elif f1 < f0 * 0.9 and d1 < d0 * 0.8:
            msg.append("Kedipan turun TAPI jumlah deteksi ikut runtuh -> "
                       "tanda model berhenti mendeteksi, bukan membaik.")
        elif f1 > f0 * 1.1:
            msg.append("Kedipan NAIK -> adaptasi membuat keluaran makin labil.")
        else:
            msg.append("Kedipan relatif datar.")
    if d1 < d0 * 0.5:
        msg.append("PERINGATAN: deteksi per frame turun lebih dari separuh; "
                   "periksa apakah terjadi keruntuhan kelas.")
    return msg
