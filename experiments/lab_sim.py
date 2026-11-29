"""Simulasi skala lab NGABUDI (v2.1).

Perubahan v2.1 terhadap v2 -- ketiganya lahir dari hasil baseline pertama
(0.8035 / 0.6616 / 0.9607 dengan ukuran task 5491 / 66 / 429):

  1. VAL BEBAS KEBOCORAN. Frame val kini diambil HANYA dari split val
     `prepare_kitti.py`, dan frame online HANYA dari split train-nya. Pada v2,
     val diambil sebagai 20% pertama stem terurut per task -- pembelahan yang
     berbeda dari `data/kitti.py`, sehingga sekitar 80% frame val sudah dipakai
     melatih base model. Itulah asal mAP Pedestrian 0.9607 yang mustahil.

  2. PENUGASAN FRAME BERDASARKAN KELAS TERLANGKA. Sebuah frame kini masuk ke
     task dari kelas TERLANGKA yang dikandungnya, bukan task pertama yang
     kebetulan cocok. Karena Car hadir di hampir setiap frame KITTI, aturan v2
     membuat task 0 menyerap 6863 dari ~7481 frame dan menyisakan 82 frame untuk
     task 1 -- mAP atas 16 frame val hanyalah derau.

  3. KELAS TANPA PROMPT DIKECUALIKAN DARI EVALUASI. `Misc` tidak punya frasa
     open-vocabulary yang bermakna, jadi teacher tidak akan pernah
     mengusulkannya. Menilainya berarti menghukum sistem atas sesuatu yang
     mustahil dipelajari.

Tambahan: `--class-order vru` yang mengelompokkan kelas menurut narasi AV --
kendaraan umum, lalu kendaraan besar, lalu pengguna jalan rentan.
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass, field

import numpy as np

from config.config_base import (CLASS_PROMPTS_MULTI, NGABUDI_VERSION,
                                default_config)
from core.types import Frame
from data.kitti import parse_kitti_label
from data.shift import PhotometricShift, shift_for_task
from data.splits import base_train_val_stems, verify_no_leak
from eval.continual import ContinualMetrics
from eval.metrics import evaluate_detections
from sacps.controller import SACPSController


@dataclass
class LabTask:
    online: list[str]
    val: list[str]
    active_class_ids: list[int]
    eval_class_ids: list[int]
    shift: PhotometricShift = field(default_factory=PhotometricShift)


# ------------------------------------------------------------------------- #
def _image_path(cfg, stem):
    base = os.path.join(cfg.dataset.root, cfg.dataset.split, cfg.dataset.image_subdir)
    for ext in (".png", ".jpg", ".jpeg"):
        p = os.path.join(base, stem + ext)
        if os.path.isfile(p):
            return p
    return None


def _label_path(cfg, stem):
    return os.path.join(cfg.dataset.root, cfg.dataset.split,
                        cfg.dataset.label_subdir, stem + ".txt")


def _classes_per_stem(cfg, stems, class_index) -> dict[str, set[int]]:
    return {s: {d.class_id
                for d in parse_kitti_label(_label_path(cfg, s), class_index)}
            for s in stems}


def _promptable(class_names) -> set[int]:
    """Kelas yang punya minimal satu frasa prompt open-vocabulary."""
    return {i for i, c in enumerate(class_names) if CLASS_PROMPTS_MULTI.get(c)}


# ------------------------------------------------------------------------- #
# Pengelompokan kelas
# ------------------------------------------------------------------------- #
VRU_GROUPS = [
    ["Car", "Van"],                                   # kendaraan umum
    ["Truck", "Tram"],                                # kendaraan besar
    ["Pedestrian", "Cyclist", "Person_sitting"],      # pengguna jalan rentan
]


def _class_groups(order: str, T: int, class_names, freq: dict[int, int],
                  eligible: set[int]) -> list[list[int]]:
    idx = {c: i for i, c in enumerate(class_names)}

    if order == "vru":
        if T != 3:
            print(f"[lab] --class-order vru hanya untuk --tasks 3 (diminta {T}); "
                  f"beralih ke 'frequency'.")
        else:
            groups = [[idx[c] for c in g
                       if idx[c] in eligible and freq.get(idx[c], 0) > 0]
                      for g in VRU_GROUPS]
            if all(groups):
                return groups
            print("[lab] sebagian grup VRU kosong pada dataset ini; "
                  "beralih ke 'frequency'.")

    ranked = sorted([c for c in eligible if freq.get(c, 0) > 0],
                    key=lambda c: freq[c], reverse=True)
    if order == "interleave":
        groups = [ranked[i::T] for i in range(T)]
    else:  # frequency: potongan kontigu, dari tersering ke terlangka
        size = max(1, len(ranked) // T)
        groups = [ranked[i * size:(i + 1) * size] for i in range(T)]
        if len(ranked) > T * size:
            groups[-1].extend(ranked[T * size:])
    return [g for g in groups if g]


def _assign_by_rarest(stems, stem_classes, groups, freq) -> list[list[str]]:
    """
    Tugaskan tiap frame ke task dari kelas TERLANGKA yang dikandungnya.

    Ini yang menyeimbangkan ukuran task. Frame berisi Car + Pedestrian masuk ke
    task Pedestrian, karena di situlah nilai belajarnya berada; Car sudah
    terwakili di ribuan frame lain.
    """
    task_of_class = {c: t for t, g in enumerate(groups) for c in g}
    buckets: list[list[str]] = [[] for _ in groups]
    for s in stems:
        cand = [c for c in stem_classes.get(s, ()) if c in task_of_class]
        if not cand:
            continue
        rarest = min(cand, key=lambda c: freq.get(c, 0))
        buckets[task_of_class[rarest]].append(s)
    return [sorted(b) for b in buckets]


# ------------------------------------------------------------------------- #
def build_class_incremental(cfg, train_stems, val_stems, T, max_per_task,
                            max_val_per_task, class_names, order="vru",
                            cumulative_vocab=True):
    class_index = {c: i for i, c in enumerate(class_names)}
    eligible = _promptable(class_names)

    tr_classes = _classes_per_stem(cfg, train_stems, class_index)
    va_classes = _classes_per_stem(cfg, val_stems, class_index)

    freq: dict[int, int] = {}
    for cs in tr_classes.values():
        for c in cs:
            freq[c] = freq.get(c, 0) + 1

    groups = _class_groups(order, T, class_names, freq, eligible)
    tr_buckets = _assign_by_rarest(train_stems, tr_classes, groups, freq)
    va_buckets = _assign_by_rarest(val_stems, va_classes, groups, freq)

    tasks, cumulative = [], []
    for t, new_ids in enumerate(groups):
        cumulative.extend(new_ids)
        online = tr_buckets[t][:max_per_task] if max_per_task > 0 else tr_buckets[t]
        val = va_buckets[t][:max_val_per_task] if max_val_per_task > 0 else va_buckets[t]
        active = list(cumulative) if cumulative_vocab else list(new_ids)
        tasks.append(LabTask(online, val, active, list(new_ids)))
    return tasks


def build_sequential(cfg, train_stems, val_stems, T, max_per_task,
                     max_val_per_task, class_names):
    eligible = sorted(_promptable(class_names))
    st = max(1, len(train_stems) // T)
    sv = max(1, len(val_stems) // T)
    tasks = []
    for t in range(T):
        online = train_stems[t * st:(t + 1) * st]
        val = val_stems[t * sv:(t + 1) * sv]
        if max_per_task > 0:
            online = online[:max_per_task]
        if max_val_per_task > 0:
            val = val[:max_val_per_task]
        tasks.append(LabTask(online, val, eligible, eligible))
    return tasks


def build_condition_shift(cfg, train_stems, val_stems, T, max_per_task,
                          max_val_per_task, class_names, seed):
    tasks = build_sequential(cfg, train_stems, val_stems, T, max_per_task,
                             max_val_per_task, class_names)
    for t, tk in enumerate(tasks):
        tk.shift = shift_for_task(t, T, seed)
    return tasks


# ------------------------------------------------------------------------- #
def _evaluate_task(student, cfg, task: LabTask, class_names,
                   use_ema: bool | None = None, detail: bool = False):
    import cv2

    class_index = {c: i for i, c in enumerate(class_names)}
    preds, gts = [], []
    for s in task.val:
        ip = _image_path(cfg, s)
        if ip is None:
            continue
        bgr = cv2.imread(ip)
        if bgr is None:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        if not task.shift.is_identity:
            rgb = task.shift.apply(rgb)
        preds.append(student.predict_for_eval(rgb, use_ema=use_ema))
        gts.append(parse_kitti_label(_label_path(cfg, s), class_index))

    if not preds:
        return (0.0, {}) if detail else 0.0
    res = evaluate_detections(preds, gts, len(class_names), class_names, iou_thresh=0.5)
    aps = [res["per_class"][class_names[c]]["ap"]
           for c in task.eval_class_ids
           if res["per_class"][class_names[c]]["n_gt"] > 0]
    score = float(np.mean(aps)) if aps else 0.0
    if not detail:
        return score
    # skor maksimum yang pernah dikeluarkan model untuk tiap kelas target --
    # membedakan "kelas tidak pernah menyala" dari "menyala tapi salah tempat"
    best = {c: 0.0 for c in task.eval_class_ids}
    for img_preds in preds:
        for d in img_preds:
            if d.class_id in best and d.score > best[d.class_id]:
                best[d.class_id] = float(d.score)
    info = {class_names[c]: {
        "ap": res["per_class"][class_names[c]]["ap"],
        "n_gt": res["per_class"][class_names[c]]["n_gt"],
        "skor_maks": round(best[c], 5)} for c in task.eval_class_ids}
    return score, info


class TaskStats:
    """Rekap kualitas pseudo-label dan pelatihan per task.

    Tanpa ini, satu-satunya sinyal yang terlihat adalah mAP akhir -- yang tidak
    bisa membedakan "teacher menghasilkan label buruk" dari "trainer merusak
    bobot". Kedua kegagalan itu menuntut perbaikan yang sangat berbeda.
    """

    def __init__(self, n_classes: int):
        self.n_frames = 0
        self.n_accepted = 0
        self.pl_counts: list[int] = []
        self.ign_counts: list[int] = []
        self.qualities: list[float] = []
        self.class_hist = np.zeros(n_classes, np.int64)
        self.ignore_hist = np.zeros(n_classes, np.int64)
        self.trained_hist = np.zeros(n_classes, np.int64)
        self.updates: list[dict] = []
        self.guard_status: dict[str, int] = {}
        self.peaks: list[dict] = []          # kurva pemerolehan per update

    def observe(self, rec: dict):
        self.n_frames += 1
        sig = rec["signals"]
        if sig.get("pl_accepted"):
            self.n_accepted += 1
        self.pl_counts.append(int(sig.get("n_teacher", 0)))
        self.ign_counts.append(int(sig.get("n_ignore", 0)))
        self.qualities.append(float(sig.get("pl_quality", 0.0)))

        # v2.6: histogram datang lewat `signals`. Di v2.5 pemanggil harus
        # mengoper `pls` yang tidak pernah dikembalikan controller, sehingga
        # laporan selalu mencetak "kelas pseudo-label: (kosong)".
        for c, n in (sig.get("pos_class_hist") or {}).items():
            if 0 <= int(c) < len(self.class_hist):
                self.class_hist[int(c)] += int(n)
        for c, n in (sig.get("ignore_class_hist") or {}).items():
            if 0 <= int(c) < len(self.ignore_hist):
                self.ignore_hist[int(c)] += int(n)

        u = rec.get("event", {}).get("update")
        if u and "det_loss" in u:
            self.updates.append(u)
            g = (u.get("guard") or {}).get("status", "-")
            self.guard_status[g] = self.guard_status.get(g, 0) + 1
            for c, n in (u.get("bt_classes") or {}).items():
                if 0 <= int(c) < len(self.trained_hist):
                    self.trained_hist[int(c)] += int(n)
            if u.get("cls_peak"):
                self.peaks.append(u["cls_peak"])

    @staticmethod
    def _hist_line(hist, class_names, k=6) -> str:
        top = np.argsort(-hist)[:k]
        s = ", ".join(f"{class_names[c]}={hist[c]}" for c in top if hist[c] > 0)
        return s or "(kosong)"

    def report(self, class_names, eval_class_ids=None) -> str:
        if not self.n_frames:
            return "  (tidak ada frame)"
        pl = np.array(self.pl_counts)
        lines = [
            f"  frame={self.n_frames} diterima={self.n_accepted} "
            f"({100.0 * self.n_accepted / self.n_frames:.0f}%)",
            f"  pseudo-label/frame: rata2={pl.mean():.2f} median={np.median(pl):.0f} "
            f"maks={pl.max()} nol={(pl == 0).sum()}",
            f"  ignore/frame={np.mean(self.ign_counts):.2f}  "
            f"kualitas={np.mean(self.qualities):.3f}",
            f"  POSITIF per kelas : {self._hist_line(self.class_hist, class_names)}",
            f"  IGNORE  per kelas : {self._hist_line(self.ignore_hist, class_names)}",
        ]

        # Pemeriksaan paling penting untuk skenario class-incremental:
        # apakah kelas TARGET task ini pernah masuk batch pelatihan sama sekali?
        if eval_class_ids:
            tot_pos = sum(int(self.class_hist[c]) for c in eval_class_ids)
            tot_ign = sum(int(self.ignore_hist[c]) for c in eval_class_ids)
            names = "/".join(class_names[c] for c in eval_class_ids)
            lines.append(f"  kelas target task ini ({names}): "
                         f"POSITIF={tot_pos}  IGNORE={tot_ign}")
            if tot_pos == 0:
                lines.append("    !! NOL label positif untuk kelas target. "
                             "Student TIDAK MUNGKIN mempelajarinya; masalahnya "
                             "ada di TEACHER/FILTER, bukan di trainer.")
            elif tot_ign > 3 * max(tot_pos, 1):
                lines.append("    !! Sebagian besar deteksi kelas target turun "
                             "ke IGNORE. Longgarkan pos_thresh / matikan "
                             "gerbang temporal.")

        if self.updates:
            det = np.array([u["det_loss"] for u in self.updates], float)
            kd = np.array([np.nan if u.get("kd_loss") is None else u["kd_loss"]
                           for u in self.updates], float)
            half = max(1, len(det) // 2)
            second = det[half:] if len(det) > half else det[-1:]
            kd_txt = ("mati" if np.all(np.isnan(kd))
                      else f"{np.nanmean(kd):.3f}")
            lrs = [u.get("lr") for u in self.updates if u.get("lr") is not None]
            lines.append(
                f"  update={len(self.updates)}  det_loss {det[:half].mean():.3f}"
                f" -> {second.mean():.3f}  kd {kd_txt}")
            if lrs:
                lines.append(f"  lr: awal={lrs[0]:.2e} akhir={lrs[-1]:.2e}")
                if lrs[-1] < lrs[0] * 0.2:
                    lines.append("    !! lr runtuh -- guard terlalu agresif.")
            lines.append(f"  latih per kelas   : "
                         f"{self._hist_line(self.trained_hist, class_names)}")
            # KURVA PEMEROLEHAN: skor puncak kelas target di awal vs akhir task.
            # Inilah pengukuran yang membedakan "butuh anggaran optimisasi lebih
            # besar" (naik, tapi belum sampai) dari "ada yang menghalangi"
            # (datar). Diambil langsung dari keluaran head, praktis gratis.
            if self.peaks and eval_class_ids:
                k = max(1, len(self.peaks) // 5)
                first = self.peaks[0]
                last = self.peaks[-1]
                mid = self.peaks[len(self.peaks) // 2]
                parts = []
                for c in eval_class_ids:
                    a = float(first.get(c, first.get(str(c), 0.0)) or 0.0)
                    m = float(mid.get(c, mid.get(str(c), 0.0)) or 0.0)
                    z = float(last.get(c, last.get(str(c), 0.0)) or 0.0)
                    parts.append(f"{class_names[c]} {a:.4f}->{m:.4f}->{z:.4f}")
                lines.append("  puncak skor kelas target (awal->tengah->akhir): "
                             + " | ".join(parts))
                grew = any(
                    float(last.get(c, last.get(str(c), 0.0)) or 0.0) >
                    3.0 * max(float(first.get(c, first.get(str(c), 0.0)) or 0.0),
                              1e-6)
                    for c in eval_class_ids)
                lines.append("    -> " + ("NAIK: arah benar, anggaran optimisasi "
                                          "belum cukup. Naikkan --lr / "
                                          "--inner-steps / turunkan "
                                          "--update-interval."
                                          if grew else
                                          "DATAR: menambah anggaran tidak akan "
                                          "menolong; ada yang menghalangi."))
            lines.append(f"  guard: {self.guard_status}")
        else:
            lines.append("  update=0  <-- student tidak pernah dilatih")
        return "\n".join(lines)


def _iter_frames(paths, shift=None, start_id: int = 0):
    """Baca frame langsung dari daftar path.

    `UnlabeledFrameStream` menyelesaikan sumber lewat `os.path.isdir()` sehingga
    hanya menerima string; mengopernya sebuah list melempar TypeError. Task di
    sini adalah himpunan stem yang tersebar, bukan direktori, jadi lebih bersih
    membaca sendiri daripada memaksakan abstraksi stream.

    `start_id` membuat frame_id terus menaik lintas task. Kalau di-reset tiap
    task, `warmup_frames` SACPS akan menekan deteksi drift tepat di batas task
    -- justru saat drift paling nyata dan paling perlu direspons.
    """
    import cv2

    for i, path in enumerate(paths):
        bgr = cv2.imread(path)
        if bgr is None:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        if shift is not None and not shift.is_identity:
            rgb = shift.apply(rgb)
        yield Frame(image=rgb, frame_id=start_id + i, source=path)


def _make_oracle(cfg, class_names, active_class_ids):
    """Kait `label_override`: ganti pseudo-label dengan GT KITTI.

    Ini eksperimen pemisah yang paling menentukan. Kegagalan "kelas baru tetap
    0.0000" punya DUA sebab yang gejalanya identik pada mAP akhir:

        (a) teacher tidak pernah mengusulkan kelas itu (masalah persepsi), atau
        (b) trainer tidak mampu memasangnya ke head tanpa merusak kelas lama
            (masalah continual learning).

    Dengan label sempurna, (a) hilang. Kalau mAP kelas baru NAIK, teacher/
    filter-lah yang harus diperbaiki. Kalau tetap nol, trainer-lah masalahnya.
    Menjalankan satu run ini menghemat berhari-hari menebak.
    """
    import cv2  # noqa: F401  (dipakai pemanggil)

    class_index = {c: i for i, c in enumerate(class_names)}
    active = set(active_class_ids)

    def override(frame, pls):
        stem = os.path.splitext(os.path.basename(frame.source))[0]
        dets = [d for d in parse_kitti_label(_label_path(cfg, stem), class_index)
                if d.class_id in active]
        for d in dets:
            d.origin, d.score, d.votes = "gt", 1.0, 1
        pls.detections = dets
        pls.ignore_regions = []
        pls.quality = 1.0
        pls.accepted = bool(dets)
        pls.context["pos_class_hist"] = {d.class_id: 1 for d in dets} and {
            c: sum(1 for d in dets if d.class_id == c)
            for c in {d.class_id for d in dets}}
        pls.context["ignore_class_hist"] = {}
        return pls

    return override


def _audit_teacher(controller, cfg, task: LabTask, class_names, n_frames: int):
    """Bandingkan pseudo-label POSITIF dengan GT: recall & presisi per kelas.

    Dijalankan SEBELUM pelatihan, jadi menjawab "apakah teacher open-vocab
    sanggup melihat kelas ini sama sekali" tanpa menunggu satu run penuh.
    """
    import cv2

    from core.geometry import iou_matrix_np

    class_index = {c: i for i, c in enumerate(class_names)}
    tp = np.zeros(len(class_names), np.int64)
    n_pred = np.zeros(len(class_names), np.int64)
    n_gt = np.zeros(len(class_names), np.int64)
    n_ign = np.zeros(len(class_names), np.int64)

    stems = task.online[:n_frames]
    for s in stems:
        ip = _image_path(cfg, s)
        if ip is None:
            continue
        bgr = cv2.imread(ip)
        if bgr is None:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        if not task.shift.is_identity:
            rgb = task.shift.apply(rgb)
        frame = Frame(image=rgb, frame_id=-1, source=ip)
        pls = controller.teacher.process(frame, student=controller.student)
        gts = parse_kitti_label(_label_path(cfg, s), class_index)

        for d in pls.ignore_regions:
            n_ign[d.class_id] += 1
        for c in range(len(class_names)):
            g = [d for d in gts if d.class_id == c]
            p = [d for d in pls.detections if d.class_id == c]
            n_gt[c] += len(g)
            n_pred[c] += len(p)
            if not g or not p:
                continue
            iou = iou_matrix_np(np.array([d.bbox for d in p], np.float32),
                                np.array([d.bbox for d in g], np.float32))
            used = set()
            for i in range(len(p)):
                j = int(np.argmax(iou[i]))
                if iou[i, j] >= 0.5 and j not in used:
                    tp[c] += 1
                    used.add(j)

    print(f"\n-- AUDIT TEACHER ({len(stems)} frame) --")
    print(f"  {'kelas':<16}{'GT':>6}{'POS':>7}{'TP':>6}{'recall':>9}"
          f"{'presisi':>9}{'IGNORE':>8}")
    for c, name in enumerate(class_names):
        if n_gt[c] == 0 and n_pred[c] == 0:
            continue
        rec = tp[c] / n_gt[c] if n_gt[c] else 0.0
        pre = tp[c] / n_pred[c] if n_pred[c] else 0.0
        flag = "  <-- BUTA" if (n_gt[c] >= 10 and rec < 0.05) else ""
        print(f"  {name:<16}{n_gt[c]:>6}{n_pred[c]:>7}{tp[c]:>6}"
              f"{rec:>9.3f}{pre:>9.3f}{n_ign[c]:>8}{flag}")
    print("  recall rendah + IGNORE tinggi = filter terlalu ketat.")
    print("  recall rendah + IGNORE rendah = teacher memang tidak melihatnya "
          "(perbaiki prompt / bobot VLOD).")


def _seed_buffer(controller, cfg, task: LabTask, class_names, n_max: int):
    import cv2

    class_index = {c: i for i, c in enumerate(class_names)}
    active = set(task.active_class_ids)
    pairs = []
    for s in task.online[:n_max]:
        ip = _image_path(cfg, s)
        if ip is None:
            continue
        bgr = cv2.imread(ip)
        if bgr is None:
            continue
        dets = [d for d in parse_kitti_label(_label_path(cfg, s), class_index)
                if d.class_id in active]
        if dets:
            pairs.append((cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), dets))
    return controller.trainer.seed_buffer_from_gt(pairs, task_id=0)


# ------------------------------------------------------------------------- #
def main():
    p = argparse.ArgumentParser(description="Simulasi skala lab NGABUDI v2.1")
    p.add_argument("--scenario", required=True,
                   choices=["sequential", "condition_shift",
                            "class_incremental", "vocabulary_expansion"])
    p.add_argument("--root", default=None)
    p.add_argument("--split", default="training")
    p.add_argument("--weights", default=None)
    p.add_argument("--tasks", type=int, default=3)
    p.add_argument("--class-order", default="vru",
                   choices=["vru", "frequency", "interleave"])
    p.add_argument("--max-per-task", type=int, default=0,
                   help="batas frame online per task (0 = semua). "
                        "Gunakan 600-1000 saat iterasi.")
    p.add_argument("--max-val-per-task", type=int, default=250,
                   help="batas frame val per task; 0 = semua")
    p.add_argument("--no-replay", action="store_true")
    p.add_argument("--no-kd", action="store_true")
    p.add_argument("--no-fusion", action="store_true")
    p.add_argument("--no-guard", action="store_true",
                   help="matikan rollback guard (ablasi)")
    p.add_argument("--temporal", action="store_true",
                   help="nyalakan gerbang konsistensi temporal. HANYA sah bila "
                        "frame benar-benar berurutan (KITTI raw/tracking). "
                        "Pada KITTI object detection ini menjatuhkan ~99% "
                        "deteksi kelas baru ke IGNORE.")
    p.add_argument("--pos-thresh", type=float, default=None,
                   help="timpa filter.pos_thresh")
    # --- knop anggaran optimisasi (untuk sweep, tanpa mengedit kode) ---
    p.add_argument("--lr", type=float, default=None,
                   help="timpa trainer.lr")
    p.add_argument("--inner-steps", type=int, default=None,
                   help="langkah gradien per pemicuan update")
    p.add_argument("--update-interval", type=int, default=None,
                   help="frame antar update terjadwal (kecil = lebih banyak "
                        "update per task)")
    p.add_argument("--batch-cap", type=int, default=None)
    p.add_argument("--replay-frac", type=float, default=None,
                   help="porsi maksimum batch yang boleh diisi replay (0..1)")
    p.add_argument("--head-lr-mult", type=float, default=None)
    p.add_argument("--oracle-labels", action="store_true",
                   help="ganti pseudo-label dengan GT KITTI (kosakata aktif "
                        "saja). BATAS ATAS sistem: kalau kelas baru TETAP "
                        "tidak terpelajari di sini, masalahnya di trainer, "
                        "bukan di teacher.")
    p.add_argument("--audit", type=int, default=0,
                   help="audit recall/presisi teacher terhadap GT pada N frame "
                        "pertama tiap task, lalu lanjut.")
    p.add_argument("--audit-only", action="store_true",
                   help="hanya jalankan audit teacher, tanpa pelatihan.")
    p.add_argument("--eval-raw", action="store_true",
                   help="evaluasi model MENTAH di samping model EMA. Memisahkan "
                        "'student tidak belajar' dari 'EMA terlalu lambat "
                        "sehingga pembelajaran belum sampai ke model yang "
                        "dinilai'.")
    p.add_argument("--activate-classes", action="store_true",
                   help="setel ulang bias head kelas baru ke prior inisialisasi "
                        "Ultralytics. DEFAULT MATI: bukti dari run Anda "
                        "menunjukkan bias BUKAN penghambatnya (Car mencapai "
                        "AP 0.82 dengan bias -9.36, lebih rendah dari prior). "
                        "Menaikkannya justru berisiko menambah deteksi palsu. "
                        "Bias tetap DILAPORKAN per kelas apa pun pilihannya.")
    p.add_argument("--seed-gt", type=int, default=64)
    p.add_argument("--baseline-only", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", default=None)
    args = p.parse_args()

    cfg = default_config()
    if args.root:
        cfg.dataset.root = args.root
    cfg.dataset.split = args.split
    if args.weights:
        cfg.student.weights = args.weights
    if args.no_replay:
        cfg.adaer.capacity = 0
    if args.no_kd:
        cfg.trainer.kd_weight = 0.0
    if args.no_fusion:
        cfg.fusion.enabled = False
    if args.no_guard:
        cfg.trainer.guard_enabled = False
    cfg.filter.temporal_enabled = bool(args.temporal)
    if args.pos_thresh is not None:
        cfg.filter.pos_thresh = float(args.pos_thresh)
    if args.lr is not None:
        cfg.trainer.lr = float(args.lr)
        cfg.trainer.lr_min = float(args.lr) / 10.0
    if args.inner_steps is not None:
        cfg.trainer.inner_steps = int(args.inner_steps)
    if args.update_interval is not None:
        cfg.sacps.update_interval = int(args.update_interval)
    if args.batch_cap is not None:
        cfg.trainer.batch_cap = int(args.batch_cap)
    if args.replay_frac is not None:
        cfg.trainer.replay_frac = float(args.replay_frac)
    if args.head_lr_mult is not None:
        cfg.trainer.head_lr_mult = float(args.head_lr_mult)

    class_names = cfg.student_classes

    # SIDIK JARI KONFIGURASI. Baris pertama keluaran, sengaja: kalau salah satu
    # angka di sini tidak sesuai harapan, hentikan run sekarang -- salinan repo
    # yang dipakai bukan yang Anda kira.
    print(f"[ngabudi] v{NGABUDI_VERSION}  lr={cfg.trainer.lr:.1e} "
          f"lr_min={cfg.trainer.lr_min:.1e} head_lr_mult={cfg.trainer.head_lr_mult} "
          f"replay_frac={cfg.trainer.replay_frac} batch_cap={cfg.trainer.batch_cap}")
    print(f"[ngabudi] ema_decay={cfg.trainer.ema_decay} "
          f"ema_warmup={cfg.trainer.ema_warmup}/task  "
          f"guard(tol={cfg.trainer.guard_tolerance} pat={cfg.trainer.guard_patience} "
          f"grace={cfg.trainer.guard_grace_updates})  "
          f"update_interval={cfg.sacps.update_interval} "
          f"inner_steps={cfg.trainer.inner_steps}")
    print(f"[ngabudi] filter(pos={cfg.filter.pos_thresh} "
          f"temporal={cfg.filter.temporal_enabled} "
          f"wbf_damping={cfg.vlod.wbf_vote_damping})  "
          f"kd(w={cfg.trainer.kd_weight} strict={cfg.trainer.kd_strict})")

    # ---- split bebas kebocoran, identik dengan prepare_kitti.py ----
    train_stems, val_stems = base_train_val_stems(cfg)
    leak = verify_no_leak(train_stems, val_stems)
    print(f"[split] train={leak['n_train']} val={leak['n_val']} "
          f"overlap={leak['n_overlap']} "
          f"({'BERSIH' if leak['clean'] else 'BOCOR'})")
    print(f"[split] frame val TIDAK PERNAH dipakai melatih base model "
          f"(replika pembelahan prepare_kitti.py, seed={cfg.dataset.seed}, "
          f"ratio={cfg.dataset.val_ratio})")

    skipped = [c for c in class_names if not CLASS_PROMPTS_MULTI.get(c)]
    if skipped:
        print(f"[lab] dikecualikan dari kurikulum & evaluasi "
              f"(tanpa prompt open-vocab): {skipped}")

    if args.scenario == "sequential":
        tasks = build_sequential(cfg, train_stems, val_stems, args.tasks,
                                 args.max_per_task, args.max_val_per_task, class_names)
    elif args.scenario == "condition_shift":
        tasks = build_condition_shift(cfg, train_stems, val_stems, args.tasks,
                                      args.max_per_task, args.max_val_per_task,
                                      class_names, args.seed)
    else:
        tasks = build_class_incremental(cfg, train_stems, val_stems, args.tasks,
                                        args.max_per_task, args.max_val_per_task,
                                        class_names, order=args.class_order,
                                        cumulative_vocab=True)

    T = len(tasks)
    print(f"\nSkenario: {args.scenario} | {T} task | urutan={args.class_order} | "
          f"replay={'OFF' if args.no_replay else 'ON'} "
          f"kd={'OFF' if args.no_kd else 'ON'} "
          f"fusi={'OFF' if args.no_fusion else 'ON'}")
    for t, tk in enumerate(tasks):
        warn = "  <-- val terlalu kecil, mAP akan berderau" if len(tk.val) < 50 else ""
        print(f"  task {t}: online={len(tk.online)} val={len(tk.val)} "
              f"eval_cls={[class_names[c] for c in tk.eval_class_ids]}{warn}")

    controller = SACPSController.from_config(cfg)

    print("\n===== BASELINE (model beku, tanpa adaptasi) =====")
    base_scores = []
    for j, tk in enumerate(tasks):
        sc = _evaluate_task(controller.student, cfg, tk, class_names)
        base_scores.append(sc)
        print(f"   mAP task {j} = {sc:.4f}  "
              f"[{', '.join(class_names[c] for c in tk.eval_class_ids)}]")
    if max(base_scores) == 0.0:
        print("   !! Seluruh baseline nol -> masalah pada checkpoint atau "
              "pemetaan kelas, BUKAN pada continual learning.")
    if args.baseline_only:
        return

    cm = ContinualMetrics(T)
    cm.set_baseline(base_scores)

    frame_offset = 0
    for t, task in enumerate(tasks):
        controller.begin_task(task_id=t)
        controller.teacher.adapt_teacher(task.active_class_ids)

        if args.audit > 0 or args.audit_only:
            _audit_teacher(controller, cfg, task, class_names,
                           args.audit or 60)
            if args.audit_only:
                continue

        # --- buka slot head untuk kelas yang BARU masuk kosakata ---
        new_ids = [c for c in task.eval_class_ids if base_scores[t] == 0.0]
        if new_ids and args.scenario == "class_incremental":
            before = controller.student.class_logit_bias(new_ids)
            known = controller.student.class_logit_bias(
                [c for c in range(len(class_names)) if base_scores[0] > 0
                 and c in tasks[0].eval_class_ids])
            ref = (f"  (pembanding kelas terlatih: " +
                   ", ".join(f"{class_names[c]}={v:+.2f}"
                             for c, v in known.items()) + ")") if known else ""
            if args.activate_classes:
                n_act = controller.student.activate_classes(new_ids)
                after = controller.student.class_logit_bias(new_ids)
                print("\n[head] bias kelas baru disetel ke prior (" + ", ".join(
                    f"{class_names[c]}: {before.get(c, float('nan')):+.2f} -> "
                    f"{after.get(c, float('nan')):+.2f}" for c in new_ids) +
                    f"); {n_act} kanal." + ref)
            else:
                print("\n[head] bias kelas baru (apa adanya): " +
                      ", ".join(f"{class_names[c]}={before[c]:+.2f}"
                                for c in new_ids if c in before) + ref)

        if t == 0 and args.seed_gt > 0:
            n = _seed_buffer(controller, cfg, task, class_names, args.seed_gt)
            print(f"\n[seed] {n} eksemplar GT masuk memori "
                  f"(buffer={len(controller.buffer)})")

        override = (_make_oracle(cfg, class_names, task.active_class_ids)
                    if args.oracle_labels else None)

        paths = [q for q in (_image_path(cfg, s) for s in task.online) if q]
        stats = TaskStats(len(class_names))
        n_upd = 0
        for frame in _iter_frames(paths, task.shift, start_id=frame_offset):
            rec = controller.process_frame(frame, label_override=override)
            stats.observe(rec)
            if rec["plan"]["update"]:
                n_upd += 1
                u = rec["event"].get("update", {})
                if n_upd <= 3 or n_upd % 20 == 0:
                    kd = u.get("kd_loss")
                    lr = u.get("lr")
                    print(f"    [{frame.frame_id}] update #{n_upd} "
                          f"({rec['plan']['reason']}) det={u.get('det_loss')} "
                          f"kd={'mati' if kd is None else kd} "
                          f"lr={'-' if lr is None else format(lr, '.2e')} "
                          f"R={u.get('n_replay')} Bt={u.get('n_bt')} "
                          f"guard={(u.get('guard') or {}).get('status')}")
        frame_offset += len(paths)
        print(f"\n-- statistik task {t} --")
        print(stats.report(class_names, task.eval_class_ids))

        cc = controller.buffer.class_counts
        print("  isi memori replay : " +
              (", ".join(f"{class_names[c]}={int(cc[c])}"
                         for c in np.argsort(-cc)[:6] if cc[c] > 0) or "(kosong)"))

        print(f"\n== Setelah task {t} (updates={controller.state.n_updates}, "
              f"buffer={len(controller.buffer)}) ==")
        for j in range(t + 1):
            sc, det = _evaluate_task(controller.student, cfg, tasks[j],
                                     class_names, detail=True)
            cm.record(t, j, sc)
            line = (f"   mAP task {j} = {sc:.4f}  "
                    f"(baseline {base_scores[j]:.4f}, {sc - base_scores[j]:+.4f})")
            if args.eval_raw:
                raw = _evaluate_task(controller.student, cfg, tasks[j],
                                     class_names, use_ema=False)
                line += f"   [mentah={raw:.4f}]"
                if raw > max(sc, 1e-6) * 3 and raw > 0.01:
                    line += "  <-- EMA TERTINGGAL: student belajar, model yang dinilai belum"
            print(line)
            if j == t:
                bias = controller.student.class_logit_bias(tasks[j].eval_class_ids)
                for name, d in det.items():
                    c = class_names.index(name)
                    print(f"       {name:<16} AP={d['ap']:.4f}  n_gt={d['n_gt']:<5}"
                          f"  skor_maks={d['skor_maks']:.4f}"
                          f"  bias_head={bias.get(c, float('nan')):+.2f}")
                if det and all(d["skor_maks"] < cfg.student.eval_conf * 10
                               for d in det.values()):
                    print("       !! Kelas ini tidak pernah menyala di atas ambang. "
                          "Periksa bias_head dan kelambatan EMA, bukan filter.")

    if args.audit_only:
        return

    summary = cm.summary()
    summary.update({"scenario": args.scenario, "class_order": args.class_order,
                    "no_replay": args.no_replay, "no_kd": args.no_kd,
                    "no_fusion": args.no_fusion, "no_guard": args.no_guard,
                    "temporal": args.temporal,
                    "oracle_labels": args.oracle_labels,
                    "pos_thresh": cfg.filter.pos_thresh,
                    "baseline": [round(b, 4) for b in base_scores],
                    "task_sizes": [{"online": len(t_.online), "val": len(t_.val)}
                                   for t_ in tasks]})

    out = args.out or (f"runs/lab/{args.scenario}_{args.class_order}"
                       f"{'_oracle' if args.oracle_labels else ''}"
                       f"{'_noreplay' if args.no_replay else ''}"
                       f"{'_nokd' if args.no_kd else ''}"
                       f"{'_nofusion' if args.no_fusion else ''}"
                       f"{'_noguard' if args.no_guard else ''}.json")
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out, "w") as f:
        json.dump(summary, f, indent=2)

    print("\n===== HASIL SIMULASI LAB =====")
    print(f"Average Accuracy      : {summary['average_accuracy']:.4f}")
    print(f"Backward Transfer     : {summary['backward_transfer']:+.4f}  (>0 lebih baik)")
    print(f"Forgetting (vs puncak): {summary['forgetting']:.4f}")
    print(f"Forgetting (vs beku)  : {summary['forgetting_vs_baseline']:+.4f}  "
          f"<-- yang benar-benar hilang")
    print(f"Acquisition (semua)   : {summary['acquisition']:+.4f}")
    print(f"Acquisition KELAS BARU: {summary['acquisition_new_only']:+.4f}  "
          f"<-- pertanyaan penelitian utama")
    print(f"Gain vs baseline      : {summary['gain_over_baseline']:+.4f}  "
          f"(<0 berarti adaptasi MERUGIKAN)")
    if summary["acquisition_new_only"] <= 0.0:
        print("\n  DIAGNOSIS: kelas baru tidak diperoleh sama sekali.")
        print("  Jalankan pemisah sebab berikut SEBELUM menyetel apa pun lagi:")
        print("    1) --audit-only            -> apakah teacher melihat kelas itu?")
        print("    2) --oracle-labels         -> dengan GT sempurna, apakah tetap 0?")
        print("       tetap 0 -> masalah TRAINER;  naik -> masalah TEACHER/FILTER.")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
