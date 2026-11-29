"""Subsistem teacher.

Alur v2.9:

    Frame mentah
      |-- analyze() ------------------------------------> statistik fotometrik
      |-- [restorasi bebas-label]  -> frame teacher       (aksi Configuration)
      |     |-- VLOD-TTA -> VLOD multi-view -> WBF
      |     |-- MODEL JANGKAR (bobot dasar beku)
      |-- student (frame MENTAH)
      +--> Filter 3-tingkat -> Fusi 3-sumber -> PseudoLabelSet(image=MENTAH)

=============================================================================
DUA PERUBAHAN v2.9 DAN ALASANNYA
=============================================================================

1. RESTORASI DI JALUR TEACHER SAJA.
   Self-training hanya menaikkan akurasi bila sumber label lebih baik dari
   student di domain sasaran. Ketika teacher menerima frame yang sama gelapnya,
   ia justru lebih buruk, dan setiap langkah gradien mengajarkan "tidak ada
   objek di sini". Teacher kini menerima frame yang dinormalkan; student tetap
   belajar pada frame MENTAH (`pls.image` selalu gambar mentah), sehingga
   pengetahuan berakhir di dalam bobot student dan inferensi deploy tetap satu
   forward pass tanpa biaya restorasi.

2. SUMBER JANGKAR.
   Salinan beku bobot dasar dijalankan pada frame terestorasi. Di domain
   tergeser inilah sumber label terkuat yang tersedia TANPA ground truth: ia
   model yang sama yang mencetak baris baseline, hanya diberi masukan yang
   sudah berada di pita operasinya. Tidak ada label sebenarnya yang masuk lewat
   jalur ini.

Konsekuensi yang harus disebut di naskah: karena teacher membaca frame
terestorasi, sebagian gain berasal dari restorasi itu sendiri. Karena itu
`deploy_sim.py` menyediakan baris `--eval-restored` -- baseline beku yang
dievaluasi pada gambar terestorasi -- sebagai pembanding yang jujur. Klaim yang
sah adalah "adaptasi memindahkan kemampuan itu ke dalam bobot", bukan
"adaptasi menciptakannya dari ketiadaan".
"""

from __future__ import annotations

import numpy as np

from config.config_base import SystemConfig, build_prompt_tables
from core.fusion import iou_matrix_np
from core.types import Detection, Frame, PseudoLabelSet
from data.restore import PhotometricRestore, analyze
from teacher.pseudo_label_filter import PseudoLabelFilter
from teacher.vlod import Proposal, VLODTeacher
from teacher.vlod_tta import VLODTTA


def _merge_proposals(a: Proposal, b: Proposal) -> Proposal:
    """Gabung dua Proposal mentah. WBF/NMS di filter yang membereskan duplikat."""
    if len(a.boxes) == 0:
        return b
    if len(b.boxes) == 0:
        return a
    return Proposal(
        boxes=np.concatenate([np.asarray(a.boxes, np.float32).reshape(-1, 4),
                              np.asarray(b.boxes, np.float32).reshape(-1, 4)]),
        scores=np.concatenate([np.asarray(a.scores, np.float32).reshape(-1),
                               np.asarray(b.scores, np.float32).reshape(-1)]),
        class_ids=np.concatenate([np.asarray(a.class_ids, np.int64).reshape(-1),
                                  np.asarray(b.class_ids, np.int64).reshape(-1)]),
        votes=np.concatenate([np.asarray(a.votes, np.int64).reshape(-1),
                              np.asarray(b.votes, np.int64).reshape(-1)]),
        n_views=max(a.n_views, b.n_views),
    )


class TeacherSubsystem:
    def __init__(self, cfg: SystemConfig):
        self.cfg = cfg
        prompts, prompt_to_class = cfg.prompt_tables()
        cfg.vlod.prompts = prompts

        self.vlod = VLODTeacher(cfg.vlod)
        self.tta = VLODTTA(self.vlod, cfg.tta)
        self.filter = PseudoLabelFilter(cfg.filter, prompt_to_class,
                                        cfg.student_classes)
        self._active_classes = list(range(len(cfg.student_classes)))

        # --- restorasi fotometrik (dikendalikan Configuration) ---
        self.restore = PhotometricRestore(cfg.restore)
        self._restore_allowed = bool(cfg.restore.enabled)
        self._restore_on = False

        # --- model jangkar: bobot dasar beku, dipasang dari luar ---
        self.anchor = None

    # ------------------------------------------------------------------ #
    def set_restoration(self, on: bool) -> bool:
        """Aksi Configuration. Master switch `cfg.restore.enabled` tetap
        berkuasa, supaya ablasi `--no-restore` benar-benar mematikannya."""
        self._restore_on = bool(on) and self._restore_allowed
        return self._restore_on

    @property
    def restoration_on(self) -> bool:
        return self._restore_on

    def set_anchor(self, anchor) -> None:
        """Pasang model jangkar (salinan beku bobot dasar student)."""
        self.anchor = anchor

    # ------------------------------------------------------------------ #
    def process(self, frame: Frame, student=None,
                student_dets=None) -> PseudoLabelSet:
        """
        `student_dets` boleh diisi deteksi student yang sudah dihitung
        pemanggil. Controller tetap membutuhkannya untuk keluaran operasional,
        jadi mengopernya ke sini menghemat satu forward pass penuh per frame.
        """
        raw = frame.image
        photo = analyze(raw)

        t_img = self.restore(raw, photo) if self._restore_on else raw
        restored = t_img is not raw

        tta_info = self.tta.adapt(t_img)

        if self.cfg.vlod.views_hflip or len(self.cfg.vlod.views_scales) > 1:
            proposal = self.vlod.predict_multiview(t_img)
        else:
            proposal = self.vlod.predict(t_img)

        # Dual-view: jalankan juga pada frame mentah. Objek yang justru hilang
        # akibat restorasi (mis. sorot lampu yang ter-clip) tetap terjaring.
        if restored and getattr(self.cfg.restore, "dual_view", False):
            raw_prop = (self.vlod.predict_multiview(raw)
                        if (self.cfg.vlod.views_hflip
                            or len(self.cfg.vlod.views_scales) > 1)
                        else self.vlod.predict(raw))
            proposal = _merge_proposals(proposal, raw_prop)

        ctx = dict(tta_info or {})
        ctx.update({
            "photo": {k: round(float(v), 5) for k, v in photo.items()},
            "restored": bool(restored),
            "restore_params": vars(self.restore.last) if restored else {},
        })

        # PENTING: `image` yang masuk ke PseudoLabelSet adalah frame MENTAH.
        # Inilah yang disimpan ke memori AdaER dan yang dilatihkan ke student.
        pls = self.filter(proposal, frame.frame_id, raw, context=ctx)
        # Penghitung SUMBER BEBAS per kotak (teacher / jangkar / student).
        # `votes` tidak bisa dipakai: ia menghitung view TTA, bukan sumber.
        for d in pls.detections:
            d.n_src = 1

        # ---- fusi berlapis: jangkar dulu (kualitas tertinggi), lalu student --
        pls.context["n_anchor_added"] = 0
        if (self.cfg.fusion.enabled and self.anchor is not None
                and self.cfg.fusion.anchor_enabled):
            a_dets = self.anchor.predict(
                t_img, conf=min(self.cfg.fusion.anchor_ignore_conf,
                                self.cfg.fusion.anchor_conf))
            pls = self._fuse_source(
                pls, a_dets, origin="anchor",
                pos_conf=self.cfg.fusion.anchor_conf,
                ignore_conf=self.cfg.fusion.anchor_ignore_conf,
                bonus=self.cfg.fusion.anchor_bonus,
                counter="n_anchor_added")

        if self.cfg.fusion.enabled and (student is not None or student_dets is not None):
            pls = self._fuse_with_student(pls, student, student_dets)

        self._enforce_min_sources(pls)
        self._refresh_hist(pls)
        self._regate(pls)
        return pls

    # ------------------------------------------------------------------ #
    def _enforce_min_sources(self, pls: PseudoLabelSet) -> None:
        """Kotak POSITIF harus disepakati >= N sumber bebas, KELAS SAMA.

        Tiga sumbernya saling bebas dan salah dengan cara yang berbeda:
        teacher open-vocab tertukar antar frasa yang mirip ("cyclist" vs
        "pedestrian"), student mewarisi kesalahannya sendiri, dan model jangkar
        -- yang dilatih pada label KITTI sungguhan -- tidak membuat kekeliruan
        frasa itu sama sekali. Menuntut kesepakatan menyaring persis
        kekeliruan yang tidak dibagi bersama.

        Yang tidak lolos turun ke IGNORE, BUKAN ke background: kalau ia
        memang objek, model tetap tidak diajari menghapusnya.
        """
        need = int(getattr(self.cfg.fusion, "min_sources_positive", 1) or 1)
        if need <= 1 or not pls.detections:
            return
        only = getattr(self.cfg.fusion, "min_sources_classes", ()) or ()
        if only:
            names = set(only)
            subject = {i for i, n in enumerate(self.cfg.student_classes)
                       if n in names}
        else:
            subject = None                      # kosong = berlaku untuk semua
        keep, demoted = [], []
        for d in pls.detections:
            if subject is not None and d.class_id not in subject:
                keep.append(d)
                continue
            if int(getattr(d, "n_src", 1)) >= need:
                keep.append(d)
            else:
                demoted.append(d)
        pls.detections = keep
        pls.ignore_regions.extend(demoted)
        pls.context["n_demoted_min_src"] = len(demoted)
        pls.context["min_sources_positive"] = need

    # ------------------------------------------------------------------ #
    def _regate(self, pls: PseudoLabelSet) -> None:
        """Jalankan ulang gerbang kualitas frame ATAS LABEL AKHIR.

        Filter menilai gerbang sebelum jangkar dan student ikut melabeli, jadi
        keputusannya diambil atas himpunan yang bukan himpunan yang dilatihkan.
        Pada frame gelap itu berarti frame ditolak karena teacher sepi, padahal
        jangkar memberinya label yang baik. Sebaliknya, membiarkan `accepted`
        menjadi True hanya karena ada tambahan akan MEMATIKAN gerbangnya --
        karena itu di sini gerbang benar-benar dihitung ulang, bukan dilewati.
        """
        fc = self.cfg.filter
        if not fc.frame_gate_enabled:
            return
        pos = pls.detections
        if not pos:
            pls.accepted = False
            pls.context["gate_reason"] = "no_positives"
            return
        if len(pos) > fc.frame_gate_max_boxes:
            pls.accepted = False
            pls.context["gate_reason"] = "too_many_boxes"
            return
        ms = float(np.mean([d.score for d in pos]))
        pls.accepted = ms >= fc.frame_gate_min_mean_score
        pls.context["mean_score_final"] = round(ms, 4)
        pls.context["gate_reason"] = "" if pls.accepted else "low_mean_score"

    # ------------------------------------------------------------------ #
    def _fuse_source(self, pls: PseudoLabelSet, dets, origin: str,
                     pos_conf: float, ignore_conf: float, bonus: float,
                     counter: str, as_ignore_only: bool = False) -> PseudoLabelSet:
        """Gabungkan satu sumber deteksi ke dalam pseudo-label.

        Tiga aturan, sama untuk setiap sumber:
          * IoU tinggi, kelas SAMA -> sepakat, naikkan skor kotak yang ada.
          * IoU tinggi, kelas BEDA -> konflik, masuk IGNORE. Menambahkannya
            sebagai positif akan mengajarkan dua label bertumpuk yang saling
            kontradiksi di lokasi yang sama.
          * IoU rendah              -> objek baru: POSITIF bila skor >= pos_conf,
            IGNORE bila hanya melewati ignore_conf.

        Cabang IGNORE itulah penangkal utama keruntuhan v2.8: kotak yang tidak
        cukup yakin TIDAK BOLEH menjadi background, karena background pada loss
        YOLO berarti "pastikan tidak ada objek di sini".
        """
        fcfg = self.cfg.fusion
        dets = [d for d in (dets or []) if d.score >= ignore_conf]
        if not dets:
            pls.context.setdefault(counter, 0)
            return pls

        t_dets = list(pls.detections)
        iou = None
        t_cls = None
        if t_dets:
            tb = np.array([d.bbox for d in t_dets], np.float32).reshape(-1, 4)
            sb = np.array([d.bbox for d in dets], np.float32).reshape(-1, 4)
            iou = iou_matrix_np(sb, tb)                    # (n_src, n_t)
            t_cls = np.array([d.class_id for d in t_dets], np.int64)

        additions: list[Detection] = []
        boosted: set[int] = set()
        n_conflict = 0
        n_ignored = 0

        for i, sd in enumerate(dets):
            overlap = -1
            if iou is not None:
                cand = np.where(iou[i] >= fcfg.agree_iou)[0]
                if len(cand):
                    overlap = int(cand[np.argmax(iou[i][cand])])

            if overlap >= 0 and int(t_cls[overlap]) == sd.class_id:
                if overlap not in boosted:
                    td = t_dets[overlap]
                    td.score = float(min(1.0, td.score + bonus))
                    td.origin = "both"
                    td.votes += 1
                    # Sepakat pada KELAS YANG SAMA -> satu sumber bebas lagi.
                    td.n_src = int(getattr(td, "n_src", 1)) + 1
                    boosted.add(overlap)
                continue

            det = Detection(bbox=np.asarray(sd.bbox, np.float32),
                            score=float(sd.score), class_id=sd.class_id,
                            class_name=sd.class_name, origin=origin, votes=1)
            det.n_src = 1

            if overlap >= 0:
                pls.ignore_regions.append(det)     # konflik kelas
                n_conflict += 1
            elif sd.score >= pos_conf and not as_ignore_only:
                additions.append(det)
            elif fcfg.low_conf_union_ignore or as_ignore_only:
                pls.ignore_regions.append(det)
                n_ignored += 1

        pls.detections = t_dets + additions
        pls.context[counter] = len(additions)
        pls.context[f"{origin}_conflict"] = n_conflict
        pls.context[f"{origin}_to_ignore"] = n_ignored
        pls.context[f"{origin}_agree"] = len(boosted)

        return pls

    # ------------------------------------------------------------------ #
    def _fuse_with_student(self, pls: PseudoLabelSet, student,
                           student_dets=None) -> PseudoLabelSet:
        """Fusi dengan deteksi student sendiri (dihitung pada frame MENTAH)."""
        fcfg = self.cfg.fusion
        if student_dets is None:
            try:
                student_dets = student.predict(pls.image, conf=fcfg.student_conf)
            except Exception:
                pls.context.setdefault("n_student_added", 0)
                return pls

        floor = min(fcfg.student_ignore_conf, fcfg.student_conf)
        # `student_only_as_ignore` HANYA berlaku untuk sumber student.
        # Kotak yang tidak didukung sumber lain mana pun tetap dilindungi dari
        # perlakuan background, tetapi TIDAK dilatihkan sebagai positif --
        # melatih model atas tebakannya sendiri adalah confirmation bias, dan
        # pada domain tergeser tebakan itulah yang paling sering salah.
        pls = self._fuse_source(pls, [d for d in student_dets if d.score >= floor],
                                origin="student",
                                pos_conf=fcfg.student_conf,
                                ignore_conf=floor,
                                bonus=fcfg.agree_bonus,
                                counter="n_student_added",
                                as_ignore_only=bool(fcfg.student_only_as_ignore))
        pls.context["n_student_conflict"] = pls.context.get("student_conflict", 0)
        pls.context["n_pseudo_labels"] = len(pls.detections)
        return pls

    # ------------------------------------------------------------------ #
    @staticmethod
    def _refresh_hist(pls: PseudoLabelSet) -> None:
        """Histogram kelas disegarkan SETELAH seluruh fusi, supaya laporan
        mencerminkan label yang benar-benar dipakai melatih."""
        pos_hist: dict[int, int] = {}
        for d in pls.detections:
            pos_hist[d.class_id] = pos_hist.get(d.class_id, 0) + 1
        ign_hist: dict[int, int] = {}
        for d in pls.ignore_regions:
            ign_hist[d.class_id] = ign_hist.get(d.class_id, 0) + 1
        pls.context["pos_class_hist"] = pos_hist
        pls.context["ignore_class_hist"] = ign_hist
        pls.context["n_pseudo_labels"] = len(pls.detections)
        pls.context["n_ignore"] = len(pls.ignore_regions)

    # ------------------------------------------------------------------ #
    def adapt_teacher(self, active_class_ids: list[int]) -> None:
        """Batasi kosakata teacher pada subset kelas (skenario class-IL)."""
        self._active_classes = list(active_class_ids)
        from config.config_base import CLASS_PROMPTS_MULTI

        names = [self.cfg.student_classes[c] for c in active_class_ids]
        sub_map = {n: CLASS_PROMPTS_MULTI.get(n, []) for n in names}

        prompts, prompt_to_class_local = build_prompt_tables(names, sub_map)
        # petakan indeks kelas lokal -> class_id student global
        remap = {i: active_class_ids[c] for i, c in prompt_to_class_local.items()}

        self.vlod.set_prompts(prompts)
        self.filter.set_prompt_table(remap)

    def set_full_vocabulary(self) -> None:
        prompts, prompt_to_class = self.cfg.prompt_tables()
        self.vlod.set_prompts(prompts)
        self.filter.set_prompt_table(prompt_to_class)
        self._active_classes = list(range(len(self.cfg.student_classes)))
