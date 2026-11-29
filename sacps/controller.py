from __future__ import annotations

import collections
import json
import os

from config.config_base import SystemConfig
from sacps.cognition import Cognition
from sacps.configuration import Configuration, RunState
from sacps.monitor import Monitor


class SACPSController:
    def __init__(self, cfg: SystemConfig, teacher, student, trainer, buffer, operational):
        self.cfg = cfg
        self.teacher = teacher
        self.student = student
        self.trainer = trainer
        self.buffer = buffer
        self.operational = operational

        self.monitor = Monitor(cfg.sacps)
        self.cognition = Cognition(cfg.sacps)
        self.configuration = Configuration(cfg.sacps)
        self.state = RunState()

        # v1 tidak pernah membersihkan antrean bila update tidak terjadi,
        # sehingga deque tumbuh tanpa batas berisi frame full-resolution.
        self._pending = collections.deque(maxlen=cfg.sacps.max_pending_frames)

        # PENGUKURAN WAKTU. Naskah mengklaim efisiensi komputasi untuk aplikasi
        # real-time; klaim itu perlu angka. Yang dipisahkan di sini adalah dua
        # biaya yang sangat berbeda sifatnya:
        #   student  -- jalur yang BENAR-BENAR dijalankan saat deployment,
        #               satu forward pass pada frame mentah;
        #   teacher + update -- biaya PEMBELAJARAN, yang pada sistem nyata
        #               berjalan di latar dan tidak menghalangi persepsi.
        # Menggabungkan keduanya menjadi satu angka akan menutupi justru
        # perbedaan yang menopang klaim tersebut.
        self.timing = {"student": 0.0, "teacher": 0.0, "update": 0.0,
                       "n_frames": 0, "n_updates": 0}

    @classmethod
    def from_config(cls, cfg: SystemConfig):
        from student.adaer import AdaERBuffer
        from student.incremental_trainer import IncrementalTrainer
        from student.operational_output import OperationalOutput
        from student.yolo26_student import YOLO26Student
        from teacher.teacher_subsystem import TeacherSubsystem

        student = YOLO26Student(cfg.student, cfg.student_classes)
        teacher = TeacherSubsystem(cfg)
        buffer = AdaERBuffer(cfg.adaer, num_classes=len(cfg.student_classes))
        trainer = IncrementalTrainer(student, buffer, cfg.trainer, cfg.adaer,
                                     device=student.device)
        operational = OperationalOutput(cfg.operational)

        # KD LINTAS-DOMAIN: snapshot menerima versi TERESTORASI dari frame yang
        # sama. Instansnya sendiri (bukan milik teacher) supaya penghitung
        # `frac_applied` di laporan teacher tetap mengukur jalur teacher saja.
        if cfg.trainer.kd_cross_domain and cfg.restore.enabled:
            from data.restore import PhotometricRestore
            trainer.set_kd_restore(PhotometricRestore(cfg.restore))
        elif cfg.trainer.kd_cross_domain:
            print("[trainer] PERINGATAN: kd_cross_domain=ON tetapi restorasi "
                  "dimatikan -> L_KD kembali menjadi LwF (rem, bukan mesin).")

        # MODEL JANGKAR: salinan bobot dasar yang TIDAK PERNAH dilatih.
        # Dijalankan pada frame terestorasi sebagai sumber pseudo-label ketiga.
        # Ini model yang sama persis dengan baris baseline; satu-satunya
        # perbedaan adalah masukannya sudah dinormalkan. Tidak ada ground truth
        # yang masuk lewat jalur ini.
        if cfg.fusion.enabled and cfg.fusion.anchor_enabled:
            anchor = YOLO26Student(cfg.student, cfg.student_classes, verbose=False)
            for p in anchor.model.parameters():
                p.requires_grad_(False)
            for p in anchor.model_ema.parameters():
                p.requires_grad_(False)
            anchor.model.eval()
            anchor.model_ema.eval()
            # Jangkar hanya dipakai untuk INFERENSI, dan `predict()` memakai
            # kembaran EMA. Kembaran latihnya dipindahkan ke CPU supaya tidak
            # ikut menahan VRAM sepanjang run.
            try:
                anchor.model.to("cpu")
            except Exception:
                pass
            teacher.set_anchor(anchor)
            print("[jangkar] bobot dasar beku dipasang sebagai sumber "
                  "pseudo-label pada frame terestorasi")

        return cls(cfg, teacher, student, trainer, buffer, operational)

    # ------------------------------------------------------------------ #
    def begin_task(self, task_id: int | None = None) -> int:
        """Tandai batas task semantik. Dipanggil protokol eksperimen."""
        self.state.task_id = (self.state.task_id + 1) if task_id is None else task_id
        self.trainer.on_task_boundary()
        self._pending.clear()
        return self.state.task_id

    # ------------------------------------------------------------------ #
    @staticmethod
    def _now() -> float:
        """Waktu dinding dengan sinkronisasi CUDA.

        Tanpa sinkronisasi, kernel GPU berjalan asinkron dan pengukuran hanya
        mencatat waktu ANTREAN, bukan waktu komputasi -- angkanya akan tampak
        jauh lebih cepat daripada kenyataan, dan itu justru arah kesalahan yang
        paling merugikan bila dipakai menopang klaim real-time.
        """
        import time
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.synchronize()
        except Exception:
            pass
        return time.perf_counter()

    def process_frame(self, frame, label_override=None) -> dict:
        # Student diprediksi SEKALI lalu dipakai ulang: keluaran operasional
        # dan fusi pseudo-label sama-sama membutuhkannya. Memanggil dua kali
        # berarti satu forward pass terbuang di setiap frame.
        _t0 = self._now()
        student_dets = self.student.predict(frame.image)
        _t1 = self._now()

        pls = self.teacher.process(frame, student=self.student,
                                   student_dets=student_dets)
        _t2 = self._now()
        self.timing["student"] += _t1 - _t0
        self.timing["teacher"] += _t2 - _t1
        self.timing["n_frames"] += 1
        # Kait untuk protokol eksperimen: mengganti pseudo-label dengan label
        # sebenarnya (mode oracle). Ini yang memisahkan "teacher menghasilkan
        # label buruk" dari "trainer merusak bobot" -- dua kegagalan yang
        # gejalanya identik pada mAP akhir tetapi obatnya berlawanan.
        if label_override is not None:
            pls = label_override(frame, pls)
        if pls.accepted and len(pls) > 0:
            self._pending.append(pls)

        alerts = self.operational.process(frame, student_dets)

        # Statistik fotometrik sudah dihitung teacher untuk memutuskan
        # restorasi; dioper ke Monitor supaya tidak dihitung dua kali per frame.
        signals = self.monitor.observe(frame, pls, student_dets, alerts,
                                       photo=pls.context.get("photo"))
        plan = self.cognition.decide(
            signals,
            pending_labels=sum(len(p) for p in self._pending),
            pending_frames=len(self._pending))
        _t3 = self._now()
        event = self.configuration.apply(plan, self.teacher, self.trainer,
                                         self._pending, self.state)
        if event.get("update") or event.get("bn_adapt"):
            self.timing["update"] += self._now() - _t3
            self.timing["n_updates"] += 1
        self.state.n_frames += 1

        return {
            "frame_id": frame.frame_id,
            "signals": {
                "disagreement": round(signals.disagreement, 4),
                "mean_conf": round(signals.mean_conf, 4),
                "conf_drop": round(signals.conf_drop, 4),
                "rate_change": round(signals.rate_change, 4),
                "n_teacher": signals.n_teacher,
                "n_student": signals.n_student,
                "pl_quality": pls.quality,
                "pl_accepted": pls.accepted,
                "n_ignore": len(pls.ignore_regions),
                # Histogram kelas diteruskan ke pemanggil. Di v2.5,
                # experiments/lab_sim.py memanggil `stats.observe(rec)` tanpa
                # argumen `pls`, sehingga `class_hist` selalu kosong dan
                # laporan mencetak "kelas pseudo-label: (kosong)" -- satu-
                # satunya diagnosis yang bisa menjawab "apakah kelas baru
                # pernah masuk batch pelatihan" justru buta.
                "pos_class_hist": dict(pls.context.get("pos_class_hist", {})),
                "ignore_class_hist": dict(pls.context.get("ignore_class_hist", {})),
                "n_student_added": pls.context.get("n_student_added", 0),
                "n_student_conflict": pls.context.get("n_student_conflict", 0),
                "n_anchor_added": pls.context.get("n_anchor_added", 0),
                "restored": pls.context.get("restored", False),
                "luma": round(signals.luma_mean, 4),
                "contrast": round(signals.rms_contrast, 4),
                "noise": round(signals.noise_sigma, 4),
            },
            "plan": {"update": plan.update_student, "adapt_teacher": plan.adapt_teacher,
                     "new_task": plan.new_task, "drift": plan.drift,
                     "drift_score": plan.drift_score, "reason": plan.reason,
                     "context": plan.context, "restore": plan.restore,
                     "bn_adapt": plan.bn_adapt},
            "event": event,
        }

    # ------------------------------------------------------------------ #
    def run(self, stream, max_frames: int = 0):
        log_path = self.cfg.sacps.log_path
        os.makedirs(os.path.dirname(log_path) or ".", exist_ok=True)
        n = 0
        with open(log_path, "w") as logf:
            for frame in stream:
                rec = self.process_frame(frame)
                logf.write(json.dumps(rec) + "\n")
                n += 1
                if rec["plan"]["update"]:
                    u = rec["event"].get("update", {})
                    print(f"[{frame.frame_id}] UPDATE ({rec['plan']['reason']}) "
                          f"task={self.state.task_id} buffer={len(self.buffer)} "
                          f"det={u.get('det_loss')} kd={u.get('kd_loss')} "
                          f"guard={(u.get('guard') or {}).get('status')}")
                if max_frames and n >= max_frames:
                    break
        print(f"Selesai. {n} frame | updates={self.state.n_updates} "
              f"drifts={self.state.n_drifts} teacher_adapts={self.state.n_teacher_adapts}")
        return self.state
