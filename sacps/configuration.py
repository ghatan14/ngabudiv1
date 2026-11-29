from __future__ import annotations

from dataclasses import dataclass


@dataclass
class RunState:
    task_id: int = 0
    n_updates: int = 0
    n_drifts: int = 0
    n_teacher_adapts: int = 0
    n_frames: int = 0
    # --- v2.9: aksi Configuration berbasis konteks ---
    context: str = "nominal"
    restore_on: bool = False
    n_context_switch: int = 0
    n_bn_adapt: int = 0


class Configuration:
    def __init__(self, cfg):
        self.cfg = cfg
        self._bn_pending = False

    def apply(self, plan, teacher, trainer, pending_batch, state: RunState) -> dict:
        event = {"reason": plan.reason, "drift": plan.drift,
                 "drift_score": plan.drift_score, "task_id": state.task_id}

        if plan.drift:
            state.n_drifts += 1

        # ---------------- aksi berbasis KONTEKS ----------------
        # Ini rekonfigurasi jalur persepsi, bukan pembaruan bobot: Cognition
        # menyimpulkan lingkungan berada di luar pita operasi, Configuration
        # memasang front-end restorasi pada jalur teacher. Student TIDAK ikut
        # direstorasi -- ia harus tetap belajar bekerja pada frame mentah,
        # supaya saat deploy tetap satu forward pass tanpa biaya restorasi.
        if plan.context != state.context:
            state.context = plan.context
            state.n_context_switch += 1
            event["context"] = plan.context
        if hasattr(teacher, "set_restoration") and plan.restore != state.restore_on:
            # Nilai yang dicatat adalah nilai yang BENAR-BENAR berlaku di
            # teacher, bukan yang diminta: master switch `restore.enabled`
            # (ablasi --no-restore) berhak menolak. Mencatat permintaan akan
            # membuat log melaporkan restorasi=ON pada run yang mematikannya.
            state.restore_on = bool(teacher.set_restoration(plan.restore))
            event["restore"] = state.restore_on

        # Adaptasi statistik BN: bebas gradien, dijalankan sekali per konteks
        # baru. Bila antrean masih kosong saat konteks berpindah, permintaannya
        # DITAHAN sampai ada frame -- bukan dibuang diam-diam.
        if plan.bn_adapt:
            self._bn_pending = True
        if self._bn_pending and pending_batch and hasattr(trainer, "adapt_bn"):
            imgs = [p.image for p in list(pending_batch)]
            info = trainer.adapt_bn(imgs)
            if info.get("ok"):
                state.n_bn_adapt += 1
                self._bn_pending = False
                event["bn_adapt"] = info

        if plan.new_task:
            state.task_id += 1
            event["new_task_id"] = state.task_id
            trainer.on_task_boundary()

        if plan.adapt_teacher:
            # v1 memanggil teacher.tta.reset() yang tidak pernah ada -> setiap
            # drift melempar AttributeError.
            if hasattr(teacher.tta, "reset") and teacher.tta.reset():
                state.n_teacher_adapts += 1
                event["teacher_adapted"] = True

        if plan.update_student and pending_batch:
            # v1 memanggil dengan inner_steps= tapi step() tidak menerimanya.
            info = trainer.step(list(pending_batch), state.task_id,
                                inner_steps=plan.inner_steps)
            state.n_updates += 1
            event["update"] = info
            pending_batch.clear()

        return event
