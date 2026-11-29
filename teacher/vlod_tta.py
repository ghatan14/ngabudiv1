"""Adaptasi teacher saat-uji (entropi berbobot-IoU).

Perbaikan vs v1:
  * `net.paramaters()` -> `net.parameters()` (typo yang membuat cabang
    tune_scope="all" selalu crash).
  * Method `reset()` ditambahkan -- `sacps/configuration.py` memanggilnya tapi
    tidak pernah ada, sehingga setiap drift dengan adapt_teacher_on_drift=True
    melempar AttributeError.
  * Gradient clipping + pengaman divergensi: bila loss meledak, bobot awal
    dikembalikan otomatis. TTA yang lepas kendali merusak pseudo-label, dan
    pseudo-label rusak merusak student.
"""

from __future__ import annotations

import copy

import torch
import torch.nn as nn

from config.config_base import VLODTTAConfig
from core.torch_utils import count_norm_params, is_fused, safe_copy_state


def _select_tta_params(net, scope: str):
    for p in net.parameters():
        p.requires_grad_(False)

    params = []
    if scope == "all":
        for p in net.parameters():          # v1: net.paramaters() -> typo
            p.requires_grad_(True)
            params.append(p)
        return params

    norm_types = (nn.BatchNorm2d, nn.GroupNorm, nn.LayerNorm, nn.InstanceNorm2d)
    for m in net.modules():
        if isinstance(m, norm_types):
            for p in m.parameters(recurse=False):
                if p is not None:
                    p.requires_grad_(True)
                    params.append(p)
    return params


class VLODTTA:
    def __init__(self, teacher, cfg: VLODTTAConfig):
        self.teacher = teacher
        self.cfg = cfg
        self._optim = None
        self._init_state = None
        self._frame_count = 0
        self._loss_ewma: float | None = None
        if cfg.enabled:
            self._setup()

    def _setup(self):
        net = self.teacher.model.model
        if is_fused(net):
            print("[tta] teacher sudah difusikan: tidak ada BatchNorm tersisa, "
                  "jadi tune_scope='norm' tidak punya parameter. TTA dimatikan. "
                  "Panggil disable_fusion() sebelum predict() pertama.")
            self.cfg.enabled = False
            return
        params = _select_tta_params(net, self.cfg.tune_scope)
        if not params:
            print(f"[tta] tidak ada parameter trainable untuk "
                  f"tune_scope='{self.cfg.tune_scope}'; TTA dimatikan.")
            self.cfg.enabled = False
            return
        print(f"[tta] aktif: {len(params)} tensor "
              f"(dari {count_norm_params(net)} parameter norm)")
        self._params = params
        self._optim = torch.optim.SGD(params, lr=self.cfg.lr, momentum=0.9)
        self._init_state = copy.deepcopy(net.state_dict())

    # ------------------------------------------------------------------ #
    @staticmethod
    def iou_weighted_entropy(boxes, class_logits, iou_thresh: float):
        from core.geometry_torch import pairwise_iou_torch

        eps = 1e-8
        probs = torch.softmax(class_logits, dim=1)
        entropy = -(probs * (probs + eps).log()).sum(dim=1)
        scores = probs.max(dim=1).values

        iou = pairwise_iou_torch(boxes)
        iou = iou - torch.diag_embed(torch.diagonal(iou))
        iou = torch.where(iou >= iou_thresh, iou, torch.zeros_like(iou))

        weights = (iou * scores.unsqueeze(0)).sum(dim=1)
        return (weights * entropy).sum() / (weights.sum() + eps)

    # ------------------------------------------------------------------ #
    def adapt(self, image) -> dict:
        if not self.cfg.enabled or self._optim is None:
            return {"tta": "disabled", "tta_loss": None, "tta_steps": 0}

        net = self.teacher.model.model
        net.train()
        # KUNCI STATISTIK RUNNING BN.
        # `net.train()` membuat BatchNorm memperbarui running_mean/var dari
        # batch berukuran SATU gambar, di SETIAP frame. Setelah ratusan frame,
        # statistik teacher meluruh menjadi statistik satu gambar dan kualitas
        # proposal turun perlahan tanpa satu pun pesan error -- persis
        # kesalahan yang sudah diperbaiki di sisi student lewat freeze_bn,
        # tetapi tertinggal di sisi teacher.
        # Parameter affine tetap menerima gradien; hanya buffer yang dibekukan.
        for m in net.modules():
            if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
                m.eval()
        info = {"tta_loss": None, "tta_steps": 0}

        for _ in range(max(1, self.cfg.steps)):
            try:
                boxes, class_logits = self.teacher.forward_logits(image)
            except Exception as e:
                info["tta"] = f"forward_failed: {type(e).__name__}"
                net.eval()
                return info

            if boxes.shape[0] < 2:
                break

            loss = self.iou_weighted_entropy(
                boxes, class_logits, self.cfg.iou_cluster_thresh) * self.cfg.entropy_weight

            if not torch.isfinite(loss):
                info["tta"] = "non_finite_loss"
                break

            self._optim.zero_grad(set_to_none=True)
            loss.backward()
            if self.cfg.max_grad_norm > 0:
                torch.nn.utils.clip_grad_norm_(self._params, self.cfg.max_grad_norm)
            self._optim.step()

            lv = float(loss.detach().cpu())
            info["tta_loss"] = lv
            info["tta_steps"] += 1

            # Pengaman divergensi.
            if self._loss_ewma is None:
                self._loss_ewma = lv
            else:
                if lv > self.cfg.divergence_factor * max(self._loss_ewma, 1e-6):
                    self.reset()
                    info["tta"] = "diverged_reset"
                    break
                self._loss_ewma = 0.9 * self._loss_ewma + 0.1 * lv

        net.eval()
        self._frame_count += 1
        if self.cfg.reset_every and self._frame_count % self.cfg.reset_every == 0:
            self.reset()
        return info

    # ------------------------------------------------------------------ #
    def reset(self) -> bool:
        """Kembalikan teacher ke bobot awal. Dipanggil SACPS saat drift."""
        if self._init_state is None:
            return False
        copied, skipped = safe_copy_state(self.teacher.model.model, self._init_state)
        if skipped:
            print(f"[tta] reset: {skipped} tensor dilewati (topologi berbeda)")
        if self._optim is not None:
            self._optim.state = type(self._optim.state)()
        self._loss_ewma = None
        return True
