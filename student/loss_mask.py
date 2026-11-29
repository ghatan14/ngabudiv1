"""Bobot per-anchor / per-kelas untuk loss klasifikasi deteksi.

=============================================================================
MENGAPA MODUL INI ADA
=============================================================================

Loss deteksi Ultralytics menghitung BCE klasifikasi atas SELURUH anchor dan
SELURUH kanal kelas:

    bce_loss = self.bce(pred_scores, target_scores)   # (B, A, nc)
    loss[1]  = bce_loss.sum() / target_scores_sum

Setiap anchor yang tidak ditugasi sebuah GT adalah BACKGROUND bagi setiap
kelas. Dalam pembelajaran berkelanjutan berbasis pseudo-label, dua konsekuensi
dari sifat itu merusak pemerolehan kelas baru, dan keduanya TIDAK terlihat
pada metrik mana pun kecuali mAP akhir:

1. REGION IGNORE TIDAK PERNAH BENAR-BENAR DIABAIKAN.
   `PseudoLabelSet.ignore_regions` didokumentasikan sebagai "bukan objek
   positif, tapi juga bukan background". Pada implementasi sebelumnya region
   itu hanya dipakai untuk MEMPERKUAT suku distilasi; loss deteksi tidak
   pernah melihatnya. Jadi setiap kotak yang turun ke IGNORE tetap mengajarkan
   "tidak ada objek di sini" -- dan pada audit teacher Anda, kelas baru justru
   didominasi IGNORE (Pedestrian: 202 POSITIF vs 307 IGNORE, Cyclist: 226 vs
   443). Mekanisme yang dimaksudkan MELINDUNGI kelas baru justru menghapusnya.

2. REPLAY ADALAH BUKTI NEGATIF BAGI KELAS BARU.
   Ini khas DETEKSI dan tidak muncul pada continual learning klasifikasi.
   Sebuah frame yang disimpan ke memori pada task 0 dilabeli dengan kosakata
   task 0 (Car/Van). Frame itu BERISI truk dan pejalan kaki yang tidak
   dilabeli. Ketika frame yang sama diputar ulang di task 1, setiap piksel
   truk di dalamnya mengajarkan "Truck = background", persis melawan apa yang
   sedang diajarkan frame baru. Dengan `replay_frac = 0.5`, setengah batch
   membatalkan setengah lainnya.

Keduanya diperbaiki oleh satu mekanisme: BOBOT pada BCE klasifikasi.

    keep = anchor_keep (B,1,A)  x  class_keep (B,1,nc)

`anchor_keep` bernilai `ignore_loss_weight` (default 0.0) di anchor yang
pusatnya jatuh di region IGNORE, 1.0 di tempat lain. `class_keep` bernilai 0.0
untuk kanal kelas yang BELUM masuk kosakata saat sampel itu dilabeli, 1.0
untuk sisanya.

ANCHOR POSITIF TIDAK PERNAH DIBUANG. `target_scores > 0` menandai anchor yang
benar-benar ditugasi sebuah label; bobotnya dipaksa kembali ke 1.0 supaya
penyamaran tidak sengaja menghapus supervisi yang sah -- misalnya ketika satu
kotak IGNORE kebetulan menutupi kotak POSITIF kelas lain.

Penyebut `target_scores_sum` sengaja TIDAK diubah: yang kita lakukan adalah
memberi bobot pada suku, bukan mendefinisikan ulang normalisasinya.

=============================================================================
CARA PEMASANGAN
=============================================================================

`v8DetectionLoss.__init__` menyimpan `self.bce = nn.BCEWithLogitsLoss(
reduction="none")` dan memanggilnya dengan `(pred_scores, target_scores)`.
Membungkus objek itu memberi kita akses ke KEDUA tensor tanpa menyalin satu
baris pun kode loss Ultralytics -- jadi modul ini tetap benar ketika versi
Ultralytics berubah, selama atribut `bce` masih ada. Bila tidak ada,
`install()` melapor gagal dan sistem berjalan seperti sebelumnya (tanpa
penyamaran) ketimbang menabrak.

Head end-to-end YOLO26 memakai DUA kriterion (`one2many` dan `one2one`);
keduanya dipasangi pembungkus yang sama.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


class MaskedBCE(nn.Module):
    """Pembungkus BCEWithLogitsLoss yang mengalikan hasilnya dengan bobot."""

    def __init__(self, base: nn.Module):
        super().__init__()
        self.base = base
        self.anchor_keep: torch.Tensor | None = None   # (B,1,A) atau None
        self.class_keep: torch.Tensor | None = None    # (B,1,nc) atau None
        self.n_calls = 0
        self.last_kept = 1.0

    def clear(self):
        self.anchor_keep = None
        self.class_keep = None

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        loss = self.base(pred, target)                 # (B, A, nc)
        if self.anchor_keep is None and self.class_keep is None:
            return loss

        keep = torch.ones((), device=loss.device, dtype=loss.dtype)
        if self.anchor_keep is not None:
            a = self.anchor_keep
            if a.shape[-1] == loss.shape[1]:           # (B,1,A) -> (B,A,1)
                a = a.transpose(1, 2)
            keep = keep * a.to(loss.dtype)
        if self.class_keep is not None:
            keep = keep * self.class_keep.to(loss.dtype)

        # Anchor yang benar-benar ditugasi label tidak boleh ikut disamarkan.
        keep = torch.maximum(keep, (target > 0).to(loss.dtype))
        self.n_calls += 1
        self.last_kept = float(keep.mean().detach().cpu())
        return loss * keep


# --------------------------------------------------------------------------- #
def _criteria(model) -> list:
    """Semua v8DetectionLoss di dalam kriterion model (1 biasa, 2 end-to-end)."""
    crit = getattr(model, "criterion", None)
    if crit is None:
        return []
    out = []
    for attr in ("one2many", "one2one"):
        sub = getattr(crit, attr, None)
        if sub is not None and hasattr(sub, "bce"):
            out.append(sub)
    if not out and hasattr(crit, "bce"):
        out.append(crit)
    return out


def ensure_criterion(model) -> bool:
    """Bangun kriterion sekarang supaya pembungkus bisa dipasang lebih awal."""
    if getattr(model, "criterion", None) is None:
        try:
            model.criterion = model.init_criterion()
        except Exception:
            return False
    return getattr(model, "criterion", None) is not None


def install(model) -> int:
    """Pasang MaskedBCE. Idempoten. Return jumlah kriterion yang dipasangi."""
    if not ensure_criterion(model):
        return 0
    n = 0
    for c in _criteria(model):
        if not isinstance(c.bce, MaskedBCE):
            c.bce = MaskedBCE(c.bce)
        n += 1
    return n


def wrappers(model) -> list[MaskedBCE]:
    return [c.bce for c in _criteria(model) if isinstance(c.bce, MaskedBCE)]


def set_masks(model, anchor_keep=None, class_keep=None) -> int:
    ws = wrappers(model)
    for w in ws:
        w.anchor_keep = anchor_keep
        w.class_keep = class_keep
    return len(ws)


def clear_masks(model) -> None:
    for w in wrappers(model):
        w.clear()


def coverage(model) -> float:
    ws = wrappers(model)
    return float(np.mean([w.last_kept for w in ws])) if ws else 1.0


# --------------------------------------------------------------------------- #
# Pembangunan bobot
# --------------------------------------------------------------------------- #
def head_strides(model, default=(8, 16, 32)) -> tuple:
    try:
        s = model.model[-1].stride
        vals = tuple(int(v) for v in s)
        return vals or default
    except Exception:
        return default


def anchor_grid(imgsz: int, strides, device) -> tuple[torch.Tensor, list]:
    """Pusat anchor (A,2) piksel, urutan `make_anchors` Ultralytics."""
    pts, shapes = [], []
    for s in strides:
        H = W = int(imgsz // s)
        shapes.append((H, W))
        sy = (torch.arange(H, device=device, dtype=torch.float32) + 0.5) * s
        sx = (torch.arange(W, device=device, dtype=torch.float32) + 0.5) * s
        yy, xx = torch.meshgrid(sy, sx, indexing="ij")
        pts.append(torch.stack((xx.reshape(-1), yy.reshape(-1)), 1))
    return (torch.cat(pts, 0) if pts else torch.zeros((0, 2), device=device)), shapes


def build_anchor_keep(ignore_boxes, imgsz: int, strides, device,
                      ignore_weight: float = 0.0) -> torch.Tensor | None:
    """(B,1,A): `ignore_weight` di dalam region IGNORE, 1.0 di luar."""
    if not ignore_boxes:
        return None
    if all(b is None or len(b) == 0 for b in ignore_boxes):
        return None
    ctr, _ = anchor_grid(imgsz, strides, device)
    A = ctr.shape[0]
    if A == 0:
        return None
    B = len(ignore_boxes)
    keep = torch.ones((B, 1, A), device=device)
    cx, cy = ctr[:, 0], ctr[:, 1]
    for bi, boxes in enumerate(ignore_boxes):
        if boxes is None or len(boxes) == 0:
            continue
        t = torch.as_tensor(np.asarray(boxes, np.float32).reshape(-1, 4),
                            device=device, dtype=torch.float32)
        inside = ((cx[None, :] >= t[:, 0:1]) & (cx[None, :] <= t[:, 2:3])
                  & (cy[None, :] >= t[:, 1:2]) & (cy[None, :] <= t[:, 3:4])).any(0)
        keep[bi, 0][inside] = float(ignore_weight)
    return keep


def build_class_keep(vocabs, nc: int, device) -> torch.Tensor | None:
    """(B,1,nc): 0.0 untuk kelas di luar kosakata sampel, 1.0 untuk sisanya.

    `vocabs[i] = None` berarti "kosakata penuh" (sampel dilabeli dengan
    kosakata sekarang) dan tidak menyamarkan apa pun.
    """
    if not vocabs or all(v is None for v in vocabs):
        return None
    B = len(vocabs)
    keep = torch.ones((B, 1, nc), device=device)
    for i, v in enumerate(vocabs):
        if v is None:
            continue
        keep[i, 0] = 0.0
        for c in v:
            if 0 <= int(c) < nc:
                keep[i, 0, int(c)] = 1.0
    return keep
