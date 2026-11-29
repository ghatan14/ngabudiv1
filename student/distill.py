"""Distilasi dari snapshot student lama (Learning-without-Forgetting untuk deteksi).

=============================================================================
v2.6 -- DITULIS ULANG UNTUK LAYOUT HEAD YOLO26 YANG SEBENARNYA
=============================================================================

Versi sebelumnya melapor `kd_mode = unavailable` pada SETIAP update, sehingga
L_KD identik 0 dan seluruh mekanisme anti-forgetting tidak pernah berjalan.
Penyebabnya sudah diverifikasi langsung terhadap head YOLO26 (ultralytics
8.4.x):

    net.train(); net(x)  ->
      {"one2many": {"boxes":  Tensor(B, 4,  A),
                    "scores": Tensor(B, nc, A),
                    "feats":  [Tensor(B,64,80,80), Tensor(B,128,40,40),
                               Tensor(B,256,20,20)]},
       "one2one":  { ...sama... }}

`_extract_groups` lama hanya memungut tensor 4-D, jadi satu-satunya yang
terlihat adalah `feats` NECK -- kanalnya 64/128/256, tidak seragam, sehingga
uji `(C - nc) % 4 == 0` gagal dan seluruh grup dibuang. Tensor yang benar-benar
dibutuhkan, `boxes` dan `scores`, berdimensi 3 dan tidak pernah tersentuh.

Modul ini sekarang membaca `boxes`/`scores` secara langsung, dan tetap
mendukung layout lama (YOLOv8/v10: daftar tensor 4-D `cat(cv2, cv3)`) lewat
`_from_legacy_maps`.

Bobot IGNORE kini bekerja pada tingkat ANCHOR, bukan sel feature-map, karena
di YOLO26 anchor sudah diratakan menjadi satu sumbu A. Grid anchor dibangun
ulang dari bentuk `feats` (stride = imgsz / H), sehingga tidak bergantung pada
internal Ultralytics versi tertentu.

MENGAPA SUKU INI PENTING
------------------------
Loss deteksi YOLO memperlakukan setiap anchor yang tidak cocok dengan label
sebagai BACKGROUND. Karena recall pseudo-label teacher selalu bocor, setiap
objek yang terlewat mendorong logit kelasnya ke nol; setelah ratusan update
kelas itu terhapus dari head. Suku distilasi menahan tarikan tersebut pada
anchor tempat model lama YAKIN, dan DIPERKUAT (`ignore_gain`) di dalam region
IGNORE -- yaitu tepat di tempat teacher berkata "mungkin ada objek di sini,
saya tidak yakin". Tanpa suku ini, IGNORE = BACKGROUND dan region ignore
justru mempercepat penghapusan kelas.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


# --------------------------------------------------------------------------- #
# Introspeksi head
# --------------------------------------------------------------------------- #
def _head_meta(model):
    """Ambil (nc, reg_max) dari modul Detect terakhir."""
    try:
        head = model.model[-1]
    except Exception:
        return None, None
    nc = getattr(head, "nc", None)
    reg_max = getattr(head, "reg_max", None)
    if not isinstance(reg_max, int) or reg_max < 1:
        reg_max = 1                       # YOLO26 membuang DFL
    return nc, reg_max


def _from_legacy_maps(tensors, nc):
    """Layout lama (YOLOv8/v10): daftar peta 4-D `cat(box, cls)` per level.

    Return (boxes, scores, shapes) yang sudah diratakan ke sumbu anchor,
    supaya sisa modul hanya perlu menangani SATU bentuk data.
    """
    if nc is None:
        return None
    maps = [t for t in tensors if torch.is_tensor(t) and t.dim() == 4]
    if not maps:
        return None
    chans = {int(t.shape[1]) for t in maps}
    if len(chans) != 1:
        return None                       # fitur neck, bukan keluaran head
    c = chans.pop()
    nb = c - int(nc)
    if nb <= 0 or nb % 4 != 0:
        return None
    b_list, s_list, shapes = [], [], []
    for t in maps:
        B, _, H, W = t.shape
        shapes.append((H, W))
        b_list.append(t[:, :nb].reshape(B, nb, H * W))
        s_list.append(t[:, nb:].reshape(B, int(nc), H * W))
    return (torch.cat(b_list, 2), torch.cat(s_list, 2), shapes)


def head_streams(preds, nc=None) -> dict:
    """Normalisasi keluaran head menjadi {cabang: (boxes, scores, shapes)}.

    Menangani tiga bentuk:
      * YOLO26   : dict {"one2one"/"one2many": {"boxes","scores","feats"}}
      * eval mode: tuple (keluaran_terpostproses, dict di atas)
      * YOLOv8/10: daftar tensor 4-D (dibungkus sebagai cabang "one2many")
    """
    if isinstance(preds, (list, tuple)):
        # eval mode YOLO26 -> (y, dict); YOLOv8 -> daftar peta 4-D
        for item in preds:
            if isinstance(item, dict):
                return head_streams(item, nc)
        legacy = _from_legacy_maps(list(preds), nc)
        return {"one2many": legacy} if legacy else {}

    if not isinstance(preds, dict):
        return {}

    # dict gaya YOLO26
    if "boxes" in preds and "scores" in preds:
        feats = preds.get("feats") or []
        shapes = [tuple(f.shape[2:]) for f in feats if torch.is_tensor(f)]
        return {"one2many": (preds["boxes"], preds["scores"], shapes)}

    out = {}
    for key in ("one2one", "one2many"):
        v = preds.get(key)
        if v is None:
            continue
        if isinstance(v, dict) and "boxes" in v and "scores" in v:
            feats = v.get("feats") or []
            shapes = [tuple(f.shape[2:]) for f in feats if torch.is_tensor(f)]
            out[key] = (v["boxes"], v["scores"], shapes)
        elif isinstance(v, (list, tuple)):
            legacy = _from_legacy_maps(list(v), nc)
            if legacy:
                out[key] = legacy
    return out


# --------------------------------------------------------------------------- #
# Bobot IGNORE pada tingkat anchor
# --------------------------------------------------------------------------- #
def anchor_centers(shapes, imgsz: int, device) -> torch.Tensor:
    """Pusat anchor (A, 2) dalam piksel kanvas, urutan Ultralytics make_anchors.

    Level diurutkan stride menaik (8, 16, 32); tiap level diratakan row-major.
    """
    pts = []
    for (H, W) in shapes:
        stride = imgsz / float(H)
        sy = (torch.arange(H, device=device, dtype=torch.float32) + 0.5) * stride
        sx = (torch.arange(W, device=device, dtype=torch.float32) + 0.5) * stride
        yy, xx = torch.meshgrid(sy, sx, indexing="ij")
        pts.append(torch.stack((xx.reshape(-1), yy.reshape(-1)), 1))
    return torch.cat(pts, 0) if pts else torch.zeros((0, 2), device=device)


def ignore_anchor_mask(ignore_boxes, shapes, imgsz: int, A: int,
                       device) -> torch.Tensor | None:
    """(B, 1, A) bernilai 1.0 di anchor yang pusatnya jatuh di region IGNORE."""
    if not ignore_boxes or not shapes:
        return None
    ctr = anchor_centers(shapes, imgsz, device)
    if len(ctr) != A:                     # bentuk tak terduga -> jangan menebak
        return None
    B = len(ignore_boxes)
    mask = torch.zeros((B, 1, A), device=device)
    cx, cy = ctr[:, 0], ctr[:, 1]
    for bi, boxes in enumerate(ignore_boxes):
        if boxes is None or len(boxes) == 0:
            continue
        arr = np.asarray(boxes, np.float32).reshape(-1, 4)
        t = torch.as_tensor(arr, device=device, dtype=torch.float32)
        inside = ((cx[None, :] >= t[:, 0:1]) & (cx[None, :] <= t[:, 2:3])
                  & (cy[None, :] >= t[:, 1:2]) & (cy[None, :] <= t[:, 3:4]))
        mask[bi, 0] = inside.any(0).float()
    return mask


# --------------------------------------------------------------------------- #
# L_KD
# --------------------------------------------------------------------------- #
def distillation_loss(preds_new, preds_old, model_for_meta=None,
                      conf_thresh: float = 0.25,
                      ignore_boxes=None, imgsz: int = 640,
                      ignore_gain: float = 3.0,
                      box_weight: float = 0.5,
                      branches: tuple[str, ...] = ("one2one", "one2many"),
                      report: dict | None = None) -> torch.Tensor:
    """L_KD antara keluaran head baru dan snapshot lama.

    Anchor yang diikutsertakan:
      * model lama YAKIN di sana (max sigmoid >= conf_thresh), ATAU
      * anchor berada di dalam region IGNORE.

    Bobotnya `ignore_gain` di dalam region IGNORE, 1.0 di luar. Penyebutnya
    memakai JUMLAH ANCHOR terpilih, bukan jumlah bobot -- kalau memakai jumlah
    bobot, faktor ignore_gain muncul di pembilang dan penyebut lalu saling
    meniadakan sehingga penguatan menjadi no-op.
    """
    nc, _ = _head_meta(model_for_meta) if model_for_meta is not None else (None, None)
    sn = head_streams(preds_new, nc)
    so = head_streams(preds_old, nc)

    if report is not None:
        report["kd_nc"] = nc
        report["kd_branches_new"] = sorted(sn)
        report["kd_branches_old"] = sorted(so)

    shared = [b for b in branches if b in sn and b in so]
    if not shared:
        if report is not None:
            report["kd_mode"] = "unavailable"
            report["kd_levels"] = 0
        dev = _any_device(preds_new)
        return torch.zeros((), device=dev)

    device = sn[shared[0]][0].device
    total = torch.zeros((), device=device)
    n_terms = 0
    shapes_used = None

    for br in shared:
        bn, cn, shapes = sn[br]
        bo, co, _ = so[br]
        if bn.shape != bo.shape or cn.shape != co.shape:
            continue
        shapes_used = shapes or shapes_used

        A = cn.shape[-1]
        ign = ignore_anchor_mask(ignore_boxes, shapes, imgsz, A, device) \
            if (ignore_boxes is not None and ignore_gain > 1.0) else None

        p_old = torch.sigmoid(co.detach())
        conf_old = p_old.max(dim=1, keepdim=True).values          # (B,1,A)

        sel = (conf_old >= conf_thresh).float()
        if ign is not None:
            sel = torch.maximum(sel, ign)                          # ignore selalu ikut
            w = sel * (1.0 + (ignore_gain - 1.0) * ign)
        else:
            w = sel
        denom = sel.sum().clamp(min=1.0)

        cls_kd = F.binary_cross_entropy_with_logits(cn, p_old, reduction="none")
        cls_kd = (cls_kd.mean(dim=1, keepdim=True) * w).sum() / denom

        box_kd = F.smooth_l1_loss(bn, bo.detach(), reduction="none", beta=1.0)
        box_kd = (box_kd.mean(dim=1, keepdim=True) * w).sum() / denom

        total = total + cls_kd + box_weight * box_kd
        n_terms += 1

    if report is not None:
        report["kd_mode"] = "yolo26_head" if n_terms else "unavailable"
        report["kd_levels"] = n_terms
        report["kd_shapes"] = shapes_used
    if n_terms == 0:
        return torch.zeros((), device=device)
    return total / n_terms


def _any_device(preds):
    if torch.is_tensor(preds):
        return preds.device
    if isinstance(preds, dict):
        for v in preds.values():
            d = _any_device(v)
            if d is not None:
                return d
    if isinstance(preds, (list, tuple)):
        for v in preds:
            d = _any_device(v)
            if d is not None:
                return d
    return torch.device("cpu")


# --------------------------------------------------------------------------- #
def l2sp_penalty(model, base_state: dict, weight: float) -> torch.Tensor:
    """Regularisasi ||theta - theta_base||^2 (L2-SP). 0 = nonaktif."""
    dev = next(model.parameters()).device
    if weight <= 0 or not base_state:
        return torch.zeros((), device=dev)
    total = None
    for name, p in model.named_parameters():
        if not p.requires_grad or name not in base_state:
            continue
        ref = base_state[name]
        if ref.shape != p.shape:
            continue
        term = (p - ref.to(p.device)).pow(2).sum()
        total = term if total is None else total + term
    if total is None:
        return torch.zeros((), device=dev)
    return weight * total


# --------------------------------------------------------------------------- #
# Kompatibilitas mundur (dipakai uji lama / kode pihak ketiga)
# --------------------------------------------------------------------------- #
def _extract_groups(preds) -> list[list[torch.Tensor]]:
    if torch.is_tensor(preds):
        return [[preds]] if preds.dim() == 4 else []
    if isinstance(preds, dict):
        groups = []
        for key in ("one2one", "one2many"):
            if key in preds:
                groups.extend(_extract_groups(preds[key]))
        if groups:
            return groups
        for v in preds.values():
            groups.extend(_extract_groups(v))
        return groups
    if isinstance(preds, (list, tuple)):
        direct = [t for t in preds if torch.is_tensor(t) and t.dim() == 4]
        if direct:
            return [direct]
        groups = []
        for v in preds:
            groups.extend(_extract_groups(v))
        return groups
    return []