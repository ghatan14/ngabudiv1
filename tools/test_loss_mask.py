"""Uji regresi penyamaran loss klasifikasi (student/loss_mask.py).

Kode ini mengubah nilai loss secara diam-diam. Kalau urutan anchor tidak
cocok dengan `make_anchors` Ultralytics, atau kalau anchor positif ikut
tersamarkan, seluruh hasil di hilirnya salah tanpa satu pun error muncul.
Empat pemeriksaan di bawah menutup persis kemungkinan itu.

    python -m tools.test_loss_mask
"""

from __future__ import annotations

import os
import sys

import numpy as np
import torch

_HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from student import loss_mask                                     # noqa: E402


def _model():
    """Head YOLO26 apa adanya. `nc` tidak penting di sini: yang diuji adalah
    urutan anchor dan aritmetika bobot, bukan ruang kelas KITTI."""
    from ultralytics import YOLO

    from student.yolo26_student import ensure_loss_hyp
    net = YOLO("yolo26n.yaml").model
    ensure_loss_hyp(net)
    return net


def _batch(net, imgsz, boxes_xywhn, classes, device="cpu"):
    n = len(classes)
    return {
        "img": torch.rand(1, 3, imgsz, imgsz, device=device) * 0.5 + 0.25,
        "cls": torch.tensor(classes, dtype=torch.float32, device=device).view(-1, 1),
        "bboxes": torch.tensor(boxes_xywhn, dtype=torch.float32, device=device).view(n, 4),
        "batch_idx": torch.zeros(n, device=device),
    }


def main():
    torch.manual_seed(0)
    imgsz = 256
    net = _model()
    nc = net.model[-1].nc
    net.train()
    for m in net.modules():
        if isinstance(m, torch.nn.BatchNorm2d):
            m.eval()

    batch = _batch(net, imgsz, [[0.25, 0.25, 0.12, 0.10]], [0.0])
    strides = loss_mask.head_strides(net)
    ctr, shapes = loss_mask.anchor_grid(imgsz, strides, torch.device("cpu"))
    A = ctr.shape[0]

    with torch.no_grad():
        preds = net(batch["img"])
    base, _ = net.loss(batch, preds)
    base = float(base.sum())
    ok = True

    # --- 1. jumlah anchor cocok dengan yang dilihat kriterion -------------- #
    A_crit = int(preds["one2one"]["scores"].shape[-1])
    print(f"[1] anchor: grid={A}  head={A_crit}  "
          f"shapes={shapes}  -> {'OK' if A == A_crit else 'GAGAL'}")
    ok &= (A == A_crit)

    # --- 2. IGNORE di area KOSONG menurunkan loss -------------------------- #
    # kotak ignore di kuadran kanan-bawah, jauh dari GT di kiri-atas
    ign = [np.array([[0.55 * imgsz, 0.55 * imgsz, 0.98 * imgsz, 0.98 * imgsz]], np.float32)]
    keep = loss_mask.build_anchor_keep(ign, imgsz, strides, torch.device("cpu"), 0.0)
    frac = float((keep == 0).float().mean())
    loss_mask.install(net)
    loss_mask.set_masks(net, keep, None)
    masked, _ = net.loss(batch, preds)
    masked = float(masked.sum())
    loss_mask.clear_masks(net)
    print(f"[2] IGNORE menutup {frac * 100:.1f}% anchor  "
          f"loss {base:.4f} -> {masked:.4f}  "
          f"-> {'OK' if masked < base else 'GAGAL'}")
    ok &= masked < base

    # --- 3. anchor POSITIF tidak ikut disamarkan --------------------------- #
    # ignore menutup SELURUH gambar; loss harus tetap jauh di atas nol karena
    # suku positif (box + dfl + cls pada anchor bertarget) dipertahankan.
    ign_all = [np.array([[0.0, 0.0, float(imgsz), float(imgsz)]], np.float32)]
    keep_all = loss_mask.build_anchor_keep(ign_all, imgsz, strides,
                                           torch.device("cpu"), 0.0)
    loss_mask.set_masks(net, keep_all, None)
    masked_all, _ = net.loss(batch, preds)
    masked_all = float(masked_all.sum())
    loss_mask.clear_masks(net)
    print(f"[3] IGNORE menutup 100% anchor  loss={masked_all:.4f} "
          f"(harus > 0 dan < {base:.4f})  "
          f"-> {'OK' if 0.0 < masked_all < base else 'GAGAL'}")
    ok &= 0.0 < masked_all < base

    # --- 4. class_keep memblokir kanal di luar kosakata -------------------- #
    ck = loss_mask.build_class_keep([(0,)], nc, torch.device("cpu"))
    loss_mask.set_masks(net, None, ck)
    masked_c, _ = net.loss(batch, preds)
    masked_c = float(masked_c.sum())
    loss_mask.clear_masks(net)
    n_open = int(ck.sum())
    print(f"[4] kosakata {{0}} -> {n_open}/{nc} kanal terbuka  "
          f"loss {base:.4f} -> {masked_c:.4f}  "
          f"-> {'OK' if masked_c < base else 'GAGAL'}")
    ok &= masked_c < base

    # --- 5. tanpa mask, hasilnya identik dengan sebelum pemasangan --------- #
    again, _ = net.loss(batch, preds)
    again = float(again.sum())
    same = abs(again - base) < 1e-5
    print(f"[5] tanpa mask setelah dipasang: {again:.4f} vs {base:.4f}  "
          f"-> {'OK' if same else 'GAGAL'}")
    ok &= same

    print("\n" + ("SEMUA PEMERIKSAAN LULUS" if ok else "ADA PEMERIKSAAN GAGAL"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
