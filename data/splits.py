"""Pembelahan train/val yang konsisten dengan `prepare_kitti.py`.

Tanpa modul ini, frame val lab_sim diambil dari kumpulan yang sama dengan set
pelatihan `train_base.py`, sehingga model dievaluasi pada gambar yang sudah
dihafalnya. Gejalanya: mAP Pedestrian 0.96 pada YOLO nano -- angka yang tidak
mungkin dicapai tanpa kebocoran.

`data/kitti.py::kitti_to_yolo` membelah seperti ini:

    images  = sorted(glob(*.png) + glob(*.jpg))     # path LENGKAP, bukan stem
    rng     = random.Random(cfg.seed)
    rng.shuffle(images)
    val_set = set(images[: int(len(images) * val_ratio)])

Fungsi di bawah mereplikasinya persis, termasuk fakta bahwa pengacakan bekerja
pada path lengkap dan bukan pada stem -- urutan keduanya berbeda, jadi detail
ini penting.
"""

from __future__ import annotations

import glob
import os
import random


def _all_image_paths(cfg) -> list[str]:
    d = os.path.join(cfg.dataset.root, cfg.dataset.split, cfg.dataset.image_subdir)
    return sorted(glob.glob(os.path.join(d, "*.png"))
                  + glob.glob(os.path.join(d, "*.jpg")))


def base_train_val_stems(cfg, val_ratio: float | None = None,
                         seed: int | None = None) -> tuple[list[str], list[str]]:
    """Return (stem_train, stem_val) identik dengan pembelahan prepare_kitti."""
    images = _all_image_paths(cfg)
    if not images:
        raise FileNotFoundError(
            f"Tidak ada gambar di {cfg.dataset.root}/{cfg.dataset.split}/"
            f"{cfg.dataset.image_subdir}")

    ratio = cfg.dataset.val_ratio if val_ratio is None else val_ratio
    rng = random.Random(cfg.dataset.seed if seed is None else seed)
    shuffled = list(images)
    rng.shuffle(shuffled)

    n_val = int(len(shuffled) * ratio)
    val_paths = set(shuffled[:n_val])

    to_stem = lambda p: os.path.splitext(os.path.basename(p))[0]  # noqa: E731
    val = sorted(to_stem(p) for p in val_paths)
    train = sorted(to_stem(p) for p in images if p not in val_paths)
    return train, val


def verify_no_leak(train_stems, val_stems) -> dict:
    a, b = set(train_stems), set(val_stems)
    overlap = a & b
    return {"n_train": len(a), "n_val": len(b),
            "n_overlap": len(overlap), "clean": not overlap}
