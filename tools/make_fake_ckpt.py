"""Buat checkpoint YOLO26 8-kelas berbobot acak untuk uji struktur.

Dipakai oleh tools/repro_kd.py, tools/test_kd_fixed.py, tools/e2e_smoke.py.
BUKAN model terlatih -- tujuannya hanya memberi head dengan bentuk yang benar
supaya jalur kode (loss, distilasi, EMA, guard) bisa diuji tanpa GPU, tanpa
KITTI, dan tanpa mengunduh bobot apa pun.

    python -m tools.make_fake_ckpt
"""
import os
import warnings

warnings.filterwarnings("ignore")

import torch
from ultralytics.nn.tasks import DetectionModel
from ultralytics.utils import DEFAULT_CFG_DICT, IterableSimpleNamespace

NAMES = ["Car", "Van", "Truck", "Pedestrian", "Person_sitting", "Cyclist",
         "Tram", "Misc"]
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "runs", "base", "fake8.pt")


def main(out: str = OUT):
    os.makedirs(os.path.dirname(out), exist_ok=True)
    net = DetectionModel("yolo26n.yaml", nc=len(NAMES), verbose=False)
    net.names = {i: n for i, n in enumerate(NAMES)}
    net.args = IterableSimpleNamespace(**DEFAULT_CFG_DICT)
    torch.save({"model": net.half(), "date": "synthetic",
                "version": "fake", "train_args": dict(DEFAULT_CFG_DICT)}, out)
    print(f"[fake-ckpt] -> {out}")
    return out


if __name__ == "__main__":
    main()
