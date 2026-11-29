"""Jalankan `experiments.deploy_sim` (NGABUDI penuh) dengan seed tertentu
TANPA mengubah satu baris pun deploy_sim.py.

    python -m pembanding.ngabudi_seed --seed 1 -- \
        --weights runs/base/yolo26s_kitti.pt --stream data/kitti/training/image_2 \
        --eval-root data/kitti --shift 0.4 --trigger-frames 20 --checkpoints 12 \
        --eval-restored --save-adapted runs/pembanding/ngabudi_s1_adapted.pt \
        --out runs/pembanding/ngabudi_s1.json

Yang diseed: `random`, `numpy`, `torch` (CPU+CUDA) dan `cfg.adaer.seed`
(sampling AdaER, kandidat C-CMR, rng trainer). Aliran, set evaluasi, seed
derau pergeseran (42), dan seluruh hiperparameter TIDAK berubah -- persis
definisi "five independent seeds" di naskah.

deploy_sim.py v2.9.8 tidak punya flag --seed; tanpa pembungkus ini satu-satunya
sumber variasi antar-run adalah nondeterminisme GPU.
"""

from __future__ import annotations

import argparse
import json
import os
import sys


def main():
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--seed", type=int, required=True)
    args, rest = p.parse_known_args()
    if rest and rest[0] == "--":
        rest = rest[1:]

    from pembanding.umum import set_seed
    set_seed(args.seed)

    import experiments.deploy_sim as ds
    _orig = ds.default_config

    def _dc():
        cfg = _orig()
        cfg.adaer.seed = int(args.seed)
        return cfg

    ds.default_config = _dc
    sys.argv = ["experiments.deploy_sim"] + list(rest)
    print(f"[ngabudi-seed] seed={args.seed}  (random/numpy/torch + cfg.adaer.seed)")
    ds.main()

    # cap seed ke JSON keluaran deploy_sim
    out = None
    for i, a in enumerate(rest):
        if a == "--out" and i + 1 < len(rest):
            out = rest[i + 1]
        elif a.startswith("--out="):
            out = a.split("=", 1)[1]
    if out and os.path.isfile(out):
        with open(out) as f:
            obj = json.load(f)
        obj["seed"] = int(args.seed)
        obj["metode"] = "ngabudi"
        with open(out, "w") as f:
            json.dump(obj, f, indent=2)


if __name__ == "__main__":
    main()
