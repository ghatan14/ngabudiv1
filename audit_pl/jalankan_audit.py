"""Satu run NGABUDI (deploy_sim, seed tertentu) + rekaman pseudo-label + audit.

    python -m audit_pl.jalankan_audit --seed 0 -- --weights runs/base/yolo26s_kitti.pt --stream data/kitti/training/image_2 --eval-root data/kitti --eval-split training --shift 0.4 --trigger-frames 20 --checkpoints 12 --eval-restored --no-progress --out runs/audit_pl/ngabudi_s0_audit.json

Semua argumen sesudah `--` diteruskan apa adanya ke experiments.deploy_sim,
jadi run ini SAMA dengan run utama (pembanding.driver memakai argumen yang
sama). Seed dipasang persis seperti pembanding.ngabudi_seed: random, numpy,
torch (CPU+CUDA), dan cfg.adaer.seed.

Keluaran:
  <out>                    JSON deploy_sim biasa (mAP, kurva, dsb.)
  <out tanpa .json>.pl.jsonl  rekaman pseudo-label per frame (tanpa GT)
  <out tanpa .json>_pl_*      hasil audit (dibuat audit_pl.analisis)

GT KITTI tidak dibaca selama run. Ia baru dibaca oleh audit_pl.analisis
setelah run selesai.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time


def _set_seed(seed: int) -> None:
    try:
        from pembanding.umum import set_seed      # identik dengan run pembanding
        set_seed(seed)
        return
    except Exception:
        pass
    import numpy as np
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _ambil(rest, nama, bawaan=None):
    for i, a in enumerate(rest):
        if a == nama and i + 1 < len(rest):
            return rest[i + 1]
        if a.startswith(nama + "="):
            return a.split("=", 1)[1]
    return bawaan


def main(argv=None):
    p = argparse.ArgumentParser(add_help=True,
                                description="Run NGABUDI + audit pseudo-label")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--log", default=None,
                   help="berkas rekaman JSONL (bawaan: <out>.pl.jsonl)")
    p.add_argument("--jendela", type=int, default=6,
                   help="jumlah jendela aliran untuk kurva evolusi (bawaan 6)")
    p.add_argument("--tanpa-analisis", action="store_true")
    args, rest = p.parse_known_args(argv)
    if rest and rest[0] == "--":
        rest = rest[1:]

    out = _ambil(rest, "--out")
    if out is None:
        out = os.path.join("runs", "audit_pl", f"ngabudi_s{args.seed}_audit.json")
        rest = rest + ["--out", out]
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    stem_out = os.path.splitext(out)[0]
    log = args.log or stem_out + ".pl.jsonl"

    # --- seed: urutan sama dengan pembanding.ngabudi_seed ---
    _set_seed(args.seed)
    import experiments.deploy_sim as ds
    _orig = ds.default_config

    def _dc():
        cfg = _orig()
        cfg.adaer.seed = int(args.seed)
        return cfg

    ds.default_config = _dc

    from audit_pl import AUDIT_VERSION, rekam
    rekam.pasang(log, meta={"audit_version": AUDIT_VERSION, "seed": args.seed,
                            "argv": rest, "mulai": time.strftime("%Y-%m-%d %H:%M:%S")})
    print(f"[audit-pl] v{AUDIT_VERSION} seed={args.seed}  rekaman -> {log}")
    print("[audit-pl] kait perekam PASIF terpasang; GT tidak dibaca selama run.")

    sys.argv = ["experiments.deploy_sim"] + list(rest)
    try:
        ds.main()
    finally:
        n = rekam.tutup()
        print(f"[audit-pl] {n} baris rekaman ditulis.")

    if os.path.isfile(out):
        try:
            with open(out, encoding="utf-8") as f:
                obj = json.load(f)
            obj["seed"] = int(args.seed)
            obj["metode"] = "ngabudi"
            obj["audit_pl_log"] = log
            with open(out, "w", encoding="utf-8") as f:
                json.dump(obj, f, indent=2)
            rows = [r for r in obj.get("rows", []) if not r.get("comparator")]
            if rows:
                fin = rows[-1]
                print(f"[audit-pl] mAP50 akhir run ini = {fin['mAP']:.4f} "
                      f"(mAP50-95 {fin['mAP_50_95']:.4f}). Bandingkan dengan "
                      f"runs/pembanding/ngabudi_s{args.seed}.json -- selisih "
                      f"kecil wajar (nondeterminisme GPU).")
        except Exception as e:
            print(f"[audit-pl] peringatan: tidak bisa membaca {out}: {e!r}")

    if not args.tanpa_analisis:
        from audit_pl import analisis
        analisis.main(["--log", log,
                       "--eval-root", _ambil(rest, "--eval-root", "data/kitti"),
                       "--eval-split", _ambil(rest, "--eval-split", "training"),
                       "--jendela", str(args.jendela),
                       "--out-prefix", stem_out + "_pl"])


if __name__ == "__main__":
    main()
