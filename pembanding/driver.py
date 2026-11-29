"""Jalankan seluruh tabel pembanding dari SATU perintah (dengan resume).

    python -m pembanding.driver --weights runs/base/yolo26s_kitti.pt \
        --stream data/kitti/training/image_2 --eval-root data/kitti --shift 0.4 \
        --seeds 0,1,2 --sapu-lr --ngabudi

Urutan kerja:
  1. `beku` lebih dulu -- harus 0.5890 (baris naskah). Bila tidak, berhenti.
  2. (--sapu-lr) untuk tiap metode bergradien, seed pertama dijalankan pada
     tiap lr di grid metode itu; lr dengan mAP50 akhir TERTINGGI pada set
     evaluasi dipilih. Pemilihan "oracle" ini MENGUNTUNGKAN pembanding --
     NGABUDI tidak mendapat penyetelan serupa -- sehingga perbandingannya
     konservatif. Sebut ini di naskah.
  3. Seluruh metode x seed (seed pertama memakai ulang run sapuan terbaik).
  4. (--ngabudi) NGABUDI penuh per seed lewat pembanding.ngabudi_seed, lalu
     retensi 400 citra bersih dari checkpoint EMA-nya.
  5. Tabel: pembanding.tabel.

Setiap run = proses terpisah; satu run gagal/OOM tidak menjatuhkan sisanya.
JSON yang sudah ada dilewati (resume) kecuali --no-resume.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time

BAWAAN = "beku,adabn,tent,mt,mt_r,cotta,sfod_fixed,whw,rtsfod,rtsfod_r"


def _lr_grid(metode: str):
    from pembanding.jalankan import METODE
    K = METODE[metode]
    return tuple(K.lr_grid), K.lr_bawaan


def _jalan(cmd, dry):
    print("\n$ " + " ".join(cmd), flush=True)
    if dry:
        return 0
    t0 = time.time()
    rc = subprocess.call(cmd)
    print(f"[driver] selesai rc={rc} dalam {(time.time() - t0) / 60:.1f} menit", flush=True)
    return rc


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--weights", default="runs/base/yolo26s_kitti.pt")
    p.add_argument("--stream", default="data/kitti/training/image_2")
    p.add_argument("--eval-root", default="data/kitti")
    p.add_argument("--eval-split", default="training")
    p.add_argument("--val-list", default=None)
    p.add_argument("--max-eval", type=int, default=0)
    p.add_argument("--max-frames", type=int, default=0)
    p.add_argument("--shift", type=float, default=0.4)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--checkpoints", type=int, default=4)
    p.add_argument("--metode", default=BAWAAN)
    p.add_argument("--seeds", default="0,1,2")
    p.add_argument("--sapu-lr", action="store_true")
    p.add_argument("--ngabudi", action="store_true",
                   help="jalankan juga NGABUDI penuh per seed (~40 menit/seed di RTX 4090)")
    p.add_argument("--ngabudi-extra",
                   default="--trigger-frames 20 --checkpoints 12 --eval-restored",
                   help="argumen deploy_sim untuk NGABUDI (HARUS sama dengan run utama)")
    p.add_argument("--out-dir", default="runs/pembanding")
    p.add_argument("--no-resume", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args(argv)

    from pembanding.tabel import _stdout_aman
    _stdout_aman()
    py = sys.executable
    seeds = [int(s) for s in a.seeds.split(",") if s.strip()]
    metode = [m.strip() for m in a.metode.split(",") if m.strip()]
    os.makedirs(a.out_dir, exist_ok=True)
    sapu_dir = os.path.join(a.out_dir, "sapu")
    umum = ["--weights", a.weights, "--stream", a.stream, "--eval-root", a.eval_root,
            "--eval-split", a.eval_split, "--shift", str(a.shift),
            "--batch", str(a.batch), "--out-dir", a.out_dir, "--no-progress"]
    if a.val_list:
        umum += ["--val-list", a.val_list]
    if a.max_eval:
        umum += ["--max-eval", str(a.max_eval)]
    if a.max_frames:
        umum += ["--max-frames", str(a.max_frames)]
    ada = (lambda q: os.path.isfile(q) and not a.no_resume)
    gagal = []

    # 1) kontrol beku lebih dulu
    if "beku" in metode:
        out = os.path.join(a.out_dir, f"beku_s{seeds[0]}.json")
        if not ada(out):
            rc = _jalan([py, "-m", "pembanding.jalankan", "--metode", "beku",
                         "--seed", str(seeds[0]), "--out", out] + umum, a.dry_run)
            if rc:
                gagal.append(out)
        if os.path.isfile(out) and not a.dry_run:
            with open(out) as f:
                ob = json.load(f)
            b = ob["final"]["mAP"]
            rb = (ob.get("retensi_bersih") or {}).get("mAP")
            print(f"[driver] kontrol beku mAP50 = {b:.4f} (naskah Tabel 6: 0.5890)"
                  + (f" | retensi bersih 400 = {rb:.4f} (naskah Tabel 8: 0.9272)"
                     if rb is not None else ""))
            if abs(b - 0.5890) > 0.002 and not a.max_eval and not a.max_frames:
                print("[driver] BERHENTI: harness tidak sebangun dengan run naskah. "
                      "Periksa --weights / --shift / --eval-root.")
                return 2
            if rb is not None and abs(rb - 0.9272) > 0.002 and not a.max_eval:
                print("[driver] PERINGATAN: retensi bersih beku tidak sama dengan "
                      "Tabel 8 (0.9272). Periksa sebelum memakai kolom retensi.")

    # 2) sapuan lr (seed pertama)
    pilihan = {}
    pil_path = os.path.join(sapu_dir, "pilihan_lr.json")
    if os.path.isfile(pil_path) and not a.no_resume:
        with open(pil_path) as f:
            pilihan = json.load(f)
    for m in metode:
        grid, lr0 = _lr_grid(m)
        if not grid or not a.sapu_lr:
            continue
        if m in pilihan and not a.no_resume:
            continue
        hasil = {}
        for lr in grid:
            out = os.path.join(sapu_dir, f"{m}_lr{lr:g}_s{seeds[0]}.json")
            if not ada(out):
                rc = _jalan([py, "-m", "pembanding.jalankan", "--metode", m,
                             "--seed", str(seeds[0]), "--lr", str(lr),
                             "--checkpoints", "1", "--lewati-awal",
                             "--out", out] + umum, a.dry_run)
                if rc:
                    gagal.append(out)
                    continue
            if os.path.isfile(out):
                with open(out) as f:
                    fin = json.load(f)["final"]
                hasil[lr] = (fin["mAP"], fin["mAP_50_95"])
        if hasil:
            best = max(hasil, key=lambda k: hasil[k])
            pilihan[m] = {"lr": best, "grid": {str(k): v for k, v in hasil.items()}}
            print(f"[driver] {m}: lr terpilih {best:g}  "
                  + "  ".join(f"{k:g}->{v[0]:.4f}" for k, v in sorted(hasil.items())))
            os.makedirs(sapu_dir, exist_ok=True)
            with open(pil_path, "w") as f:
                json.dump(pilihan, f, indent=2)

    # 3) seluruh metode x seed
    for m in metode:
        if m == "beku":
            continue
        grid, lr0 = _lr_grid(m)
        lr = pilihan.get(m, {}).get("lr", lr0)
        for s in seeds:
            out = os.path.join(a.out_dir, f"{m}_s{s}.json")
            if ada(out):
                continue
            src = os.path.join(sapu_dir, f"{m}_lr{lr:g}_s{s}.json") if lr is not None else ""
            if src and os.path.isfile(src) and not a.dry_run:
                shutil.copyfile(src, out)          # pakai ulang run sapuan terbaik
                print(f"[driver] {out} <- {src} (run sapuan terbaik, dipakai ulang)")
                continue
            cmd = [py, "-m", "pembanding.jalankan", "--metode", m, "--seed", str(s),
                   "--checkpoints", str(a.checkpoints), "--out", out] + umum
            if lr is not None:
                cmd += ["--lr", str(lr)]
            if _jalan(cmd, a.dry_run):
                gagal.append(out)

    # 4) NGABUDI
    if a.ngabudi:
        extra = a.ngabudi_extra.split()
        for s in seeds:
            out = os.path.join(a.out_dir, f"ngabudi_s{s}.json")
            ck = os.path.join(a.out_dir, f"ngabudi_s{s}_adapted.pt")
            if not ada(out):
                cmd = [py, "-m", "pembanding.ngabudi_seed", "--seed", str(s), "--",
                       "--weights", a.weights, "--stream", a.stream,
                       "--eval-root", a.eval_root, "--eval-split", a.eval_split,
                       "--shift", str(a.shift), "--save-adapted", ck,
                       "--out", out, "--no-progress"] + extra
                if a.val_list:
                    cmd += ["--val-list", a.val_list]
                if _jalan(cmd, a.dry_run):
                    gagal.append(out)
                    continue
            rout = os.path.join(a.out_dir, f"ngabudi_s{s}_retensi.json")
            if (os.path.isfile(ck) or a.dry_run) and not ada(rout):
                cmd = [py, "-m", "pembanding.jalankan", "--metode", "muat",
                       "--ckpt", ck, "--seed", str(s), "--lewati-awal",
                       "--checkpoints", "1", "--out", rout] + umum
                if _jalan(cmd, a.dry_run):
                    gagal.append(rout)

    if not a.dry_run:
        from pembanding import tabel
        tabel.main(["--out-dir", a.out_dir])
    if gagal:
        print("\n[driver] RUN GAGAL (lihat log di atas):")
        for g in gagal:
            print("   ", g)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
