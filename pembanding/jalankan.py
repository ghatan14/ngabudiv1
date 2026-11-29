"""Jalankan SATU metode pembanding pada protokol deploy_sim.

    python -m pembanding.jalankan --metode mt_r --seed 0 \
        --weights runs/base/yolo26s_kitti.pt \
        --stream data/kitti/training/image_2 --eval-root data/kitti --shift 0.4

Metode yang tersedia: lihat METODE di bawah (atau --help).

Keluaran: satu JSON (default runs/pembanding/<metode>_s<seed>.json) berisi
baris-baris kurva (format SAMA dengan `rows` deploy_sim), baris akhir,
retensi domain sumber pada 400 citra bersih, dan biaya pembelajaran.

Pemeriksaan wajib sebelum mempercayai tabel: `--metode beku` harus
menghasilkan mAP50 0.5890 / mAP50-95 0.3946 (baris 'beku' naskah). Kalau tidak
sama, harness tidak sebangun dengan deploy_sim -- berhenti dan periksa.
"""

from __future__ import annotations

import argparse
import os
import time

from pembanding import PEMBANDING_VERSION
from pembanding.metode_bn import AdaBNOnline, Beku, Muat, Tent
from pembanding.metode_mt import (CoTTA, MeanTeacher, MeanTeacherR, RTSFOD,
                                  RTSFODR, SimpleSFOD, SimpleSFODR)
from pembanding.metode_whw import WHW
from pembanding.umum import (N_RETENSI, Stopwatch, bangun_shift, iter_batch,
                             set_seed, siapkan_data, tulis_json)

METODE = {
    "beku": Beku,
    "muat": Muat,
    "adabn": AdaBNOnline,
    "tent": Tent,
    "mt": MeanTeacher,
    "mt_r": MeanTeacherR,
    "cotta": CoTTA,
    "sfod_fixed": SimpleSFOD,
    "sfod_fixed_r": SimpleSFODR,
    "whw": WHW,
    "rtsfod": RTSFOD,
    "rtsfod_r": RTSFODR,
}


def _ringkas(res: dict) -> dict:
    return {k: round(float(res[k]), 6) for k in
            ("precision", "recall", "mAP", "mAP_50_95") if k in res}


def main(argv=None):
    p = argparse.ArgumentParser(description="Pembanding head-to-head NGABUDI")
    p.add_argument("--metode", required=True, choices=sorted(METODE))
    p.add_argument("--weights", default="runs/base/yolo26s_kitti.pt",
                   help="checkpoint YOLO26s dasar (SAMA dengan run NGABUDI)")
    p.add_argument("--ckpt", default=None,
                   help="khusus --metode muat: checkpoint yang dievaluasi")
    p.add_argument("--stream", default="data/kitti/training/image_2")
    p.add_argument("--eval-root", default="data/kitti")
    p.add_argument("--eval-split", default="training")
    p.add_argument("--val-list", default=None)
    p.add_argument("--max-eval", type=int, default=0)
    p.add_argument("--max-frames", type=int, default=0)
    p.add_argument("--shift", type=float, default=0.4)
    p.add_argument("--batch", type=int, default=8,
                   help="frame per pembaruan online (bawaan 8)")
    p.add_argument("--checkpoints", type=int, default=4,
                   help="titik evaluasi sepanjang aliran (1 = hanya akhir)")
    p.add_argument("--imgsz", type=int, default=0, help="0 = cfg.student.imgsz")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--lr", type=float, default=None,
                   help="timpa lr bawaan metode (dipakai --sapu-lr driver)")
    p.add_argument("--device", default=None)
    p.add_argument("--lewati-awal", action="store_true",
                   help="lewati evaluasi model awal (hemat ~1 menit)")
    p.add_argument("--tanpa-retensi", action="store_true",
                   help="lewati evaluasi retensi 400 citra bersih")
    p.add_argument("--out-dir", default="runs/pembanding")
    p.add_argument("--out", default=None)
    p.add_argument("--no-progress", action="store_true")
    args = p.parse_args(argv)

    from pembanding.tabel import _stdout_aman
    _stdout_aman()
    t_start = time.time()
    set_seed(args.seed)

    from config.config_base import NGABUDI_VERSION, default_config
    from core.progress import pbar
    from experiments.deploy_sim import _row, evaluate_fixed
    from student.yolo26_student import YOLO26Student

    cfg = default_config()
    if args.metode == "muat":
        if not args.ckpt:
            raise SystemExit("--metode muat membutuhkan --ckpt")
        cfg.student.weights = args.ckpt
    else:
        cfg.student.weights = args.weights
    cfg.dataset.root = args.eval_root
    cfg.dataset.split = args.eval_split
    if args.device:
        cfg.student.device = args.device
    class_names = cfg.student_classes

    eval_stems, stream_paths, dropped = siapkan_data(cfg, args)
    shift = bangun_shift(args.shift)
    Kelas = METODE[args.metode]
    print(f"[pembanding] v{PEMBANDING_VERSION} (NGABUDI v{NGABUDI_VERSION})  "
          f"metode={args.metode} ({Kelas.label})  seed={args.seed}  "
          f"shift={args.shift}  batch={args.batch}")
    print(f"[eval] {len(eval_stems)} citra evaluasi tetap | [stream] "
          f"{len(stream_paths)} citra adaptasi"
          + (f" | [bocor] {dropped} dibuang (ANTI-BOCOR)" if dropped else ""))

    student = YOLO26Student(cfg.student, class_names)
    metode = Kelas(student, cfg, args)
    metode.set_anggaran(len(stream_paths))
    if metode.lr is not None:
        print(f"[pembanding] lr={metode.lr:g}  anggaran ~{metode.total_langkah} langkah")

    rows = []
    if not args.lewati_awal:
        base = evaluate_fixed(student, cfg, eval_stems, class_names, shift=shift,
                              tag="awal")
        rows.append(_row("beku (baseline)", 0, 0, 0, base))
        print(f"   awal: P={base['precision']:.4f} R={base['recall']:.4f} "
              f"mAP50={base['mAP']:.4f} mAP50-95={base['mAP_50_95']:.4f}")

    if metode.tanpa_aliran or not stream_paths:
        if not rows:
            res = evaluate_fixed(student, cfg, eval_stems, class_names,
                                 shift=shift, tag="akhir")
            rows.append(_row("tanpa adaptasi", 0, 0, 0, res))
    else:
        with Stopwatch(metode.device) as sw:
            metode.mulai(stream_paths, shift)
        metode.biaya.detik += sw.dt

        K = max(1, int(args.checkpoints))
        every = max(1, len(stream_paths) // K)
        next_cp = every
        bar = (None if args.no_progress else
               pbar(total=len(stream_paths), desc=f"  {args.metode}", unit="frame"))
        prev = 0
        for consumed, rgbs in iter_batch(stream_paths, shift, args.batch):
            with Stopwatch(metode.device) as sw:
                metode.adaptasi(rgbs)
            metode.biaya.detik += sw.dt
            if bar is not None:
                bar.update(consumed - prev)
            prev = consumed
            akhir = consumed == len(stream_paths)
            # titik antara hanya bila masih tersisa >= satu batch; titik
            # terakhir SELALU di ujung aliran (tidak ada evaluasi ganda).
            if akhir or (consumed >= next_cp
                         and len(stream_paths) - consumed >= args.batch):
                metode.siapkan_evaluasi()
                res = evaluate_fixed(student, cfg, eval_stems, class_names,
                                     shift=shift, tag=f"titik {len(rows)}")
                rows.append(_row(f"setelah {consumed} gambar", consumed,
                                 metode.n_update, metode.n_step, res))
                print(f"\n== {args.metode} | {consumed} gambar | {metode.n_update} "
                      f"update | {metode.n_step} langkah ==  P={res['precision']:.4f} "
                      f"R={res['recall']:.4f} mAP50={res['mAP']:.4f} "
                      f"mAP50-95={res['mAP_50_95']:.4f}")
                while next_cp <= consumed:
                    next_cp += every
        if bar is not None:
            bar.close()

    final = rows[-1]
    retensi = None
    if not args.tanpa_retensi:
        metode.siapkan_evaluasi()
        r = evaluate_fixed(student, cfg, eval_stems[:N_RETENSI], class_names,
                           shift=None, tag="retensi")
        retensi = _ringkas(r)
        print(f"   retensi domain sumber ({min(N_RETENSI, len(eval_stems))} citra "
              f"bersih): mAP50={r['mAP']:.4f}")

    out = args.out or os.path.join(args.out_dir, f"{args.metode}_s{args.seed}.json")
    obj = {
        "pembanding_version": PEMBANDING_VERSION,
        "ngabudi_version": NGABUDI_VERSION,
        "metode": args.metode,
        "label": Kelas.label,
        "rujukan": Kelas.rujukan,
        "yang_diperbarui": Kelas.yang_diperbarui,
        "seed": args.seed,
        "lr": metode.lr,
        "weights": cfg.student.weights,
        "protokol": {"shift": args.shift, "batch": args.batch,
                     "imgsz": metode.imgsz, "n_stream": len(stream_paths),
                     "n_eval": len(eval_stems), "dropped_bocor": dropped,
                     "checkpoints": args.checkpoints,
                     "eval_split": args.eval_split, "val_list": args.val_list,
                     "max_eval": args.max_eval, "max_frames": args.max_frames,
                     "n_retensi": min(N_RETENSI, len(eval_stems)),
                     "evaluasi": "experiments.deploy_sim.evaluate_fixed (EMA twin)"},
        "rows": rows,
        "final": {"label": final["label"], "frames": final["frames"],
                  "updates": final["updates"], "steps": final["steps"],
                  **{k: final[k] for k in ("precision", "recall", "mAP", "mAP_50_95")}},
        "retensi_bersih": retensi,
        "biaya": {**metode.biaya.as_dict(), "langkah": metode.n_step,
                  "update": metode.n_update},
        "info": metode.info(),
        "detik_total": round(time.time() - t_start, 1),
    }
    tulis_json(out, obj)
    print(f"\n[akhir] {args.metode} seed={args.seed}: mAP50={final['mAP']:.4f} "
          f"mAP50-95={final['mAP_50_95']:.4f} | langkah={metode.n_step} "
          f"backward={metode.biaya.n_backward} adaptasi={metode.biaya.detik:.0f}s")
    print(f"-> {out}")
    return obj


if __name__ == "__main__":
    main()
