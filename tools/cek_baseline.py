"""Bandingkan harness NGABUDI dengan `yolo val` pada bobot dan gambar yang SAMA.

    python -m tools.cek_baseline --weights runs/base/yolo26n_kitti.pt \
        --data kitti.yaml --eval-root data/kitti

Gunanya satu: memastikan baris "tanpa shift (bersih)" di blok JURANG DOMAIN
sepadan dengan angka `yolo val`. Kalau tidak sepadan, seluruh tabel berdiri di
atas pipa prediksi yang berbeda dari yang dilaporkan orang lain, dan tidak ada
gunanya menafsirkan delta adaptasi sebelum itu beres.

Selisih yang WAJAR (< ~0.01 mAP50): interpolasi AP seluruh titik (VOC) di sini
vs 101 titik gaya COCO di Ultralytics, plus `rect=True` pada val Ultralytics
(640x224 untuk KITTI) vs letterbox persegi 640x640 di sini.

Selisih yang TIDAK wajar (>= ~0.05 mAP50): ada beda pada pipa prediksinya.
Kasus nyata pada repo ini: predictor Ultralytics menganggap masukan numpy
sebagai BGR dan membaliknya, sementara NGABUDI memakai konvensi RGB di
mana-mana -- student DILATIH pada RGB tetapi DIEVALUASI pada kanal tertukar.
mAP50 0.7846 vs 0.919. Diperbaiki di v2.9.2 lewat `core.fusion.to_predictor_input`.
"""

from __future__ import annotations

import argparse
import os
import sys

ROOT = os.path.abspath(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--weights", required=True)
    p.add_argument("--data", default=None,
                   help="data yaml untuk `yolo val` (mis. kitti.yaml). "
                        "Kosong = lewati pembandingnya.")
    p.add_argument("--eval-root", default="data/kitti")
    p.add_argument("--eval-split", default="training")
    p.add_argument("--val-list", default=None)
    p.add_argument("--max-eval", type=int, default=0)
    p.add_argument("--imgsz", type=int, default=640)
    args = p.parse_args()

    from config.config_base import default_config
    from data.splits import base_train_val_stems
    from experiments.deploy_sim import evaluate_fixed
    from sacps.controller import SACPSController

    cfg = default_config()
    cfg.student.weights = args.weights
    cfg.student.imgsz = args.imgsz
    cfg.dataset.root = args.eval_root
    cfg.dataset.split = args.eval_split
    # Jangkar dan teacher tidak diperlukan untuk pemeriksaan ini.
    cfg.fusion.anchor_enabled = False

    from student.yolo26_student import YOLO26Student
    student = YOLO26Student(cfg.student, cfg.student_classes)

    if args.val_list:
        with open(args.val_list) as f:
            stems = [ln.strip() for ln in f if ln.strip()]
    else:
        _, stems = base_train_val_stems(cfg)
    if args.max_eval > 0:
        stems = stems[: args.max_eval]
    print(f"[cek] {len(stems)} gambar evaluasi, bobot={args.weights}")

    ours = evaluate_fixed(student, cfg, stems, cfg.student_classes)

    print("\n" + "=" * 66)
    hdr = f"  {'sumber':<24}{'P':>9}{'R':>9}{'mAP50':>9}{'mAP50-95':>11}"
    print(hdr)
    print("  " + "-" * (len(hdr) - 2))
    print(f"  {'harness NGABUDI':<24}{ours['precision']:>9.4f}"
          f"{ours['recall']:>9.4f}{ours['mAP']:>9.4f}{ours['mAP_50_95']:>11.4f}")

    if args.data:
        from ultralytics import YOLO
        m = YOLO(args.weights)
        r = m.val(data=args.data, imgsz=args.imgsz, conf=0.001, max_det=300,
                  verbose=False)
        b = r.box
        print(f"  {'yolo val (Ultralytics)':<24}{float(b.mp):>9.4f}"
              f"{float(b.mr):>9.4f}{float(b.map50):>9.4f}{float(b.map):>11.4f}")
        d = ours["mAP"] - float(b.map50)
        print(f"\n  selisih mAP50: {d:+.4f}")
        if abs(d) < 0.01:
            print("  SEPADAN. Beda sisa berasal dari interpolasi AP dan "
                  "letterbox rect vs persegi.")
        elif abs(d) < 0.05:
            print("  BATAS. Periksa imgsz, conf, dan max_det di kedua sisi.")
        else:
            print("  TIDAK SEPADAN. Ada beda pada pipa prediksinya -- JANGAN "
                  "tafsirkan delta adaptasi sebelum ini beres.\n"
                  "  Tersangka: urutan kanal (RGB vs BGR), letterbox, "
                  "eval_conf, max_det, atau bobot yang berbeda.")
    else:
        print("\n  (jalankan ulang dengan --data kitti.yaml untuk membandingkan "
              "dengan `yolo val`)")

    print("\n  Per kelas (harness):")
    for n, v in ours["per_class"].items():
        if v["n_gt"]:
            print(f"    {n:<16} AP={v['ap']:.4f}  P={v['precision']:.3f} "
                  f"R={v['recall']:.3f}  n_gt={v['n_gt']}")


if __name__ == "__main__":
    main()
