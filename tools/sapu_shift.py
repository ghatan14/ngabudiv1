"""Sapu keparahan shift: berapa jurang yang BISA dipulihkan di tiap keparahan.

    python -m tools.sapu_shift --weights runs/base/yolo26n_kitti.pt \
        --eval-root data/kitti --sev 0.2,0.3,0.4,0.6 --max-eval 400

=============================================================================
KENAPA INI PERLU DIJALANKAN SEBELUM MEMILIH --shift
=============================================================================
`PhotometricShift` menerapkan  x = ((v/255)^gamma * 255) * alpha + beta  dengan
beta NEGATIF. Semua piksel di bawah ambang tertentu menjadi 0 dan
informasinya HILANG PERMANEN -- bukan digelapkan, tetapi dipotong. Tidak ada
restorasi, dan tidak ada metode adaptasi mana pun, yang bisa mengembalikannya.

    keparahan   piksel jadi 0   taksiran % piksel KITTI yang hilang
    0.2         v < 17.5        ~4%
    0.3         v < 31.5        ~6%
    0.4         v < 47.0        ~11%
    0.6         v < 78.9        ~26%

Pada 0.6, seperempat citra benar-benar hitam. Itu sebabnya baris
"shift + restorasi" hanya naik 0.3254 -> 0.3792: langit-langitnya rendah
karena datanya memang sudah tidak ada.

Yang dicari dari sapuan ini adalah keparahan dengan JURANG BESAR dan
LANGIT-LANGIT TINGGI sekaligus -- di situ adaptasi punya ruang untuk
menunjukkan sesuatu yang nyata. Kolom `ruang` adalah ruang itu:

    ruang = mAP50(shift + restorasi) - mAP50(shift mentah)

Melaporkan sapuan ini di naskah lebih kuat daripada satu titik: ia menunjukkan
perolehan adaptasi sebagai fungsi besar jurang, dan menutup pertanyaan
"kenapa keparahan itu yang dipilih?" sebelum reviewer menanyakannya.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

ROOT = os.path.abspath(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)


def clip_threshold(sev: float) -> float:
    """Nilai piksel di bawah mana citra dipotong menjadi 0."""
    g, a, b = 1.0 + 1.6 * sev, 1.0 - 0.30 * sev, -35.0 * sev
    if b >= 0 or a <= 0:
        return 0.0
    t = (-b) / (255.0 * a)
    return 255.0 * (t ** (1.0 / g)) if t > 0 else 0.0


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--weights", required=True)
    p.add_argument("--eval-root", default="data/kitti")
    p.add_argument("--eval-split", default="training")
    p.add_argument("--val-list", default=None)
    p.add_argument("--sev", default="0.2,0.3,0.4,0.6")
    p.add_argument("--max-eval", type=int, default=400,
                   help="0 = semua. 400 sudah cukup untuk memilih keparahan; "
                        "angka final tetap dari run penuh.")
    p.add_argument("--out", default="runs/deploy/sapu_shift.json")
    args = p.parse_args()

    from config.config_base import default_config, domain_adaptation_profile
    from data.restore import PhotometricRestore
    from data.shift import PhotometricShift
    from data.splits import base_train_val_stems
    from experiments.deploy_sim import evaluate_fixed
    from student.yolo26_student import YOLO26Student

    cfg = default_config()
    domain_adaptation_profile(cfg)
    cfg.student.weights = args.weights
    cfg.dataset.root = args.eval_root
    cfg.dataset.split = args.eval_split

    student = YOLO26Student(cfg.student, cfg.student_classes)
    restore = PhotometricRestore(cfg.restore)

    if args.val_list:
        with open(args.val_list) as f:
            stems = [ln.strip() for ln in f if ln.strip()]
    else:
        _, stems = base_train_val_stems(cfg)
    if args.max_eval > 0:
        stems = stems[: args.max_eval]
    print(f"[sapu] {len(stems)} gambar evaluasi")

    clean = evaluate_fixed(student, cfg, stems, cfg.student_classes)
    print(f"[sapu] bersih: mAP50={clean['mAP']:.4f} "
          f"mAP50-95={clean['mAP_50_95']:.4f}\n")

    hdr = (f"  {'sev':>5}{'v_clip':>8}{'mentah':>9}{'+restorasi':>12}"
           f"{'jurang':>9}{'ruang':>9}{'pulih%':>9}")
    print(hdr)
    print("  " + "-" * (len(hdr) - 2))

    rows = []
    for s in [float(x) for x in args.sev.split(",") if x.strip()]:
        sh = PhotometricShift(gamma=1.0 + 1.6 * s, alpha=1.0 - 0.30 * s,
                              beta=-35.0 * s, noise_std=12.0 * s, seed=42)
        raw = evaluate_fixed(student, cfg, stems, cfg.student_classes, shift=sh)
        res = evaluate_fixed(student, cfg, stems, cfg.student_classes,
                             shift=sh, restore=restore)
        gap = clean["mAP"] - raw["mAP"]
        room = res["mAP"] - raw["mAP"]
        frac = 100.0 * room / gap if gap > 1e-6 else 0.0
        print(f"  {s:>5.2f}{clip_threshold(s):>8.1f}{raw['mAP']:>9.4f}"
              f"{res['mAP']:>12.4f}{gap:>9.4f}{room:>9.4f}{frac:>8.1f}%")
        rows.append({"sev": s, "v_clip": round(clip_threshold(s), 2),
                     "raw": raw, "restored": res,
                     "gap": round(gap, 4), "room": round(room, 4),
                     "recovered_frac": round(frac, 2)})

    print("\n  jurang = mAP50(bersih) - mAP50(mentah)   -> besarnya kerusakan")
    print("  ruang  = mAP50(+restorasi) - mAP50(mentah) -> yang BISA dipulihkan")
    print("  pulih% = ruang / jurang                    -> berapa persen "
          "kerusakan itu masih terpulihkan\n")
    print("  Pilih keparahan dengan JURANG besar DAN pulih% tinggi. Keparahan")
    print("  dengan pulih% rendah berarti informasinya sudah dipotong habis:")
    print("  di situ adaptasi tidak punya ruang, dan hasil datar bukan")
    print("  kegagalan metode melainkan eksperimen yang salah rancang.")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump({"weights": args.weights, "n_eval": len(stems),
                   "clean": clean, "rows": rows}, f, indent=2)
    print(f"\n-> {args.out}")


if __name__ == "__main__":
    main()
