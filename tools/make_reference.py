"""Buat label acuan untuk set evaluasi video (SEKALI, lalu dibekukan).

    python -m tools.make_reference --root data/video_lab --model yolov8x.pt

Label ditulis ke `<root>/labels_ref/<stem>.txt` dalam format KITTI.

DIBEKUKAN. Label acuan dibuat SATU KALI di awal dan tidak pernah dibuat ulang
selama eksperimen. Kalau dibuat ulang di tiap titik evaluasi, "akurasi" akan
ikut bergerak mengikuti derau reference dan kurvanya tidak bisa ditafsirkan.

HANYA UNTUK FRAME EVALUASI. Frame aliran adaptasi sengaja TIDAK diberi label
acuan: kalau tersedia, godaan untuk memakainya sebagai sinyal latih akan
merusak seluruh premis "belajar tanpa anotasi".
"""

from __future__ import annotations

import argparse
import json
import os

from config.config_base import default_config
from tools.reference_model import ReferenceDetector, to_kitti_lines


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True, help="folder keluaran prepare_video")
    p.add_argument("--model", default="yolov8x.pt")
    p.add_argument("--imgsz", type=int, default=960)
    p.add_argument("--conf", type=float, default=0.35)
    p.add_argument("--min-votes", type=int, default=2,
                   help="kotak harus disetujui >= N view TTA. 2 menaikkan "
                        "presisi acuan; label acuan yang salah lebih merusak "
                        "daripada label acuan yang hilang.")
    p.add_argument("--no-tta", action="store_true")
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()

    import cv2

    man_path = os.path.join(args.root, "manifest.json")
    with open(man_path) as f:
        man = json.load(f)
    stems = man["eval_stems"]

    out_dir = os.path.join(args.root, "labels_ref")
    if os.path.isdir(out_dir) and not args.overwrite:
        done = len([q for q in os.listdir(out_dir) if q.endswith(".txt")])
        if done >= len(stems):
            print(f"[ref] {done} label acuan sudah ada di {out_dir}. "
                  f"Pakai --overwrite untuk membuat ulang "
                  f"(TIDAK disarankan di tengah rangkaian eksperimen).")
            return
    os.makedirs(out_dir, exist_ok=True)

    cfg = default_config()
    names = cfg.student_classes
    ref = ReferenceDetector(args.model, imgsz=args.imgsz, conf=args.conf,
                            tta=not args.no_tta, class_names=names)

    frames_dir = os.path.join(args.root, "frames")
    hist: dict[str, int] = {}
    n_box = 0
    for i, s in enumerate(stems):
        ip = os.path.join(frames_dir, s + ".jpg")
        bgr = cv2.imread(ip)
        if bgr is None:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        dets = ref(rgb, min_votes=args.min_votes)
        with open(os.path.join(out_dir, s + ".txt"), "w") as f:
            f.write("\n".join(to_kitti_lines(dets)) + ("\n" if dets else ""))
        for d in dets:
            hist[d.class_name] = hist.get(d.class_name, 0) + 1
        n_box += len(dets)
        if (i + 1) % 25 == 0:
            print(f"  {i + 1}/{len(stems)}  ({n_box} kotak sejauh ini)")

    print(f"\n[ref] {len(stems)} frame -> {out_dir}")
    print(f"[ref] {n_box} kotak acuan, rata-rata {n_box / max(len(stems),1):.2f}/frame")
    print("[ref] per kelas: " + (", ".join(f"{k}={v}" for k, v in
                                           sorted(hist.items(), key=lambda x: -x[1]))
                                 or "(kosong)"))
    if n_box == 0:
        print("  !! Tidak ada kotak sama sekali. Periksa --conf / --min-votes, "
              "atau apakah frame-nya memang berisi objek lalu lintas.")
    thin = [k for k, v in hist.items() if v < 50]
    if thin:
        print(f"  Catatan: kelas dengan < 50 kotak acuan ({thin}) akan berderau; "
              f"perbesar --n-eval di prepare_video atau keluarkan dari klaim.")

    man["reference"] = {"model": args.model, "imgsz": args.imgsz,
                        "conf": args.conf, "min_votes": args.min_votes,
                        "tta": not args.no_tta, "n_boxes": n_box,
                        "class_hist": hist}
    with open(man_path, "w") as f:
        json.dump(man, f, indent=1)
    print(f"[ref] manifest diperbarui: {man_path}")


if __name__ == "__main__":
    main()
