"""Ukur reliabilitas pseudo-reference terhadap GT KITTI yang sesungguhnya.

    python -m tools.calibrate_reference --kitti-root data/kitti --n 300

INI LANGKAH YANG MEMBUAT SELURUH EKSPERIMEN VIDEO BISA DIPERTANGGUNGJAWABKAN.

Pada video mentah tidak ada GT, jadi "akurasi" diukur terhadap label acuan.
Pertanyaan yang pasti diajukan penguji: *seberapa bisa dipercaya label acuan
itu?* Skrip ini menjawabnya dengan angka. Ia menjalankan `ReferenceDetector`
yang SAMA PERSIS -- bobot, imgsz, ambang, TTA, aturan Cyclist yang sama -- pada
frame KITTI val yang punya GT sungguhan, lalu melaporkan AP, presisi, dan
recall per kelas.

Hasilnya dipakai dua kali:

  1. Sebagai angka yang dilaporkan: "label acuan mencapai AP@0.5 = 0.xx untuk
     Car dan 0.yy untuk Pedestrian terhadap GT KITTI."
  2. Sebagai penyaring kelas: kelas dengan AP acuan rendah TIDAK layak dipakai
     mengevaluasi apa pun di video, dan skrip ini menandainya.

Catatan: KITTI val adalah domain LAIN dari video Anda, jadi angka ini perkiraan
batas atas kepercayaan, bukan jaminan. Nyatakan begitu di paper.
"""

from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np

from config.config_base import default_config
from data.kitti import parse_kitti_label
from data.splits import base_train_val_stems
from eval.metrics import evaluate_detections
from tools.reference_model import (UNREFERENCEABLE, ReferenceDetector,
                                   referenceable_class_ids)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--kitti-root", default=None)
    p.add_argument("--split", default="training")
    p.add_argument("--model", default="yolov8x.pt",
                   help="detektor acuan. JANGAN memakai model YOLO-World.")
    p.add_argument("--imgsz", type=int, default=960)
    p.add_argument("--conf", type=float, default=0.35)
    p.add_argument("--no-tta", action="store_true")
    p.add_argument("--n", type=int, default=300, help="jumlah frame val")
    p.add_argument("--out", default="runs/reference/calibration.json")
    args = p.parse_args()

    import cv2

    cfg = default_config()
    if args.kitti_root:
        cfg.dataset.root = args.kitti_root
    cfg.dataset.split = args.split
    names = cfg.student_classes
    class_index = {c: i for i, c in enumerate(names)}

    _, val_stems = base_train_val_stems(cfg)
    val_stems = val_stems[: args.n]
    print(f"[kalibrasi] {len(val_stems)} frame KITTI val (GT sungguhan)")

    ref = ReferenceDetector(args.model, imgsz=args.imgsz, conf=args.conf,
                            tta=not args.no_tta, class_names=names)

    base = os.path.join(cfg.dataset.root, cfg.dataset.split)
    preds, gts = [], []
    for i, s in enumerate(val_stems):
        ip = None
        for ext in (".png", ".jpg", ".jpeg"):
            q = os.path.join(base, cfg.dataset.image_subdir, s + ext)
            if os.path.isfile(q):
                ip = q
                break
        if ip is None:
            continue
        bgr = cv2.imread(ip)
        if bgr is None:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        preds.append(ref(rgb))
        gts.append(parse_kitti_label(
            os.path.join(base, cfg.dataset.label_subdir, s + ".txt"), class_index))
        if (i + 1) % 50 == 0:
            print(f"  {i + 1}/{len(val_stems)}")

    res = evaluate_detections(preds, gts, len(names), names, iou_thresh=0.5)

    # presisi/recall per kelas pada ambang operasional reference
    tp = np.zeros(len(names)); npred = np.zeros(len(names)); ngt = np.zeros(len(names))
    from core.geometry import iou_matrix_np
    for pr, gt in zip(preds, gts):
        for c in range(len(names)):
            P = [d for d in pr if d.class_id == c]
            G = [d for d in gt if d.class_id == c]
            npred[c] += len(P); ngt[c] += len(G)
            if not P or not G:
                continue
            m = iou_matrix_np(np.array([d.bbox for d in P], np.float32),
                              np.array([d.bbox for d in G], np.float32))
            used = set()
            for a in range(len(P)):
                b = int(np.argmax(m[a]))
                if m[a, b] >= 0.5 and b not in used:
                    tp[c] += 1; used.add(b)

    refable = set(referenceable_class_ids(names))
    print("\n===== RELIABILITAS LABEL ACUAN (vs GT KITTI) =====")
    print(f"  {'kelas':<16}{'n_gt':>7}{'n_pred':>8}{'AP@.5':>9}"
          f"{'presisi':>9}{'recall':>9}   status")
    report = {}
    for c, name in enumerate(names):
        ap = res["per_class"][name]["ap"]
        g, q = int(ngt[c]), int(npred[c])
        pre = tp[c] / q if q else 0.0
        rec = tp[c] / g if g else 0.0
        if name in UNREFERENCEABLE:
            status = "TIDAK DIREFERENSIKAN (tak ada padanan COCO)"
        elif c not in refable:
            status = "di luar peta kelas"
        elif g < 30:
            status = "n_gt terlalu kecil, angka berderau"
        elif ap >= 0.60:
            status = "LAYAK dipakai mengevaluasi"
        elif ap >= 0.35:
            status = "marginal - laporkan dengan hati-hati"
        else:
            status = "TIDAK LAYAK - keluarkan dari evaluasi video"
        report[name] = {"ap": ap, "n_gt": g, "n_pred": q,
                        "precision": round(float(pre), 4),
                        "recall": round(float(rec), 4), "status": status}
        print(f"  {name:<16}{g:>7}{q:>8}{ap:>9.4f}{pre:>9.3f}{rec:>9.3f}   {status}")

    usable = [n for n, r in report.items()
              if r["status"].startswith("LAYAK") or r["status"].startswith("marginal")]
    print(f"\n  Kelas yang layak dipakai mengevaluasi video: {usable or '(tidak ada)'}")
    if not usable:
        print("  !! Tidak ada kelas yang cukup andal. Naikkan --imgsz, turunkan "
              "--conf, atau ganti --model dengan detektor yang lebih kuat.")
    print("\n  Kalimat untuk paper: 'Label acuan dihasilkan detektor kosakata-"
          "tetap terlatih COCO yang independen dari teacher open-vocabulary; "
          "pada KITTI val ia mencapai AP@0.5 " +
          ", ".join(f"{n}={report[n]['ap']:.2f}" for n in usable) +
          ". Pengukuran pada video karenanya adalah KESESUAIAN dengan acuan "
          "berkualitas tersebut, bukan mAP absolut.'")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump({"model": args.model, "imgsz": args.imgsz, "conf": args.conf,
                   "tta": not args.no_tta, "n_frames": len(preds),
                   "per_class": report, "usable_classes": usable}, f, indent=2)
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
