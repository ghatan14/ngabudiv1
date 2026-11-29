from __future__ import annotations

import argparse
import glob
import os
import random

from config.config_base import default_config
from eval.evaluator import evaluate_student_on_kitti


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--weights", required=True)
    p.add_argument("--root", default=None)
    p.add_argument("--split", default="training")
    p.add_argument("--val-ratio", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--iou-range", action="store_true", help="hitung juga mAP@[.5:.95]")
    args = p.parse_args()

    cfg = default_config()
    if args.root: cfg.dataset.root = args.root
    cfg.dataset.split = args.split
    cfg.student.weights = args.weights

    from student.yolo26_student import YOLO26Student
    student = YOLO26Student(cfg.student, cfg.student_classes)

    # ambil val split (deterministik, sama seperti prepare_kitti.py)
    img_dir = os.path.join(cfg.dataset.root, args.split, cfg.dataset.image_subdir)
    stems = sorted(os.path.splitext(os.path.basename(x))[0]
                   for x in glob.glob(os.path.join(img_dir, "*.png"))
                   + glob.glob(os.path.join(img_dir, "*.jpg")))
    rng = random.Random(args.seed)
    rng.shuffle(stems)
    n_val = int(len(stems) * args.val_ratio)
    val_stems = sorted(stems[:n_val])

    print(f"Evaluasi {len(val_stems)} frame val...")
    res = evaluate_student_on_kitti(student, cfg.dataset, val_stems,
                                    iou_range=args.iou_range)

    print(f"\nmAP@0.5 = {res['mAP']:.4f}")
    if "mAP_50_95" in res:
        print(f"mAP@[.5:.95] = {res['mAP_50_95']:.4f}")
    print("\nAP per kelas:")
    for name, v in res["per_class"].items():
        print(f"  {name:16s} AP={v['ap']:.4f}  (n_gt={v['n_gt']})")


if __name__ == "__main__":
    main()