from __future__ import annotations
import argparse
from config.config_base import default_config
from data.kitti import kitti_to_yolo

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=None, help="root KITTI (berisi training/)")
    p.add_argument("--out", default=None, help="tujuan dataset YOLO")
    p.add_argument("--val-ratio", type=float, default=None)
    p.add_argument("--symlink", action="store_true", help="symlink gambar (hemat disk)")
    args = p.parse_args()

    cfg = default_config()
    if args.root:
        cfg.dataset.root = args.root
    if args.out: 
        cfg.dataset.yolo_out = args.out
    if args.val_ratio is not None:
        cfg.dataset.val_ratio = args.val_ratio
    
    yaml_path = kitti_to_yolo(cfg.dataset, cfg.student_classes, copy_images=not args.symlink)
    print(f"data.yaml -> {yaml_path}")

if __name__ == "__main__":
    main()