from __future__ import annotations
import argparse
import json
import os
from config.config_base import default_config
from data.frame_stream import UnlabeledFrameStream
from teacher.teacher_subsystem import TeacherSubsystem
import cv2

def parse_args():
    p = argparse.ArgumentParser(description="Teacher Subsystem Runner")
    p.add_argument("--source", default=None, help="folder gambar/video/indeks kamera")
    p.add_argument("--out", default=None, help="direktori keluaran pseudo-label")
    p.add_argument('--weights', default=None, help="bobot YOLO-World")
    p.add_argument("--conf", type=float, default=None, help="ambang filter pseudo-label")
    p.add_argument("--no-tta", action="store_true", help="matikan VLOD-TTA")
    p.add_argument("--max-frames", type=int, default=0, help="0 = semua frame")
    p.add_argument("--save-images", action="store_true", help="salin gambar ke keluaran")
    return p.parse_args()

def build_config(args):
    cfg = default_config()
    if args.source:
        cfg.stream.source = args.source
    if args.weights: 
        cfg.vlod.weights = args.weights
    if args.conf is not None:
        cfg.filter.conf_thresh = args.conf
    if args.out:
        cfg.pseudo_label_out = args.out
    if args.no_tta:
        cfg.tta.enabled = False
    return cfg

def main():
    args = parse_args()
    cfg = build_config()
    out = cfg.pseudo_label_out
    img_dir = os.path.join(out, "images")
    lbl_dir = os.path.join(out, "labels")
    os.makedirs(img_dir, exist_ok=True)
    os.makedirs(lbl_dir, exist_ok=True)
    ctx_path = os.path.join(out, "context.json1")

    stream = UnlabeledFrameStream(cfg.stream)
    teacher = TeacherSubsystem(cfg)

    n_frames = n_labels = 0
    with open(ctx_path, "w") as ctx_f:
        for frame in stream:
            pls = teacher.process(frame)
            stem = f"frame_{frame.frame_id:06d}"
            with open(os.path.join(lbl_dir, f"{stem}.txt"), "w") as f:
                f.write("\n".join(pls.to_yolo_lines()))
            
            if args.save_images:
                bgr = cv2.cvtColor(pls.image, cv2.COLOR_RGB2BGR)
                cv2.imwrite(os.path.join(img_dir), f"{stem}.jpg", bgr)
            
            ctx_f.write(json.dumps({"frame_id": frame.frame_id,
                                    "source": frame.source,
                                    **pls.context}) + "\n")
            
            n_frames += 1
            n_labels += len(pls)
            if frame.frame_id % 20 == 0:
                print(f"[{frame.frame_id}] pseudo-labels={len(pls)} "
                      f"ctx={pls.context.get('tta_loss')}")
            if args.max_frames and n_frames >= args.max_frames:
                break
    
    print(f"Selesai. {n_frames} frames. {n_labels} pseudo-label -> {out}")

if __name__ == "__main__":
    main()