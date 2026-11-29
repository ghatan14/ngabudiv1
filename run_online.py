from __future__ import annotations

import argparse

from config.config_base import default_config
from data.frame_stream import UnlabeledFrameStream
from sacps.controller import SACPSController


def main():
    p = argparse.ArgumentParser(description="Online self-learning (SACPS)")
    p.add_argument("--source", default=None, help="folder gambar / video / kamera")
    p.add_argument("--weights", default=None, help="checkpoint student YOLO26")
    p.add_argument("--max-frames", type=int, default=0)
    p.add_argument("--no-tta", action="store_true", help="matikan VLOD-TTA teacher")
    args = p.parse_args()

    cfg = default_config()
    if args.source:  cfg.stream.source = args.source
    if args.weights: cfg.student.weights = args.weights
    if args.no_tta:  cfg.tta.enabled = False

    stream = UnlabeledFrameStream(cfg.stream)
    controller = SACPSController.from_config(cfg)
    controller.run(stream, max_frames=args.max_frames)


if __name__ == "__main__":
    main()