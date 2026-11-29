from __future__ import annotations

import argparse
import glob
import json
import os

from config.config_base import default_config
from data.frame_stream import UnlabeledFrameStream
from eval.continual import ContinualMetrics
from eval.evaluator import evaluate_student_on_kitti
from sacps.controller import SACPSController


def _split_tasks(stems: list[str], n_tasks: int, max_per_task: int):
    """Pecah daftar frame terurut menjadi n_tasks segmen -> (online, val) per task."""
    size = len(stems) // n_tasks
    tasks = []
    for t in range(n_tasks):
        seg = stems[t * size:(t + 1) * size]
        if max_per_task > 0:
            seg = seg[:max_per_task]
        n_val = max(1, int(len(seg) * 0.2))
        val = seg[:n_val]
        online = seg[n_val:]
        tasks.append((online, val))
    return tasks


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=None)
    p.add_argument("--split", default="training")
    p.add_argument("--weights", default=None, help="checkpoint student awal")
    p.add_argument("--tasks", type=int, default=4)
    p.add_argument("--max-per-task", type=int, default=0, help="0 = semua frame")
    p.add_argument("--no-replay", action="store_true",
                   help="matikan replay AdaER (baseline forgetting)")
    p.add_argument("--out", default="runs/continual/result.json")
    args = p.parse_args()

    cfg = default_config()
    if args.root:    cfg.dataset.root = args.root
    cfg.dataset.split = args.split
    if args.weights: cfg.student.weights = args.weights
    if args.no_replay:
        cfg.adaer.capacity = 0        # tanpa memori -> tanpa replay (baseline)

    img_dir = os.path.join(cfg.dataset.root, args.split, cfg.dataset.image_subdir)
    stems = sorted(os.path.splitext(os.path.basename(x))[0]
                   for x in glob.glob(os.path.join(img_dir, "*.png"))
                   + glob.glob(os.path.join(img_dir, "*.jpg")))
    if not stems:
        raise FileNotFoundError(f"Tidak ada gambar di {img_dir}")

    tasks = _split_tasks(stems, args.tasks, args.max_per_task)
    print(f"{args.tasks} task | frame/task ~ {[len(o)+len(v) for o,v in tasks]}")

    controller = SACPSController.from_config(cfg)
    cm = ContinualMetrics(args.tasks)

    for t, (online_stems, _val) in enumerate(tasks):
        controller.begin_task()
        # stream online untuk task t
        paths = []
        for s in online_stems:
            for ext in (".png", ".jpg", ".jpeg"):
                pth = os.path.join(img_dir, s + ext)
                if os.path.isfile(pth):
                    paths.append(pth); break
        cfg.stream.source = paths
        stream = UnlabeledFrameStream(cfg.stream)
        for frame in stream:
            controller.process_frame(frame)

        # evaluasi student atas val setiap task j <= t
        print(f"\n== Setelah task {t} (task_id={controller.state.task_id}) ==")
        for j in range(t + 1):
            _, val_stems = tasks[j]
            res = evaluate_student_on_kitti(controller.student, cfg.dataset, val_stems)
            cm.record(t, j, res["mAP"])
            print(f"   mAP task {j} = {res['mAP']:.4f}")

    summary = cm.summary()
    summary["config"] = {"tasks": args.tasks, "no_replay": args.no_replay,
                         "adaer_capacity": cfg.adaer.capacity}
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(summary, f, indent=2)

    print("\n===== HASIL CONTINUAL LEARNING =====")
    print(f"Average Accuracy : {summary['average_accuracy']:.4f}")
    print(f"Backward Transfer: {summary['backward_transfer']:.4f}  (>0 lebih baik)")
    print(f"Forgetting       : {summary['forgetting']:.4f}  (<lebih kecil lebih baik)")
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()