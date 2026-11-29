"""Reproduksi mandiri: SANGGUPKAH trainer memperoleh satu kelas baru?

Tanpa KITTI, tanpa teacher open-vocab, tanpa GPU. Tiga menit di CPU.

MENGAPA ALAT INI ADA
--------------------
"Acquisition KELAS BARU = 0.0000" pada lab_sim butuh 30+ menit per run untuk
diukur, dan hasilnya mencampur empat sumber kegagalan sekaligus (teacher,
filter, trainer, evaluasi). Alat ini mengisolasi satu pertanyaan saja:

    Dengan label SEMPURNA dan kelas yang ditekan persis seperti pada
    checkpoint `--classes Car,Van`, berapa anggaran optimisasi yang
    dibutuhkan supaya kelas itu menyeberang ambang deteksi?

Datanya sintetis dan strukturnya meniru KITTI class-incremental:
kelas 0/1 dilabeli saat pelatihan dasar, kelas 2/3 HADIR di frame yang sama
tetapi TIDAK dilabeli -- jadi pelatihan dasar aktif menekannya sebagai
background, sama seperti Truck/Pedestrian pada checkpoint Anda.

Jalur kode yang diuji adalah jalur SEBENARNYA: YOLO26Student,
IncrementalTrainer, AdaERBuffer, distillation_loss, loss_mask, guard.

PEMAKAIAN
---------
    python -m tools.repro_acquisition data      # buat dataset sintetis
    python -m tools.repro_acquisition base      # latih model dasar (~6 menit)
    python -m tools.repro_acquisition probe --lr 2e-3 --tag baru
    python -m tools.repro_acquisition probe --lr 5e-4 --ema-decay 0.98 \
        --ignore-loss-weight 1.0 --vocab-replay 0 --kd-restrict 0 --tag lama

CARA MEMBACANYA
---------------
`peak c2` = skor tertinggi kanal kelas baru pada keluaran head selama
pelatihan. Naik dari ~0.005 ke >0.3 berarti kelas itu benar-benar dipelajari;
tetap di ~0.005 berarti tidak. AP(EMA) vs AP(mentah) memisahkan "belum
belajar" dari "sudah belajar tetapi belum sampai ke model yang dinilai".
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

_HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

ROOT = os.path.join("runs", "repro_acq")
NC = 8
NAMES = [f"c{i}" for i in range(NC)]
COLORS = {0: (60, 90, 220), 1: (200, 190, 60), 2: (40, 160, 240), 3: (220, 60, 200)}
SHAPE = {0: (0.16, 0.09), 1: (0.13, 0.12), 2: (0.22, 0.15), 3: (0.05, 0.14)}


# --------------------------------------------------------------------------- #
# 1. Dataset
# --------------------------------------------------------------------------- #
def _draw(img, cid, cx, cy, w, h):
    import cv2
    H, W = img.shape[:2]
    x1, y1 = int((cx - w / 2) * W), int((cy - h / 2) * H)
    x2, y2 = int((cx + w / 2) * W), int((cy + h / 2) * H)
    cv2.rectangle(img, (x1, y1), (x2, y2), COLORS[cid], -1)
    cv2.rectangle(img, (x1, y1), (x2, y2), (20, 20, 20), 2)
    if cid == 0:
        cv2.line(img, (x1, (y1 + y2) // 2), (x2, (y1 + y2) // 2), (250, 250, 250), 2)
    elif cid == 1:
        cv2.circle(img, ((x1 + x2) // 2, (y1 + y2) // 2),
                   max(2, (y2 - y1) // 5), (250, 250, 250), -1)
    elif cid == 2:
        for k in range(3):
            xx = x1 + (k + 1) * (x2 - x1) // 4
            cv2.line(img, (xx, y1), (xx, y2), (250, 250, 250), 2)
    elif cid == 3:
        cv2.circle(img, ((x1 + x2) // 2, y1 + (y2 - y1) // 5),
                   max(2, (x2 - x1) // 3), (250, 250, 250), -1)


def _make(n, out, sz, label_classes, present, seed):
    import cv2
    r = np.random.default_rng(seed)
    os.makedirs(f"{out}/images", exist_ok=True)
    os.makedirs(f"{out}/labels", exist_ok=True)
    for i in range(n):
        img = np.full((sz, sz, 3), 110, np.uint8)
        img[: sz // 3] = 150
        img = (img.astype(np.int16)
               + r.integers(-14, 14, img.shape)).clip(0, 255).astype(np.uint8)
        lines = []
        for _ in range(int(r.integers(2, 6))):
            cid = int(r.choice(present))
            w, h = SHAPE[cid]
            s = float(r.uniform(0.7, 1.5))
            w, h = w * s, h * s
            cx = float(r.uniform(w / 2 + .02, 1 - w / 2 - .02))
            cy = float(r.uniform(0.36 + h / 2, 1 - h / 2 - .02))
            _draw(img, cid, cx, cy, w, h)
            if cid in label_classes:
                lines.append(f"{cid} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
        cv2.imwrite(f"{out}/images/{i:05d}.jpg", img)
        open(f"{out}/labels/{i:05d}.txt", "w").write("\n".join(lines))


def cmd_data(a):
    sz = a.imgsz
    _make(160, f"{ROOT}/base/train", sz, {0, 1}, [0, 0, 1, 2, 3], 1)
    _make(48, f"{ROOT}/base/val", sz, {0, 1}, [0, 0, 1, 2, 3], 2)
    _make(240, f"{ROOT}/task1/train", sz, {0, 1, 2, 3}, [0, 0, 1, 2, 3], 3)
    _make(80, f"{ROOT}/task1/val", sz, {0, 1, 2, 3}, [0, 0, 1, 2, 3], 4)
    names = "\n".join(f"  {i}: {n}" for i, n in enumerate(NAMES))
    open(f"{ROOT}/base.yaml", "w").write(
        f"path: {os.path.abspath(ROOT)}/base\ntrain: train/images\n"
        f"val: val/images\nnames:\n{names}\n")
    print(f"dataset sintetis siap di {ROOT} (imgsz {sz})")


# --------------------------------------------------------------------------- #
# 2. Model dasar
# --------------------------------------------------------------------------- #
def cmd_base(a):
    from ultralytics import YOLO
    YOLO("yolo26n.yaml").train(
        data=os.path.abspath(f"{ROOT}/base.yaml"), epochs=a.epochs, imgsz=a.imgsz,
        batch=8, workers=2, device=a.device, project=os.path.abspath(f"{ROOT}/runs"),
        name="base", exist_ok=True, verbose=False, plots=False, val=False,
        pretrained=False, optimizer="SGD", lr0=0.01, seed=0, deterministic=False,
        mosaic=0.0, close_mosaic=0, erasing=0.0, hsv_h=0.0, hsv_s=0.2, hsv_v=0.2,
        degrees=0.0, translate=0.05, scale=0.2, fliplr=0.5, cache=True)
    print(f"model dasar: {ROOT}/runs/base/weights/best.pt")


# --------------------------------------------------------------------------- #
# 3. Probe pemerolehan
# --------------------------------------------------------------------------- #
def _load_split(d):
    import cv2
    out = []
    from core.types import Detection
    for f in sorted(os.listdir(f"{d}/images")):
        stem = os.path.splitext(f)[0]
        img = cv2.cvtColor(cv2.imread(f"{d}/images/{f}"), cv2.COLOR_BGR2RGB)
        H, W = img.shape[:2]
        dets = []
        for line in open(f"{d}/labels/{stem}.txt").read().split("\n"):
            if not line.strip():
                continue
            c, cx, cy, w, h = line.split()
            c, cx, cy, w, h = int(c), float(cx), float(cy), float(w), float(h)
            dets.append(Detection(
                np.array([(cx - w / 2) * W, (cy - h / 2) * H,
                          (cx + w / 2) * W, (cy + h / 2) * H], np.float32),
                1.0, c, NAMES[c], origin="gt"))
        out.append((img, dets))
    return out


def _evaluate(student, data, use_ema=None):
    from eval.metrics import evaluate_detections
    preds = [student.predict_for_eval(im, use_ema=use_ema) for im, _ in data]
    return evaluate_detections(preds, [d for _, d in data], NC, NAMES, iou_thresh=0.5)


def cmd_probe(a):
    import torch
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    from config.config_base import SystemConfig
    from core.types import PseudoLabelSet
    from student.adaer import AdaERBuffer
    from student.incremental_trainer import IncrementalTrainer
    from student.yolo26_student import YOLO26Student

    cfg = SystemConfig()
    cfg.student_classes = list(NAMES)
    cfg.student.weights = f"{ROOT}/runs/base/weights/best.pt"
    cfg.student.imgsz = a.imgsz
    cfg.student.eval_conf = 0.001
    cfg.student.device = a.device
    t = cfg.trainer
    t.lr, t.lr_min = a.lr, a.lr / 10
    t.head_lr_mult = a.head_lr_mult
    t.replay_frac = a.replay_frac
    t.batch_cap = a.batch_cap
    t.train_imgsz = a.imgsz
    t.inner_steps = a.inner_steps
    t.ema_decay = a.ema_decay
    t.kd_weight = 1.0 if a.kd else 0.0
    t.kd_strict = False
    t.ignore_loss_weight = a.ignore_loss_weight
    t.vocab_aware_replay = bool(a.vocab_replay)
    t.kd_restrict_to_known = bool(a.kd_restrict)

    student = YOLO26Student(cfg.student, NAMES, verbose=False)
    trainer = IncrementalTrainer(student, AdaERBuffer(cfg.adaer, NC), t,
                                 cfg.adaer, device=student.device)

    base_data = _load_split(f"{ROOT}/base/train")[:32]
    task = _load_split(f"{ROOT}/task1/train")[:a.frames]
    val = _load_split(f"{ROOT}/task1/val")

    res0 = _evaluate(student, val)
    print(f"[{a.tag}] BASELINE  " + "  ".join(
        f"{NAMES[c]}={res0['per_class'][NAMES[c]]['ap']:.3f}" for c in range(4)))

    trainer.on_task_boundary(refresh_snapshot=True, active_class_ids=[0, 1])
    trainer.seed_buffer_from_gt(base_data, task_id=0)
    trainer.on_task_boundary(refresh_snapshot=True, active_class_ids=[0, 1, 2, 3])

    rng = np.random.default_rng(7)
    pending, n_upd, peaks, t0 = [], 0, [], time.time()
    for i, (img, dets) in enumerate(task):
        pos, ign = [], []
        for d in dets:
            (ign if (d.class_id in (2, 3) and rng.random() < a.ignore_frac)
             else pos).append(d)
        pls = PseudoLabelSet(frame_id=i, image=img, detections=pos,
                             ignore_regions=ign, quality=1.0, accepted=bool(pos))
        if pls.accepted:
            pending.append(pls)
        if len(pending) >= a.update_interval:
            info = trainer.step(list(pending), task_id=1)
            pending.clear()
            if "det_loss" in info:
                n_upd += 1
                peaks.append(info.get("cls_peak") or {})
                if n_upd % 10 == 0:
                    cp = peaks[-1]
                    print(f"    upd#{n_upd:3d} det={info['det_loss']:.3f} "
                          f"langkah={info['n_steps']} peak c2={cp.get(2, 0):.4f} "
                          f"c0={cp.get(0, 0):.4f} guard={info['guard'].get('status')}")

    res, res_raw = _evaluate(student, val), _evaluate(student, val, use_ema=False)
    ap = {NAMES[c]: round(res["per_class"][NAMES[c]]["ap"], 4) for c in range(4)}
    ap_raw = {NAMES[c]: round(res_raw["per_class"][NAMES[c]]["ap"], 4) for c in range(4)}
    print(f"[{a.tag}] AP(EMA)    " + "  ".join(f"{k}={v:.3f}" for k, v in ap.items()))
    print(f"[{a.tag}] AP(mentah) " + "  ".join(f"{k}={v:.3f}" for k, v in ap_raw.items()))
    acq = ap["c2"] - round(res0["per_class"]["c2"]["ap"], 4)
    print(f"[{a.tag}] PEMEROLEHAN c2 = {acq:+.4f}   "
          f"({'BERHASIL' if acq > 0.005 else 'GAGAL'})  "
          f"updates={n_upd} waktu={time.time() - t0:.0f}s")
    os.makedirs(f"{ROOT}/out", exist_ok=True)
    json.dump({"tag": a.tag, "lr": a.lr, "ap": ap, "ap_raw": ap_raw,
               "acquisition_c2": acq, "updates": n_upd},
              open(f"{ROOT}/out/{a.tag}.json", "w"), indent=2)


# --------------------------------------------------------------------------- #
def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    d = sub.add_parser("data"); d.add_argument("--imgsz", type=int, default=256)
    d.set_defaults(fn=cmd_data)

    b = sub.add_parser("base")
    b.add_argument("--imgsz", type=int, default=256)
    b.add_argument("--epochs", type=int, default=22)
    b.add_argument("--device", default="cpu")
    b.set_defaults(fn=cmd_base)

    q = sub.add_parser("probe")
    q.add_argument("--lr", type=float, default=2e-3)
    q.add_argument("--head-lr-mult", type=float, default=5.0)
    q.add_argument("--replay-frac", type=float, default=0.5)
    q.add_argument("--batch-cap", type=int, default=16)
    q.add_argument("--update-interval", type=int, default=6)
    q.add_argument("--inner-steps", type=int, default=1)
    q.add_argument("--ema-decay", type=float, default=0.95)
    q.add_argument("--kd", type=int, default=1)
    q.add_argument("--kd-restrict", type=int, default=1)
    q.add_argument("--vocab-replay", type=int, default=1)
    q.add_argument("--ignore-loss-weight", type=float, default=0.0)
    q.add_argument("--ignore-frac", type=float, default=0.0)
    q.add_argument("--imgsz", type=int, default=256)
    q.add_argument("--frames", type=int, default=240)
    q.add_argument("--device", default="cpu")
    q.add_argument("--tag", default="probe")
    q.set_defaults(fn=cmd_probe)

    a = p.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
