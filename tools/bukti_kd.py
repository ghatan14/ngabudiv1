"""BUKTI END-TO-END: apakah loop pelatihan benar-benar MENAIKKAN mAP?

    python -m tools.bukti_kd --epochs 20 --device cpu      # ~10 menit di CPU
    python -m tools.bukti_kd --epochs 30 --device 0        # <2 menit di 4090

Berbeda dari `e2e_deploy_smoke` yang memakai bobot ACAK dan hanya membuktikan
pipa-nya hidup, skrip ini MELATIH model dasar sungguhan sampai mAP-nya tinggi,
merusaknya dengan pergeseran fotometrik, lalu menjalankan adaptasi. Ia
menjawab satu pertanyaan yang tidak bisa dijawab bobot acak:

    apakah L_KD lintas-domain benar-benar memulihkan mAP yang hilang?

Empat tahap, semuanya di dalam satu skrip:

  1. Bangun dataset sintetis bergaya KITTI (bersih) + latih YOLO26n di atasnya.
  2. Ukur mAP model dasar: bersih vs tergeser vs tergeser+restorasi.
  3. Jalankan adaptasi dengan L_KD LINTAS-DOMAIN.
  4. Jalankan lagi dengan `--no-cross-kd` (L_KD = LwF klasik) sebagai ablasi.

Yang dibaca dari keluarannya:

    * Tahap 3 mAP NAIK di atas baseline  -> loop pelatihan bekerja.
    * Tahap 4 datar atau turun           -> yang membuatnya bekerja memang
                                            L_KD lintas-domain, bukan hal lain.

CATATAN. Ini dataset sintetis; angkanya BUKAN hasil untuk paper. Yang
dibuktikan adalah MEKANISMENYA -- bahwa optimasi yang berjalan mendorong mAP ke
arah yang benar. Angka untuk paper tetap harus dari KITTI di GPU.
"""

from __future__ import annotations

import argparse
import os
import random
import shutil
import sys
import warnings

warnings.filterwarnings("ignore")
ROOT = os.path.abspath(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from config.config_base import STUDENT_CLASSES  # noqa: E402

W, H = 416, 208
ROOT_DS = os.path.abspath("data/bukti")
YOLO_DS = os.path.abspath("data/bukti_yolo")
IMD = f"{ROOT_DS}/training/image_2"
LBD = f"{ROOT_DS}/training/label_2"
CKPT = os.path.abspath("runs/base/bukti.pt")

# Ukuran khas per kelas; dibedakan bentuk DAN kecerahan supaya tugasnya tidak
# bergantung warna saja (pergeseran fotometrik mengubah warna).
SHAPE = {"Car": (58, 30), "Van": (54, 40), "Truck": (78, 50),
         "Pedestrian": (18, 46), "Cyclist": (28, 46), "Tram": (86, 58)}
TONE = {"Car": 205, "Van": 175, "Truck": 150, "Pedestrian": 120,
        "Cyclist": 95, "Tram": 70}


# --------------------------------------------------------------------------- #
def build(n=320, seed=0):
    for d in (ROOT_DS, YOLO_DS):
        if os.path.isdir(d):
            shutil.rmtree(d)
    for d in (IMD, LBD,
              f"{YOLO_DS}/train/images", f"{YOLO_DS}/train/labels",
              f"{YOLO_DS}/val/images", f"{YOLO_DS}/val/labels"):
        os.makedirs(d, exist_ok=True)

    rng = random.Random(seed)
    nprng = np.random.default_rng(seed)
    for idx in range(n):
        img = np.zeros((H, W, 3), np.uint8)
        img[:] = 96
        img[int(H * 0.5):] = 128
        img = np.clip(img.astype(np.int16)
                      + nprng.normal(0, 9, (H, W, 3)), 0, 255).astype(np.uint8)
        kitti, yolo = [], []
        names = rng.sample(list(SHAPE), rng.randint(2, 4))
        for name in names:
            bw, bh = SHAPE[name]
            bw = int(bw * rng.uniform(.85, 1.2))
            bh = int(bh * rng.uniform(.85, 1.2))
            x = rng.randint(2, max(3, W - bw - 2))
            y = rng.randint(int(H * .38), max(int(H * .38) + 1, H - bh - 2))
            t = TONE[name]
            cv2.rectangle(img, (x, y), (x + bw, y + bh), (t, t, t), -1)
            cv2.rectangle(img, (x, y), (x + bw, y + bh),
                          (max(0, t - 60),) * 3, 2)
            kitti.append(f"{name} 0.00 0 0.0 {x:.2f} {y:.2f} "
                         f"{x + bw:.2f} {y + bh:.2f} 0 0 0 0 0 0 0")
            c = STUDENT_CLASSES.index(name)
            yolo.append(f"{c} {(x + bw / 2) / W:.6f} {(y + bh / 2) / H:.6f} "
                        f"{bw / W:.6f} {bh / H:.6f}")
        stem = f"{idx:06d}"
        cv2.imwrite(f"{IMD}/{stem}.png", img)
        open(f"{LBD}/{stem}.txt", "w").write("\n".join(kitti) + "\n")
        split = "val" if (idx % 5 == 0) else "train"
        cv2.imwrite(f"{YOLO_DS}/{split}/images/{stem}.png", img)
        open(f"{YOLO_DS}/{split}/labels/{stem}.txt", "w").write(
            "\n".join(yolo) + "\n")

    import yaml
    spec = {"path": YOLO_DS, "train": "train/images", "val": "val/images",
            "names": {i: n for i, n in enumerate(STUDENT_CLASSES)}}
    with open(f"{YOLO_DS}/data.yaml", "w") as f:
        yaml.safe_dump(spec, f)
    print(f"[bukti] {n} gambar sintetis -> {ROOT_DS} dan {YOLO_DS}")


def train_base(epochs=20, imgsz=256, device="cpu", batch=16):
    from ultralytics import YOLO
    from ultralytics.nn.tasks import DetectionModel

    net = DetectionModel("yolo26n.yaml", nc=len(STUDENT_CLASSES), verbose=False)
    net.names = {i: n for i, n in enumerate(STUDENT_CLASSES)}
    tmp = os.path.abspath("runs/base/_bukti_init.pt")
    os.makedirs(os.path.dirname(tmp), exist_ok=True)
    import torch
    from ultralytics.utils import DEFAULT_CFG_DICT
    torch.save({"model": net, "train_args": dict(DEFAULT_CFG_DICT)}, tmp)

    m = YOLO(tmp)
    m.train(data=f"{YOLO_DS}/data.yaml", epochs=epochs, imgsz=imgsz,
            batch=batch, device=device, workers=2, plots=False, verbose=False,
            project="runs/base", name="bukti_train", exist_ok=True,
            mosaic=0.0, hsv_h=0.0, hsv_s=0.0, hsv_v=0.0, erasing=0.0,
            fliplr=0.5, scale=0.2, translate=0.05, val=True, patience=0)
    os.makedirs(os.path.dirname(CKPT), exist_ok=True)
    m.save(CKPT)
    print(f"[bukti] model dasar -> {CKPT}")


# --------------------------------------------------------------------------- #
def install_stubs(seed=1):
    """Teacher VLOD tiruan (bobot open-vocab tidak bisa diunduh di sandbox).

    Recall-nya bergantung kecerahan masukan, sama seperti detektor open-vocab
    sungguhan pada frame gelap.
    """
    import teacher.teacher_subsystem as TS
    from config.config_base import CLASS_PROMPTS_MULTI
    from data.kitti import parse_kitti_label
    from teacher.vlod import Proposal

    class_index = {c: i for i, c in enumerate(STUDENT_CLASSES)}
    rng = np.random.default_rng(seed)

    class StubVLOD:
        CURRENT = [""]

        def __init__(self, cfg):
            self.cfg, self.prompts, self.device = cfg, list(cfg.prompts), "cpu"

        def set_prompts(self, p):
            self.prompts = list(p)

        def _pid(self, cid):
            for ph in CLASS_PROMPTS_MULTI.get(STUDENT_CLASSES[cid], []):
                if ph in self.prompts:
                    return self.prompts.index(ph)
            return None

        def predict_multiview(self, image):
            luma = float(image.mean()) / 255.0
            recall = float(np.clip((luma - 0.10) / 0.32, 0, 1)) * 0.65 + 0.15
            stem = os.path.splitext(os.path.basename(StubVLOD.CURRENT[0]))[0]
            gts = parse_kitti_label(f"{LBD}/{stem}.txt", class_index)
            b, s, c, v = [], [], [], []
            for d in gts:
                pid = self._pid(d.class_id)
                if pid is None or rng.random() > recall:
                    continue
                b.append(np.asarray(d.bbox, np.float32) + rng.normal(0, 1.2, 4))
                s.append(float(np.clip(rng.normal(0.30 + 0.45 * recall, .08),
                                       .05, .98)))
                c.append(pid)
                v.append(int(rng.integers(2, 5)))
            if not b:
                return Proposal(np.zeros((0, 4), np.float32),
                                np.zeros((0,), np.float32),
                                np.zeros((0,), np.int64),
                                np.zeros((0,), np.int64), 4)
            return Proposal(np.stack(b).astype(np.float32),
                            np.array(s, np.float32), np.array(c, np.int64),
                            np.array(v, np.int64), 4)

        predict = predict_multiview

    class StubTTA:
        def __init__(self, teacher, cfg):
            self.cfg = cfg

        def adapt(self, image):
            return {"tta": "stub", "tta_loss": None, "tta_steps": 0}

        def reset(self):
            return True

    TS.VLODTeacher, TS.VLODTTA = StubVLOD, StubTTA
    orig = TS.TeacherSubsystem.process

    def process(self, frame, student=None, student_dets=None):
        StubVLOD.CURRENT[0] = frame.source
        return orig(self, frame, student=student, student_dets=student_dets)

    TS.TeacherSubsystem.process = process


def light(imgsz, device):
    import config.config_base as CB
    orig = CB.default_config

    def f():
        cfg = orig()
        cfg.student.weights = CKPT
        cfg.student.device = device
        cfg.student.imgsz = imgsz
        cfg.trainer.train_imgsz = imgsz
        cfg.trainer.interference_candidates = 6
        cfg.trainer.guard_size = 8
        cfg.trainer.batch_cap = 8
        cfg.trainer.ccmr_bt_cap = 4
        cfg.adaer.capacity = 80
        cfg.adaer.store_max_side = imgsz
        cfg.tta.enabled = False
        return cfg

    CB.default_config = f
    import experiments.deploy_sim as DS
    DS.default_config = f
    return DS


def run(DS, argv, tag):
    print("\n" + "#" * 74)
    print(f"# {tag}")
    print("#" * 74, flush=True)
    sys.argv = ["deploy_sim"] + argv
    DS.main()


# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--imgsz", type=int, default=256)
    p.add_argument("--device", default="cpu")
    p.add_argument("--n", type=int, default=320)
    p.add_argument("--shift", type=float, default=0.5)
    p.add_argument("--skip-build", action="store_true")
    args = p.parse_args()

    if not args.skip_build or not os.path.isfile(CKPT):
        build(args.n)
        train_base(args.epochs, args.imgsz, args.device)

    install_stubs()
    DS = light(args.imgsz, args.device)

    common = ["--weights", CKPT, "--stream", IMD, "--eval-root", ROOT_DS,
              "--shift", str(args.shift), "--trigger-frames", "20",
              "--checkpoints", "4", "--passes", "2"]

    run(DS, common + ["--eval-restored", "--out", "runs/deploy/bukti_kd.json"],
        f"A. L_KD LINTAS-DOMAIN (shift {args.shift})")
    run(DS, common + ["--no-cross-kd", "--out", "runs/deploy/bukti_lwf.json"],
        f"B. ABLASI --no-cross-kd: L_KD = LwF klasik (shift {args.shift})")

    import json
    print("\n" + "=" * 74)
    print("RINGKASAN BUKTI")
    print("=" * 74)
    hdr = f"  {'varian':<28}{'P':>9}{'R':>9}{'mAP50':>9}{'mAP50-95':>11}"
    print(hdr)
    print("  " + "-" * (len(hdr) - 2))
    for tag, path in (("A. KD lintas-domain", "runs/deploy/bukti_kd.json"),
                      ("B. KD = LwF (ablasi)", "runs/deploy/bukti_lwf.json")):
        d = json.load(open(path))
        rows = [r for r in d["rows"] if not r.get("comparator")]
        r0, r1 = rows[0], rows[-1]
        if tag.startswith("A"):
            print(f"  {'beku (baseline)':<28}{r0['precision']:>9.4f}"
                  f"{r0['recall']:>9.4f}{r0['mAP']:>9.4f}{r0['mAP_50_95']:>11.4f}")
            comp = [r for r in d["rows"] if r.get("comparator")]
            if comp:
                c = comp[0]
                print(f"  {'beku + restorasi':<28}{c['precision']:>9.4f}"
                      f"{c['recall']:>9.4f}{c['mAP']:>9.4f}{c['mAP_50_95']:>11.4f}")
        print(f"  {tag:<28}{r1['precision']:>9.4f}{r1['recall']:>9.4f}"
              f"{r1['mAP']:>9.4f}{r1['mAP_50_95']:>11.4f}"
              f"   ({r1['mAP'] - r0['mAP']:+.4f})")
    print("\n  Baris A di atas 'beku (baseline)' = loop pelatihan MENAIKKAN mAP.")
    print("  Baris B datar/turun = yang menaikkannya memang L_KD lintas-domain.")
    print("\n  Dataset sintetis: yang dibuktikan MEKANISME, bukan besar angkanya.")
