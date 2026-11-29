"""Uji END-TO-END deploy_sim v2.9 di CPU, tanpa KITTI dan tanpa bobot asli.

    python -m tools.e2e_deploy_smoke

Yang DIJALANKAN SUNGGUHAN: seluruh sacps/*, teacher/teacher_subsystem,
teacher/pseudo_label_filter, data/restore, student/*, eval/*, dan
experiments/deploy_sim.

Yang DITIRU: bobot VLOD (tidak bisa diunduh di sandbox) dan dataset KITTI.

PENTING -- INI BUKAN HASIL EKSPERIMEN.
Teacher tiruan di sini sengaja dibuat sensitif terhadap kecerahan (recall
turun pada frame gelap, naik pada frame terang) supaya mekanisme restorasi
benar-benar terlatih di jalur kode. Angka mAP yang keluar berasal dari
detektor palsu berbobot acak pada gambar sintetis; ia hanya membuktikan
PIPA-NYA hidup dan arah mekanismenya masuk akal, bukan besarnya perbaikan
pada KITTI. Angka untuk paper HANYA boleh datang dari run di GPU dengan
bobot dan data sungguhan.
"""
import os
import shutil
import sys
import warnings

warnings.filterwarnings("ignore")
ROOT = os.path.abspath(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from config.config_base import CLASS_PROMPTS_MULTI, STUDENT_CLASSES  # noqa: E402

H, W = 188, 621
DATA = os.path.abspath("data/kitti_smoke")
IMD = f"{DATA}/training/image_2"
LBD = f"{DATA}/training/label_2"

SHAPE = {"Car": (60, 34), "Van": (58, 44), "Truck": (86, 56), "Tram": (96, 66),
         "Pedestrian": (20, 50), "Cyclist": (30, 50), "Person_sitting": (24, 32)}


def build_dataset(n=180, seed=0):
    import random
    if os.path.isdir(DATA):
        shutil.rmtree(DATA)
    os.makedirs(IMD)
    os.makedirs(LBD)
    rng = random.Random(seed)
    for idx in range(n):
        img = np.full((H, W, 3), 96, np.uint8)
        img[int(H * 0.55):] = 132
        img = (img.astype(np.int16)
               + rng.randint(-12, 12)).clip(0, 255).astype(np.uint8)
        lines = []
        present = ["Car"] + [rng.choice(list(SHAPE)) for _ in range(rng.randint(1, 3))]
        for name in present:
            bw, bh = SHAPE[name]
            bw = int(bw * rng.uniform(.8, 1.3))
            bh = int(bh * rng.uniform(.8, 1.3))
            x = rng.randint(4, max(5, W - bw - 4))
            y = rng.randint(int(H * .42), max(int(H * .42) + 1, H - bh - 4))
            i = STUDENT_CLASSES.index(name)
            cv2.rectangle(img, (x, y), (x + bw, y + bh),
                          (40 + 25 * i, 200 - 18 * i, 160), -1)
            cv2.rectangle(img, (x, y), (x + bw, y + bh), (255, 255, 255), 1)
            lines.append(f"{name} 0.00 0 0.0 {x:.2f} {y:.2f} "
                         f"{x + bw:.2f} {y + bh:.2f} 0 0 0 0 0 0 0")
        stem = f"{idx:06d}"
        cv2.imwrite(f"{IMD}/{stem}.png", img)
        open(f"{LBD}/{stem}.txt", "w").write("\n".join(lines) + "\n")
    print(f"[dataset] {n} frame sintetis -> {DATA}")


def install_stubs(seed=1):
    """VLOD tiruan yang RECALL-nya bergantung pada kecerahan masukan.

    Inilah properti yang membuat uji ini bermakna: bila jalur restorasi tidak
    tersambung, teacher menerima frame gelap dan recall-nya runtuh -- persis
    kegagalan yang terjadi pada run v2.8 sungguhan.
    """
    import teacher.teacher_subsystem as TS
    from data.kitti import parse_kitti_label
    from teacher.vlod import Proposal

    class_index = {c: i for i, c in enumerate(STUDENT_CLASSES)}
    rng = np.random.default_rng(seed)

    class StubVLOD:
        CURRENT = [""]
        log = {"n_calls": 0, "recall_sum": 0.0, "luma_sum": 0.0}

        def __init__(self, cfg):
            self.cfg = cfg
            self.prompts = list(cfg.prompts)
            self.device = "cpu"

        def set_prompts(self, prompts):
            self.prompts = list(prompts)

        def _prompt_id(self, cid):
            for ph in CLASS_PROMPTS_MULTI.get(STUDENT_CLASSES[cid], []):
                if ph in self.prompts:
                    return self.prompts.index(ph)
            return None

        def predict_multiview(self, image):
            luma = float(image.mean()) / 255.0
            # recall 0.15 pada frame sangat gelap -> 0.85 pada frame normal
            recall = float(np.clip((luma - 0.10) / 0.32, 0.0, 1.0)) * 0.70 + 0.15
            self.log["n_calls"] += 1
            self.log["recall_sum"] += recall
            self.log["luma_sum"] += luma

            stem = os.path.splitext(os.path.basename(StubVLOD.CURRENT[0]))[0]
            gts = parse_kitti_label(f"{LBD}/{stem}.txt", class_index)
            b, s, c, v = [], [], [], []
            for d in gts:
                pid = self._prompt_id(d.class_id)
                if pid is None or rng.random() > recall:
                    continue
                b.append(np.asarray(d.bbox, np.float32) + rng.normal(0, 1.5, 4))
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

    TS.VLODTeacher = StubVLOD
    TS.VLODTTA = StubTTA

    orig = TS.TeacherSubsystem.process

    def process(self, frame, student=None, student_dets=None):
        StubVLOD.CURRENT[0] = frame.source
        return orig(self, frame, student=student, student_dets=student_dets)

    TS.TeacherSubsystem.process = process
    return StubVLOD


def light_config():
    import config.config_base as CB
    orig = CB.default_config

    def light():
        cfg = orig()
        cfg.student.weights = os.path.abspath("runs/base/fake8.pt")
        cfg.student.device = "cpu"
        cfg.student.imgsz = 320
        cfg.trainer.train_imgsz = 320
        cfg.trainer.interference_candidates = 4
        cfg.trainer.guard_size = 6
        cfg.trainer.batch_cap = 4
        cfg.trainer.kd_strict = False
        cfg.trainer.bn_adapt_max_images = 12
        cfg.adaer.capacity = 40
        cfg.adaer.store_max_side = 320
        cfg.tta.enabled = False
        return cfg

    CB.default_config = light
    import experiments.deploy_sim as DS
    DS.default_config = light
    return DS


def run(DS, argv, tag):
    print("\n" + "#" * 74)
    print(f"# {tag}")
    print("#" * 74)
    sys.argv = ["deploy_sim"] + argv
    DS.main()


if __name__ == "__main__":
    build_dataset()
    stub = install_stubs()
    from tools.make_fake_ckpt import main as make_ckpt
    make_ckpt(os.path.abspath("runs/base/fake8.pt"))
    DS = light_config()

    common = ["--weights", "runs/base/fake8.pt",
              "--stream", IMD, "--eval-root", DATA,
              "--shift", "0.6", "--trigger-frames", "30",
              "--checkpoints", "2", "--max-eval", "24", "--max-frames", "90"]

    run(DS, common + ["--eval-restored", "--out", "runs/deploy/smoke_v29.json"],
        "A. v2.9 LENGKAP (restorasi + jangkar + BN-adapt + jangkar-KD base)")
    print(f"\n[stub-teacher] rerata luma masukan="
          f"{stub.log['luma_sum'] / max(1, stub.log['n_calls']):.3f}  "
          f"rerata recall={stub.log['recall_sum'] / max(1, stub.log['n_calls']):.3f}")

    stub.log.update(n_calls=0, recall_sum=0.0, luma_sum=0.0)
    run(DS, common + ["--no-restore", "--no-anchor", "--no-bn-adapt",
                      "--kd-anchor", "task",
                      "--out", "runs/deploy/smoke_v28.json"],
        "B. ABLASI setara v2.8 (tanpa restorasi/jangkar/BN, jangkar-KD task)")
    print(f"\n[stub-teacher] rerata luma masukan="
          f"{stub.log['luma_sum'] / max(1, stub.log['n_calls']):.3f}  "
          f"rerata recall={stub.log['recall_sum'] / max(1, stub.log['n_calls']):.3f}")

    import json
    for tag, p in (("v2.9", "runs/deploy/smoke_v29.json"),
                   ("v2.8", "runs/deploy/smoke_v28.json")):
        d = json.load(open(p))
        r0, r1 = d["rows"][0], d["rows"][-1]
        print(f"\n[{tag}] mAP50 {r0['mAP']:.4f} -> {r1['mAP']:.4f}  "
              f"({r1['mAP'] - r0['mAP']:+.4f})   "
              f"R {r0['recall']:.4f} -> {r1['recall']:.4f}")
    print("\nCATATAN: angka di atas berasal dari bobot ACAK pada gambar "
          "sintetis.\nIa membuktikan pipa-nya hidup, BUKAN besarnya perbaikan "
          "pada KITTI.")
