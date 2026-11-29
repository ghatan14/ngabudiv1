"""Uji end-to-end seluruh loop NGABUDI di container (tanpa KITTI / bobot asli).

Yang DIUJI SUNGGUHAN (bukan tiruan):
  sacps/*  student/yolo26_student  student/incremental_trainer  student/adaer
  student/distill  teacher/pseudo_label_filter  teacher/teacher_subsystem
  eval/*  experiments/lab_sim

Yang ditiru: bobot VLOD (tidak bisa diunduh di sandbox) dan dataset KITTI.
Teacher tiruan meniru detektor open-vocab yang tidak sempurna: recall ~70%,
skor berderau, plus deteksi palsu.
"""
import os, sys, shutil, warnings, random
warnings.filterwarnings("ignore")
ROOT = os.path.abspath(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

import numpy as np, cv2

from config.config_base import STUDENT_CLASSES, CLASS_PROMPTS_MULTI

H, W = 188, 621
DATA = os.path.abspath("data/kitti")
IMD = f"{DATA}/training/image_2"
LBD = f"{DATA}/training/label_2"

TASK_CLASSES = {0: ["Car", "Van"], 1: ["Truck", "Tram"],
                2: ["Pedestrian", "Cyclist", "Person_sitting"]}
SHAPE = {"Car": (60, 34), "Van": (58, 44), "Truck": (86, 56), "Tram": (96, 66),
         "Pedestrian": (20, 50), "Cyclist": (30, 50), "Person_sitting": (24, 32)}


def build_dataset(n_per_task=90, seed=0):
    if os.path.isdir(DATA):
        shutil.rmtree(DATA)
    os.makedirs(IMD); os.makedirs(LBD)
    rng = random.Random(seed)
    idx = 0
    for t, names in TASK_CLASSES.items():
        for _ in range(n_per_task):
            img = np.full((H, W, 3), 90, np.uint8)
            img[int(H * 0.55):] = 120                       # jalan
            lines = []
            # Car selalu hadir (meniru KITTI); kelas task ditambahkan
            present = ["Car"] + [rng.choice(names) for _ in range(rng.randint(1, 3))]
            for name in present:
                bw, bh = SHAPE[name]
                bw = int(bw * rng.uniform(.8, 1.3)); bh = int(bh * rng.uniform(.8, 1.3))
                x = rng.randint(4, max(5, W - bw - 4))
                y = rng.randint(int(H * 0.42), max(int(H * 0.42) + 1, H - bh - 4))
                col = (40 + 25 * STUDENT_CLASSES.index(name),
                       200 - 18 * STUDENT_CLASSES.index(name), 160)
                cv2.rectangle(img, (x, y), (x + bw, y + bh), col, -1)
                cv2.rectangle(img, (x, y), (x + bw, y + bh), (255, 255, 255), 1)
                lines.append(f"{name} 0.00 0 0.0 {x:.2f} {y:.2f} "
                             f"{x+bw:.2f} {y+bh:.2f} 0 0 0 0 0 0 0")
            stem = f"{idx:06d}"; idx += 1
            cv2.imwrite(f"{IMD}/{stem}.png", img)
            open(f"{LBD}/{stem}.txt", "w").write("\n".join(lines) + "\n")
    print(f"[dataset] {idx} frame sintetis di {DATA}")


# --------------------------------------------------------------------- #
def install_stubs(recall=0.7, fp_rate=0.25, score_mu=0.55, seed=1):
    """Ganti VLODTeacher + VLODTTA dengan tiruan; sisanya kode asli."""
    import teacher.teacher_subsystem as TS
    from teacher.vlod import Proposal
    from data.kitti import parse_kitti_label

    class_index = {c: i for i, c in enumerate(STUDENT_CLASSES)}
    rng = np.random.default_rng(seed)

    class StubVLOD:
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
            path = getattr(image, "_src", None) or StubVLOD.CURRENT[0]
            stem = os.path.splitext(os.path.basename(path))[0]
            gts = parse_kitti_label(f"{LBD}/{stem}.txt", class_index)
            b, s, c, v = [], [], [], []
            for d in gts:
                pid = self._prompt_id(d.class_id)
                if pid is None or rng.random() > recall:
                    continue
                jit = rng.normal(0, 2.0, 4)
                b.append(np.asarray(d.bbox, np.float32) + jit)
                s.append(float(np.clip(rng.normal(score_mu, .10), .05, .98)))
                c.append(pid); v.append(int(rng.integers(1, 5)))
            if rng.random() < fp_rate and self.prompts:
                pid = int(rng.integers(0, len(self.prompts)))
                x, y = rng.uniform(0, W - 60), rng.uniform(H * .4, H - 60)
                b.append(np.array([x, y, x + 40, y + 40], np.float32))
                s.append(float(rng.uniform(.15, .45))); c.append(pid); v.append(1)
            if not b:
                return Proposal(np.zeros((0, 4), np.float32), np.zeros((0,), np.float32),
                                np.zeros((0,), np.int64), np.zeros((0,), np.int64), 4)
            return Proposal(np.stack(b).astype(np.float32), np.array(s, np.float32),
                            np.array(c, np.int64), np.array(v, np.int64), 4)

        predict = predict_multiview

    StubVLOD.CURRENT = [""]

    class StubTTA:
        def __init__(self, teacher, cfg):
            self.cfg = cfg
            print("[tta] tiruan (bobot VLOD tidak tersedia di sandbox)")

        def adapt(self, image):
            return {"tta": "stub", "tta_loss": None, "tta_steps": 0}

        def reset(self):
            return True

    TS.VLODTeacher = StubVLOD
    TS.VLODTTA = StubTTA

    # teacher.process() menerima Frame -> catat sumbernya untuk stub
    orig = TS.TeacherSubsystem.process

    def process(self, frame, student=None, student_dets=None):
        StubVLOD.CURRENT[0] = frame.source
        return orig(self, frame, student=student, student_dets=student_dets)

    TS.TeacherSubsystem.process = process


# --------------------------------------------------------------------- #
def run(argv, tag):
    import importlib
    import experiments.lab_sim as LS
    importlib.reload(LS)
    print("\n" + "#" * 74)
    print(f"# {tag}")
    print("#" * 74)
    sys.argv = ["lab_sim"] + argv
    LS.main()


if __name__ == "__main__":
    build_dataset()
    install_stubs()

    # konfigurasi ringan supaya muat di CPU sandbox
    import config.config_base as CB
    _orig_default = CB.default_config

    def light():
        cfg = _orig_default()
        cfg.student.weights = os.path.abspath("runs/base/fake8.pt")
        cfg.student.device = "cpu"
        cfg.student.imgsz = 320
        cfg.trainer.train_imgsz = 320
        cfg.trainer.interference_candidates = 6
        cfg.trainer.guard_size = 8
        cfg.trainer.batch_cap = 6
        cfg.adaer.capacity = 60
        cfg.adaer.store_max_side = 320
        cfg.sacps.update_interval = 20
        cfg.tta.enabled = False
        return cfg

    CB.default_config = light
    import experiments.lab_sim as LS
    LS.default_config = light

    run(["--scenario", "class_incremental", "--tasks", "3",
         "--class-order", "vru", "--max-per-task", "40",
         "--max-val-per-task", "12", "--seed-gt", "8",
         "--out", "runs/lab/smoke.json"], "E2E: pipeline penuh (teacher tiruan)")
