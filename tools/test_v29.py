"""Uji unit v2.9 -- dijalankan TANPA bobot, dataset, atau GPU.

    python -m tools.test_v29

Yang diuji di sini adalah bagian yang bisa salah secara diam-diam dan baru
ketahuan setelah satu run 30 menit:

  1. Restorasi benar-benar membawa statistik frame gelap kembali ke pita
     operasi, dan MELEWATKAN frame yang sudah normal (kalau tidak, ablasi
     --no-restore tidak bermakna).
  2. Precision/Recall/AP di eval/metrics.py memberi angka yang benar pada
     kasus yang jawabannya diketahui secara analitik.
  3. Cognition menyalakan restorasi pada aliran yang gelap SEJAK FRAME
     PERTAMA -- kasus di mana Page-Hinkley secara struktural buta.
  4. Histeresis konteks tidak berkedip pada satu frame menyimpang.
  5. Fusi tiga sumber: kotak berskor rendah masuk IGNORE, bukan background.
  6. adapt_bn benar-benar menggeser running_mean/var dan menyalinnya ke EMA.
  7. Masa tenggang guard tidak lagi melebihi anggaran update per segmen.
"""

from __future__ import annotations

import sys

import numpy as np

FAIL = 0


def check(name: str, cond: bool, detail: str = ""):
    global FAIL
    print(f"  [{'OK ' if cond else 'GAGAL'}] {name}" + (f"  {detail}" if detail else ""))
    if not cond:
        FAIL += 1


# --------------------------------------------------------------------------- #
def make_scene(h=375, w=1242, seed=0) -> np.ndarray:
    """Adegan sintetis dengan tekstur dan objek terang -- statistiknya mirip
    KITTI (rerata luminans ~0.45, kontras RMS ~0.2)."""
    rng = np.random.default_rng(seed)
    y = np.linspace(0, 1, h)[:, None]
    base = (70 + 120 * (1 - y)) * np.ones((h, w))         # langit -> jalan
    base += 26 * rng.standard_normal((h, w))
    for _ in range(22):                                    # "objek"
        x0, y0 = rng.integers(0, w - 90), rng.integers(h // 3, h - 60)
        base[y0:y0 + 50, x0:x0 + 80] += rng.integers(-90, 120)
    img = np.clip(base, 0, 255).astype(np.uint8)
    return np.stack([img, img, img], -1)


def test_restore():
    print("\n1) Restorasi fotometrik")
    from data.restore import PhotometricRestore, analyze
    from data.shift import PhotometricShift

    clean = make_scene()
    st_clean = analyze(clean)
    sev = 0.6
    shift = PhotometricShift(gamma=1.0 + 1.6 * sev, alpha=1.0 - 0.30 * sev,
                             beta=-35.0 * sev, noise_std=12.0 * sev, seed=42)
    dark = shift.apply(clean)
    st_dark = analyze(dark)

    r = PhotometricRestore()
    fixed = r(dark)
    st_fix = analyze(fixed)

    print(f"      bersih : luma={st_clean['luma_mean']:.3f} "
          f"kontras={st_clean['rms_contrast']:.3f}")
    print(f"      gelap  : luma={st_dark['luma_mean']:.3f} "
          f"kontras={st_dark['rms_contrast']:.3f}")
    print(f"      pulih  : luma={st_fix['luma_mean']:.3f} "
          f"kontras={st_fix['rms_contrast']:.3f}  {vars(r.last)}")

    check("frame gelap terdeteksi di luar pita", r.needs_restoration(st_dark))
    check("restorasi menaikkan luminans",
          st_fix["luma_mean"] > st_dark["luma_mean"] * 1.5,
          f"{st_dark['luma_mean']:.3f} -> {st_fix['luma_mean']:.3f}")
    check("luminans masuk pita operasi", 0.28 <= st_fix["luma_mean"] <= 0.70)
    check("kontras naik", st_fix["rms_contrast"] > st_dark["rms_contrast"])

    # Frame yang sudah normal harus DILEWATKAN apa adanya.
    out_clean = r(clean)
    check("frame normal dilewatkan apa adanya (identitas)",
          out_clean is clean and not r.last.applied)

    # Tidak boleh ada kebocoran parameter shift.
    import inspect

    import data.restore as mod
    src = inspect.getsource(mod)
    code = "\n".join(ln for ln in src.splitlines()
                     if not ln.lstrip().startswith("#"))
    check("tidak ada kebocoran parameter dari data.shift",
          "data.shift" not in code and "PhotometricShift(" not in code)


def test_metrics():
    print("\n2) Precision / Recall / AP")
    from core.types import Detection
    from eval.metrics import evaluate_detections

    def d(x1, y1, x2, y2, s=1.0, c=0):
        return Detection(np.array([x1, y1, x2, y2], np.float32), s, c, "Car")

    # Kasus sempurna: 2 GT, 2 prediksi tepat.
    gts = [[d(0, 0, 10, 10), d(20, 20, 30, 30)]]
    preds = [[d(0, 0, 10, 10, 0.9), d(20, 20, 30, 30, 0.8)]]
    r = evaluate_detections(preds, gts, 1, ["Car"])
    check("P=1 R=1 AP=1 pada deteksi sempurna",
          abs(r["precision"] - 1) < 1e-6 and abs(r["recall"] - 1) < 1e-6
          and abs(r["mAP"] - 1) < 1e-6, str(r["per_class"]["Car"]))

    # Satu terlewat -> recall 0.5, precision 1.
    preds = [[d(0, 0, 10, 10, 0.9)]]
    r = evaluate_detections(preds, gts, 1, ["Car"])
    check("satu objek terlewat -> R=0.5, P=1.0",
          abs(r["recall"] - 0.5) < 1e-6 and abs(r["precision"] - 1) < 1e-6,
          f"P={r['precision']} R={r['recall']} AP={r['mAP']}")

    # Satu false positive berskor RENDAH: titik F1-maks harus mengabaikannya.
    preds = [[d(0, 0, 10, 10, 0.9), d(20, 20, 30, 30, 0.8), d(90, 90, 99, 99, 0.05)]]
    r = evaluate_detections(preds, gts, 1, ["Car"])
    check("FP berskor rendah tidak menurunkan P di titik F1-maks",
          abs(r["precision"] - 1) < 1e-6 and abs(r["recall"] - 1) < 1e-6,
          f"P={r['precision']} R={r['recall']} conf*={r['per_class']['Car']['conf']}")

    # Kelas tanpa GT tidak boleh ikut menarik rata-rata.
    gts2 = [[d(0, 0, 10, 10, c=0)]]
    preds2 = [[d(0, 0, 10, 10, 0.9, c=0)]]
    r = evaluate_detections(preds2, gts2, 3, ["Car", "Van", "Truck"])
    check("kelas dengan n_gt=0 dikecualikan dari rata-rata",
          abs(r["mAP"] - 1) < 1e-6 and r["per_class"]["Van"]["n_gt"] == 0)


def test_cognition():
    print("\n3-4) Cognition: konteks absolut + histeresis")
    from config.config_base import SACPSConfig
    from sacps.cognition import Cognition
    from sacps.monitor import Signals

    cfg = SACPSConfig()
    cfg.warmup_frames = 0
    cog = Cognition(cfg)

    def sig(i, luma, contrast=0.10, noise=0.01):
        return Signals(frame_id=i, n_teacher=3, n_student=3, agreement=1.0,
                       disagreement=0.0, mean_conf=0.5, conf_drop=0.0,
                       det_rate=3.0, rate_change=0.0, tta_loss=None,
                       luma_mean=luma, rms_contrast=contrast,
                       noise_sigma=noise, dynamic_range=0.3)

    plan = None
    for i in range(cfg.ctx_hysteresis + 2):
        plan = cog.decide(sig(i, 0.13), pending_labels=0, pending_frames=0)
    check("aliran gelap sejak frame pertama -> restorasi menyala",
          plan.restore and "gelap" in plan.context, f"konteks='{plan.context}'")
    check("Page-Hinkley TIDAK menyala (tidak ada titik-ubah)", not plan.drift)
    check("BN-adapt diminta tepat sekali per konteks",
          cog._bn_done_for == {plan.context})

    # satu frame menyimpang tidak boleh mematikan restorasi
    p2 = cog.decide(sig(99, 0.50, 0.25), 0, 0)
    check("satu frame terang tidak langsung mematikan restorasi (histeresis)",
          p2.restore, f"konteks='{p2.context}'")

    cog2 = Cognition(cfg)
    plan2 = None
    for i in range(cfg.ctx_hysteresis + 2):
        plan2 = cog2.decide(sig(i, 0.45, 0.22), 0, 0)
    check("aliran normal -> restorasi tetap mati",
          (not plan2.restore) and plan2.context == "nominal")


def test_fusion():
    print("\n5) Fusi tiga sumber: skor rendah -> IGNORE, bukan background")
    from config.config_base import default_config
    from core.types import Detection, PseudoLabelSet
    from teacher.teacher_subsystem import TeacherSubsystem

    cfg = default_config()
    img = np.zeros((375, 1242, 3), np.uint8)

    def d(x1, y1, x2, y2, s, c=0):
        return Detection(np.array([x1, y1, x2, y2], np.float32), s, c,
                         cfg.student_classes[c])

    pls = PseudoLabelSet(frame_id=0, image=img,
                         detections=[d(100, 100, 200, 200, 0.8)],
                         ignore_regions=[])
    src = [d(100, 100, 200, 200, 0.9),      # sepakat -> boost
           d(400, 100, 500, 200, 0.60),     # baru, yakin -> POSITIF
           d(700, 100, 800, 200, 0.15),     # baru, ragu  -> IGNORE
           d(100, 100, 200, 200, 0.7, c=1)]  # konflik kelas -> IGNORE

    out = TeacherSubsystem._fuse_source(
        _stub(cfg), pls, src, origin="anchor", pos_conf=0.35,
        ignore_conf=0.10, bonus=0.15, counter="n_anchor_added")

    check("kotak yakin ditambahkan sebagai POSITIF",
          out.context["n_anchor_added"] == 1, str(out.context["n_anchor_added"]))
    check("kotak ragu masuk IGNORE (bukan background)",
          out.context["anchor_to_ignore"] == 1)
    check("konflik kelas masuk IGNORE", out.context["anchor_conflict"] == 1)
    check("kotak yang disepakati mendapat bonus skor",
          out.detections[0].score > 0.8 and out.detections[0].origin == "both",
          f"{out.detections[0].score:.3f}")
    check("total IGNORE = 2", len(out.ignore_regions) == 2)


class _stub:
    """Objek minimal yang cukup untuk _fuse_source (tanpa memuat YOLO)."""

    def __init__(self, cfg):
        self.cfg = cfg

    def __getattr__(self, k):
        raise AttributeError(k)


def test_bn_adapt():
    print("\n6) Adaptasi statistik BatchNorm (bebas gradien)")
    import torch
    import torch.nn as nn

    from config.config_base import TrainerConfig
    from student.incremental_trainer import IncrementalTrainer

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.c = nn.Conv2d(3, 8, 3, stride=2, padding=1)
            self.b = nn.BatchNorm2d(8)

        def forward(self, x):
            return self.b(self.c(x))

    model, model_ema = Net(), Net()
    model_ema.load_state_dict(model.state_dict())

    class StudentStub:
        pass

    st = StudentStub()
    st.model, st.model_ema = model, model_ema

    trainer = IncrementalTrainer.__new__(IncrementalTrainer)
    trainer.student = st
    trainer.device = "cpu"
    trainer.cfg = TrainerConfig()
    trainer.cfg.train_imgsz = 160
    trainer.cfg.bn_adapt_batch = 4

    before = model.b.running_mean.clone()
    model.eval()                       # mode awal yang harus dipulihkan
    imgs = [make_scene(120, 400, seed=i) // 4 for i in range(8)]   # gelap
    info = trainer.adapt_bn(imgs)

    check("adapt_bn berjalan", info.get("ok"), str(info))
    check("running_mean bergeser",
          not torch.allclose(before, model.b.running_mean, atol=1e-6),
          f"delta={float((model.b.running_mean - before).abs().max()):.5f}")
    check("statistik BN tersalin APA ADANYA ke EMA",
          torch.allclose(model.b.running_mean, model_ema.b.running_mean, atol=1e-9))
    check("model kembali ke mode semula (eval) & tidak ada gradien",
          (not model.training) and (not model.b.training)
          and all(p.grad is None for p in model.parameters()))


def test_guard_grace():
    print("\n7) Masa tenggang guard")
    from config.config_base import TrainerConfig
    from student.incremental_trainer import IncrementalTrainer

    t = IncrementalTrainer.__new__(IncrementalTrainer)
    t.cfg = TrainerConfig()
    t.updates_per_segment = 8
    g = t._grace_budget()
    check("masa tenggang < anggaran update per segmen (guard bisa menyala)",
          g < 8, f"tenggang={g}, anggaran=8")

    t.cfg.guard_grace_updates = 20
    t.updates_per_segment = 0
    check("nilai v2.8 (20) akan mematikan guard pada 8 update/segmen",
          t._grace_budget() >= 8, "ini yang terjadi di run Anda")


def test_ccmr_cap_and_oom():
    print("\n8) Batas batch C-CMR + penanganan CUDA OOM")
    import random

    import torch
    import torch.nn as nn

    from config.config_base import TrainerConfig
    from student.incremental_trainer import IncrementalTrainer, _is_oom

    check("_is_oom mengenali pesan CUDA OOM",
          _is_oom(RuntimeError("CUDA out of memory. Tried to allocate 314.00 MiB")))
    check("_is_oom TIDAK menelan error lain",
          not _is_oom(RuntimeError("shape mismatch")))

    seen = {"n": None}

    class ModelStub(nn.Module):
        def __init__(self):
            super().__init__()
            self.p = nn.Parameter(torch.zeros(2))

    class StudentStub:
        def __init__(self):
            self.model = ModelStub()

        def eval_mode(self):
            pass

        def build_batch(self, samples, device, imgsz):
            seen["n"] = len(samples)
            raise RuntimeError("CUDA out of memory. Tried to allocate 12.00 GiB")

    class BufStub:
        samples = [object() for _ in range(10)]

    t = IncrementalTrainer.__new__(IncrementalTrainer)
    t.cfg = TrainerConfig()
    t.cfg.interference_candidates = 4
    t.buffer = BufStub()
    t.student = StudentStub()
    t.device = "cpu"
    t.rng = random.Random(0)
    t._ccmr_oom = 0
    t._eval_losses = lambda s, chunk=None: np.zeros(len(s))

    out = t._interference([object() for _ in range(100)])

    check("virtual-update C-CMR dibatasi ccmr_bt_cap",
          seen["n"] == t.cfg.ccmr_bt_cap,
          f"batch={seen['n']} (v2.8: 100 -> inilah OOM-nya)")
    check("OOM di C-CMR mengembalikan None, run tidak mati", out is None)
    check("kejadian OOM dicatat", t._ccmr_oom == 1)


def test_channel_order():
    print("\n9) Urutan kanal ke predictor Ultralytics (RGB -> BGR)")
    import inspect

    import torch
    import torch.nn as nn
    from ultralytics.engine.predictor import BasePredictor

    from config.config_base import StudentConfig, STUDENT_CLASSES
    from core.fusion import to_predictor_input
    from student.yolo26_student import YOLO26Student

    # 1) kontrak Ultralytics benar-benar seperti yang diasumsikan
    src = inspect.getsource(BasePredictor.preprocess)
    check("predictor Ultralytics membalik kanal masukan numpy",
          "im[..., ::-1]" in src)

    # 2) helper membalik kanal dan menghasilkan array kontigu
    a = np.zeros((4, 5, 3), np.uint8)
    a[..., 0] = 10       # R
    a[..., 2] = 30       # B
    b = to_predictor_input(a)
    check("to_predictor_input menukar R dan B",
          b[0, 0, 0] == 30 and b[0, 0, 2] == 10 and b.flags["C_CONTIGUOUS"])

    # 3) student BENAR-BENAR menyerahkan BGR ke predictor
    seen = {}

    class YoloStub:
        class _M(nn.Module):
            def __init__(self):
                super().__init__()
                self.p = nn.Parameter(torch.zeros(1))

        def __init__(self):
            self.model = YoloStub._M()

        def predict(self, arr, **kw):
            seen["arr"] = arr
            return [types_ns(boxes=None)]

    def types_ns(**kw):
        import types as _t
        return _t.SimpleNamespace(**kw)

    st = YOLO26Student.__new__(YOLO26Student)
    st.cfg = StudentConfig()
    st.imgsz = 64
    st.device = "cpu"
    st.class_names = list(STUDENT_CLASSES)
    st.yolo = st.yolo_ema = YoloStub()

    img = np.zeros((32, 96, 3), np.uint8)
    img[..., 0] = 200            # kanal MERAH terang
    st.predict(img)
    arr = seen.get("arr")
    ok = arr is not None and int(arr[arr.shape[0] // 2, arr.shape[1] // 2, 2]) == 200
    check("predict() menyerahkan BGR (merah ada di kanal terakhir)", ok,
          "" if ok else "masih RGB -- model akan menerima kanal tertukar")


def test_domain_profile():
    print("\n10) Profil adaptasi domain: head beku, tanpa melatih diri sendiri")
    import torch.nn as nn

    from config.config_base import default_config, domain_adaptation_profile
    from core.types import Detection, PseudoLabelSet
    from student.incremental_trainer import IncrementalTrainer
    from teacher.teacher_subsystem import TeacherSubsystem

    cfg = domain_adaptation_profile(default_config())
    check("head dibekukan (adapt_scope='stem')", cfg.trainer.adapt_scope == "stem")
    check("lr head tidak lagi 5x", cfg.trainer.head_lr_mult == 1.0)
    check("affine BN boleh dilatih", cfg.trainer.freeze_bn_affine is False)
    check("kotak student-only -> IGNORE", cfg.fusion.student_only_as_ignore)
    check("ambang adaptif dimatikan", not cfg.filter.adaptive_thresh)

    # --- pembekuan benar-benar terjadi pada modul ---
    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = nn.ModuleList([
                nn.Sequential(nn.Conv2d(3, 8, 3), nn.BatchNorm2d(8)),
                nn.Sequential(nn.Conv2d(8, 8, 3), nn.BatchNorm2d(8)),
                nn.Conv2d(8, 12, 1),                     # "head"
            ])

    net = Net()

    class StudentStub:
        pass

    st = StudentStub()
    st.model = net
    t = IncrementalTrainer.__new__(IncrementalTrainer)
    t.student = st
    t.cfg = cfg.trainer
    t._apply_freezing()

    head_frozen = all(not p.requires_grad for p in net.model[-1].parameters())
    body_open = any(p.requires_grad for p in net.model[0].parameters())
    bn = net.model[0][1]
    check("parameter head TIDAK dilatih", head_frozen)
    check("backbone/neck dilatih", body_open)
    check("affine BN dilatih", bn.weight.requires_grad and bn.bias.requires_grad)

    # --- fusi: student-only ke IGNORE, jangkar tetap boleh POSITIF ---
    img = np.zeros((100, 300, 3), np.uint8)

    def d(x1, s, c=0):
        return Detection(np.array([x1, 10, x1 + 40, 60], np.float32), s, c,
                         cfg.student_classes[c])

    stub = _stub(cfg)

    pls = PseudoLabelSet(frame_id=0, image=img, detections=[], ignore_regions=[])
    pls = TeacherSubsystem._fuse_source(stub, pls, [d(0, 0.9)], origin="anchor",
                                        pos_conf=cfg.fusion.anchor_conf,
                                        ignore_conf=0.10, bonus=0.15,
                                        counter="n_anchor_added")
    check("jangkar TETAP boleh menambah POSITIF", len(pls.detections) == 1)

    pls2 = PseudoLabelSet(frame_id=0, image=img, detections=[], ignore_regions=[])
    pls2 = TeacherSubsystem._fuse_source(
        stub, pls2, [d(200, 0.9)], origin="student", pos_conf=0.30,
        ignore_conf=0.08, bonus=0.15, counter="n_student_added",
        as_ignore_only=True)
    check("kotak student-only berskor TINGGI pun masuk IGNORE",
          len(pls2.detections) == 0 and len(pls2.ignore_regions) == 1,
          f"positif={len(pls2.detections)} ignore={len(pls2.ignore_regions)}")


class _PickleNet(__import__("torch").nn.Module):
    """Kelas tingkat MODUL. Kelas yang didefinisikan di dalam fungsi tidak bisa
    dipickle sama sekali, sehingga uji ini akan gagal karena alasan yang salah."""

    def __init__(self):
        super().__init__()
        import torch.nn as nn
        self.c = nn.Conv2d(3, 4, 3)


def test_fusion_patch_pickle():
    print("\n11) Patch fusi tidak boleh ikut tersimpan ke checkpoint")
    import tempfile
    import types as _t

    import torch
    import torch.nn as nn

    from core.torch_utils import (disable_fusion, tolerant_unpickle,
                                  without_fusion_patch)

    # --- patch memasang atribut INSTANS, dan itu yang merusak pickle ---
    m = _PickleNet()
    disable_fusion(m)
    check("disable_fusion memasang fuse/is_fused sebagai atribut instans",
          "fuse" in m.__dict__ and "is_fused" in m.__dict__)

    with without_fusion_patch(m):
        inside = ("fuse" not in m.__dict__ and "is_fused" not in m.__dict__)
    check("without_fusion_patch melepas patch di dalam blok", inside)
    check("...dan memasangnya kembali setelah blok",
          "fuse" in m.__dict__ and "is_fused" in m.__dict__)

    d = tempfile.mkdtemp()
    rusak, bersih = f"{d}/rusak.pt", f"{d}/bersih.pt"

    # --- reproduksi kegagalan versi lama: lambda terikat ikut dipickle ---
    old = _PickleNet()
    old.fuse = _t.MethodType(lambda self, verbose=False: self, old)
    torch.save({"model": old}, rusak)
    failed = False
    try:
        torch.load(rusak, map_location="cpu", weights_only=False)
    except AttributeError as e:
        failed = "<lambda>" in str(e)
    check("checkpoint ber-patch GAGAL dimuat secara normal", failed,
          "inilah bug 'DetectionModel object has no attribute <lambda>'")

    ok = False
    try:
        with tolerant_unpickle():
            torch.load(rusak, map_location="cpu", weights_only=False)
        ok = True
    except Exception as e:
        ok = f"{type(e).__name__}: {e}"
    check("tolerant_unpickle menyelamatkan checkpoint lama", ok is True, str(ok))
    check("nn.Module.__getattr__ dipulihkan setelah blok",
          nn.Module.__getattr__.__qualname__.startswith("Module"))

    # --- menyimpan lewat without_fusion_patch menghasilkan berkas bersih ---
    with without_fusion_patch(m):
        torch.save({"model": m}, bersih)
    clean = False
    try:
        torch.load(bersih, map_location="cpu", weights_only=False)
        clean = True
    except Exception as e:
        clean = f"{type(e).__name__}: {e}"
    check("checkpoint yang disimpan dengan patch dilepas dimuat normal",
          clean is True, str(clean))


# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    test_restore()
    test_metrics()
    test_cognition()
    test_fusion()
    test_bn_adapt()
    test_guard_grace()
    test_ccmr_cap_and_oom()
    test_channel_order()
    test_domain_profile()
    test_fusion_patch_pickle()
    print(f"\n{'SEMUA LULUS' if FAIL == 0 else str(FAIL) + ' UJI GAGAL'}")
    sys.exit(1 if FAIL else 0)
