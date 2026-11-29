"""Utilitas bersama harness pembanding.

Prinsip yang dipegang di seluruh modul ini:

1. PROTOKOL DIBACA DARI KODE NGABUDI, BUKAN DITULIS ULANG.
   Split evaluasi (`data.splits.base_train_val_stems`), daftar aliran +
   anti-bocor (`experiments.deploy_sim._list_images/_stem`), pergeseran
   (`data.shift.PhotometricShift`, seed derau 42), dan metrik
   (`experiments.deploy_sim.evaluate_fixed`) semuanya diimpor dari repo.
   Kalau ada yang berubah di sana, pembanding ikut berubah -- tidak ada dua
   versi protokol yang bisa saling menyimpang.

2. MODEL YANG DINILAI = `student.model_ema`.
   `evaluate_fixed` memanggil `student.predict_for_eval`, yang memakai kembaran
   EMA. Setiap metode wajib memastikan model yang ia "deploy" berada di sana
   sebelum evaluasi (lihat `MetodeDasar.siapkan_evaluasi`).

3. ONLINE, SATU LINTASAN.
   Aliran diproses berurutan dalam batch kecil (`--batch`, bawaan 8), setiap
   frame dilihat sekali. Tidak ada metode yang boleh melihat frame masa depan.
"""

from __future__ import annotations

import json
import math
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn

from core.fusion import letterbox_square

N_RETENSI = 400   # sama dengan subset 400 citra pada Tabel 8 naskah


# --------------------------------------------------------------------------- #
# Seed & perangkat
# --------------------------------------------------------------------------- #
def set_seed(seed: int) -> None:
    """Seed seluruh sumber acak Python/NumPy/PyTorch.

    CATATAN: cuDNN tidak dipaksa deterministik (akan memperlambat run 2-3x).
    Variasi antar-seed karena itu mencakup juga nondeterminisme GPU -- sama
    seperti run NGABUDI.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def sinkron(device) -> None:
    if str(device).startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()


# --------------------------------------------------------------------------- #
# Protokol data -- diimpor dari NGABUDI
# --------------------------------------------------------------------------- #
def bangun_shift(sev: float):
    """IDENTIK dengan experiments/deploy_sim.py (gamma, alpha, beta, sigma, seed=42)."""
    from data.shift import PhotometricShift
    if sev <= 0:
        return PhotometricShift()
    return PhotometricShift(gamma=1.0 + 1.6 * sev, alpha=1.0 - 0.30 * sev,
                            beta=-35.0 * sev, noise_std=12.0 * sev, seed=42)


def siapkan_data(cfg, args):
    """Set evaluasi tetap + aliran adaptasi, persis seperti deploy_sim."""
    from data.splits import base_train_val_stems
    from experiments.deploy_sim import _list_images, _stem

    if getattr(args, "val_list", None):
        with open(args.val_list) as f:
            eval_stems = [ln.strip() for ln in f if ln.strip()]
    else:
        _, eval_stems = base_train_val_stems(cfg)
    if getattr(args, "max_eval", 0) > 0:
        eval_stems = eval_stems[: args.max_eval]

    stream_paths = _list_images(args.stream) if args.stream else []
    eset = set(eval_stems)
    before = len(stream_paths)
    stream_paths = [q for q in stream_paths if _stem(q) not in eset]
    dropped = before - len(stream_paths)
    if getattr(args, "max_frames", 0) > 0:
        stream_paths = stream_paths[: args.max_frames]
    return eval_stems, stream_paths, dropped


def baca_rgb(path: str, shift=None):
    import cv2
    bgr = cv2.imread(path)
    if bgr is None:
        return None
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    if shift is not None and not shift.is_identity:
        rgb = shift.apply(rgb)
    return rgb


def iter_batch(paths, shift, bs: int):
    """Yield (jumlah_frame_terkonsumsi, [rgb,...]) berurutan, satu lintasan."""
    buf = []
    for i, p in enumerate(paths):
        rgb = baca_rgb(p, shift)
        if rgb is not None:
            buf.append(rgb)
        if len(buf) == bs:
            yield i + 1, buf
            buf = []
    if buf:
        yield len(paths), buf


def ke_tensor(rgbs, imgsz: int, device) -> torch.Tensor:
    """Letterbox persegi (fungsi yang sama dengan build_batch NGABUDI) -> (B,3,S,S)."""
    t = []
    for im in rgbs:
        canvas, _, _, _ = letterbox_square(im, imgsz)
        t.append(torch.from_numpy(np.ascontiguousarray(canvas))
                 .permute(2, 0, 1).float() / 255.0)
    return torch.stack(t).to(device)


# --------------------------------------------------------------------------- #
# BatchNorm
# --------------------------------------------------------------------------- #
def lapisan_bn(model) -> list[nn.BatchNorm2d]:
    return [m for m in model.modules() if isinstance(m, nn.BatchNorm2d)]


def bn_eval(model) -> None:
    """Kunci statistik running BN (affine tetap boleh dilatih)."""
    for m in lapisan_bn(model):
        m.eval()


@torch.no_grad()
def adabn(model, batches, device, imgsz: int, reset: bool = True) -> int:
    """AdaBN (Li dkk., 2018): estimasi ulang statistik BN pada data sasaran.

    `momentum=None` = rerata kumulatif -- definisi asli AdaBN. Mengembalikan
    jumlah citra yang dilihat. Bobot tidak berubah sama sekali.
    """
    bns = lapisan_bn(model)
    old_mom = [m.momentum for m in bns]
    was = model.training
    model.eval()
    for m in bns:
        if reset:
            m.reset_running_stats()
        m.momentum = None
        m.train()
    n = 0
    try:
        for rgbs in batches:
            model(ke_tensor(rgbs, imgsz, device))
            n += len(rgbs)
    finally:
        for m, mo in zip(bns, old_mom):
            m.momentum = mo
            m.eval()
        model.train(was)
        if was:
            bn_eval(model)
    return n


# --------------------------------------------------------------------------- #
# Keluaran detektor
# --------------------------------------------------------------------------- #
@torch.no_grad()
def deteksi_eval(net, x, conf: float, max_det: int = 300, keep_preds=False):
    """Deteksi pasca-proses dari `net` (mode eval) pada tensor kanvas.

    YOLO26 (end2end, NMS-free) mengembalikan (y, preds) dengan y berbentuk
    (B, max_det, 6) = [x1, y1, x2, y2, skor, kelas] dalam piksel kanvas.
    Model non-end2end ditangani lewat NMS Ultralytics.

    Return list per citra: (boxes (n,4) float32, scores (n,), cls (n,) int64),
    semuanya di CPU/numpy. Bila `keep_preds`, kembalikan juga dict mentah.
    """
    was = net.training
    net.eval()
    out = net(x)
    net.train(was)
    if was:
        bn_eval(net)
    y = out[0] if isinstance(out, (list, tuple)) else out
    preds = out[1] if isinstance(out, (list, tuple)) and len(out) > 1 else None
    res = []
    if torch.is_tensor(y) and y.dim() == 3 and y.shape[-1] == 6:
        for b in range(y.shape[0]):
            yb = y[b]
            m = yb[:, 4] >= conf
            yb = yb[m][:max_det]
            res.append((yb[:, :4].float().cpu().numpy(),
                        yb[:, 4].float().cpu().numpy(),
                        yb[:, 5].long().cpu().numpy()))
    else:
        from ultralytics.utils.nms import non_max_suppression
        dets = non_max_suppression(y, conf_thres=conf, iou_thres=0.7, max_det=max_det)
        for d in dets:
            res.append((d[:, :4].float().cpu().numpy(),
                        d[:, 4].float().cpu().numpy(),
                        d[:, 5].long().cpu().numpy()))
    return (res, preds) if keep_preds else res


def filter_kotak(boxes, scores, cls, min_side: float = 4.0):
    if len(boxes) == 0:
        return boxes, scores, cls
    w = boxes[:, 2] - boxes[:, 0]
    h = boxes[:, 3] - boxes[:, 1]
    m = (w >= min_side) & (h >= min_side)
    return boxes[m], scores[m], cls[m]


def batch_ultralytics(x: torch.Tensor, labels, flip=None) -> dict:
    """Batch latih Ultralytics dari kanvas + label (xyxy piksel kanvas).

    `flip` (tensor bool (B,)) membalik koordinat-x kotak untuk citra yang
    dibalik horizontal oleh augmentasi.
    """
    S = int(x.shape[-1])
    cls, boxes, bidx = [], [], []
    for b, lab in enumerate(labels):
        bx, cl = lab[0], lab[2] if len(lab) == 3 else lab[1]
        fl = bool(flip[b]) if flip is not None else False
        for (x1, y1, x2, y2), c in zip(bx, cl):
            if fl:
                x1, x2 = S - x2, S - x1
            w, h = x2 - x1, y2 - y1
            if w < 2 or h < 2:
                continue
            boxes.append([(x1 + x2) / 2 / S, (y1 + y2) / 2 / S, w / S, h / S])
            cls.append(float(c))
            bidx.append(b)
    dev = x.device
    n = len(cls)
    return {
        "img": x,
        "cls": (torch.tensor(cls, dtype=torch.float32, device=dev).view(-1, 1)
                if n else torch.zeros((0, 1), device=dev)),
        "bboxes": (torch.tensor(boxes, dtype=torch.float32, device=dev)
                   if n else torch.zeros((0, 4), device=dev)),
        "batch_idx": (torch.tensor(bidx, dtype=torch.float32, device=dev)
                      if n else torch.zeros((0,), device=dev)),
    }


def aug_kuat(x: torch.Tensor, flip_p: float = 0.5):
    """Augmentasi kuat untuk STUDENT (gaya Mean Teacher / RT-SFOD).

    Fotometrik (kecerahan, kontras, gamma) + degradasi (derau Gaussian, blur)
    + flip horizontal. Augmentasi geometrik skala/translasi TIDAK dipakai
    (disebut di naskah sebagai penyederhanaan).
    """
    B = x.shape[0]
    dev = x.device
    flip = torch.rand(B, device=dev) < flip_p
    y = x.clone()
    if flip.any():
        y[flip] = y[flip].flip(-1)
    b = (torch.rand(B, 1, 1, 1, device=dev) - 0.5) * 0.2          # +-0.1
    c = 0.8 + 0.4 * torch.rand(B, 1, 1, 1, device=dev)            # 0.8..1.2
    g = torch.exp((torch.rand(B, 1, 1, 1, device=dev) - 0.5) * 0.45)  # ~0.8..1.25
    mu = y.mean(dim=(1, 2, 3), keepdim=True)
    y = ((y - mu) * c + mu + b).clamp(0, 1).pow(g)
    sig = 0.03 * torch.rand(B, 1, 1, 1, device=dev)
    y = y + torch.randn_like(y) * sig
    blur = torch.rand(B, device=dev) < 0.3
    if blur.any():
        y[blur] = torch.nn.functional.avg_pool2d(y[blur], 3, stride=1, padding=1)
    return y.clamp(0, 1), flip


# --------------------------------------------------------------------------- #
# Optimisasi
# --------------------------------------------------------------------------- #
class Optimasi:
    """Optimizer + jadwal lr per LANGKAH gradien.

    Bawaan meniru profil domain NGABUDI (AdamW, cosine ke lr_min, warmup
    singkat, grad-clip 10) supaya perbedaan hasil tidak berasal dari pilihan
    optimizer. Metode yang punya resep sendiri (WHW: SGD lr 1e-3 konstan)
    memakai resepnya sendiri.
    """

    def __init__(self, params, nama: str = "adamw", lr: float = 1e-4,
                 lr_min: float = 1e-6, total: int = 1000, jadwal: str = "cosine",
                 warmup_frac: float = 0.02, momentum: float = 0.9,
                 wd: float = 0.0, clip: float = 10.0):
        self.params = [p for p in params if p.requires_grad]
        if not self.params:
            raise RuntimeError("Tidak ada parameter yang dapat dilatih.")
        self.lr0, self.lr_min = float(lr), float(lr_min)
        self.total = max(1, int(total))
        self.jadwal = jadwal
        self.warm = max(0, int(round(warmup_frac * self.total)))
        self.clip = clip
        self.t = 0
        if nama == "sgd":
            self.opt = torch.optim.SGD(self.params, lr=lr, momentum=momentum,
                                       weight_decay=wd)
        else:
            self.opt = torch.optim.AdamW(self.params, lr=lr, betas=(0.9, 0.999),
                                         weight_decay=wd)

    def lr_saat_ini(self) -> float:
        if self.warm > 0 and self.t < self.warm:
            return self.lr0 * (self.t + 1) / self.warm
        if self.jadwal == "cosine":
            u = min(1.0, self.t / float(self.total))
            return self.lr_min + 0.5 * (self.lr0 - self.lr_min) * (1 + math.cos(math.pi * u))
        return self.lr0

    def langkah(self, loss: torch.Tensor) -> float | None:
        if not torch.isfinite(loss):
            self.opt.zero_grad(set_to_none=True)
            return None
        lr = self.lr_saat_ini()
        for g in self.opt.param_groups:
            g["lr"] = lr
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(
            self.params, self.clip if self.clip and self.clip > 0 else float("inf"))
        self.opt.step()
        self.t += 1
        return float(gn)


@torch.no_grad()
def ema_update(dst: nn.Module, src: nn.Module, decay: float) -> None:
    """EMA defensif antar dua jaringan sebangun (lewati kunci tak cocok)."""
    s = src.state_dict()
    for k, v in dst.state_dict().items():
        w = s.get(k)
        if w is None or w.shape != v.shape:
            continue
        if v.dtype.is_floating_point:
            v.mul_(decay).add_(w.detach().to(v.device), alpha=1.0 - decay)
        else:
            v.copy_(w)


def hitung_param(model, hanya_latih: bool = False) -> int:
    return int(sum(p.numel() for p in model.parameters()
                   if (p.requires_grad or not hanya_latih)))


# --------------------------------------------------------------------------- #
# Biaya
# --------------------------------------------------------------------------- #
class Biaya:
    """Penghitung biaya pembelajaran (di luar evaluasi)."""

    def __init__(self):
        self.detik = 0.0
        self.n_forward = 0          # forward model yang diadaptasi
        self.n_backward = 0         # langkah gradien
        self.n_forward_teacher = 0  # forward jaringan pemberi label (bila ada)
        self.n_skip = 0             # pembaruan yang dilewati (WHW "when")

    def as_dict(self) -> dict:
        return {"detik_adaptasi": round(self.detik, 2),
                "n_forward": self.n_forward, "n_backward": self.n_backward,
                "n_forward_teacher": self.n_forward_teacher,
                "n_skip": self.n_skip}


# --------------------------------------------------------------------------- #
# Kelas dasar metode
# --------------------------------------------------------------------------- #
class MetodeDasar:
    """Antarmuka satu metode adaptasi online.

    Siklus: __init__ (boleh memodifikasi arsitektur SEBELUM evaluasi pertama)
    -> mulai(stream_paths, shift) -> adaptasi(rgbs) berulang ->
    siapkan_evaluasi() sebelum tiap evaluasi.
    """

    nama = "dasar"
    label = "dasar"
    rujukan = ""
    yang_diperbarui = "-"
    tanpa_aliran = False         # True = tidak perlu memproses aliran (kontrol)
    lr_bawaan: float | None = None
    lr_grid: tuple = ()

    def __init__(self, student, cfg, args):
        self.student = student
        self.cfg = cfg
        self.args = args
        self.device = student.device
        self.imgsz = int(getattr(args, "imgsz", 0) or cfg.student.imgsz)
        self.biaya = Biaya()
        self.n_update = 0
        self.n_step = 0
        self.lr = (float(args.lr) if getattr(args, "lr", None) is not None
                   else self.lr_bawaan)
        self.total_langkah = 1

    def set_anggaran(self, n_frames: int) -> None:
        bs = max(1, int(self.args.batch))
        self.total_langkah = max(1, math.ceil(n_frames / bs))

    def mulai(self, stream_paths, shift) -> None:
        pass

    def adaptasi(self, rgbs) -> None:
        raise NotImplementedError

    def siapkan_evaluasi(self) -> None:
        pass

    def info(self) -> dict:
        return {}


# --------------------------------------------------------------------------- #
# Keluaran
# --------------------------------------------------------------------------- #
def tulis_json(path: str, obj: dict) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp, path)


class Stopwatch:
    def __init__(self, device):
        self.device = device

    def __enter__(self):
        sinkron(self.device)
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        sinkron(self.device)
        self.dt = time.perf_counter() - self.t0
        return False
