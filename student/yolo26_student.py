"""Student YOLO26.

Perbaikan vs v1:
  1. PREPROCESSING KONSISTEN antara training dan inferensi (letterbox_square).
  2. MODEL EMA terpisah untuk inferensi/evaluasi.
  3. conf evaluasi dapat diatur (v1 memakai 0.25 untuk mAP -- memotong ekor PR).
  4. Checkpoint hilang -> GAGAL KERAS (opsional).

Perbaikan v2.3 -- FUSI CONV+BN DINONAKTIFKAN:

    Ultralytics memfusikan Conv+BatchNorm menjadi Conv-dengan-bias pada
    `predict()` pertama. Karena hanya model EMA yang dipakai memprediksi, ia
    terfusi sementara model yang dilatih tidak, dan `sync_ema_from_model()`
    gugur:

        Missing key(s):    "model.0.conv.bias", ...
        Unexpected key(s): "model.0.bn.weight", ...

    Fusi memang tidak boleh terjadi di sistem belajar-online: bobot berubah
    terus, jadi Conv+BN terfusi menjadi basi begitu BN diperbarui, dan modul
    terfusi tidak bisa dilatih maupun di-EMA. `_disable_fusion` menjadikan
    `fuse()` no-op pada kedua model. Inferensi sedikit lebih lambat, hasil
    numeriknya identik, dan kedua model tetap sebangun selamanya.
"""

from __future__ import annotations

import copy
import os
import types

import numpy as np
import torch

from config.config_base import StudentConfig
from core.fusion import (boxes_from_canvas, boxes_to_canvas, letterbox_square,
                         to_predictor_input)
from core.torch_utils import disable_fusion
from core.types import Detection


def _resolve_device(device: str) -> str:
    if device != "auto":
        return device
    try:
        return "cuda:0" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


# Alias demi kompatibilitas impor; implementasinya kini dipakai bersama teacher.
_disable_fusion = disable_fusion


def ensure_loss_hyp(nn_model, verbose: bool = False):
    """Pastikan `model.args` berupa namespace, bukan dict.

    Kriterion Ultralytics mengakses gain sebagai atribut (`self.hyp.box`).
    Saat model dilatih lewat Trainer, `model.args` dipasang sebagai
    IterableSimpleNamespace berisi gain tersebut. Saat dimuat dari checkpoint
    untuk INFERENSI -- persis yang kita lakukan -- `model.args` hanyalah dict
    `train_args` mentah dari file, sehingga:

        AttributeError: 'dict' object has no attribute 'box'

    Ketidakcocokan ini tak pernah terlihat di jalur inferensi karena loss
    deteksi memang tidak pernah dipanggil di sana.

    Nilai dari checkpoint dipertahankan bila ada; sisanya diisi default
    Ultralytics. `criterion` dibuang supaya dibangun ulang dengan hyp benar.
    """
    args = getattr(nn_model, "args", None)

    try:
        from ultralytics.utils import DEFAULT_CFG_DICT, IterableSimpleNamespace
        ns_cls, defaults = IterableSimpleNamespace, dict(DEFAULT_CFG_DICT)
    except Exception:
        import types as _types
        ns_cls, defaults = _types.SimpleNamespace, {}
    defaults.setdefault("box", 7.5)
    defaults.setdefault("cls", 0.5)
    defaults.setdefault("dfl", 1.5)

    if args is not None and not isinstance(args, dict) and hasattr(args, "box"):
        return args                                   # sudah benar

    merged = dict(defaults)
    if isinstance(args, dict):
        merged.update({k: v for k, v in args.items()
                       if not defaults or k in defaults})
    elif args is not None:
        merged.update({k: v for k, v in vars(args).items()
                       if not defaults or k in defaults})

    nn_model.args = ns_cls(**merged)
    nn_model.criterion = None                         # bangun ulang dengan hyp benar
    if verbose:
        print(f"[student] hyp loss dipulihkan: box={merged.get('box')} "
              f"cls={merged.get('cls')} dfl={merged.get('dfl')}")
    return nn_model.args


def describe_head(nn_model) -> dict:
    """Introspeksi modul Detect -- menentukan strategi distilasi yang dipakai."""
    try:
        head = nn_model.model[-1]
    except Exception:
        return {"type": "unknown"}
    branches = [n for n, _ in head.named_children()]
    nc = getattr(head, "nc", None)
    reg_max = getattr(head, "reg_max", None)
    info = {
        "type": type(head).__name__,
        "nc": nc,
        "reg_max": reg_max,
        "end2end": bool(getattr(head, "end2end", False)),
        "no": getattr(head, "no", None),
        "branches": branches,
        "one2many": any(b in ("cv2", "cv3") for b in branches),
        "one2one": any(b.startswith("one2one") for b in branches),
    }
    if nc is not None:
        rm = reg_max if isinstance(reg_max, int) and reg_max > 0 else 1
        info["expected_channels"] = 4 * rm + nc
    return info


class YOLO26Student:
    def __init__(self, cfg: StudentConfig, class_names: list[str], verbose: bool = True):
        self.cfg = cfg
        self.class_names = list(class_names)
        self.imgsz = cfg.imgsz
        self.device = _resolve_device(cfg.device)

        self.yolo = self._load()
        self.model = self.yolo.model
        self.model.to(self.device)

        # deepcopy DULU, baru patch -- deepcopy atas bound method itu berantakan.
        self.yolo_ema = copy.deepcopy(self.yolo)
        self.model_ema = self.yolo_ema.model.to(self.device)

        _disable_fusion(self.model)
        _disable_fusion(self.model_ema)

        for p in self.model_ema.parameters():
            p.requires_grad_(False)
        self.model_ema.eval()

        ensure_loss_hyp(self.model, verbose=verbose)
        self.head_info = describe_head(self.model)
        if verbose:
            h = self.head_info
            print(f"[student] head={h.get('type')} nc={h.get('nc')} "
                  f"reg_max={h.get('reg_max')} end2end={h.get('end2end')} "
                  f"cabang={h.get('branches')}")
            if h.get("end2end") and not h.get("one2many"):
                print("[student] head end-to-end NMS-free tanpa cabang one2many; "
                      "distilasi memakai jalur one2one.")

        self._verify_twin()

    # ------------------------------------------------------------------ #
    def _load(self):
        from ultralytics import YOLO

        weights = self.cfg.weights
        if not os.path.isfile(weights):
            msg = (f"[student] checkpoint '{weights}' tidak ditemukan. "
                   f"Jalankan train_base.py terlebih dahulu.")
            if self.cfg.strict_weights:
                raise FileNotFoundError(
                    msg + " (set student.strict_weights=False untuk memakai "
                          "fallback -- TIDAK disarankan: ruang kelas fallback "
                          "adalah COCO, bukan KITTI.)")
            print(msg + f" -> fallback '{self.cfg.fallback_weights}'.")
            weights = self.cfg.fallback_weights

        # `tolerant_unpickle` menyelamatkan checkpoint yang ditulis SEBELUM
        # perbaikan `save()`: berkas itu memuat rujukan ke `<lambda>` yang
        # kalau tidak akan melempar AttributeError saat dimuat.
        from core.torch_utils import tolerant_unpickle

        with tolerant_unpickle():
            yolo = YOLO(weights)
        nc = getattr(yolo.model, "nc", None)
        if nc is not None and int(nc) != len(self.class_names):
            print(f"[student] PERINGATAN: head punya {nc} kelas, "
                  f"class_names punya {len(self.class_names)}. "
                  f"Pemetaan class_id akan salah.")
        return yolo

    def _verify_twin(self) -> None:
        """Pastikan model latih dan model EMA punya topologi identik."""
        a = set(self.model.state_dict().keys())
        b = set(self.model_ema.state_dict().keys())
        if a != b:
            raise RuntimeError(
                f"[student] model latih dan EMA tidak sebangun "
                f"(hanya-latih={len(a - b)}, hanya-EMA={len(b - a)}). "
                f"Biasanya berarti salah satu telah difusikan Ultralytics; "
                f"periksa _disable_fusion.")

    # ------------------------------------------------------------------ #
    def predict(self, image: np.ndarray, conf: float | None = None,
                max_det: int | None = None, use_ema: bool | None = None) -> list[Detection]:
        """Inferensi. AMAN dipanggil pada model latih.

        Predictor Ultralytics memanggil `requires_grad_(False)` pada seluruh
        model yang dipakainya. Selama hanya model EMA yang dipakai memprediksi,
        efek samping ini tak terlihat. Begitu model LATIH ikut diprediksi
        (mis. evaluasi `--eval-raw`), seluruh parameter kehilangan gradiennya
        dan pembangunan optimizer berikutnya gagal dengan
        "Tidak ada parameter trainable" -- atau, lebih buruk, pelatihan
        berjalan terus tanpa satu pun bobot yang berubah.

        Flag `requires_grad` karena itu dipotret dan dipulihkan di sini.
        """
        conf = self.cfg.conf if conf is None else conf
        want_ema = self.cfg.use_ema_for_inference if use_ema is None else use_ema
        yolo = self.yolo_ema if want_ema else self.yolo

        net = yolo.model
        grad_flags = [p.requires_grad for p in net.parameters()]

        canvas, r, px, py = letterbox_square(image, self.imgsz)
        # `canvas` RGB (konvensi NGABUDI); predictor Ultralytics menganggap
        # numpy sebagai BGR dan membaliknya. Lihat core.fusion.to_predictor_input.
        canvas_in = to_predictor_input(canvas)
        try:
            res = yolo.predict(canvas_in, imgsz=self.imgsz, conf=conf,
                               max_det=max_det or self.cfg.eval_max_det,
                               device=self.device, verbose=False)[0]
        finally:
            for p, g in zip(net.parameters(), grad_flags):
                p.requires_grad_(g)

        if res.boxes is None or len(res.boxes) == 0:
            return []

        xyxy = res.boxes.xyxy.cpu().numpy().astype(np.float32)
        xyxy = boxes_from_canvas(xyxy, r, px, py, image.shape[:2])
        confs = res.boxes.conf.cpu().numpy()
        clss = res.boxes.cls.cpu().numpy().astype(int)

        out: list[Detection] = []
        for b, s, c in zip(xyxy, confs, clss):
            if not (0 <= c < len(self.class_names)):
                continue
            out.append(Detection(bbox=b, score=float(s), class_id=int(c),
                                 class_name=self.class_names[c], origin="student"))
        return out

    def predict_for_eval(self, image: np.ndarray,
                         use_ema: bool | None = None) -> list[Detection]:
        return self.predict(image, conf=self.cfg.eval_conf,
                            max_det=self.cfg.eval_max_det, use_ema=use_ema)

    # ------------------------------------------------------------------ #
    @torch.no_grad()
    def class_logit_bias(self, class_ids=None, use_ema: bool = False) -> dict:
        """Bias kanal kelas pada konvolusi terakhir cabang klasifikasi.

        Ini termometer paling langsung untuk skenario class-incremental.
        Kelas yang tidak pernah muncul saat pelatihan dasar berakhir dengan
        bias yang sangat negatif -- head-nya secara harfiah dimatikan. Selama
        bias itu masih di sekitar -9, tidak ada jumlah pseudo-label yang bisa
        membuat kelas tersebut melewati `eval_conf`.
        """
        model = self.model_ema if use_ema else self.model
        head = model.model[-1]
        ids = (list(range(len(self.class_names))) if class_ids is None
               else list(class_ids))
        out: dict[int, float] = {}
        for c in ids:
            vals = []
            for br in ("cv3", "one2one_cv3"):
                m = getattr(head, br, None)
                if m is None:
                    continue
                for lvl in m:
                    last = lvl[-1] if hasattr(lvl, "__getitem__") else lvl
                    b = getattr(last, "bias", None)
                    if b is not None and b.numel() == len(self.class_names):
                        vals.append(float(b[c]))
            if vals:
                out[c] = float(np.mean(vals))
        return out

    @torch.no_grad()
    def activate_classes(self, class_ids, sync_ema: bool = True) -> int:
        """Buka slot head untuk kelas yang BARU masuk kosakata.

        Mengapa ini perlu, dan mengapa ini bukan "curang":

        Pelatihan dasar `train_base.py --classes Car,Van` menyisakan enam slot
        kelas tanpa satu pun contoh positif. Loss YOLO memperlakukan setiap
        anchor sebagai background bagi kelas-kelas itu, sehingga bias-nya
        didorong ke sekitar -9 (p ~ 1e-4). Melatihnya kembali dari sana dengan
        SGD lr=2e-4 selama ~100 update online tidak akan pernah cukup: kelas
        tetap di bawah `eval_conf` dan mAP-nya tepat 0.0000 berapa pun
        banyaknya pseudo-label yang benar.

        Yang dilakukan di sini hanyalah mengembalikan bias ke PRIOR INISIALISASI
        Ultralytics (`Detect.bias_init`: log(5 / nc / (640/stride)^2)) -- nilai
        yang sama yang dipakai model mana pun sebelum melihat data. Tidak ada
        informasi label yang disuntikkan; yang disuntikkan adalah "kelas ini
        sekarang mungkin ada". Dalam kerangka SACPS ini adalah aksi
        Configuration yang wajar atas keputusan Cognition bahwa kosakata
        berubah.

        CATATAN PENTING. Fungsi ini hanya MENAIKKAN bias yang berada DI BAWAH
        prior; kelas yang sudah dikuasai tidak tersentuh. Kalau bias kelas baru
        pada checkpoint Anda ternyata sudah ~= prior, operasi ini nyaris tidak
        berpengaruh -- dan itu informasi yang berguna: berarti head tidak
        tertekan dan penyebab mAP 0.0000 ada di tempat lain (lihat --eval-raw).
        Baris log `[head] slot kelas baru dibuka (...: X -> Y)` menunjukkan
        persis seberapa jauh pergerakannya.

        Nonaktifkan lewat `--no-activate-classes` untuk ablasi.
        """
        import math

        head = self.model.model[-1]
        strides = getattr(head, "stride", None)
        nc = len(self.class_names)
        n = 0
        for br in ("cv3", "one2one_cv3"):
            m = getattr(head, br, None)
            if m is None:
                continue
            for i, lvl in enumerate(m):
                last = lvl[-1] if hasattr(lvl, "__getitem__") else lvl
                b = getattr(last, "bias", None)
                if b is None or b.numel() != nc:
                    continue
                s = float(strides[i]) if strides is not None else 8.0 * (2 ** i)
                # konstanta 640 mengikuti Ultralytics Detect.bias_init apa adanya
                prior = math.log(5.0 / nc / (640.0 / s) ** 2)
                for c in class_ids:
                    if 0 <= c < nc and float(b[c]) < prior:
                        b[c] = prior
                        n += 1
        if n and sync_ema:
            self.sync_ema_from_model()
        return n

    # ------------------------------------------------------------------ #
    def build_batch(self, samples, device, imgsz: int | None = None,
                    teacher_fn=None) -> dict:
        """Batch training; membawa `ignore_boxes` (koordinat kanvas) untuk KD.

        `teacher_fn` (opsional): fungsi citra->citra yang menghasilkan PASANGAN
        masukan untuk snapshot KD, mis. restorasi fotometrik. Hasilnya
        diletterbox dengan parameter yang SAMA PERSIS, jadi anchor kedua
        citra sejajar satu-satu dan L_KD membandingkan lokasi yang sama pada
        dua versi adegan yang sama. Restorasi tidak mengubah geometri, jadi
        kesejajarannya eksak, bukan perkiraan.
        """
        imgsz = imgsz or self.imgsz
        imgs, cls, boxes, bidx = [], [], [], []
        teacher_imgs: list[torch.Tensor] = []
        ignore_per_image: list[np.ndarray] = []

        for i, s in enumerate(samples):
            raw = (np.array([d.bbox for d in s.labels], np.float32).reshape(-1, 4)
                   if s.labels else np.zeros((0, 4), np.float32))
            canvas, r, px, py = letterbox_square(s.image, imgsz)
            cb = boxes_to_canvas(raw, r, px, py)

            imgs.append(torch.from_numpy(np.ascontiguousarray(canvas))
                        .permute(2, 0, 1).float() / 255.0)

            if teacher_fn is not None:
                t_canvas, _, _, _ = letterbox_square(teacher_fn(s.image), imgsz)
                teacher_imgs.append(
                    torch.from_numpy(np.ascontiguousarray(t_canvas))
                    .permute(2, 0, 1).float() / 255.0)

            for j, d in enumerate(s.labels):
                x1, y1, x2, y2 = cb[j]
                bw, bh = (x2 - x1) / imgsz, (y2 - y1) / imgsz
                if bw <= 0 or bh <= 0:
                    continue
                boxes.append([((x1 + x2) / 2) / imgsz, ((y1 + y2) / 2) / imgsz, bw, bh])
                cls.append(float(d.class_id))
                bidx.append(i)

            ign_raw = (np.array([d.bbox for d in getattr(s, "ignore", [])], np.float32)
                       .reshape(-1, 4) if getattr(s, "ignore", None) else
                       np.zeros((0, 4), np.float32))
            ignore_per_image.append(boxes_to_canvas(ign_raw, r, px, py))

        batch = {"img": torch.stack(imgs).to(device)}
        n = len(cls)
        batch["cls"] = (torch.tensor(cls, dtype=torch.float32, device=device).view(-1, 1)
                        if n else torch.zeros((0, 1), device=device))
        batch["bboxes"] = (torch.tensor(boxes, dtype=torch.float32, device=device)
                           if n else torch.zeros((0, 4), device=device))
        batch["batch_idx"] = (torch.tensor(bidx, dtype=torch.float32, device=device)
                              if n else torch.zeros((0,), device=device))
        batch["ignore_boxes"] = ignore_per_image
        batch["imgsz"] = imgsz
        if teacher_imgs:
            batch["img_teacher"] = torch.stack(teacher_imgs).to(device)
        return batch

    # ------------------------------------------------------------------ #
    def forward_raw(self, imgs: torch.Tensor, module=None):
        m = module if module is not None else self.model
        return m(imgs)

    def compute_loss(self, batch, preds=None):
        """Loss deteksi Ultralytics, DINORMALISASI terhadap ukuran batch.

        v1 memakai `loss.sum()` mentah; kriterion Ultralytics sudah mengalikan
        loss dengan batch size, sehingga magnitudo gradien ikut berubah-ubah
        mengikuti |R| + |B_t| (1 sampai 32).
        """
        bs = max(int(batch["img"].shape[0]), 1)
        if preds is not None:
            try:
                loss, items = self.model.loss(batch, preds)
            except Exception:
                # Sebagian head end-to-end menuntut bentuk preds tertentu;
                # forward ulang lebih mahal tapi selalu benar.
                loss, items = self.model.loss(batch)
        else:
            loss, items = self.model.loss(batch)
        return loss.sum() / bs, items

    def smoke_test_loss(self, device) -> dict:
        """Hitung satu loss sintetis untuk menyingkap masalah konfigurasi SEGERA.

        Tanpa ini, kesalahan seperti `model.args` berupa dict baru muncul saat
        update pertama terpicu -- belasan frame dan satu evaluasi baseline
        kemudian. Kegagalan sebaiknya terjadi di detik pertama.
        """
        import types as _types

        sample = _types.SimpleNamespace(
            image=np.full((375, 1242, 3), 114, np.uint8),
            labels=[Detection(np.array([400., 150., 560., 260.], np.float32),
                              0.9, 0, self.class_names[0])],
            ignore=[])
        was_training = self.model.training
        self.model.train()
        # Uji-asap tidak boleh mengubah statistik running BatchNorm: satu batch
        # sintetis berisi kotak abu-abu polos akan menggeser mean/var sebelum
        # frame pertama sempat diproses.
        for m in self.model.modules():
            if isinstance(m, torch.nn.BatchNorm2d):
                m.eval()
        try:
            batch = self.build_batch([sample], device)
            loss, items = self.compute_loss(batch)
            ok = bool(torch.isfinite(loss))
            info = {"ok": ok, "loss": float(loss.detach().cpu()),
                    "n_items": int(items.numel()) if torch.is_tensor(items) else None}
        finally:
            self.model.zero_grad(set_to_none=True)
            if not was_training:
                self.model.eval()
        return info

    def train_mode(self):
        self.model.train()

    def eval_mode(self):
        self.model.eval()

    # ------------------------------------------------------------------ #
    @torch.no_grad()
    def update_ema(self, decay: float) -> int:
        """EMA defensif: lewati kunci yang hilang atau tidak sebangun."""
        msd = self.model.state_dict()
        n = 0
        for k, v in self.model_ema.state_dict().items():
            src = msd.get(k)
            if src is None or src.shape != v.shape:
                continue
            if v.dtype.is_floating_point:
                v.mul_(decay).add_(src.detach().to(v.device), alpha=1.0 - decay)
            else:
                v.copy_(src)
            n += 1
        return n

    @torch.no_grad()
    def sync_ema_from_model(self) -> int:
        msd = self.model.state_dict()
        esd = self.model_ema.state_dict()
        n = 0
        for k, v in esd.items():
            src = msd.get(k)
            if src is None or src.shape != v.shape:
                continue
            v.copy_(src)
            n += 1
        missing = len(esd) - n
        if missing:
            print(f"[student] sync EMA: {missing} tensor dilewati "
                  f"(hilang / bentuk tidak cocok)")
        return n

    @torch.no_grad()
    def load_into_model(self, state: dict) -> int:
        """Muat state_dict ke model latih dengan aman (lewati yang tak cocok)."""
        msd = self.model.state_dict()
        n = 0
        for k, v in msd.items():
            src = state.get(k)
            if src is None or src.shape != v.shape:
                continue
            v.copy_(src.to(v.device))
            n += 1
        return n

    def save(self, path: str, ema: bool = True):
        """Simpan bobot. Patch fusi DILEPAS dulu, kalau tidak berkasnya rusak.

        `disable_fusion` memasang metode terikat pada instans; `torch.save`
        memickle-nya lewat nama, dan pemuatan berikutnya gagal dengan
        "'DetectionModel' object has no attribute '<lambda>'". Kegagalannya
        muncul saat MEMUAT, bukan saat menyimpan, jadi tanpa pelepasan ini
        berkasnya tampak sehat sampai dipakai.
        """
        from core.torch_utils import without_fusion_patch

        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        yolo = self.yolo_ema if ema else self.yolo
        with without_fusion_patch(yolo.model):
            yolo.save(path)
