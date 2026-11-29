"""Teacher open-vocabulary (YOLO-World) dengan inferensi multi-view.

Perbaikan vs v1:
  * `predict_multiview` menjalankan beberapa view (asli, horizontal-flip,
    multi-skala) lalu menggabungkan dengan WBF. Kotak yang disetujui banyak
    view mendapat `votes` tinggi -- sinyal keandalan yang dipakai filter.
  * Pemetaan prompt -> class_id student dilakukan lewat tabel eksplisit,
    sehingga satu kelas boleh punya banyak frasa prompt.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch

from config.config_base import VLODConfig
from core.torch_utils import disable_fusion


@dataclass
class Proposal:
    boxes: np.ndarray                     # (N,4) xyxy, koordinat gambar asli
    scores: np.ndarray                    # (N,)
    class_ids: np.ndarray                 # (N,) indeks PROMPT (bukan kelas student)
    votes: np.ndarray = field(default_factory=lambda: np.zeros((0,), np.int64))
    n_views: int = 1


def _resolve_device(device: str) -> str:
    if device != "auto":
        return device
    try:
        return "cuda:0" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


class VLODTeacher:
    def __init__(self, cfg: VLODConfig):
        self.cfg = cfg
        self.device = _resolve_device(cfg.device)
        self.prompts = list(cfg.prompts)
        self.model = self._load()

    # ------------------------------------------------------------------ #
    def _load(self):
        try:
            from ultralytics import YOLOWorld
        except ImportError:  # tata letak vendored pada repo asli
            from shared_data.ultralytics.ultralytics import YOLOWorld
        model = YOLOWorld(self.cfg.weights)
        model.set_classes(self.prompts)
        # WAJIB sebelum predict() pertama. Fusi mengganti modul BatchNorm,
        # membuat parameter yang dipegang optimizer VLOD-TTA menjadi yatim dan
        # adaptasi teacher berhenti bekerja tanpa satu pun pesan error.
        disable_fusion(model.model)
        return model

    def _sync_text_device(self) -> None:
        """Samakan atribut `.device` encoder teks CLIP dengan device bobotnya.

        `clip_model` adalah submodul WorldModel, jadi ikut berpindah saat model
        dipindah ke GPU -- tetapi atribut `.device` pada pembungkus TextModel
        tetap 'cpu'. `tokenize()` memakai atribut itu, sehingga token dibuat di
        cpu sementara token_embedding sudah di cuda:

            RuntimeError: Expected all tensors to be on the same device

        Tidak terlihat saat pemanggilan pertama karena model masih di cpu; baru
        muncul pada set_classes berikutnya, yaitu di batas task.
        """
        clip = getattr(self.model.model, "clip_model", None)
        if clip is None:
            return
        try:
            dev = next(clip.parameters()).device
        except (StopIteration, AttributeError):
            return
        if getattr(clip, "device", None) != dev:
            try:
                clip.device = dev
            except Exception:
                pass

    def set_prompts(self, prompts: list[str]) -> None:
        self.prompts = list(prompts)
        self._sync_text_device()
        try:
            self.model.set_classes(self.prompts)
        except RuntimeError as e:
            if "same device" not in str(e).lower():
                raise
            # Cadangan: encode di CPU lalu kembalikan ke device semula.
            net = self.model.model
            net.to("cpu")
            self._sync_text_device()
            self.model.set_classes(self.prompts)
            net.to(self.device)
            # `txt_feats` adalah atribut tensor biasa, bukan buffer terdaftar,
            # sehingga .to() pada modul TIDAK memindahkannya.
            tf = getattr(net, "txt_feats", None)
            if torch.is_tensor(tf):
                net.txt_feats = tf.to(self.device)
            print("[vlod] set_classes dialihkan lewat CPU (device encoder teks)")

    # ------------------------------------------------------------------ #
    def _predict_once(self, image: np.ndarray):
        # `image` RGB; predictor Ultralytics menganggap numpy sebagai BGR.
        # Tanpa konversi ini, jalur DETEKSI teacher menerima kanal tertukar
        # sementara `forward_logits` (jalur gradien TTA) menerima RGB yang
        # benar -- teacher tidak konsisten dengan dirinya sendiri.
        from core.fusion import to_predictor_input

        res = self.model.predict(to_predictor_input(image), imgsz=self.cfg.imgsz,
                                 conf=self.cfg.conf,
                                 iou=self.cfg.iou, max_det=self.cfg.max_det,
                                 device=self.device, verbose=False)[0]
        if res.boxes is None or len(res.boxes) == 0:
            return (np.zeros((0, 4), np.float32), np.zeros((0,), np.float32),
                    np.zeros((0,), np.int64))
        return (res.boxes.xyxy.cpu().numpy().astype(np.float32),
                res.boxes.conf.cpu().numpy().astype(np.float32),
                res.boxes.cls.cpu().numpy().astype(np.int64))

    def predict(self, image: np.ndarray) -> Proposal:
        b, s, c = self._predict_once(image)
        return Proposal(boxes=b, scores=s, class_ids=c,
                        votes=np.ones(len(b), np.int64), n_views=1)

    def predict_multiview(self, image: np.ndarray) -> Proposal:
        """Inferensi beberapa view + Weighted Box Fusion."""
        import cv2

        from core.fusion import weighted_box_fusion

        h, w = image.shape[:2]
        all_b, all_s, all_c = [], [], []
        n_views = 0

        scales = tuple(self.cfg.views_scales) or (1.0,)
        for sc in scales:
            if abs(sc - 1.0) < 1e-3:
                view = image
            else:
                view = cv2.resize(image, (max(1, int(w * sc)), max(1, int(h * sc))),
                                  interpolation=cv2.INTER_LINEAR)

            variants = [("id", view)]
            if self.cfg.views_hflip:
                variants.append(("flip", view[:, ::-1].copy()))

            for kind, img in variants:
                b, s, c = self._predict_once(img)
                n_views += 1
                if len(b) == 0:
                    continue
                if kind == "flip":
                    vw = img.shape[1]
                    b = b.copy()
                    x1 = vw - b[:, 2]
                    x2 = vw - b[:, 0]
                    b[:, 0], b[:, 2] = x1, x2
                if abs(sc - 1.0) > 1e-3:
                    b = b / sc                       # kembalikan ke skala asli
                b[:, [0, 2]] = np.clip(b[:, [0, 2]], 0, w - 1)
                b[:, [1, 3]] = np.clip(b[:, [1, 3]], 0, h - 1)
                all_b.append(b)
                all_s.append(s)
                all_c.append(c)

        if not all_b:
            return Proposal(boxes=np.zeros((0, 4), np.float32),
                            scores=np.zeros((0,), np.float32),
                            class_ids=np.zeros((0,), np.int64),
                            votes=np.zeros((0,), np.int64),
                            n_views=max(n_views, 1))

        fb, fs, fc, fv = weighted_box_fusion(
            np.concatenate(all_b), np.concatenate(all_s), np.concatenate(all_c),
            iou_thresh=0.55, n_views=max(n_views, 1),
            vote_damping=getattr(self.cfg, "wbf_vote_damping", 0.0))
        return Proposal(boxes=fb, scores=fs, class_ids=fc, votes=fv,
                        n_views=max(n_views, 1))

    # ------------------------------------------------------------------ #
    def forward_logits(self, image: np.ndarray):
        """Keluaran mentah head (untuk loss entropi TTA)."""
        try:
            from ultralytics.data.augment import LetterBox
        except ImportError:
            from shared_data.ultralytics.ultralytics.data.augment import LetterBox

        lb = LetterBox((self.cfg.imgsz, self.cfg.imgsz), auto=False)
        img = lb(image=image)
        t = torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1).float().div(255.0)
        t = t.unsqueeze(0).to(self.device)

        raw = self.model.model(t)
        pred = raw[0] if isinstance(raw, (tuple, list)) else raw
        pred = pred.squeeze(0)
        boxes_xywh = pred[:4].transpose(0, 1)
        class_logits = pred[4:].transpose(0, 1)

        cx, cy, w, h = boxes_xywh.unbind(dim=1)
        boxes = torch.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], dim=1)
        return boxes, class_logits
