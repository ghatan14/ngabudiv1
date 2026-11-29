"""Pseudo-reference: label acuan dari detektor besar yang INDEPENDEN.

MENGAPA MODUL INI ADA
---------------------
Video mentah tidak punya label, jadi "akurasi naik" tidak bisa diukur secara
langsung. Jalan keluarnya adalah label acuan dari model yang jauh lebih kuat.
Itu hanya sah bila dua syarat dipenuhi, dan modul ini dirancang untuk keduanya:

  (1) INDEPENDEN dari teacher adaptasi. Teacher NGABUDI adalah YOLO-World:
      open-vocabulary, dikondisikan embedding teks CLIP. Reference di sini
      adalah detektor kosakata-tetap terlatih COCO. Sumber pelatihan, ruang
      kelas, dan mekanisme klasifikasinya berbeda, sehingga galat keduanya
      tidak berkorelasi. Kalau reference-nya juga YOLO-World, pengukurannya
      melingkar: kita hanya mengukur seberapa mirip student dengan gurunya.

  (2) RELIABILITASNYA TERUKUR, bukan diasumsikan. `tools/calibrate_reference.py`
      menjalankan FUNGSI YANG SAMA PERSIS di KITTI val, tempat GT sungguhan
      ada, lalu melaporkan AP per kelas. Angka itu masuk ke paper sebagai
      batas kepercayaan pengukuran video. Tanpa langkah kalibrasi ini,
      pseudo-reference hanyalah asumsi tak teruji.

BATAS YANG HARUS DINYATAKAN DI PAPER
------------------------------------
Pengukuran terhadap pseudo-reference bersifat MENJENUH di reference: bila
student menjadi lebih baik daripada reference pada suatu kasus, kita tidak bisa
melihatnya. Karena itu klaim yang tepat adalah "kesesuaian dengan detektor
acuan yang reliabilitasnya X pada KITTI", bukan "mAP absolut".

PEMETAAN KELAS COCO -> KITTI
---------------------------
Hanya kelas yang punya padanan bersih yang dipakai:

    car        -> Car
    truck,bus  -> Truck
    train      -> Tram
    person     -> Pedestrian   (kecuali menunggangi sepeda/motor, lihat bawah)
    bicycle    -> Cyclist      (digabung dengan pengendaranya)

    Van, Person_sitting, Misc  -> TIDAK PERNAH direferensikan.
        COCO tidak membedakan van dari mobil, maupun orang duduk dari
        orang berdiri. Mereferensikannya berarti mengarang label; kelas-kelas
        ini dikeluarkan dari evaluasi dan itu dinyatakan terbuka.

ATURAN CYCLIST. Kotak `Cyclist` KITTI mencakup orang DAN sepedanya. Jadi tiap
deteksi bicycle/motorcycle dicari pengendaranya di antara deteksi person yang
bertumpang tindih; keduanya digabung menjadi satu kotak Cyclist, dan person itu
dikeluarkan dari daftar Pedestrian.
"""

from __future__ import annotations

import os

import numpy as np

from core.fusion import weighted_box_fusion
from core.geometry import iou_matrix_np
from core.types import Detection

# id kelas COCO -> nama kelas KITTI
COCO_TO_KITTI = {
    2: "Car",
    7: "Truck",
    5: "Truck",          # bus: KITTI tidak punya kelas bus
    6: "Tram",           # train
    0: "Pedestrian",
    1: "Cyclist",        # bicycle  (digabung dgn pengendara)
    3: "Cyclist",        # motorcycle
}

# Kelas yang TIDAK bisa direferensikan secara jujur dari COCO.
UNREFERENCEABLE = ("Van", "Person_sitting", "Misc")

RIDEABLE_COCO = (1, 3)
PERSON_COCO = 0


def referenceable_class_ids(class_names) -> list[int]:
    return [i for i, c in enumerate(class_names)
            if c not in UNREFERENCEABLE and c in set(COCO_TO_KITTI.values())]


class ReferenceDetector:
    """Detektor acuan kosakata-tetap (COCO) dengan multi-view TTA + WBF."""

    def __init__(self, weights: str = "yolov8x.pt", imgsz: int = 960,
                 conf: float = 0.35, iou: float = 0.6, device: str = "auto",
                 tta: bool = True, class_names=None, verbose: bool = True):
        import torch
        from ultralytics import YOLO

        if "world" in os.path.basename(weights).lower():
            raise ValueError(
                f"'{weights}' adalah model YOLO-World -- itu detektor yang SAMA "
                f"dengan teacher adaptasi NGABUDI. Memakainya sebagai reference "
                f"membuat pengukuran melingkar. Pilih detektor kosakata-tetap "
                f"(mis. yolov8x.pt / yolo11x.pt / rtdetr-l.pt).")

        self.device = device if device != "auto" else (
            "cuda:0" if torch.cuda.is_available() else "cpu")
        self.model = YOLO(weights)
        self.imgsz, self.conf, self.iou, self.tta = imgsz, conf, iou, tta
        self.class_names = list(class_names)
        self.idx = {c: i for i, c in enumerate(self.class_names)}
        if verbose:
            print(f"[ref] {weights} imgsz={imgsz} conf={conf} tta={tta} "
                  f"device={self.device}")
            print(f"[ref] kelas yang direferensikan: "
                  f"{[self.class_names[c] for c in referenceable_class_ids(self.class_names)]}")
            print(f"[ref] TIDAK direferensikan (tak ada padanan COCO): "
                  f"{[c for c in UNREFERENCEABLE if c in self.idx]}")

    # ------------------------------------------------------------------ #
    def _raw(self, img):
        res = self.model.predict(img, imgsz=self.imgsz, conf=self.conf,
                                 iou=self.iou, device=self.device,
                                 verbose=False, max_det=300)[0]
        if res.boxes is None or len(res.boxes) == 0:
            return (np.zeros((0, 4), np.float32), np.zeros((0,), np.float32),
                    np.zeros((0,), np.int64))
        return (res.boxes.xyxy.cpu().numpy().astype(np.float32),
                res.boxes.conf.cpu().numpy().astype(np.float32),
                res.boxes.cls.cpu().numpy().astype(np.int64))

    def _multiview(self, img):
        import cv2

        h, w = img.shape[:2]
        views = [("id", img)]
        if self.tta:
            views.append(("flip", img[:, ::-1].copy()))
            big = cv2.resize(img, (int(w * 1.25), int(h * 1.25)),
                             interpolation=cv2.INTER_LINEAR)
            views.append(("s125", big))
        B, S, C = [], [], []
        for kind, v in views:
            b, s, c = self._raw(v)
            if len(b) == 0:
                continue
            if kind == "flip":
                vw = v.shape[1]
                b = b.copy()
                b[:, 0], b[:, 2] = vw - b[:, 2], vw - b[:, 0]
            elif kind == "s125":
                b = b / 1.25
            b[:, [0, 2]] = np.clip(b[:, [0, 2]], 0, w - 1)
            b[:, [1, 3]] = np.clip(b[:, [1, 3]], 0, h - 1)
            B.append(b); S.append(s); C.append(c)
        if not B:
            return (np.zeros((0, 4), np.float32), np.zeros((0,), np.float32),
                    np.zeros((0,), np.int64), np.zeros((0,), np.int64), len(views))
        fb, fs, fc, fv = weighted_box_fusion(
            np.concatenate(B), np.concatenate(S), np.concatenate(C),
            iou_thresh=0.6, n_views=len(views), vote_damping=0.0)
        return fb, fs, fc, fv, len(views)

    # ------------------------------------------------------------------ #
    def __call__(self, img, min_votes: int = 1) -> list[Detection]:
        """Label acuan untuk satu gambar, dalam ruang kelas KITTI."""
        b, s, c, v, n_views = self._multiview(img)
        if len(b) == 0:
            return []

        keep = v >= max(1, min_votes)
        b, s, c, v = b[keep], s[keep], c[keep], v[keep]
        if len(b) == 0:
            return []

        # --- gabungkan pengendara + kendaraan roda dua menjadi Cyclist ---
        ride = np.where(np.isin(c, RIDEABLE_COCO))[0]
        pers = np.where(c == PERSON_COCO)[0]
        used_person: set[int] = set()
        cyclists: list[tuple[np.ndarray, float]] = []
        if len(ride) and len(pers):
            iou = iou_matrix_np(b[ride], b[pers])
            for k, ri in enumerate(ride):
                order = np.argsort(-iou[k])
                for oj in order:
                    if iou[k, oj] < 0.05 or int(pers[oj]) in used_person:
                        continue
                    pj = int(pers[oj])
                    union = np.array([min(b[ri, 0], b[pj, 0]), min(b[ri, 1], b[pj, 1]),
                                      max(b[ri, 2], b[pj, 2]), max(b[ri, 3], b[pj, 3])],
                                     np.float32)
                    cyclists.append((union, float(max(s[ri], s[pj]))))
                    used_person.add(pj)
                    break

        out: list[Detection] = []
        for i in range(len(b)):
            if i in used_person:
                continue                       # sudah jadi bagian Cyclist
            if int(c[i]) in RIDEABLE_COCO:
                continue                       # ditangani di blok cyclist
            name = COCO_TO_KITTI.get(int(c[i]))
            if name is None or name not in self.idx:
                continue
            out.append(Detection(bbox=b[i].astype(np.float32), score=float(s[i]),
                                 class_id=self.idx[name], class_name=name,
                                 origin="reference", votes=int(v[i])))
        if "Cyclist" in self.idx:
            for box, sc in cyclists:
                out.append(Detection(bbox=box, score=sc,
                                     class_id=self.idx["Cyclist"],
                                     class_name="Cyclist", origin="reference"))
        # kendaraan roda dua tanpa pengendara: abaikan (KITTI tidak punya kelasnya)
        return out


def to_kitti_lines(dets: list[Detection]) -> list[str]:
    """Tulis dalam format label KITTI supaya bisa dibaca parse_kitti_label."""
    lines = []
    for d in dets:
        x1, y1, x2, y2 = [float(v) for v in d.bbox]
        lines.append(f"{d.class_name} 0.00 0 0.0 "
                     f"{x1:.2f} {y1:.2f} {x2:.2f} {y2:.2f} 0 0 0 0 0 0 0")
    return lines
