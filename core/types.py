"""Tipe data inti NGABUDI v2.

Perubahan kunci: `PseudoLabelSet` kini membawa TIGA kategori wilayah --
positif, ignore, dan (implisit) background. Region IGNORE adalah alasan utama
model v1 gagal: tanpa mekanisme ini, setiap objek yang teacher lewatkan
diperlakukan sebagai background oleh loss YOLO dan kelas tersebut terhapus.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Optional

import numpy as np


@dataclass
class Frame:
    image: np.ndarray                 # HxWx3, RGB, uint8
    frame_id: int
    source: str = "stream"
    timestamp: float = field(default_factory=time.time)

    @property
    def height(self) -> int:
        return int(self.image.shape[0])

    @property
    def width(self) -> int:
        return int(self.image.shape[1])


@dataclass
class Detection:
    bbox: np.ndarray                  # xyxy, koordinat piksel gambar asli
    score: float
    class_id: int
    class_name: str
    distance: Optional[float] = None
    # Asal label: "teacher" | "student" | "both" | "gt" | "track"
    origin: str = "teacher"
    # Berapa view TTA yang menyetujui kotak ini (indikator keandalan)
    votes: int = 1

    def area(self) -> float:
        x1, y1, x2, y2 = self.bbox
        return float(max(0.0, x2 - x1) * max(0.0, y2 - y1))

    def copy_scaled(self, sx: float, sy: float) -> "Detection":
        b = np.array([self.bbox[0] * sx, self.bbox[1] * sy,
                      self.bbox[2] * sx, self.bbox[3] * sy], np.float32)
        return Detection(bbox=b, score=self.score, class_id=self.class_id,
                         class_name=self.class_name, distance=self.distance,
                         origin=self.origin, votes=self.votes)


@dataclass
class PseudoLabelSet:
    frame_id: int
    image: np.ndarray
    detections: list[Detection] = field(default_factory=list)
    # Wilayah tak-pasti: BUKAN objek positif, tapi juga BUKAN background.
    # Loss di wilayah ini diredam / diganti distilasi dari bobot lama.
    ignore_regions: list[Detection] = field(default_factory=list)
    quality: float = 1.0              # 0..1, hasil gerbang kualitas frame
    accepted: bool = True             # False = frame ditolak, jangan dilatih
    context: dict = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.detections)

    @property
    def class_ids(self) -> set[int]:
        return {d.class_id for d in self.detections}

    def to_yolo_lines(self, class_remap: Optional[dict[int, int]] = None) -> list[str]:
        h, w = self.image.shape[:2]
        lines: list[str] = []
        for d in self.detections:
            x1, y1, x2, y2 = d.bbox
            cx = ((x1 + x2) / 2.0) / w
            cy = ((y1 + y2) / 2.0) / h
            bw = (x2 - x1) / w
            bh = (y2 - y1) / h
            cid = class_remap.get(d.class_id, d.class_id) if class_remap else d.class_id
            lines.append(f"{cid} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
        return lines
