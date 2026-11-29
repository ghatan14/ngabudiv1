from __future__ import annotations

from dataclasses import dataclass

from config.config_base import OperationalConfig
from core.types import Detection, Frame


@dataclass
class Alert:
    level: str          # "INFO" | "WARNING" | "DANGER"
    message: str
    detection: Detection


class OperationalOutput:
    def __init__(self, cfg: OperationalConfig):
        self.cfg = cfg
        self._vulnerable = set(cfg.vulnerable_classes)

    # ------------------------------------------------------------------ #
    def _in_ego_band(self, det: Detection, frame_w: int) -> bool:
        cx = (det.bbox[0] + det.bbox[2]) / 2.0 / frame_w
        lo, hi = self.cfg.ego_x_band
        return lo <= cx <= hi

    def _height_frac(self, det: Detection, frame_h: int) -> float:
        return (det.bbox[3] - det.bbox[1]) / max(1, frame_h)

    # ------------------------------------------------------------------ #
    def process(self, frame: Frame, detections: list[Detection]) -> list[Alert]:
        alerts: list[Alert] = []
        for d in detections:
            if d.class_name not in self._vulnerable:
                continue
            in_lane = self._in_ego_band(d, frame.width)
            hf = self._height_frac(d, frame.height)

            level = None
            if hf >= self.cfg.danger_height_frac and in_lane:
                level = "DANGER"
            elif hf >= self.cfg.warn_height_frac:
                level = "WARNING"

            if level:
                dist = f"{d.distance:.1f} m" if d.distance is not None else f"~{hf:.0%} tinggi"
                lane = "jalur ego" if in_lane else "tepi"
                alerts.append(Alert(
                    level=level,
                    message=f"{level}: {d.class_name} dekat ({dist}, {lane})",
                    detection=d,
                ))

        if self.cfg.speak and alerts:
            self._speak(alerts[0].message)   # hook Image->Text->Voice (opsional)
        return alerts

    def _speak(self, text: str):
        print(f"[TTS] {text}")