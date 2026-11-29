from __future__ import annotations
import glob
import os
import time
from typing import Iterator
import numpy as np
from config.config_base import StreamConfig
from core.types import Frame
import cv2

_IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

class UnlabeledFrameStream:
    def __init__(self, cfg: StreamConfig):
        self.cfg = cfg
        self._kind, self._handle = self._resolve_source(cfg.source)
    
    def _resolve_source(self, source: str):
        if isinstance(source, str) and source.isdigit():
            return "camera", int(source)
        if os.path.isdir(source):
            files = []
            for ext in _IMG_EXT:
                files.extend(glob.glob(os.path.join(source, f"*{ext}")))
                files.extend(glob.glob(os.path.join(source, f"*{ext.upper()}")))
            files = sorted(set(files))
            return "folder", files
        if os.path.isfile(source):
            return "video", source
        raise FileNotFoundError(f"Sumber stream tidak ditemukan: {source}")
    
    def _maybe_resize(self, img: np.ndarray) -> np.ndarray:
        if self.cfg.resize_to is None:
            return img
        w, h = self.cfg.resize_to
        return cv2.resize(img, (w, h))
    
    def _throttle(self, last_t: float) -> float:
        if self.cfg.fps_limit and self.cfg.fps_limit > 0:
            min_dt = 1.0 / self.cfg.fps_limit
            dt = time.time() - last_t
            if dt < min_dt:
                time.sleep(min_dt - dt)
        return time.time()
    
    def __iter__(self) -> Iterator[Frame]:
        if self._kind == "folder":
            yield from self._iter_folder()
        else:
            yield from self._iter_cv2()
    
    def _iter_folder(self) -> Iterator[Frame]:
        fid = 0
        last_t = time.time()
        while True:
            for path in self._handle:
                bgr = cv2.imread(path)
                if bgr is None:
                    continue
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                rgb = self._maybe_resize(rgb)
                yield Frame(image=rgb, frame_id=fid, source=path)
                fid += 1
                last_t = self._throttle(last_t)
            if not self.cfg.loop:
                break
    
    def _iter_cv2(self) -> Iterator[Frame]:
        fid = 0
        last_t = time.time()
        while True:
            cap = cv2.VideoCapture(self._handle)
            if not cap.isOpened():
                raise RuntimeError(f"TIdak bisa membuka: {self._handle}")
            while True:
                ok, bgr = cap.read()
                if not ok:
                    break
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                rgb = self._maybe_resize(rgb)
                yield Frame(image=rgb, frame_id=fid, source=str(self._handle))
                fid += 1
                last_t = self._throttle(last_t)
            cap.release()
            if not (self.cfg.loop and self._kind == "video"):
                break