"""Bilah progres yang aman dipakai di mana pun.

Alasan modul ini ada: run adaptasi berjalan puluhan menit dan sebelumnya
TIDAK MENCETAK APA PUN di antara titik pemeriksaan. Dari luar, "sedang
mengevaluasi 1496 gambar" dan "menggantung" terlihat persis sama. Log yang
hanya menampilkan hasil membuat satu-satunya cara memantau adalah menunggu.

`pbar()` memakai tqdm bila tersedia (Ultralytics selalu membawanya) dan
merosot ke pencetak sederhana bila tidak -- jadi ia tidak pernah menjadi
dependensi yang bisa mematikan run.
"""

from __future__ import annotations

import sys
import time


class _Fallback:
    """Pengganti tqdm: satu baris yang ditimpa ulang, tanpa dependensi."""

    def __init__(self, iterable=None, total=None, desc="", leave=True,
                 unit="it", **_):
        self.it = iterable
        self.total = total if total is not None else (
            len(iterable) if hasattr(iterable, "__len__") else None)
        self.desc = desc
        self.leave = leave
        self.unit = unit
        self.n = 0
        self._t0 = time.time()
        self._postfix = ""
        self._last = 0.0

    def _draw(self, force=False):
        now = time.time()
        if not force and now - self._last < 0.2:
            return
        self._last = now
        el = now - self._t0
        rate = self.n / el if el > 0 else 0.0
        if self.total:
            pct = 100.0 * self.n / self.total
            eta = (self.total - self.n) / rate if rate > 0 else 0.0
            msg = (f"\r{self.desc} {pct:5.1f}% {self.n}/{self.total} "
                   f"[{el:.0f}s<{eta:.0f}s, {rate:.1f}{self.unit}/s] {self._postfix}")
        else:
            msg = (f"\r{self.desc} {self.n} [{el:.0f}s, "
                   f"{rate:.1f}{self.unit}/s] {self._postfix}")
        sys.stdout.write(msg[:200])
        sys.stdout.flush()

    def __iter__(self):
        for x in (self.it or []):
            yield x
            self.n += 1
            self._draw()
        self.close()

    def update(self, k=1):
        self.n += k
        self._draw()

    def set_postfix_str(self, s):
        self._postfix = s
        self._draw()

    set_description = set_postfix_str

    def close(self):
        self._draw(force=True)
        sys.stdout.write("\n" if self.leave else "\r" + " " * 120 + "\r")
        sys.stdout.flush()

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()


def pbar(iterable=None, total=None, desc="", leave=True, unit="it", **kw):
    """tqdm bila ada, kalau tidak pengganti sederhana. Tidak pernah melempar."""
    try:
        from tqdm.auto import tqdm
        return tqdm(iterable, total=total, desc=desc, leave=leave, unit=unit,
                    dynamic_ncols=True, **kw)
    except Exception:
        return _Fallback(iterable, total=total, desc=desc, leave=leave,
                         unit=unit)
