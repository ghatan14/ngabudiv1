"""AdaER: memori replay (E-BRS untuk update, C-CMR untuk recall).

Setia pada Li, Tang & Li (2023), dengan tiga penyesuaian yang diperlukan agar
bekerja pada deteksi objek berlabel-semu, bukan klasifikasi berlabel-benar:

  (a) R_c -- buffer CLASS-BALANCED sebagai komponen ketiga di samping R_e dan
      R_t. Pada paper aslinya, keseimbangan kelas ditangani sepenuhnya di sisi
      E-BRS karena setiap sampel punya tepat satu label. Pada deteksi, satu
      gambar memuat banyak objek dari banyak kelas, sehingga E-BRS saja tidak
      menjamin kelas langka pernah ter-replay. R_c menarik langsung sampel yang
      memuat kelas paling miskin di buffer. Tanpa ini, Pedestrian/Van/Truck
      tidak pernah muncul di batch dan tetap luruh.

  (b) SEEDING dengan ground truth. Buffer awal diisi eksemplar berlabel benar
      dari task pertama sehingga replay punya jangkar yang tidak terkontaminasi
      derau pseudo-label. Sampel seed dilindungi dari eviction.

  (c) Region IGNORE ikut disimpan bersama sampel, karena loss saat replay harus
      memakai perlakuan tak-pasti yang sama seperti saat sampel itu direkam.

Selain itu, `task_id` kini benar-benar berkorespondensi dengan task semantik.
Di v1, `new_task_on_drift=True` menaikkannya setiap drift (log Anda: 5, 11, 16
untuk 3 task nyata), sehingga pengelompokan task pada R_t bekerja di atas ID
semu dan mekanisme task-conflict C-CMR tidak bermakna.
"""

from __future__ import annotations

import random
from collections import Counter
from dataclasses import dataclass, field

import numpy as np

from config.config_base import AdaERConfig
from core.types import Detection, PseudoLabelSet


@dataclass
class MemorySample:
    image: np.ndarray                   # HxWx3 RGB uint8
    labels: list[Detection]             # label positif
    task_id: int
    ignore: list[Detection] = field(default_factory=list)
    importance: float = 0.0
    classes: tuple[int, ...] = field(default_factory=tuple)
    quality: float = 1.0
    seeded: bool = False                # True = eksemplar GT, jangan dibuang

    @staticmethod
    def _resize(img, labels, ignore, max_side: int | None):
        if not max_side:
            return img, labels, ignore
        import cv2
        h, w = img.shape[:2]
        if max(h, w) <= max_side:
            return img, labels, ignore
        r = max_side / max(h, w)
        nw, nh = max(1, int(round(w * r))), max(1, int(round(h * r)))
        img2 = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
        sx, sy = nw / w, nh / h
        return (img2,
                [d.copy_scaled(sx, sy) for d in labels],
                [d.copy_scaled(sx, sy) for d in ignore])

    @staticmethod
    def from_pseudo_labels(pls: PseudoLabelSet, task_id: int,
                           max_side: int | None = None) -> "MemorySample":
        img, labels, ign = MemorySample._resize(
            pls.image, pls.detections, pls.ignore_regions, max_side)
        return MemorySample(image=np.ascontiguousarray(img), labels=labels,
                            ignore=ign, task_id=task_id,
                            classes=tuple(sorted({d.class_id for d in labels})),
                            quality=pls.quality)

    @staticmethod
    def from_ground_truth(image: np.ndarray, dets: list[Detection], task_id: int,
                          max_side: int | None = None) -> "MemorySample":
        img, labels, _ = MemorySample._resize(image, dets, [], max_side)
        return MemorySample(image=np.ascontiguousarray(img), labels=labels,
                            ignore=[], task_id=task_id,
                            classes=tuple(sorted({d.class_id for d in labels})),
                            quality=1.0, seeded=True)


class AdaERBuffer:
    def __init__(self, cfg: AdaERConfig, num_classes: int):
        self.cfg = cfg
        self.num_classes = num_classes
        self.capacity = cfg.capacity
        self.samples: list[MemorySample] = []
        self.seen: int = 0
        self.class_counts = np.zeros(num_classes, dtype=np.int64)
        self.rng = random.Random(cfg.seed)

    def __len__(self) -> int:
        return len(self.samples)

    # ------------------------------------------------------------------ #
    def _obj_counts(self, s: MemorySample) -> Counter:
        return Counter(d.class_id for d in s.labels)

    def _add(self, s: MemorySample):
        self.samples.append(s)
        for cid, n in self._obj_counts(s).items():
            if 0 <= cid < self.num_classes:
                self.class_counts[cid] += n

    def _remove(self, idx: int):
        for cid, n in self._obj_counts(self.samples[idx]).items():
            if 0 <= cid < self.num_classes:
                self.class_counts[cid] -= n
        self.samples.pop(idx)

    # ------------------------------------------------------------------ #
    # E-BRS: tahap UPDATE (Algorithm 2)
    # ------------------------------------------------------------------ #
    def update(self, sample: MemorySample) -> None:
        if len(sample.labels) < self.cfg.min_labels_to_store:
            return
        self.seen += 1
        if len(self.samples) < self.capacity:
            self._add(sample)
            return

        j = self.rng.randint(0, self.seen - 1)
        if j < self.capacity:
            evict = self._ebrs_evict_index()
            if evict is None:
                return
            self._remove(evict)
            self._add(sample)

    def _evictable(self) -> list[int]:
        if self.cfg.protect_seeded:
            idx = [i for i, s in enumerate(self.samples) if not s.seeded]
            return idx if idx else list(range(len(self.samples)))
        return list(range(len(self.samples)))

    def _ebrs_evict_index(self) -> int | None:
        pool = self._evictable()
        if not pool:
            return None
        if self.class_counts.sum() == 0:
            return min(pool, key=lambda i: self.samples[i].importance)
        # Buang sampel dari kelas TERBANYAK -> entropi kelas naik.
        y_tilde = int(np.argmax(self.class_counts))
        cand = [i for i in pool if y_tilde in self.samples[i].classes]
        if not cand:
            cand = pool
        # Di antara kandidat, buang yang paling tidak informatif.
        return min(cand, key=lambda i: (self.samples[i].importance,
                                        self.samples[i].quality))

    # ------------------------------------------------------------------ #
    # C-CMR: tahap REPLAY (Algorithm 1) + R_c
    # ------------------------------------------------------------------ #
    @staticmethod
    def interference_from_losses(loss_before, loss_after) -> np.ndarray:
        return np.clip(np.asarray(loss_after) - np.asarray(loss_before), 0.0, None)

    def recall(self, interference: np.ndarray, current_task: int | None = None,
               k_e: int | None = None, k_t: int | None = None,
               k_c: int | None = None, return_parts: bool = False):
        """R = R_e + R_t + R_c.

        `return_parts=True` mengembalikan (daftar, komposisi) supaya pemanggil
        bisa MELAPORKAN berapa sampel datang dari tiap mekanisme. Tanpa itu,
        klaim "memakai AdaER" tidak bisa diaudit dari log: R_e, R_t, dan R_c
        bisa saja tidak pernah menghasilkan apa pun tanpa ada yang menyadarinya.
        """
        if not self.samples:
            return ([], {"R_e": 0, "R_t": 0, "R_c": 0}) if return_parts else []
        k_e = self.cfg.k_e if k_e is None else k_e
        k_t = self.cfg.k_t if k_t is None else k_t
        k_c = self.cfg.k_c if k_c is None else k_c

        interference = np.asarray(interference, dtype=np.float64)
        for i, s in enumerate(self.samples):
            s.importance = float(interference[i])

        # --- R_e : top-k_e interferensi (data-conflicting) ---
        order = np.argsort(-interference)
        re_idx = list(order[: min(k_e, len(order))])
        chosen = set(int(i) for i in re_idx)

        # --- R_t : task-associated (task-conflicting), Eq. (5) ---
        rt_idx: list[int] = []
        if k_t > 0:
            task_counts = Counter(self.samples[int(i)].task_id for i in re_idx)
            if self.cfg.exclude_current_in_rt and current_task is not None:
                task_counts.pop(current_task, None)
            total = sum(task_counts.values())
            if total > 0:
                for task, cnt in task_counts.items():
                    q = int(round(k_t * cnt / total))
                    if q <= 0:
                        continue
                    pool = [i for i in range(len(self.samples))
                            if i not in chosen and self.samples[i].task_id == task]
                    pool.sort(key=lambda i: interference[i], reverse=True)
                    for i in pool[:q]:
                        rt_idx.append(i)
                        chosen.add(i)

        # --- R_c : class-balanced (perluasan untuk deteksi) ---
        rc_idx: list[int] = []
        if k_c > 0:
            present = np.where(self.class_counts > 0)[0]
            if len(present):
                # kelas paling miskin lebih dulu
                rarity = sorted(present, key=lambda c: self.class_counts[c])
                per_class = max(1, k_c // max(len(rarity), 1))
                for c in rarity:
                    if len(rc_idx) >= k_c:
                        break
                    pool = [i for i in range(len(self.samples))
                            if i not in chosen and c in self.samples[i].classes]
                    if not pool:
                        continue
                    # utamakan sampel berkualitas tinggi / seed
                    pool.sort(key=lambda i: (self.samples[i].seeded,
                                             self.samples[i].quality), reverse=True)
                    for i in pool[:per_class]:
                        if len(rc_idx) >= k_c:
                            break
                        rc_idx.append(i)
                        chosen.add(i)

        out = [self.samples[int(i)] for i in (list(re_idx) + rt_idx + rc_idx)]
        if return_parts:
            return out, {"R_e": len(re_idx), "R_t": len(rt_idx), "R_c": len(rc_idx)}
        return out

    def sample_random(self, n: int) -> list[MemorySample]:
        if not self.samples:
            return []
        n = min(n, len(self.samples))
        return [self.samples[i] for i in self.rng.sample(range(len(self.samples)), n)]

    def class_diverse_subset(self, n: int, strict_size: bool = False,
                             prefer_seeded: bool = False) -> list[MemorySample]:
        """Subset yang mencakup sebanyak mungkin kelas (untuk sanity-set guard).

        Perbaikan v2.6 -- dua cacat pada versi sebelumnya:

          * UKURAN. Syarat `not classes.issubset(covered) or len(out) < n//2`
            berhenti menambah sampel begitu semua kelas tercakup DAN
            `len(out) >= n//2`, jadi permintaan 24 sampel mengembalikan 12.
            Sanity-set setengah ukuran = dua kali lebih berderau, dan derau
            itulah yang memicu rollback palsu.
          * KOMPOSISI. Kunci pengurutan `-seeded` mendahulukan seluruh sampel
            GT seed. Karena seed hanya berasal dari task 0, sanity-set guard
            praktis hanya berisi kelas LAMA -- sehingga guard mengukur
            "apakah kelas lama memburuk" dan tidak pernah "apakah kelas baru
            membaik". `prefer_seeded` sekarang default False dan pemilihan
            dilakukan ROUND-ROBIN per kelas supaya kelas baru selalu terwakili.
        """
        if not self.samples:
            return []
        n = max(1, int(n))

        by_class: dict[int, list[int]] = {}
        for i, s in enumerate(self.samples):
            for c in (s.classes or (-1,)):
                by_class.setdefault(int(c), []).append(i)
        for c in by_class:
            by_class[c].sort(
                key=lambda i: (self.samples[i].seeded if prefer_seeded else False,
                               self.samples[i].quality),
                reverse=True)

        out_idx: list[int] = []
        seen: set[int] = set()
        cursors = {c: 0 for c in by_class}
        classes = sorted(by_class)
        # round-robin: satu sampel per kelas per putaran -> keterwakilan merata
        while len(out_idx) < n and classes:
            progressed = False
            for c in list(classes):
                if len(out_idx) >= n:
                    break
                pool = by_class[c]
                while cursors[c] < len(pool) and pool[cursors[c]] in seen:
                    cursors[c] += 1
                if cursors[c] >= len(pool):
                    classes.remove(c)
                    continue
                i = pool[cursors[c]]
                cursors[c] += 1
                out_idx.append(i)
                seen.add(i)
                progressed = True
            if not progressed:
                break

        if strict_size and len(out_idx) < n:
            for i in range(len(self.samples)):
                if len(out_idx) >= n:
                    break
                if i not in seen:
                    out_idx.append(i)
                    seen.add(i)
        return [self.samples[i] for i in out_idx[:n]]

    # ------------------------------------------------------------------ #
    def class_entropy(self) -> float:
        total = self.class_counts.sum()
        if total == 0:
            return 0.0
        p = self.class_counts / total
        p = p[p > 0]
        return float(-(p * np.log(p)).sum())

    def stats(self) -> dict:
        return {
            "size": len(self.samples),
            "seen": self.seen,
            "class_counts": self.class_counts.tolist(),
            "class_entropy": round(self.class_entropy(), 4),
            "n_tasks": len({s.task_id for s in self.samples}),
            "n_seeded": sum(1 for s in self.samples if s.seeded),
        }
