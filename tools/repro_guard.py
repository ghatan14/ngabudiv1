"""Reproduksi terarah: rollback guard membekukan sistem secara permanen.

Menyalin persis logika student/incremental_trainer.py::_run_guard dan
mekanisme lr-decay-nya, lalu memberinya angka dari log run Anda.
Tidak butuh torch.
"""
import sys, os
sys.path.insert(0, os.path.abspath(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import numpy as np
from config.config_base import TrainerConfig
from student.adaer import AdaERBuffer, MemorySample
from config.config_base import AdaERConfig
from core.types import Detection

cfg = TrainerConfig()

# ---------------------------------------------------------------- #
print("=" * 74)
print("1) lr setelah rollback beruntun  (guard_lr_decay=%.2f, lr awal=%.1e)"
      % (cfg.guard_lr_decay, cfg.lr))
print("=" * 74)
lr = cfg.lr
print(f"  {'rollback ke-':>14}  {'lr':>12}   keterangan")
marks = {0: "awal", 24: "akhir task 1 (log Anda: rolled_back=24)",
         54: "akhir task 2 (log Anda: +30 rollback lagi)"}
for k in range(0, 55):
    if k:
        lr *= cfg.guard_lr_decay
    if k in marks:
        print(f"  {k:>14}  {lr:>12.3e}   {marks[k]}")
print()
print("  lr HANYA dikalikan 0.5, tidak pernah dipulihkan: `self._lr` tidak")
print("  di-reset di on_task_boundary(). Setelah task 1 lr = 1.2e-11 -- update")
print("  berikutnya secara numerik TIDAK mengubah bobot sama sekali.")
print()
print("  Bukti di log Anda: mAP task 0 = 0.5501 setelah task 1 DAN 0.5501")
print("  setelah task 2 -- identik sampai 4 desimal. Bobot berhenti bergerak.")

# ---------------------------------------------------------------- #
print()
print("=" * 74)
print("2) Sanity-set guard = HANYA sampel kelas LAMA")
print("=" * 74)


def mk(i, classes, seeded=False):
    dets = [Detection(np.array([10., 10., 60., 90.], np.float32), 0.9, c, str(c))
            for c in classes]
    s = MemorySample(image=np.zeros((64, 64, 3), np.uint8), labels=dets,
                     task_id=0, classes=tuple(sorted(set(classes))), seeded=seeded)
    s.importance = float(i % 7)
    return s


acfg = AdaERConfig(capacity=600)
buf = AdaERBuffer(acfg, num_classes=8)
rng = np.random.default_rng(0)
for i in range(600):                       # isi penuh seperti akhir task 0
    k = rng.integers(1, 3)
    buf.update(mk(i, list(rng.choice([0, 1], size=k, replace=False)), seeded=i < 64))

NAMES = ["Car", "Van", "Truck", "Pedestrian", "Person_sitting", "Cyclist",
         "Tram", "Misc"]
for step in range(30):                     # 30 update berikutnya (task 1/2)
    sub = buf.class_diverse_subset(cfg.guard_size)
    if step in (0, 29):
        seeded = sum(1 for s in sub if s.seeded)
        cls = sorted({c for s in sub for c in s.classes})
        print(f"  update #{step + 1:>2}: |sanity|={len(sub)}  seeded={seeded}"
              f"  kelas={[NAMES[c] for c in cls]}")
    # E-BRS menyisipkan sampel BARU (kelas baru) SETELAH guard, persis step()
    for _ in range(3):
        buf.update(mk(1000 + step, [int(rng.choice([2, 6]))]))

print()
print("  class_diverse_subset() mengurutkan dengan kunci (-seeded, ...), dan")
print("  ada 64 sampel seed sementara guard_size=24 -> sanity-set SELALU 24")
print("  frame GT task-0 (Car/Van). Tidak pernah memuat kelas baru.")
print()
print("  Jadi kriteria guard berbunyi: 'jangan biarkan loss pada Car/Van naik")
print("  lebih dari 15%'. Mempelajari Truck/Tram/Pedestrian PASTI menaikkannya.")

# ---------------------------------------------------------------- #
print()
print("=" * 74)
print("3) Guard menghukum PEMEROLEHAN kelas baru")
print("=" * 74)
print("  sanity-set diambil dari buffer, yang di task 1-2 masih didominasi")
print("  sampel kelas LAMA. Mempelajari Truck/Tram/Pedestrian PASTI menaikkan")
print("  loss pada sampel Car untuk sementara. Guard membaca kenaikan itu")
print("  sebagai 'kerusakan' dan mengembalikan bobot.")
print("  Kriteria guard, sebagaimana ditulis, secara matematis MELARANG")
print("  sistem mempelajari apa pun yang baru.")

# ---------------------------------------------------------------- #
print()
print("=" * 74)
print("4) Bug pelaporan: `u.get('kd_loss') or np.nan`")
print("=" * 74)
kd_from_trainer = 0.0                       # nilai nyata saat KD nonaktif
print(f"  kd_loss dari trainer      : {kd_from_trainer}")
print(f"  0.0 or np.nan             : {kd_from_trainer or np.nan}")
print("  0.0 bernilai FALSY di Python -> laporan menampilkan 'kd nan'")
print("  padahal nilainya nol. Ini juga sumber RuntimeWarning "
      "'Mean of empty slice'.")
