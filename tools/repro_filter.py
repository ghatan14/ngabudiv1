"""Reproduksi terarah: mengapa kelas BARU tidak pernah dapat label POSITIF.

Tidak butuh torch / KITTI / checkpoint. Memakai modul asli repo:
  teacher/pseudo_label_filter.py  (apa adanya)
  core/fusion.weighted_box_fusion (apa adanya)
"""
import sys, os
sys.path.insert(0, os.path.abspath(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import numpy as np
from config.config_base import PseudoLabelFilterConfig, STUDENT_CLASSES, build_prompt_tables, CLASS_PROMPTS_MULTI
from core.fusion import weighted_box_fusion
from teacher.pseudo_label_filter import PseudoLabelFilter


rng = np.random.default_rng(0)
H, W = 375, 1242
NC = len(STUDENT_CLASSES)
PED = STUDENT_CLASSES.index("Pedestrian")

prompts, p2c = build_prompt_tables(STUDENT_CLASSES, CLASS_PROMPTS_MULTI)
# prompt index pertama utk Pedestrian
ped_prompt = [i for i, c in p2c.items() if c == PED][0]

cfg = PseudoLabelFilterConfig()
flt = PseudoLabelFilter(cfg, p2c, STUDENT_CLASSES)


def ped_box():
    x = rng.uniform(50, W - 120); y = rng.uniform(H * 0.42, H * 0.62)
    w = rng.uniform(22, 55); h = w * rng.uniform(2.2, 3.0)
    return np.array([x, y, x + w, y + h], np.float32)


# ---------- 1) EFEK PEREDAMAN SKOR WBF ----------------------------------- #
print("=" * 72)
print("1) core.fusion.weighted_box_fusion: peredaman skor sebelum ambang")
print("=" * 72)
b = ped_box()
for n_hit, n_views in [(1, 4), (2, 4), (3, 4), (4, 4)]:
    boxes = np.repeat(b[None], n_hit, 0)
    scores = np.full(n_hit, 0.60, np.float32)
    cls = np.zeros(n_hit, np.int64)
    _, s, _, v = weighted_box_fusion(boxes, scores, cls, 0.55, n_views)
    print(f"  skor VLOD mentah 0.600, cocok di {n_hit}/{n_views} view "
          f"-> skor WBF {s[0]:.3f}   (votes={v[0]})")
print("  -> kotak yang hanya muncul di 1 dari 4 view kehilangan 37.5% skornya,")
print("     lalu dibandingkan dengan pos_thresh = 0.40 yang TIDAK diturunkan.")

# ---------- 2) GERBANG TEMPORAL PADA DATA NON-TEMPORAL -------------------- #
print()
print("=" * 72)
print("2) Gerbang temporal pada KITTI object (frame TIDAK berurutan)")
print("=" * 72)


class P:  # shim Proposal tanpa torch
    def __init__(s, boxes, scores, class_ids, votes, n_views):
        s.boxes, s.scores, s.class_ids, s.votes, s.n_views = boxes, scores, class_ids, votes, n_views


def run(n_frames=300, raw_score_mu=0.55, temporal=True, adaptive=True,
        n_views=4, hits_per_view=2, damp=True):
    c = PseudoLabelFilterConfig()
    c.temporal_enabled = temporal
    c.adaptive_thresh = adaptive
    c.temporal_bypass_margin = 0.25      # nilai v2.5, dipatok agar reproduksi sah
    f = PseudoLabelFilter(c, p2c, STUDENT_CLASSES)
    img = np.zeros((H, W, 3), np.uint8)
    n_pos = n_ign = 0
    for fid in range(n_frames):
        k = rng.integers(2, 5)                      # 2-4 pejalan kaki / frame
        boxes = np.stack([ped_box() for _ in range(k)])
        raw = np.clip(rng.normal(raw_score_mu, 0.10, k), 0.05, 0.99).astype(np.float32)
        cls = np.full(k, ped_prompt, np.int64)
        votes = np.full(k, hits_per_view, np.int64)
        if damp:                                     # replika peredaman WBF
            agree = min(hits_per_view, n_views) / n_views
            sc = (raw * (0.5 + 0.5 * agree)).astype(np.float32)
        else:
            sc = raw
        pls = f(P(boxes, sc, cls, votes, n_views), fid, img)
        n_pos += len(pls.detections); n_ign += len(pls.ignore_regions)
    tot = n_pos + n_ign
    return n_pos, n_ign, 100.0 * n_pos / max(tot, 1)


for label, kw in [
    ("konfigurasi v2.5 (temporal ON, damping ON)", {}),
    ("temporal OFF", dict(temporal=False)),
    ("WBF damping OFF", dict(damp=False)),
    ("v2.6 (temporal OFF + damping OFF)", dict(temporal=False, damp=False)),
]:
    p, i, pct = run(**kw)
    print(f"  {label:42s}  POSITIF={p:5d}  IGNORE={i:5d}  ({pct:5.1f}% positif)")

print()
print("  Frame KITTI object bukan urutan video: kotak yang sama tidak muncul")
print("  di 2 dari 3 frame sebelumnya, jadi satu-satunya jalan lolos adalah")
print("  skor >= thr + 0.25. Skor VLOD-World untuk pejalan kaki jauh jarang")
print("  setinggi itu -> hampir semua jadi IGNORE.")

# ---------- 3) IGNORE = BACKGROUND karena KD mati ------------------------- #
print()
print("=" * 72)
print("3) Apa yang terjadi pada region IGNORE?")
print("=" * 72)
src = open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        "student", "yolo26_student.py")).read()
print("  build_batch() memasukkan ignore_boxes ke batch:",
      "ignore_boxes" in src)
print("  ...tetapi ignore_boxes HANYA dibaca oleh distillation_loss().")
print("  Log run Anda: '[trainer] mode distilasi = unavailable' -> L_KD = 0.")
print("  Konsekuensi: setiap kotak IGNORE dihitung sebagai BACKGROUND oleh")
print("  loss deteksi Ultralytics. Kelas baru ditekan ke nol secara aktif.")
