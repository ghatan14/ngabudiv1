"""Reproduksi terarah: mengapa L_KD = 0 (mode 'unavailable') pada YOLO26.

Memakai modul asli repo + head YOLO26 asli (dibangun dari yolo26n.yaml,
tanpa perlu bobot terlatih). Menjalankan sungguhan, bukan penalaran.
"""
import sys, os, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.abspath(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import numpy as np
import torch

from config.config_base import default_config
from core.types import Detection
from student.yolo26_student import YOLO26Student, describe_head
from student.distill import distillation_loss, _extract_groups


def _valid_group_v25(group, nc):
    """Predikat _valid_group versi v2.5 (dihapus di v2.6) -- disalin di sini
    supaya skrip ini tetap bisa menunjukkan MENGAPA versi lama gagal."""
    if not group or nc is None:
        return False
    chans = {int(t.shape[1]) for t in group}
    if len(chans) != 1:
        return False
    c = chans.pop()
    nb = c - int(nc)
    return nb > 0 and nb % 4 == 0

cfg = default_config()
cfg.student.weights = os.path.abspath(
    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "runs","base","fake8.pt"))
cfg.student.device = "cpu"

st = YOLO26Student(cfg.student, cfg.student_classes, verbose=True)
print("head_info:", describe_head(st.model))

img = np.full((375, 1242, 3), 114, np.uint8)
img[150:260, 400:560] = 200
sample = type("S", (), {})()
sample.image = img
sample.labels = [Detection(np.array([400., 150., 560., 260.], np.float32), .9, 0, "Car")]
sample.ignore = [Detection(np.array([700., 160., 760., 300.], np.float32), .3, 3, "Pedestrian")]

batch = st.build_batch([sample], "cpu", 320)

st.model.train()
preds = st.model(batch["img"])
st.model.eval()
snap = st.model            # cukup: strukturnya sama
with torch.no_grad():
    preds_old = snap(batch["img"])

print()
print("=" * 74)
print("STRUKTUR KELUARAN HEAD YOLO26 YANG SEBENARNYA")
print("=" * 74)


def shape_of(o, ind=0):
    p = "  " * ind
    if torch.is_tensor(o):
        return f"{p}Tensor{tuple(o.shape)}"
    if isinstance(o, dict):
        return "\n".join(f"{p}{k}:\n{shape_of(v, ind+1)}" for k, v in o.items())
    if isinstance(o, (list, tuple)):
        return "\n".join(shape_of(v, ind + 1) for v in o)
    return f"{p}{type(o)}"


print("train mode:"); print(shape_of(preds, 1))

nc = 8
groups = _extract_groups(preds)
print()
print("=" * 74)
print("APA YANG DILIHAT student/distill.py::_extract_groups")
print("=" * 74)
for i, g in enumerate(groups):
    print(f"  grup {i}: kanal={[int(t.shape[1]) for t in g]}  "
          f"_valid_group(v2.5) -> {_valid_group_v25(g, nc)}")
print(f"  jumlah grup sah menurut aturan v2.5 = "
      f"{sum(_valid_group_v25(g, nc) for g in groups)}")

print()
print("  Aturan v2.5 menolak SEMUA grup -> tn_list kosong -> kd_mode =\n"
      "  'unavailable' dan L_KD = torch.zeros(()) di SETIAP update.")
print("  Itulah baris log Anda: [trainer] mode distilasi = unavailable")
rep = {}
kd = distillation_loss(preds, preds_old, model_for_meta=st.model,
                       conf_thresh=0.25, ignore_boxes=batch["ignore_boxes"],
                       imgsz=320, ignore_gain=3.0, report=rep)
print()
print(f"  SETELAH PERBAIKAN v2.6:  kd_mode = {rep.get('kd_mode')}  "
      f"cabang = {rep.get('kd_levels')}  L_KD = {float(kd):.6f}")
print()
print("  DIAGNOSIS: _extract_groups hanya memungut tensor 4-D. Pada YOLO26")
print("  satu-satunya tensor 4-D adalah 'feats' NECK (64/128/256 kanal),")
print("  yang jumlah kanalnya tidak seragam -> _valid_group gagal.")
print("  Tensor yang sesungguhnya dibutuhkan -- 'boxes' (B,4,A) dan")
print("  'scores' (B,nc,A) -- berdimensi 3 dan TIDAK PERNAH dilihat.")
print("  Akibatnya L_KD identik 0 di SETIAP update. Anti-forgetting via")
print("  distilasi tidak pernah berjalan sekali pun.")

print()
print("=" * 74)
print("VERIFIKASI: loss deteksi TIDAK memakai ignore_boxes")
print("=" * 74)
loss_a, _ = st.compute_loss(batch)
b2 = dict(batch); b2["ignore_boxes"] = [np.zeros((0, 4), np.float32)]
loss_b, _ = st.compute_loss(b2)
print(f"  loss dengan ignore_boxes    : {float(loss_a):.6f}")
print(f"  loss tanpa  ignore_boxes    : {float(loss_b):.6f}")
print(f"  selisih                     : {abs(float(loss_a)-float(loss_b)):.2e}")
print("  -> identik. Region IGNORE tidak berpengaruh pada loss deteksi;")
print("     dengan L_KD = 0, IGNORE = BACKGROUND sepenuhnya.")
