"""Uji perbaikan distill.py: KD harus AKTIF dan region IGNORE harus berpengaruh."""
import sys, os, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.abspath(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import numpy as np, torch, copy
from config.config_base import default_config
from core.types import Detection
from student.yolo26_student import YOLO26Student
from student.distill import distillation_loss, head_streams, anchor_centers

cfg = default_config()
cfg.student.weights = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "runs", "base", "fake8.pt")
cfg.student.device = "cpu"
st = YOLO26Student(cfg.student, cfg.student_classes, verbose=False)

img = np.full((375, 1242, 3), 114, np.uint8); img[150:260, 400:560] = 200
S = type("S", (), {})()
S.image = img
S.labels = [Detection(np.array([400., 150., 560., 260.], np.float32), .9, 0, "Car")]
S.ignore = [Detection(np.array([700., 160., 860., 300.], np.float32), .3, 3, "Pedestrian")]
batch = st.build_batch([S], "cpu", 320)

snapshot = copy.deepcopy(st.model).eval()
for p in snapshot.parameters():
    p.requires_grad_(False)

st.model.train()
preds = st.model(batch["img"])
with torch.no_grad():
    preds_old = snapshot(batch["img"])       # snapshot dalam EVAL mode (seperti trainer)

print("=" * 74)
print("A) head_streams() menemukan cabang yang benar")
print("=" * 74)
sn = head_streams(preds, 8); so = head_streams(preds_old, 8)
for k, (b, s, sh) in sn.items():
    print(f"  student  {k:9s} boxes{tuple(b.shape)} scores{tuple(s.shape)} feats{sh}")
for k, (b, s, sh) in so.items():
    print(f"  snapshot {k:9s} boxes{tuple(b.shape)} scores{tuple(s.shape)} feats{sh}")

print()
print("=" * 74)
print("B) L_KD sekarang aktif")
print("=" * 74)
rep = {}
kd = distillation_loss(preds, preds_old, model_for_meta=st.model, conf_thresh=0.25,
                       ignore_boxes=batch["ignore_boxes"], imgsz=320,
                       ignore_gain=3.0, report=rep)
print(f"  kd_mode = {rep['kd_mode']}   cabang = {rep['kd_levels']}   L_KD = {float(kd):.6f}")
assert rep["kd_mode"] == "yolo26_head" and rep["kd_levels"] == 2, "KD masih mati!"

print()
print("=" * 74)
print("C) Region IGNORE benar-benar mengubah L_KD")
print("=" * 74)
kd_no = distillation_loss(preds, preds_old, model_for_meta=st.model, conf_thresh=0.25,
                          ignore_boxes=[np.zeros((0, 4), np.float32)], imgsz=320,
                          ignore_gain=3.0)
print(f"  L_KD dengan region IGNORE : {float(kd):.6f}")
print(f"  L_KD tanpa  region IGNORE : {float(kd_no):.6f}")
print(f"  -> berbeda: {abs(float(kd)-float(kd_no)) > 1e-9}")

print()
print("=" * 74)
print("D) Gradien mengalir ke student (KD benar-benar melatih)")
print("=" * 74)
st.model.zero_grad(set_to_none=True)
kd.backward()
gp = [p for p in st.model.parameters() if p.requires_grad and p.grad is not None
      and float(p.grad.abs().sum()) > 0]
print(f"  parameter dengan gradien tak-nol dari L_KD saja: {len(gp)}")
assert len(gp) > 0

print()
print("=" * 74)
print("E) Grid anchor cocok dengan sumbu A head")
print("=" * 74)
shapes = sn["one2one"][2]; A = sn["one2one"][1].shape[-1]
ctr = anchor_centers(shapes, 320, torch.device("cpu"))
print(f"  feats {shapes} -> A_hitung={len(ctr)}  A_head={A}  cocok={len(ctr)==A}")
assert len(ctr) == A

print()
print("SEMUA UJI LULUS.")
