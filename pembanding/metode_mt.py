"""Keluarga self-training teacher-student: Mean Teacher, CoTTA, Simple-SFOD,
RT-SFOD, beserta varian "+R" (teacher menerima citra terestorasi).

Semua varian berbagi satu implementasi supaya perbedaan antar-baris hanya
berasal dari komponen yang memang membedakan metodenya:

  metode         teacher       komponen pembeda
  -------------  ------------  ---------------------------------------------
  mt             EMA (0.99)    -- (rujukan klasik CTTA-OD)
  cotta          EMA (0.99)    + stochastic restore p=0.01 (CoTTA, CVPR'22)
  sfod_fixed     BEKU          AdaBN warm-start + pseudo-label tetap
                               (Simple-SFOD, ECCV'24)
  rtsfod         EMA (0.99)    AdaBN warm-start + DHF (fusi label dua-head
                               one2one/one2many) + MARD (RT-SFOD, ECCV'26;
                               divalidasi penulisnya pada YOLO26)
  *_r            sama          teacher melihat citra hasil PhotometricRestore
                               yang SAMA dengan jalur teacher NGABUDI

Varian "+R" ada demi keadilan: NGABUDI memberi teachernya citra terestorasi.
Tanpa varian ini, keunggulan NGABUDI atas Mean Teacher tidak bisa dibedakan
dari sekadar "teacher NGABUDI melihat citra yang lebih terang".

Penyesuaian terhadap resep asli (WAJIB disebut di naskah):
  * Online satu lintasan (bukan 60 epoch offline seperti RT-SFOD/SF-YOLO).
  * Momentum EMA teacher 0.99 (bukan 0.999): aliran hanya ~750 langkah;
    dengan 0.999 teacher di akhir run masih ~47% bobot sumber.
  * Optimizer/jadwal = profil NGABUDI (AdamW, cosine, warmup 2%), lr dipilih
    dari grid {3e-5, 1e-4, 3e-4} -- lihat --sapu-lr di driver.
  * Statistik running BN dikunci selama langkah gradien (batch kecil online);
    AdaBN warm-start memakai 64 frame pertama = anggaran AdaBN NGABUDI.
  * Augmentasi kuat tanpa transformasi geometrik skala/translasi.
"""

from __future__ import annotations

import copy

import numpy as np
import torch

from pembanding.umum import (MetodeDasar, Optimasi, adabn, aug_kuat,
                             baca_rgb, batch_ultralytics, bn_eval,
                             deteksi_eval, filter_kotak, ke_tensor)


# --------------------------------------------------------------------------- #
def _iou_np(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), np.float32)
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    ab = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(aa[:, None] + ab[None, :] - inter, 1e-9)


@torch.no_grad()
def kandidat_o2m(net, preds, conf: float, iou_dup: float, max_det: int = 300):
    """Deteksi cabang ONE-TO-MANY (perlu NMS) dari dict keluaran mode eval.

    `Detect._inference` mendekode kotak terhadap anchor/stride (xyxy untuk
    head end2end) dan menerapkan sigmoid pada skor -- fungsi yang sama yang
    dipakai Ultralytics untuk cabang one2one.
    """
    import torchvision
    head = net.model[-1]
    o2m = preds.get("one2many") if isinstance(preds, dict) else None
    if o2m is None:
        return None
    dec = head._inference(o2m)                       # (B, 4+nc, A)
    out = []
    for b in range(dec.shape[0]):
        d = dec[b]
        boxes = d[:4].T.float()
        s, c = d[4:].T.float().max(dim=1)
        m = s >= conf
        boxes, s, c = boxes[m], s[m], c[m]
        if len(s):
            keep = torchvision.ops.batched_nms(boxes, s, c, iou_dup)[:max_det]
            boxes, s, c = boxes[keep], s[keep], c[keep]
        out.append((boxes.cpu().numpy(), s.cpu().numpy(), c.long().cpu().numpy()))
    return out


def mard_loss(feats, max_rows: int = 1024) -> torch.Tensor:
    """Regularisasi keragaman representasi multi-skala (MARD, RT-SFOD).

    Implementasi ulang dari deskripsi makalah: hinge varians (std >= 1) +
    penalti dekorelasi (kuadrat korelasi di luar diagonal) pada fitur neck
    P3/P4/P5. Korelasi dipakai, bukan kovarians mentah, agar skala aman.
    """
    tot = 0.0
    n = 0
    for f in feats:
        if not torch.is_tensor(f) or f.dim() != 4:
            continue
        B, C, H, W = f.shape
        z = f.permute(0, 2, 3, 1).reshape(-1, C).float()
        if z.shape[0] > max_rows:
            idx = torch.randperm(z.shape[0], device=z.device)[:max_rows]
            z = z[idx]
        z = z - z.mean(0, keepdim=True)
        std = torch.sqrt(z.var(0) + 1e-4)
        l_var = torch.relu(1.0 - std).mean()
        zn = z / std
        corr = (zn.T @ zn) / max(1, zn.shape[0] - 1)
        off = corr - torch.diag(torch.diag(corr))
        l_cov = (off ** 2).sum() / max(1, C * (C - 1))
        tot = tot + l_var + l_cov
        n += 1
    return tot / max(1, n)


# --------------------------------------------------------------------------- #
class MeanTeacher(MetodeDasar):
    nama = "mt"
    label = "Mean Teacher"
    rujukan = "Tarvainen & Valpola, NeurIPS 2017"
    yang_diperbarui = "seluruh bobot (statistik BN dikunci)"
    lr_bawaan = 1e-4
    lr_grid = (3e-5, 1e-4, 3e-4)

    # --- opsi; varian mengubah atribut kelas ini ---
    mode = "ema"                 # "ema" | "fixed"
    ema = 0.99
    conf = 0.5
    restorasi_teacher = False
    stochastic_restore = 0.0     # CoTTA: 0.01
    dhf = False                  # RT-SFOD
    dhf_conf_o2m = 0.5
    dhf_iou_dup = 0.7
    dhf_iou_no = 0.2
    mard = 0.0                   # RT-SFOD: 0.05
    adabn_warm = 0               # jumlah frame awal untuk AdaBN warm-start

    def __init__(self, student, cfg, args):
        super().__init__(student, cfg, args)
        m = self.student.model
        for p in m.parameters():
            p.requires_grad_(True)
        self.params = [p for p in m.parameters() if p.requires_grad]
        self.restore = None
        if self.restorasi_teacher:
            from data.restore import PhotometricRestore
            self.restore = PhotometricRestore(cfg.restore)
        self.teacher = None
        self.src = None
        self.opt = None
        self.n_label = 0
        self.n_label_o2m = 0
        self.n_ema = 0

    # ------------------------------------------------------------------ #
    def mulai(self, stream_paths, shift) -> None:
        st = self.student
        if self.adabn_warm > 0 and stream_paths:
            bs = max(1, int(self.args.batch))
            frames = [baca_rgb(p, shift) for p in stream_paths[: self.adabn_warm]]
            frames = [f for f in frames if f is not None]
            batches = [frames[i:i + bs] for i in range(0, len(frames), bs)]
            n = adabn(st.model, batches, self.device, self.imgsz, reset=True)
            self.biaya.n_forward += n
            st.sync_ema_from_model()          # teacher/eval mulai dari model AdaBN
        bn_eval(st.model)

        if self.mode == "fixed":
            from core.torch_utils import disable_fusion
            self.teacher = copy.deepcopy(st.model).eval()
            disable_fusion(self.teacher)
            for p in self.teacher.parameters():
                p.requires_grad_(False)
        else:
            self.teacher = st.model_ema         # teacher = kembaran EMA

        if self.stochastic_restore > 0:
            self.src = {n: p.detach().clone()
                        for n, p in st.model.named_parameters()}
        self.opt = Optimasi(self.params, nama="adamw", lr=self.lr,
                            total=self.total_langkah)

    # ------------------------------------------------------------------ #
    def _label_semu(self, x_teacher):
        res, preds = deteksi_eval(self.teacher, x_teacher, conf=self.conf,
                                  keep_preds=True)
        o2m = (kandidat_o2m(self.teacher, preds, self.dhf_conf_o2m,
                            self.dhf_iou_dup) if self.dhf else None)
        labels = []
        for b, (bx, sc, cl) in enumerate(res):
            bx, sc, cl = filter_kotak(bx, sc, cl)
            if o2m is not None:
                ob, osc, ocl = filter_kotak(*o2m[b])
                if len(ob):
                    iou = _iou_np(ob, bx).max(1) if len(bx) else np.zeros(len(ob))
                    add = iou < self.dhf_iou_no
                    if add.any():
                        bx = np.concatenate([bx, ob[add]], 0)
                        sc = np.concatenate([sc, osc[add]], 0)
                        cl = np.concatenate([cl, ocl[add]], 0)
                        self.n_label_o2m += int(add.sum())
            self.n_label += len(bx)
            labels.append((bx, sc, cl))
        return labels

    def adaptasi(self, rgbs) -> None:
        st = self.student
        x = ke_tensor(rgbs, self.imgsz, self.device)
        if self.restore is not None:
            xt = ke_tensor([self.restore(im) for im in rgbs], self.imgsz, self.device)
        else:
            xt = x
        labels = self._label_semu(xt)
        self.biaya.n_forward_teacher += len(rgbs)

        xs, flip = aug_kuat(x)
        batch = batch_ultralytics(xs, labels, flip)
        m = st.model
        m.train()
        bn_eval(m)
        out = m(xs)
        loss, _ = st.compute_loss(batch, out)
        if self.mard > 0 and isinstance(out, dict):
            feats = (out.get("one2many") or {}).get("feats") or []
            loss = loss + self.mard * mard_loss(feats)
        g = self.opt.langkah(loss)
        self.biaya.n_forward += len(rgbs)
        if g is not None:
            self.biaya.n_backward += 1
            self.n_step += 1

        # teacher (mode ema) atau EMA evaluasi (mode fixed)
        self.n_ema += 1
        if self.mode == "ema":
            st.update_ema(self.ema)
        else:
            u = min(1.0, self.n_ema / float(self.total_langkah))
            target = 0.98 + (0.999 - 0.98) * u      # jadwal EMA evaluasi NGABUDI
            st.update_ema(min(target, (1.0 + self.n_ema) / (2.0 + self.n_ema)))

        if self.src is not None:
            with torch.no_grad():
                for n, p in m.named_parameters():
                    s = self.src.get(n)
                    if s is None:
                        continue
                    mask = torch.rand_like(p) < self.stochastic_restore
                    p.copy_(torch.where(mask, s, p))
        self.n_update += 1

    def info(self) -> dict:
        return {"mode": self.mode, "ema": self.ema, "conf": self.conf,
                "restorasi_teacher": bool(self.restorasi_teacher),
                "stochastic_restore": self.stochastic_restore,
                "dhf": bool(self.dhf), "mard": self.mard,
                "adabn_warm": self.adabn_warm,
                "label_semu_total": self.n_label,
                "label_dari_o2m": self.n_label_o2m,
                "label_per_frame": round(self.n_label / max(1, self.biaya.n_forward_teacher), 3)}


# --------------------------------------------------------------------------- #
class MeanTeacherR(MeanTeacher):
    nama = "mt_r"
    label = "Mean Teacher + R"
    restorasi_teacher = True


class CoTTA(MeanTeacher):
    nama = "cotta"
    label = "CoTTA (stochastic restore)"
    rujukan = "Wang et al., CVPR 2022"
    stochastic_restore = 0.01


class SimpleSFOD(MeanTeacher):
    nama = "sfod_fixed"
    label = "Simple-SFOD (AdaBN + fixed pseudo-labels)"
    rujukan = "Hao et al., ECCV 2024"
    yang_diperbarui = "seluruh bobot; teacher beku pasca-AdaBN"
    mode = "fixed"
    adabn_warm = 64


class SimpleSFODR(SimpleSFOD):
    nama = "sfod_fixed_r"
    label = "Simple-SFOD + R"
    restorasi_teacher = True


class RTSFOD(MeanTeacher):
    nama = "rtsfod"
    label = "RT-SFOD (online, YOLO26)"
    rujukan = "Sairam et al., ECCV 2026"
    yang_diperbarui = "seluruh bobot (AdaBN warm-start + DHF + MARD)"
    adabn_warm = 64
    dhf = True
    mard = 0.05


class RTSFODR(RTSFOD):
    nama = "rtsfod_r"
    label = "RT-SFOD + R"
    restorasi_teacher = True
