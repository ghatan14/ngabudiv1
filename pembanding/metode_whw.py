"""WHW -- Yoo, Lee, Chung, Kim & Kwak, "What, How, and When Should Object
Detectors Update in Continually Changing Test Domains?", CVPR 2024.

Ini rujukan [2] di naskah, dan naskah sendiri menulis bahwa "a controlled
experimental comparison is required" terhadapnya. Kode resminya (Detectron2,
Faster R-CNN) tidak dapat dipakai langsung pada YOLO26, jadi metodenya
diimplementasikan ulang mengikuti resep makalah:

WHAT  -- adaptor ringan (1x1 conv turun -> ReLU -> 1x1 conv naik, rasio
         reduksi r=32, proyeksi-naik diinisialisasi NOL sehingga model awal
         identik) dipasang pada keluaran tiap tahap backbone (C3k2 #2, #4, #6,
         #8 dan C2PSA #10). Seluruh bobot detektor BEKU; hanya adaptor dilatih.
HOW   -- penyelarasan fitur bebas label:
         * tingkat citra: rerata global fitur P3/P4/P5, KL antara N(mu_tr,S_tr)
           dan N(mu_te^t,S_tr) dengan mu_te^t EMA (alpha=0.01) yang gradiennya
           mengalir lewat suku batch kini;
         * tingkat objek, per kelas: fitur anchor ber-p_max>0.5 (setara RoI
           "background<0.5" pada Faster R-CNN), bobot frekuensi kelas
           w_k = log(max_i N_i / N_k) + 0.01.
WHEN  -- perbarui hanya bila L_img/D_in > tau1 (1.1) ATAU L_img/L_ema > tau2
         (1.05); D_in = KL antar dua subset data sumber, L_ema = EMA 0.99.
OPT   -- SGD lr 1e-3 konstan, momentum 0.9 (resep makalah).

Statistik sumber dihitung SEKALI dari 2.000 citra latih BERSIH (citra yang
sama yang dipakai melatih model dasar -- sah, karena data sumber tersedia saat
pelatihan) lalu di-cache.
"""

from __future__ import annotations

import hashlib
import math
import os

import numpy as np
import torch
import torch.nn as nn

from pembanding.umum import (MetodeDasar, Optimasi, baca_rgb, bn_eval,
                             ke_tensor)

LAPISAN_ADAPTOR = (2, 4, 6, 8, 10)


class AdaptorWHW(nn.Module):
    def __init__(self, c: int, r: int = 32, cmin: int = 4):
        super().__init__()
        h = max(cmin, c // r)
        self.down = nn.Conv2d(c, h, 1, bias=True)
        self.act = nn.ReLU()
        self.up = nn.Conv2d(h, c, 1, bias=True)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, y):
        return y + self.up(self.act(self.down(y)))


class LapisanBeradaptor(nn.Module):
    """Bungkus satu lapisan Ultralytics; mempertahankan atribut f/i/type/np
    yang dipakai `BaseModel._predict_once`."""

    def __init__(self, layer: nn.Module, adaptor: nn.Module):
        super().__init__()
        self.layer = layer
        self.adaptor = adaptor
        for a in ("f", "i", "type", "np"):
            if hasattr(layer, a):
                setattr(self, a, getattr(layer, a))

    def forward(self, x):
        return self.adaptor(self.layer(x))


@torch.no_grad()
def _kanal_keluaran(net, idx, imgsz, device) -> dict[int, int]:
    shapes = {}
    hooks = [net.model[i].register_forward_hook(
        lambda m, a, o, i=i: shapes.__setitem__(i, int(o.shape[1])))
        for i in idx]
    was = net.training
    net.eval()
    try:
        net(torch.zeros(1, 3, imgsz, imgsz, device=device))
    finally:
        for h in hooks:
            h.remove()
        net.train(was)
    return shapes


def pasang_adaptor(net, idx, kanal, r=32, state=None):
    mods = []
    for i in idx:
        if isinstance(net.model[i], LapisanBeradaptor):
            mods.append(net.model[i].adaptor)
            continue
        ad = AdaptorWHW(kanal[i], r=r).to(next(net.parameters()).device)
        if state is not None and i in state:
            ad.load_state_dict(state[i])
        net.model[i] = LapisanBeradaptor(net.model[i], ad)
        mods.append(ad)
    return mods


def _kl_diag(mu0, var0, mu1, var1) -> float:
    """KL(N0 || N1) untuk Gaussian diagonal (dipakai untuk D_in)."""
    return float(0.5 * (var0 / var1 + (mu1 - mu0) ** 2 / var1 - 1.0
                        + torch.log(var1 / var0)).sum())


def _rentang_level(feats):
    out, a = [], 0
    for f in feats:
        n = int(f.shape[2] * f.shape[3])
        out.append((a, a + n))
        a += n
    return out


@torch.no_grad()
def statistik_sumber(net, paths, imgsz, device, nc, bs=16, fg=0.5):
    net.train()
    bn_eval(net)
    gaps = None
    sums, sqs, cnt = {}, {}, {}
    for i in range(0, len(paths), bs):
        rgbs = [baca_rgb(p) for p in paths[i:i + bs]]
        rgbs = [r for r in rgbs if r is not None]
        if not rgbs:
            continue
        out = net(ke_tensor(rgbs, imgsz, device))
        o = out["one2many"]
        feats, scores = o["feats"], o["scores"]
        if gaps is None:
            gaps = [[] for _ in feats]
        for l, f in enumerate(feats):
            gaps[l].append(f.float().mean(dim=(2, 3)).cpu())
        pmax, cls = scores.sigmoid().max(dim=1)
        rng = _rentang_level(feats)
        for l, f in enumerate(feats):
            a, b = rng[l]
            sel = pmax[:, a:b] > fg
            if not bool(sel.any()):
                continue
            fl = f.float().flatten(2).permute(0, 2, 1)   # (B, HW, C)
            cl = cls[:, a:b]
            for k in torch.unique(cl[sel]).tolist():
                z = fl[sel & (cl == k)]
                key = (l, int(k))
                sums[key] = sums.get(key, 0) + z.sum(0).cpu()
                sqs[key] = sqs.get(key, 0) + (z ** 2).sum(0).cpu()
                cnt[key] = cnt.get(key, 0) + int(z.shape[0])
    img = []
    d_in = 0.0
    for g in gaps:
        G = torch.cat(g, 0)
        mu, var = G.mean(0), G.var(0) + 1e-5
        img.append((mu, var))
        h = G.shape[0] // 2
        a_, b_ = G[:h], G[h:]
        d_in += _kl_diag(a_.mean(0), a_.var(0) + 1e-5, b_.mean(0), b_.var(0) + 1e-5)
    obj = {}
    for key, n in cnt.items():
        if n < 10:
            continue
        mu = sums[key] / n
        var = (sqs[key] / n - mu ** 2).clamp_min(0) + 1e-5
        obj[key] = (mu, var, n)
    return {"img": img, "obj": obj, "d_in": max(d_in, 1e-6),
            "n_citra": int(sum(x.shape[0] for x in gaps[0]))}


# --------------------------------------------------------------------------- #
class WHW(MetodeDasar):
    nama = "whw"
    label = "WHW (adaptor + align + skip)"
    rujukan = "Yoo et al., CVPR 2024"
    yang_diperbarui = "adaptor saja (0.5-1% parameter)"
    lr_bawaan = 1e-3                 # resep makalah (SGD, konstan)
    # Grid ke BAWAH: KL dijumlahkan atas ~900 dimensi fitur dan dibagi varians
    # sumber, sehingga kanal bervarians kecil bisa memberi gradien besar. Pada
    # uji sintetis lr 1e-3 merusak fitur (mAP turun), 1e-4 stabil.
    lr_grid = (1e-4, 3e-4, 1e-3)

    def __init__(self, student, cfg, args, r=32, tau1=1.1, tau2=1.05,
                 alpha=0.01, fg=0.5, n_src=2000):
        super().__init__(student, cfg, args)
        self.r, self.tau1, self.tau2 = r, tau1, tau2
        self.alpha, self.fg, self.n_src = alpha, fg, n_src
        self.nc = len(student.class_names)
        m, e = student.model, student.model_ema
        kanal = _kanal_keluaran(m, LAPISAN_ADAPTOR, self.imgsz, self.device)
        for p in m.parameters():
            p.requires_grad_(False)
        self.ad = pasang_adaptor(m, LAPISAN_ADAPTOR, kanal, r=r)
        self.ad_ema = pasang_adaptor(
            e, LAPISAN_ADAPTOR, kanal, r=r,
            state={i: a.state_dict() for i, a in zip(LAPISAN_ADAPTOR, self.ad)})
        for a in self.ad:
            for p in a.parameters():
                p.requires_grad_(True)
        for a in self.ad_ema:
            for p in a.parameters():
                p.requires_grad_(False)
        self.params = [p for a in self.ad for p in a.parameters()]
        self.n_param_adaptor = int(sum(p.numel() for p in self.params))
        self.n_param_total = int(sum(p.numel() for p in m.parameters()))
        self.src = None
        self.mu_img = None
        self.mu_obj = {}
        self.N = np.zeros(self.nc, np.float64)
        self.L_ema = None
        self.opt = None
        self.n_skip = 0

    # ------------------------------------------------------------------ #
    def _cache_path(self, paths):
        w = self.cfg.student.weights
        try:
            mt = int(os.path.getmtime(w))
        except OSError:
            mt = 0
        key = f"{os.path.abspath(w)}|{mt}|{self.n_src}|{self.imgsz}|{self.fg}|{len(paths)}"
        h = hashlib.md5(key.encode()).hexdigest()[:10]
        d = getattr(self.args, "out_dir", "runs/pembanding")
        return os.path.join(d, f"whw_sumber_{h}.pt")

    def mulai(self, stream_paths, shift) -> None:
        # Citra SUMBER = versi BERSIH dari citra latih (tanpa shift).
        idx = np.linspace(0, len(stream_paths) - 1,
                          num=min(self.n_src, len(stream_paths))).astype(int)
        src_paths = [stream_paths[i] for i in sorted(set(idx.tolist()))]
        cp = self._cache_path(src_paths)
        if os.path.isfile(cp):
            self.src = torch.load(cp, map_location="cpu", weights_only=False)
            print(f"[whw] statistik sumber dimuat dari cache {cp}")
        else:
            print(f"[whw] menghitung statistik sumber dari {len(src_paths)} "
                  f"citra latih bersih (sekali saja)...")
            self.src = statistik_sumber(self.student.model, src_paths,
                                        self.imgsz, self.device, self.nc)
            os.makedirs(os.path.dirname(cp) or ".", exist_ok=True)
            torch.save(self.src, cp)
        dev = self.device
        self.src_img = [(mu.to(dev), var.to(dev)) for mu, var in self.src["img"]]
        self.src_obj = {k: (mu.to(dev), var.to(dev), n)
                        for k, (mu, var, n) in self.src["obj"].items()}
        self.d_in = float(self.src["d_in"])
        self.mu_img = [mu.clone() for mu, _ in self.src_img]   # mu_te^0 = mu_tr
        self.mu_obj = {k: v[0].clone() for k, v in self.src_obj.items()}
        self.opt = Optimasi(self.params, nama="sgd", lr=self.lr,
                            total=self.total_langkah, jadwal="const",
                            warmup_frac=0.0, momentum=0.9)
        print(f"[whw] adaptor {self.n_param_adaptor} param "
              f"({100 * self.n_param_adaptor / max(1, self.n_param_total):.2f}% model) | "
              f"D_in={self.d_in:.4f} | kelas-level sumber={len(self.src_obj)}")

    # ------------------------------------------------------------------ #
    def adaptasi(self, rgbs) -> None:
        m = self.student.model
        m.train()
        bn_eval(m)
        x = ke_tensor(rgbs, self.imgsz, self.device)
        out = m(x)
        o = out["one2many"]
        feats, scores = o["feats"], o["scores"]
        self.biaya.n_forward += len(rgbs)
        a = self.alpha

        # ---- tingkat citra ----
        L_img = 0.0
        new_img = []
        for l, f in enumerate(feats):
            g = f.float().mean(dim=(2, 3)).mean(0)
            mu = (1 - a) * self.mu_img[l] + a * g
            mu_tr, var_tr = self.src_img[l]
            L_img = L_img + 0.5 * ((mu - mu_tr) ** 2 / var_tr).sum()
            new_img.append(mu.detach())

        # ---- tingkat objek, per kelas ----
        with torch.no_grad():
            pmax, cls = scores.sigmoid().max(dim=1)
        rng = _rentang_level(feats)
        terms, new_obj = [], {}
        cnt_batch = np.zeros(self.nc, np.float64)
        for l, f in enumerate(feats):
            s0, s1 = rng[l]
            sel = pmax[:, s0:s1] > self.fg
            if not bool(sel.any()):
                continue
            fl = f.float().flatten(2).permute(0, 2, 1)
            cl = cls[:, s0:s1]
            for k in torch.unique(cl[sel]).tolist():
                key = (l, int(k))
                if key not in self.src_obj:
                    continue
                z = fl[sel & (cl == k)]
                mu = (1 - a) * self.mu_obj[key] + a * z.mean(0)
                mu_tr, var_tr, _ = self.src_obj[key]
                terms.append((int(k), 0.5 * ((mu - mu_tr) ** 2 / var_tr).sum()))
                new_obj[key] = mu.detach()
                cnt_batch[int(k)] += z.shape[0]
        self.N += cnt_batch
        L_obj = 0.0
        if terms:
            Nmax = self.N.max()
            for k, kl in terms:
                w = math.log(Nmax / max(self.N[k], 1.0)) + 0.01
                L_obj = L_obj + w * kl

        # ---- WHEN ----
        li = float(L_img.detach())
        if self.L_ema is None:
            self.L_ema = li
        r1 = li / self.d_in
        r2 = li / max(self.L_ema, 1e-12)
        perlu = (r1 > self.tau1) or (r2 > self.tau2)
        self.L_ema = 0.99 * self.L_ema + 0.01 * li

        # Statistik target selalu diperbarui (estimasi distribusi), terlepas
        # dari apakah langkah gradien diambil.
        self.mu_img = new_img
        self.mu_obj.update(new_obj)

        if perlu:
            loss = L_img + L_obj
            g = self.opt.langkah(loss)
            if g is not None:
                self.biaya.n_backward += 1
                self.n_step += 1
                self._sinkron_adaptor()
        else:
            self.n_skip += 1
            self.biaya.n_skip += 1
        self.n_update += 1

    @torch.no_grad()
    def _sinkron_adaptor(self):
        for a, b in zip(self.ad, self.ad_ema):
            b.load_state_dict(a.state_dict())

    def siapkan_evaluasi(self) -> None:
        self._sinkron_adaptor()

    def info(self) -> dict:
        return {"r": self.r, "tau1": self.tau1, "tau2": self.tau2,
                "alpha": self.alpha, "fg": self.fg, "n_src": self.n_src,
                "lapisan_adaptor": list(LAPISAN_ADAPTOR),
                "n_param_adaptor": self.n_param_adaptor,
                "persen_param": round(100 * self.n_param_adaptor / max(1, self.n_param_total), 3),
                "n_skip": self.n_skip,
                "frac_skip": round(self.n_skip / max(1, self.n_update), 4),
                "D_in": round(getattr(self, "d_in", 0.0), 6)}
