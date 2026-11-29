"""Bandingkan model DASAR vs model TERADAPTASI pada tiap jenis domain shift.

Prasyarat: jalankan tabel utama dengan `--save-adapted`, sehingga bobot hasil
adaptasi tersimpan.

    python -m experiments.deploy_sim ... --save-adapted runs/deploy/adapted.pt

    python -m tools.perbandingan_shift \
        --base runs/base/yolo26s_kitti.pt \
        --adapted runs/deploy/adapted.pt \
        --eval-root data/kitti --shift 0.6 \
        --image data/kitti/training/image_2/000123.png \
        --max-eval 400 --out figs/perbandingan

Menghasilkan:

  <out>_kualitatif.(png|pdf)  -- kisi deteksi: baris = jenis pergeseran,
                                 kolom kiri = model dasar, kanan = teradaptasi.
  <out>_kuantitatif.(png|pdf) -- batang berkelompok mAP@0.5 per jenis pergeseran.
  <out>.csv                   -- angka penuh (P/R/mAP50/mAP50-95) kedua model.

=============================================================================
KENAPA MEMBANDINGKAN PER KOMPONEN, BUKAN HANYA PADA GABUNGAN
=============================================================================
Adaptasi dijalankan HANYA pada aliran bergeser-gabungan. Menguji kedua model
pada tiap komponen secara terpisah menjawab pertanyaan yang tidak bisa dijawab
tabel utama: apakah student mempelajari sesuatu yang UMUM tentang degradasi
fotometrik, atau hanya menghafal satu kombinasi parameter?

  * Naik di SEMUA komponen  -> yang dipelajari adalah invariansi fotometrik.
  * Naik hanya di gabungan  -> yang dipelajari adalah satu titik parameter.
  * TURUN pada citra bersih -> adaptasi mengorbankan domain sumber; laporkan,
                               karena inilah pertanyaan "catastrophic
                               forgetting" dalam bentuknya yang paling konkret.

Baris `none (clean)` karena itu wajib ada, bukan pelengkap.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

ROOT = os.path.abspath(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

import cv2  # noqa: E402
import numpy as np  # noqa: E402

C_INK = "#0b0b0b"
C_SUB = "#52514e"
C_BASE = "#8a8985"        # netral: model dasar adalah rujukan
C_ADAPT = "#2a78d6"       # biru slot 1 -- sama dengan kurva utama
C_GRID = "#e7e6e2"
BOX_BASE = (138, 137, 133)
BOX_ADAPT = (42, 120, 214)


def variants(s: float) -> list[tuple[str, dict]]:
    """(nama, kwargs PhotometricShift) untuk tiap jenis pergeseran."""
    g, a, b, n = 1.0 + 1.6 * s, 1.0 - 0.30 * s, -35.0 * s, 12.0 * s
    return [
        ("none (clean)", {}),
        (f"gamma γ={g:.2f}", {"gamma": g}),
        (f"contrast α={a:.2f}", {"alpha": a}),
        (f"brightness β={b:.0f}", {"beta": b}),
        (f"noise σ={n:.1f}", {"noise_std": n}),
        (f"combined (shift={s})",
         {"gamma": g, "alpha": a, "beta": b, "noise_std": n}),
    ]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base", required=True)
    p.add_argument("--adapted", required=True)
    p.add_argument("--eval-root", default="data/kitti")
    p.add_argument("--eval-split", default="training")
    p.add_argument("--val-list", default=None)
    p.add_argument("--image", default=None,
                   help="citra untuk kisi kualitatif; default = citra evaluasi "
                        "pertama")
    p.add_argument("--shift", type=float, default=0.6)
    p.add_argument("--max-eval", type=int, default=400,
                   help="0 = semua. 400 cukup untuk gambar pendukung; angka "
                        "tabel utama tetap dari run penuh.")
    p.add_argument("--skip-quant", action="store_true")
    p.add_argument("--out", default="figs/perbandingan")
    p.add_argument("--width", type=float, default=7.0)
    p.add_argument("--device", default="auto")
    args = p.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from config.config_base import default_config
    from data.shift import PhotometricShift
    from data.splits import base_train_val_stems
    from experiments.deploy_sim import evaluate_fixed
    from student.yolo26_student import YOLO26Student
    from tools.gambar_pseudolabel import draw

    cfg = default_config()
    cfg.dataset.root = args.eval_root
    cfg.dataset.split = args.eval_split
    cfg.student.device = args.device
    cfg.fusion.anchor_enabled = False

    cfg.student.weights = args.base
    m_base = YOLO26Student(cfg.student, cfg.student_classes)
    cfg.student.weights = args.adapted
    m_adapt = YOLO26Student(cfg.student, cfg.student_classes, verbose=False)
    names = cfg.student_classes

    if args.val_list:
        with open(args.val_list) as f:
            stems = [ln.strip() for ln in f if ln.strip()]
    else:
        _, stems = base_train_val_stems(cfg)
    stems_q = stems[: args.max_eval] if args.max_eval > 0 else stems

    vs = variants(float(args.shift))
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

    # ------------------------------------------------------------------ #
    # Kisi kualitatif
    # ------------------------------------------------------------------ #
    img_path = args.image
    if img_path is None:
        base_dir = os.path.join(cfg.dataset.root, cfg.dataset.split,
                                cfg.dataset.image_subdir)
        for e in (".png", ".jpg", ".jpeg"):
            q = os.path.join(base_dir, stems[0] + e)
            if os.path.isfile(q):
                img_path = q
                break
    bgr = cv2.imread(img_path)
    if bgr is None:
        raise FileNotFoundError(img_path)
    rgb0 = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    ar = rgb0.shape[0] / rgb0.shape[1]
    cell_w = args.width / 2.0
    fig, axes = plt.subplots(len(vs), 2,
                             figsize=(args.width,
                                      len(vs) * (cell_w * ar + 0.42)))
    fig.patch.set_facecolor("white")
    for r, (nm, kw) in enumerate(vs):
        sh = PhotometricShift(seed=42, **kw)
        im = sh.apply(rgb0) if not sh.is_identity else rgb0
        for c, (mdl, col, tag) in enumerate(
                ((m_base, BOX_BASE, "base (frozen)"),
                 (m_adapt, BOX_ADAPT, "adapted (ours)"))):
            dets = mdl.predict(im, conf=cfg.student.conf)
            ax = axes[r][c]
            ax.imshow(draw(im, dets, col))
            ax.set_title(f"{nm} — {tag}  ({len(dets)} det)", fontsize=7.4,
                         color=C_INK, loc="left", pad=2.5)
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_color(C_GRID)
    fig.tight_layout(pad=0.5, h_pad=0.75, w_pad=0.6)
    for ext in ("png", "pdf"):
        fig.savefig(f"{args.out}_kualitatif.{ext}", dpi=220,
                    bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"-> {args.out}_kualitatif.png / .pdf   (citra: {img_path})")

    if args.skip_quant:
        return

    # ------------------------------------------------------------------ #
    # Kuantitatif
    # ------------------------------------------------------------------ #
    print(f"\n[kuantitatif] {len(stems_q)} citra evaluasi x {len(vs)} varian "
          f"x 2 model")
    rows = []
    for nm, kw in vs:
        sh = PhotometricShift(seed=42, **kw)
        rb = evaluate_fixed(m_base, cfg, stems_q, names,
                            shift=None if sh.is_identity else sh,
                            tag=f"{nm} base")
        ra = evaluate_fixed(m_adapt, cfg, stems_q, names,
                            shift=None if sh.is_identity else sh,
                            tag=f"{nm} adapted")
        rows.append({"variant": nm, "base": rb, "adapted": ra})
        print(f"  {nm:<22} base mAP50 {rb['mAP']:.4f}  ->  "
              f"adapted {ra['mAP']:.4f}   ({ra['mAP'] - rb['mAP']:+.4f})")

    with open(f"{args.out}.csv", "w") as f:
        f.write("variant,model,P,R,mAP50,mAP50_95\n")
        for r in rows:
            for k in ("base", "adapted"):
                v = r[k]
                f.write(f"{r['variant']},{k},{v['precision']},{v['recall']},"
                        f"{v['mAP']},{v['mAP_50_95']}\n")
    with open(f"{args.out}.json", "w") as f:
        json.dump({"base": args.base, "adapted": args.adapted,
                   "shift": args.shift, "n_eval": len(stems_q),
                   "rows": rows}, f, indent=2)
    print(f"-> {args.out}.csv / .json")

    labels = [r["variant"] for r in rows]
    vb = [r["base"]["mAP"] for r in rows]
    va = [r["adapted"]["mAP"] for r in rows]
    x = np.arange(len(labels))
    w = 0.38

    fig, ax = plt.subplots(figsize=(args.width, 3.1))
    fig.patch.set_facecolor("white")
    ax.bar(x - w / 2, vb, w, color=C_BASE, label="base (frozen)",
           edgecolor="white", linewidth=0.8)
    ax.bar(x + w / 2, va, w, color=C_ADAPT, label="adapted (ours)",
           edgecolor="white", linewidth=0.8)
    for xi, (b, a) in enumerate(zip(vb, va)):
        ax.annotate(f"{b:.3f}", (xi - w / 2, b), xytext=(0, 2),
                    textcoords="offset points", ha="center", va="bottom",
                    fontsize=6.4, color=C_SUB)
        ax.annotate(f"{a:.3f}", (xi + w / 2, a), xytext=(0, 2),
                    textcoords="offset points", ha="center", va="bottom",
                    fontsize=6.4, color=C_INK, fontweight="bold")
        ax.annotate(f"{a - b:+.3f}", (xi, max(b, a)), xytext=(0, 13),
                    textcoords="offset points", ha="center", va="bottom",
                    fontsize=6.8,
                    color=(C_ADAPT if a >= b else "#e34948"))
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.2, color=C_SUB, rotation=12,
                       ha="right")
    ax.set_ylabel("mAP@0.5", fontsize=8, color=C_SUB)
    # Lantai kecil: bila seluruh nilai nol (mis. bobot belum terlatih),
    # ylim(0, 0) membuat transformasi sumbu singular dan matplotlib memprotes.
    ax.set_ylim(0, max(max(vb + va) * 1.22, 0.05))
    ax.grid(axis="y", color=C_GRID, lw=0.6)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(C_GRID)
    ax.tick_params(labelsize=7.5, colors=C_SUB, length=3)
    ax.legend(fontsize=7.5, frameon=False, ncol=2, loc="upper right")
    ax.set_title(f"Detection accuracy per shift component "
                 f"({len(stems_q)} images, severity {args.shift})",
                 fontsize=8.5, color=C_INK, loc="left", pad=6)
    fig.tight_layout(pad=0.6)
    for ext in ("png", "pdf"):
        fig.savefig(f"{args.out}_kuantitatif.{ext}", dpi=300,
                    bbox_inches="tight", facecolor="white")
    print(f"-> {args.out}_kuantitatif.png / .pdf")

    clean = rows[0]
    d_clean = clean["adapted"]["mAP"] - clean["base"]["mAP"]
    print("\nbacaan:")
    print(f"  citra bersih (domain sumber): {d_clean:+.4f} mAP50  -> "
          + ("tidak ada pengorbanan domain sumber"
             if d_clean >= -0.01 else
             "ADA pengorbanan domain sumber; laporkan sebagai batasan"))
    naik = sum(1 for r in rows[1:]
               if r["adapted"]["mAP"] > r["base"]["mAP"])
    print(f"  komponen pergeseran membaik : {naik}/{len(rows) - 1}  -> "
          + ("invariansi fotometrik yang umum"
             if naik == len(rows) - 1 else
             "perbaikan tidak merata antar komponen"))


if __name__ == "__main__":
    main()
