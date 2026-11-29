"""Gambar bukti: seperti apa pergeseran fotometrik yang masuk ke pelatihan.

    # dari satu berkas gambar
    python -m tools.gambar_shift --image data/kitti/training/image_2/000123.png \
        --shift 0.6 --out figs/shift

    # dari frame video rekaman sendiri
    python -m tools.gambar_shift --video Video-Jalan/IMG_6985.MOV --frame 120 \
        --shift 0.6 --out figs/shift

Menghasilkan dua gambar:

  <out>_komponen.(png|pdf)  -- URAIAN: tiap komponen pergeseran diterapkan
                               SENDIRI-SENDIRI, lalu gabungannya. Inilah yang
                               membuktikan citra pelatihan memang berasal dari
                               pergeseran, dan komponen mana menyumbang apa.
  <out>_pipa.(png|pdf)      -- ALUR NYATA: mentah -> tergeser (masuk student)
                               -> terestorasi (masuk teacher), plus histogram
                               luminans ketiganya.

Angka di tiap panel dihitung dari citra panel itu sendiri, bukan disalin dari
parameter -- jadi ia benar-benar mengukur, bukan mengulang klaim.

`clip0` adalah persentase piksel yang menjadi NOL. Itu bagian citra yang
informasinya HILANG PERMANEN: offset kecerahan negatif memotongnya, dan tidak
ada restorasi maupun metode adaptasi yang bisa mengembalikannya. Angka inilah
yang menjelaskan kenapa plafon di keparahan tinggi rendah.
"""

from __future__ import annotations

import argparse
import os
import sys

ROOT = os.path.abspath(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

import cv2  # noqa: E402
import numpy as np  # noqa: E402

C_INK = "#0b0b0b"
C_SUB = "#52514e"
C_SERIES = "#2a78d6"
C_SHIFT = "#eb6834"
C_REST = "#1baf7a"
C_GRID = "#e7e6e2"


def load_frame(args) -> np.ndarray:
    """Return RGB uint8."""
    if args.image:
        bgr = cv2.imread(args.image)
        if bgr is None:
            raise FileNotFoundError(args.image)
    else:
        cap = cv2.VideoCapture(args.video)
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.set(cv2.CAP_PROP_POS_FRAMES, min(max(0, args.frame), max(0, n - 1)))
        ok, bgr = cap.read()
        cap.release()
        if not ok:
            raise RuntimeError(f"gagal membaca frame {args.frame} dari {args.video}")
        h, w = bgr.shape[:2]
        th = int(w / 3.31)                      # rasio KITTI
        y0 = max(0, (h - th) // 2)
        bgr = cv2.resize(bgr[y0:y0 + th], (1242, 375), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def stats_line(img: np.ndarray) -> str:
    from data.restore import analyze
    st = analyze(img)
    y = (0.299 * img[..., 0] + 0.587 * img[..., 1] + 0.114 * img[..., 2])
    clip0 = 100.0 * float((y < 0.5).mean())
    return (f"luma {st['luma_mean']:.3f} · contrast {st['rms_contrast']:.3f} · "
            f"noise {st['noise_sigma']:.3f} · clip0 {clip0:.1f}%")


def main():
    p = argparse.ArgumentParser()
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--image")
    g.add_argument("--video")
    p.add_argument("--frame", type=int, default=120)
    p.add_argument("--shift", type=float, default=0.6)
    p.add_argument("--target-luma", type=float, default=0.0,
                   help="setarakan EKSPOSUR frame sumber ke nilai ini sebelum "
                        "pergeseran diterapkan (0 = mati). Gunakan 0.45 bila "
                        "frame berasal dari rekaman sendiri yang jauh lebih "
                        "terang daripada KITTI, supaya gambar ilustrasi "
                        "mencerminkan kondisi eksperimen. Nyatakan di caption.")
    p.add_argument("--out", default="figs/shift")
    p.add_argument("--width", type=float, default=7.0)
    args = p.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from data.restore import PhotometricRestore
    from data.shift import PhotometricShift

    rgb = load_frame(args)

    # Penyetaraan EKSPOSUR (opsional). Bukan bagian dari eksperimen -- semata
    # supaya gambar ilustrasi dari rekaman sendiri berada pada tingkat
    # pencahayaan yang sama dengan KITTI. Diterapkan SEBELUM pergeseran, dan
    # wajib disebut di caption bila dipakai.
    if args.target_luma > 0:
        from data.restore import analyze
        m0 = float(np.clip(analyze(rgb)["luma_mean"], 1e-3, 0.999))
        # SKALA LINEAR, bukan gamma. Mengalikan seluruh kanal dengan konstanta
        # setara memperpendek waktu cahaya: rasio warna terjaga, tidak ada
        # posterisasi, dan tidak ada piksel baru yang terpotong. Memakai gamma
        # di sini justru mencacah tona dan menggeser saturasi, sehingga panel
        # "asli" tidak lagi mewakili citra sumber mana pun.
        k = float(np.clip(args.target_luma / m0, 0.05, 20.0))
        rgb = np.clip(rgb.astype(np.float32) * k, 0, 255).astype(np.uint8)
        print(f"[eksposur] skala linear x{k:.3f}: luma {m0:.3f} -> "
              f"{float(analyze(rgb)['luma_mean']):.3f} SEBELUM pergeseran")

    s = float(args.shift)
    # Parameter PERSIS seperti experiments/deploy_sim.py membangunnya.
    gamma, alpha, beta, noise = (1.0 + 1.6 * s, 1.0 - 0.30 * s,
                                 -35.0 * s, 12.0 * s)

    panels = [
        ("(a) original", rgb, "no shift"),
        (f"(b) gamma only  γ={gamma:.2f}",
         PhotometricShift(gamma=gamma, seed=42).apply(rgb),
         "non-linear tonal response (dusk / dim lighting)"),
        (f"(c) contrast only  α={alpha:.2f}",
         PhotometricShift(alpha=alpha, seed=42).apply(rgb),
         "dynamic range compressed (haze / glare)"),
        (f"(d) brightness only  β={beta:.1f}",
         PhotometricShift(beta=beta, seed=42).apply(rgb),
         "negative offset — THIS is where pixels clip to zero"),
        (f"(e) noise only  σ={noise:.1f}",
         PhotometricShift(noise_std=noise, seed=42).apply(rgb),
         "sensor noise at high ISO"),
        (f"(f) COMBINED  (shift={s})",
         PhotometricShift(gamma=gamma, alpha=alpha, beta=beta,
                          noise_std=noise, seed=42).apply(rgb),
         "THIS is the image fed to student training"),
    ]

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    ar = rgb.shape[0] / rgb.shape[1]
    cell_w = args.width / 2.0
    fig, axes = plt.subplots(3, 2, figsize=(args.width, 3 * (cell_w * ar + 0.62)))
    fig.patch.set_facecolor("white")
    for ax, (title, im, sub) in zip(axes.ravel(), panels):
        ax.imshow(im)
        ax.set_title(title, fontsize=8, color=C_INK, loc="left", pad=3)
        ax.set_xlabel(f"{sub}\n{stats_line(im)}", fontsize=6.4, color=C_SUB,
                      labelpad=3)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_color(C_GRID)
    fig.tight_layout(pad=0.5, h_pad=1.0, w_pad=0.8)
    for ext in ("png", "pdf"):
        fig.savefig(f"{args.out}_komponen.{ext}", dpi=220, bbox_inches="tight",
                    facecolor="white")
    plt.close(fig)
    print(f"-> {args.out}_komponen.png / .pdf")

    # ---------------- alur nyata + histogram ----------------
    shifted = panels[-1][1]
    restore = PhotometricRestore()
    restored = restore(shifted)

    fig = plt.figure(figsize=(args.width, 3 * (args.width * ar) + 2.3))
    fig.patch.set_facecolor("white")
    gs = fig.add_gridspec(4, 1, height_ratios=[ar, ar, ar, 0.62 * ar + 0.25])
    clipped = stats_line(shifted).split("clip0 ")[-1]
    trio = [("(a) source frame (source domain)", rgb, ""),
            (f"(b) shifted, shift={s} — STUDENT INPUT", shifted, ""),
            ("(c) restored (label-free) — TEACHER INPUT", restored,
             f"  ·  {clipped} of pixels remain lost (clipped in (b))")]
    for i, (title, im, note) in enumerate(trio):
        ax = fig.add_subplot(gs[i])
        ax.imshow(im)
        # Pada panel (c), `clip0` TIDAK boleh dibaca sebagai pemulihan:
        # restorasi mengangkat kurva tona sehingga tak ada lagi piksel bernilai
        # nol, tetapi piksel yang sudah terkolaps di (b) informasinya sudah
        # hilang. Karena itu angka dari (b) dibawa serta dan disebut eksplisit.
        ax.set_title(f"{title}   ·   {stats_line(im)}{note}", fontsize=8,
                     color=C_INK, loc="left", pad=3)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_color(C_GRID)

    ax = fig.add_subplot(gs[3])
    for im, c, lab in ((rgb, C_SERIES, "source"),
                       (shifted, C_SHIFT, "shifted"),
                       (restored, C_REST, "restored")):
        y = (0.299 * im[..., 0] + 0.587 * im[..., 1] + 0.114 * im[..., 2])
        h, edges = np.histogram(y, bins=64, range=(0, 255), density=True)
        ax.plot(0.5 * (edges[1:] + edges[:-1]), h, color=c, lw=1.6, label=lab)
    ax.set_xlabel("pixel luminance (0–255)", fontsize=8, color=C_SUB)
    ax.set_ylabel("density", fontsize=8, color=C_SUB)
    ax.set_xlim(0, 255)
    ax.grid(axis="y", color=C_GRID, lw=0.6)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(C_GRID)
    ax.tick_params(labelsize=7.5, colors=C_SUB, length=3)
    ax.legend(fontsize=7.5, frameon=False, loc="upper right")
    ax.set_title("(d) luminance distribution — the spike at 0 on the shifted "
                 "curve is permanently clipped pixels",
                 fontsize=8, color=C_INK, loc="left", pad=4)

    fig.tight_layout(pad=0.5, h_pad=1.0)
    for ext in ("png", "pdf"):
        fig.savefig(f"{args.out}_pipa.{ext}", dpi=220, bbox_inches="tight",
                    facecolor="white")
    plt.close(fig)
    print(f"-> {args.out}_pipa.png / .pdf")

    print("\nringkasan terukur:")
    for title, im, _ in panels:
        print(f"  {title:<34} {stats_line(im)}")
    print(f"  {'terestorasi (masukan teacher)':<34} {stats_line(restored)}")


if __name__ == "__main__":
    main()
