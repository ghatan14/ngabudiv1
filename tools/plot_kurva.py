"""Gambar kurva "akurasi vs waktu adaptasi" untuk naskah.

    python -m tools.plot_kurva --json runs/deploy/utama.json --out figs/kurva

Menghasilkan `figs/kurva.pdf` (untuk LaTeX) dan `figs/kurva.png` (untuk pratinjau).

Bentuknya: dua panel bersisian, satu per metrik, masing-masing dengan sumbu-y
sendiri. SATU sumbu per panel -- dua metrik dengan skala berbeda TIDAK pernah
ditumpuk pada satu sumbu ganda; itu kesalahan grafik yang paling sering
ditemukan reviewer.

Tiga garis rujukan per panel, semuanya putus-putus dan berlabel langsung:

    domain sumber    - kinerja model dasar pada citra BERSIH. Penanda besar
                       jurang; bukan angka yang harus dilampaui, karena ia
                       diukur pada himpunan gambar yang berbeda.
    baseline         - model dasar BEKU pada citra tergeser. INI yang harus
                       dilampaui: model sama, gambar sama, metrik sama.
    plafon restorasi - model dasar + restorasi saat inferensi. Kualitas sinyal
                       yang diterima teacher.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

ROOT = os.path.abspath(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

# Palet tervalidasi (light mode). Biru = deret data; oranye = plafon;
# abu-abu = rujukan netral. Teks memakai token teks, tidak pernah warna deret.
C_SERIES = "#2a78d6"
C_CEIL = "#eb6834"
C_INK = "#0b0b0b"
C_SUB = "#52514e"
C_MUTED = "#8a8985"
C_GRID = "#e7e6e2"


def load(path: str) -> dict:
    with open(path) as f:
        d = json.load(f)
    rows = d["rows"]
    ref = {"sumber": None, "plafon": None}
    base = None
    curve = []
    for r in rows:
        lab = r["label"]
        if "rujukan" in lab:
            ref["sumber"] = r
        elif "restorasi" in lab:
            ref["plafon"] = r
        elif "baseline" in lab or lab.startswith("beku"):
            base = r
        else:
            curve.append(r)
    # titik terakhir kadang terduplikasi (sisa frame); buang bila identik
    if len(curve) > 1 and curve[-1]["steps"] == curve[-2]["steps"]:
        curve = curve[:-1]
    return {"ref": ref, "base": base, "curve": curve,
            "shift": d.get("shift"), "n_eval": d.get("n_eval"),
            "trigger": d.get("trigger_frames")}


def panel(ax, curve, base, ref, key, title, ylabel):
    xs = [0] + [r["steps"] for r in curve]
    ys = [base[key]] + [r[key] for r in curve]

    lo = min(ys + [base[key], ref["plafon"][key] if ref["plafon"] else base[key]])
    hi = max(ys + [ref["sumber"][key] if ref["sumber"] else max(ys)])
    pad = 0.06 * (hi - lo)
    ax.set_ylim(lo - pad, hi + pad * 1.6)

    # --- garis rujukan (anotasi, bukan deret) ---
    if ref["sumber"]:
        ax.axhline(ref["sumber"][key], color=C_MUTED, lw=1.0, ls=(0, (1, 2)),
                   zorder=1)
        ax.annotate(f"source domain  {ref['sumber'][key]:.4f}",
                    xy=(xs[-1], ref["sumber"][key]), xytext=(-2, 3),
                    textcoords="offset points", ha="right", va="bottom",
                    fontsize=7, color=C_SUB)
    ax.axhline(base[key], color=C_SUB, lw=1.3, ls=(0, (5, 3)), zorder=1)
    ax.annotate(f"baseline (frozen)  {base[key]:.4f}",
                xy=(xs[-1], base[key]), xytext=(-2, -9),
                textcoords="offset points", ha="right", va="bottom",
                fontsize=7, color=C_SUB)
    if ref["plafon"]:
        ax.axhline(ref["plafon"][key], color=C_CEIL, lw=1.3, ls=(0, (4, 2)),
                   zorder=1)
        ax.annotate(f"restoration ceiling  {ref['plafon'][key]:.4f}",
                    xy=(xs[0], ref["plafon"][key]), xytext=(2, 3),
                    textcoords="offset points", ha="left", va="bottom",
                    fontsize=7, color=C_CEIL)

    # --- deret data ---
    ax.plot(xs, ys, color=C_SERIES, lw=1.7, marker="o", ms=4.2,
            markeredgecolor="white", markeredgewidth=0.7, zorder=3,
            clip_on=False, label="NGABUDI")
    # Label titik akhir diberi latar putih: ia sering jatuh persis di atas
    # garis rujukan, dan angka yang bertumpuk garis tidak terbaca saat dicetak.
    ax.annotate(f"{ys[-1]:.4f}", xy=(xs[-1], ys[-1]), xytext=(0, 8),
                textcoords="offset points", ha="right", va="bottom",
                fontsize=7.5, color=C_INK, fontweight="bold", zorder=5,
                bbox=dict(facecolor="white", edgecolor="none", pad=1.2))

    ax.set_title(title, fontsize=8.5, color=C_INK, pad=6, loc="left")
    ax.set_xlabel("gradient steps", fontsize=8, color=C_SUB)
    ax.set_ylabel(ylabel, fontsize=8, color=C_SUB)
    ax.set_xlim(0, xs[-1] * 1.02)
    ax.grid(axis="y", color=C_GRID, lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(C_GRID)
    ax.tick_params(labelsize=7.5, colors=C_SUB, length=3)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--json", default="runs/deploy/utama.json")
    p.add_argument("--out", default="figs/kurva")
    p.add_argument("--width", type=float, default=7.0)
    p.add_argument("--height", type=float, default=2.9)
    args = p.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    d = load(args.json)
    fig, axes = plt.subplots(1, 2, figsize=(args.width, args.height))
    fig.patch.set_facecolor("white")
    panel(axes[0], d["curve"], d["base"], d["ref"], "mAP",
          "(a) mAP@0.5", "mAP@0.5")
    panel(axes[1], d["curve"], d["base"], d["ref"], "mAP_50_95",
          "(b) mAP@0.5:0.95", "mAP@0.5:0.95")
    fig.tight_layout(pad=0.7, w_pad=2.2)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(f"{args.out}.{ext}", dpi=300, bbox_inches="tight",
                    facecolor="white")
    print(f"-> {args.out}.pdf dan {args.out}.png")

    # Tabel pendamping: grafik tidak pernah menjadi satu-satunya cara membaca
    # angkanya (aksesibilitas + reviewer yang ingin nilai persisnya).
    csv = f"{args.out}.csv"
    with open(csv, "w") as f:
        f.write("titik,frame,update,langkah,P,R,mAP50,mAP50_95\n")
        for nm, r in (("domain sumber", d["ref"]["sumber"]),
                      ("baseline beku", d["base"]),
                      ("plafon restorasi", d["ref"]["plafon"])):
            if r:
                f.write(f"{nm},,,,{r['precision']},{r['recall']},"
                        f"{r['mAP']},{r['mAP_50_95']}\n")
        for r in d["curve"]:
            f.write(f"{r['label']},{r['frames']},{r['updates']},{r['steps']},"
                    f"{r['precision']},{r['recall']},{r['mAP']},"
                    f"{r['mAP_50_95']}\n")
    print(f"-> {csv}")


if __name__ == "__main__":
    main()
