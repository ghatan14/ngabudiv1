"""Rangkum seluruh JSON pembanding (+ NGABUDI) menjadi tabel naskah.

    python -m pembanding.tabel --out-dir runs/pembanding

Keluaran: tabel_pembanding.md, tabel_pembanding.csv, tabel_pembanding.json,
dan uji_ngabudi.md (selisih NGABUDI terhadap tiap pembanding, IK 95% Welch).

Sumber yang dibaca:
  * <metode>_s<seed>.json        -- keluaran pembanding.jalankan
  * ngabudi_s<seed>.json         -- keluaran deploy_sim lewat ngabudi_seed
  * ngabudi_s<seed>_retensi.json -- retensi 400 citra bersih model NGABUDI
File di subfolder sapu/ (penyapuan lr) TIDAK ikut tabel utama.
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import math
import os
import re

URUTAN = ["beku", "adabn", "tent", "mt", "mt_r", "cotta", "sfod_fixed",
          "sfod_fixed_r", "whw", "rtsfod", "rtsfod_r", "ngabudi"]

LABEL = {
    "beku": ("Direct test (no adaptation)", "-", "-"),
    "adabn": ("AdaBN / NORM", "Li et al., PR 2018", "BN statistics"),
    "tent": ("TENT", "Wang et al., ICLR 2021", "BN affine"),
    "mt": ("Mean Teacher", "Tarvainen & Valpola, NeurIPS 2017", "all weights"),
    "mt_r": ("Mean Teacher + R", "same + our restoration", "all weights"),
    "cotta": ("CoTTA", "Wang et al., CVPR 2022", "all weights"),
    "sfod_fixed": ("Simple-SFOD (fixed PL)", "Hao et al., ECCV 2024", "all weights"),
    "sfod_fixed_r": ("Simple-SFOD + R", "same + our restoration", "all weights"),
    "whw": ("WHW", "Yoo et al., CVPR 2024", "adaptors"),
    "rtsfod": ("RT-SFOD (online)", "Sairam et al., ECCV 2026", "all weights"),
    "rtsfod_r": ("RT-SFOD + R", "same + our restoration", "all weights"),
    "ngabudi": ("NGABUDI (ours)", "-", "backbone+neck"),
}


# --------------------------------------------------------------------------- #
# Statistik kecil tanpa SciPy
# --------------------------------------------------------------------------- #
def _betacf(a, b, x, itmax=200, eps=3e-14):
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) > 1e-300 else 1e-300)
    h = d
    for m in range(1, itmax + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > 1e-300 else 1e-300)
        c = 1.0 + aa / c if abs(c) > 1e-300 else 1e300
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > 1e-300 else 1e-300)
        c = 1.0 + aa / c if abs(c) > 1e-300 else 1e300
        de = d * c
        h *= de
        if abs(de - 1.0) < eps:
            break
    return h


def _betai(a, b, x):
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0
    lbt = (math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
           + a * math.log(x) + b * math.log(1 - x))
    bt = math.exp(lbt)
    if x < (a + 1) / (a + b + 2):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1 - x) / b


def p_dua_sisi(t, df):
    return _betai(df / 2.0, 0.5, df / (df + t * t))


def t_kritis(df, alpha=0.05):
    lo, hi = 0.0, 100.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if p_dua_sisi(mid, df) > alpha:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def welch(a, b):
    """Selisih rerata (a - b), IK 95% Welch, dan p dua sisi."""
    na, nb = len(a), len(b)
    ma, mb = sum(a) / na, sum(b) / nb
    if na < 2 or nb < 2:
        return ma - mb, None, None, None
    va = sum((x - ma) ** 2 for x in a) / (na - 1)
    vb = sum((x - mb) ** 2 for x in b) / (nb - 1)
    se2 = va / na + vb / nb
    if se2 <= 0:
        return ma - mb, (ma - mb, ma - mb), 0.0 if ma != mb else 1.0, None
    se = math.sqrt(se2)
    df = se2 ** 2 / ((va / na) ** 2 / (na - 1) + (vb / nb) ** 2 / (nb - 1))
    t = (ma - mb) / se
    tc = t_kritis(df)
    return ma - mb, (ma - mb - tc * se, ma - mb + tc * se), p_dua_sisi(abs(t), df), df


def _ms(xs):
    if not xs:
        return None, None
    m = sum(xs) / len(xs)
    if len(xs) < 2:
        return m, None
    return m, math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))


# --------------------------------------------------------------------------- #
def _stdout_aman():
    """Konsol Windows/pipa (Tee-Object) memakai cp1252: simbol seperti Δ akan
    melempar UnicodeEncodeError. Ganti karakter yang tak terwakili, jangan mati."""
    import sys
    for st in (sys.stdout, sys.stderr):
        try:
            st.reconfigure(errors="replace")
        except Exception:
            pass


def _baca(out_dir):
    entri = {}
    for p in sorted(glob.glob(os.path.join(out_dir, "*.json"))):
        nm = os.path.basename(p)
        if nm.startswith("tabel_") or nm.endswith("_retensi.json"):
            continue
        try:
            with open(p) as f:
                o = json.load(f)
        except Exception:
            continue
        if "pembanding_version" in o:
            m = o["metode"]
            fin = o["final"]
            e = {"seed": o.get("seed"), "lr": o.get("lr"),
                 "P": fin["precision"], "R": fin["recall"], "mAP50": fin["mAP"],
                 "mAP5095": fin["mAP_50_95"], "steps": fin.get("steps"),
                 "backward": o["biaya"].get("n_backward"),
                 "detik": o["biaya"].get("detik_adaptasi"),
                 "retensi": (o.get("retensi_bersih") or {}).get("mAP"),
                 "file": nm}
        elif "rows" in o and "version" in o:          # deploy_sim (NGABUDI)
            mm = re.match(r"ngabudi_s(\d+)\.json$", nm)
            if not mm and o.get("metode") != "ngabudi":
                continue
            m = "ngabudi"
            rows = [r for r in o["rows"] if not r.get("comparator")]
            fin = rows[-1]
            seed = o.get("seed", int(mm.group(1)) if mm else None)
            tm = o.get("biaya_komputasi") or {}
            det = None
            if tm:
                det = round(float(tm.get("teacher", 0)) + float(tm.get("update", 0)), 2)
            e = {"seed": seed, "lr": (o.get("protokol") or {}).get("lr"),
                 "P": fin["precision"], "R": fin["recall"], "mAP50": fin["mAP"],
                 "mAP5095": fin["mAP_50_95"], "steps": fin.get("steps"),
                 "backward": fin.get("steps"), "detik": det, "retensi": None,
                 "file": nm}
            rp = os.path.join(out_dir, nm.replace(".json", "_retensi.json"))
            if os.path.isfile(rp):
                with open(rp) as f:
                    ro = json.load(f)
                e["retensi"] = (ro.get("retensi_bersih") or {}).get("mAP")
                e["cek_final_muat"] = ro.get("final", {}).get("mAP")
            for r in o["rows"]:
                if r.get("comparator") and "restorasi" in r.get("label", ""):
                    entri.setdefault("_beku_restorasi", []).append(
                        {"P": r["precision"], "R": r["recall"],
                         "mAP50": r["mAP"], "mAP5095": r["mAP_50_95"]})
        else:
            continue
        entri.setdefault(m, []).append(e)
    return entri


def _fmt(m, s, nd=4):
    if m is None:
        return "-"
    return f"{m:.{nd}f}" if s is None else f"{m:.{nd}f} ± {s:.{nd}f}"


def main(argv=None):
    _stdout_aman()
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="runs/pembanding")
    args = ap.parse_args(argv)
    E = _baca(args.out_dir)
    if not E:
        raise SystemExit(f"Tidak ada JSON di {args.out_dir}")

    beku = _ms([e["mAP50"] for e in E.get("beku", [])])[0]
    baris = []
    for m in URUTAN + sorted(k for k in E if k not in URUTAN and not k.startswith("_")):
        if m not in E:
            continue
        es = sorted(E[m], key=lambda e: (e["seed"] is None, e["seed"]))
        r = {"metode": m, "nama": LABEL.get(m, (m,))[0],
             "rujukan": LABEL.get(m, ("", "-"))[1],
             "diperbarui": LABEL.get(m, ("", "", "-"))[2],
             "n": len(es), "seeds": [e["seed"] for e in es],
             "lr": es[0].get("lr")}
        for k in ("P", "R", "mAP50", "mAP5095", "retensi", "steps", "backward", "detik"):
            vals = [e[k] for e in es if e.get(k) is not None]
            r[k] = _ms(vals)
        r["d_beku"] = (r["mAP50"][0] - beku) if (beku is not None and r["mAP50"][0] is not None) else None
        baris.append(r)

    # ---- markdown ----
    L = []
    L.append("| Method | Ref. | Updated | n | P | R | mAP50 | mAP50-95 | Δ mAP50 vs direct | Clean-source mAP50 (400) | grad. steps | adapt. time (s) |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in baris:
        L.append("| " + " | ".join([
            r["nama"], r["rujukan"], r["diperbarui"], str(r["n"]),
            _fmt(*r["P"]), _fmt(*r["R"]), _fmt(*r["mAP50"]), _fmt(*r["mAP5095"]),
            "-" if r["d_beku"] is None else f"{r['d_beku']:+.4f}",
            _fmt(*r["retensi"]),
            "-" if r["steps"][0] is None else f"{r['steps'][0]:.0f}",
            "-" if r["detik"][0] is None else f"{r['detik'][0]:.0f}",
        ]) + " |")
    if E.get("_beku_restorasi"):
        br = E["_beku_restorasi"][0]
        L.append(f"| Direct test + restoration at inference (reference) | - | - | - | "
                 f"{br['P']:.4f} | {br['R']:.4f} | {br['mAP50']:.4f} | {br['mAP5095']:.4f} | "
                 f"{(br['mAP50'] - beku) if beku is not None else 0:+.4f} | - | 0 | - |")
    md = "\n".join(L)

    # ---- uji NGABUDI vs tiap pembanding ----
    U = []
    if "ngabudi" in E:
        ng = [e["mAP50"] for e in E["ngabudi"]]
        U.append("| Comparison | Δ mAP50 (NGABUDI − method) | 95% CI (Welch) | p (two-sided) | n_NGABUDI / n_method |")
        U.append("|---|---|---|---|---|")
        for r in baris:
            if r["metode"] == "ngabudi":
                continue
            other = [e["mAP50"] for e in E[r["metode"]]]
            d, ci, p, df = welch(ng, other)
            U.append(f"| NGABUDI vs {r['nama']} | {d:+.4f} | "
                     + ("-" if ci is None else f"[{ci[0]:+.4f}, {ci[1]:+.4f}]")
                     + " | " + ("-" if p is None else f"{p:.4f}")
                     + f" | {len(ng)} / {len(other)} |")
    uji = "\n".join(U)

    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, "tabel_pembanding.md"), "w", encoding="utf-8") as f:
        f.write(md + "\n")
        if uji:
            f.write("\n" + uji + "\n")
    with open(os.path.join(args.out_dir, "tabel_pembanding.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["metode", "nama", "rujukan", "n", "seeds", "lr",
                    "P_mean", "P_sd", "R_mean", "R_sd", "mAP50_mean", "mAP50_sd",
                    "mAP5095_mean", "mAP5095_sd", "d_mAP50_vs_beku",
                    "retensi_mean", "retensi_sd", "langkah", "backward", "detik"])
        for r in baris:
            w.writerow([r["metode"], r["nama"], r["rujukan"], r["n"],
                        " ".join(str(s) for s in r["seeds"]), r["lr"],
                        *r["P"], *r["R"], *r["mAP50"], *r["mAP5095"],
                        r["d_beku"], *r["retensi"], r["steps"][0],
                        r["backward"][0], r["detik"][0]])
    with open(os.path.join(args.out_dir, "tabel_pembanding.json"), "w", encoding="utf-8") as f:
        json.dump({"baris": baris, "mentah": E}, f, indent=2, default=str)

    print(md)
    if uji:
        print("\n" + uji)
    cek = [e for e in E.get("ngabudi", []) if e.get("cek_final_muat") is not None]
    for e in cek:
        if abs(e["cek_final_muat"] - e["mAP50"]) > 0.002:
            print(f"\n[PERIKSA] NGABUDI seed {e['seed']}: mAP50 deploy_sim "
                  f"{e['mAP50']:.4f} != evaluasi ulang checkpoint {e['cek_final_muat']:.4f}")
    if beku is not None and abs(beku - 0.5890) > 0.002:
        print(f"\n[PERIKSA] baris beku = {beku:.4f}, naskah = 0.5890. Harness "
              f"tidak sebangun dengan run naskah -- jangan pakai tabel ini dulu.")
    print(f"\n-> {os.path.join(args.out_dir, 'tabel_pembanding.md')}")


if __name__ == "__main__":
    main()
