"""Revisi 3 (Reviewer 3): rangkum SEMUA angka naskah langsung dari keluaran run.

    python -m revisi3.rangkum

Tidak menjalankan model apa pun -- hanya membaca JSON/JSONL yang sudah ada:

  runs/pembanding/*.json               pembanding + NGABUDI (promosi OFF) per seed + retensi
  runs/revisi3/promo/*.json            NGABUDI dengan --student-positive (promosi ON) per seed
  runs/revisi3/silang_s<seed>.json     tools.perbandingan_shift per checkpoint seed (Tabel 8)
  runs/audit_pl/*_pl_ringkasan.json    ringkasan audit pseudo-label (T1)
  runs/audit_pl/*.pl.jsonl             rekaman audit, termasuk catatan 'update' (T2)

Keluaran: runs/revisi3/TABEL_REVISI3.md dan TABEL_REVISI3.json.
Setiap angka di berkas keluaran disertai nama berkas sumbernya (provenans), sehingga
tabel naskah dapat ditelusuri dan dibuat ulang (Reviewer 3, komentar 4).
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import re

from pembanding.tabel import LABEL, _baca, _ms, _stdout_aman, p_dua_sisi, t_kritis, welch

# Angka naskah Revisi 2 -- hanya untuk dibandingkan, BUKAN untuk dipakai.
NASKAH_R2 = {
    "beku_mAP50": 0.5890, "beku_mAP5095": 0.3946,
    "beku_restorasi_mAP50": 0.6476, "beku_restorasi_mAP5095": 0.4441,
    "tabel7_mAP50": [0.6576, 0.6603, 0.6498, 0.6551, 0.6534],
    "tabel7_mAP5095": [0.4189, 0.4211, 0.4144, 0.4176, 0.4163],
    "tabel8_bersih_beku": 0.9272, "tabel8_bersih_adaptasi": 0.9267,
    "tabel6_update_per_titik": {498: 23, 996: 46, 1494: 70, 1992: 93, 2490: 117, 2988: 141,
                                3486: 164, 3984: 188, 4482: 212, 4980: 235, 5478: 258, 5985: 281},
}
NASKAH_R2_T6_AKHIR = (0.7834, 0.5959, 0.6576, 0.4189)
NASKAH_R2_T9 = {  # (P, R, mAP50) persis seperti tercetak di Tabel 9 naskah Revisi 2
    "penuh": (0.7834, 0.5959, 0.6576), "no_anchor": (0.6665, 0.5075, 0.5386),
    "no_restore": (0.7458, 0.5307, 0.5648), "no_replay": (0.7894, 0.6064, 0.5697),
    "no_kd": (0.7145, 0.5677, 0.5779), "lr_const": (0.8205, 0.6037, 0.5841),
    "kontrol": (0.7525, 0.5552, 0.5890), "no_cross_kd": (0.7599, 0.5353, 0.5962),
    "no_ccmr": (0.7693, 0.5972, 0.5985), "det_w_const": (0.7275, 0.5614, 0.6091),
    "no_bn_adapt": (0.7648, 0.5957, 0.6148), "scope_head": (0.7769, 0.5596, 0.6204),
    "min_sources1": (0.7293, 0.5895, 0.6240), "no_guard": (0.7605, 0.5925, 0.6501),
}
MEMBANDING_R = ("mt_r", "sfod_fixed_r", "rtsfod_r")


def _f(x, nd=4):
    return "-" if x is None else f"{x:.{nd}f}"


def _pm(vals, nd=4):
    m, s = _ms(vals)
    if m is None:
        return "-"
    return f"{m:.{nd}f}" if s is None else f"{m:.{nd}f} ± {s:.{nd}f}"


def _satu_sampel(xs, c):
    """Selisih rerata(xs) - c terhadap kontrol deterministik c (uji-t satu sampel)."""
    n = len(xs)
    m = sum(xs) / n
    if n < 2:
        return m - c, None, None
    sd = math.sqrt(sum((x - m) ** 2 for x in xs) / (n - 1))
    se = sd / math.sqrt(n)
    if se == 0:
        return m - c, (m - c, m - c), None
    tc = t_kritis(n - 1)
    return m - c, (m - c - tc * se, m - c + tc * se), p_dua_sisi(abs((m - c) / se), n - 1)


def _berpasangan(a: dict, b: dict):
    """Selisih berpasangan per seed (a - b) untuk seed yang ada di keduanya."""
    s = sorted(set(a) & set(b))
    if not s:
        return None
    d = [a[k] - b[k] for k in s]
    m, ci, p = _satu_sampel(d, 0.0)
    return {"seeds": s, "diff": m, "ci": ci, "p": p, "per_seed": d}


def _teks_uji(d, ci, p, skala=100.0):
    t = f"{d * skala:+.2f}"
    if ci:
        t += f" [{ci[0] * skala:+.2f}, {ci[1] * skala:+.2f}]"
    if p is not None:
        t += f", p = {'< 0.001' if p < 0.001 else f'{p:.3f}'}"
    return t


def _per_seed(E, metode, kunci):
    return {e["seed"]: e[kunci] for e in E.get(metode, []) if e.get(kunci) is not None}


def _muat_json(p):
    try:
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def main(argv=None):
    _stdout_aman()
    ap = argparse.ArgumentParser()
    ap.add_argument("--pembanding", default="runs/pembanding")
    ap.add_argument("--promo", default="runs/revisi3/promo")
    ap.add_argument("--silang-glob", default="runs/revisi3/silang_s*.json")
    ap.add_argument("--audit-dir", default="runs/audit_pl")
    ap.add_argument("--utama", default="runs/deploy/utama.json")
    ap.add_argument("--ablasi", default="runs/ablasi/ablasi.json")
    ap.add_argument("--out", default="runs/revisi3/TABEL_REVISI3.md")
    ap.add_argument("--salin-ke", default="revisi3/hasil",
                    help="salinan hasil di folder yang ikut git (runs/ di-.gitignore); '' = tanpa salinan")
    a = ap.parse_args(argv)

    L, J = [], {}
    P = L.append
    E = _baca(a.pembanding) if os.path.isdir(a.pembanding) else {}
    if not E:
        raise SystemExit(f"Tidak ada JSON di {a.pembanding}; jalankan pembanding.driver dulu.")

    # ------------------------------------------------------------------ provenans
    P("# Tabel Revisi 3 — dibangkitkan dari keluaran run\n")
    P("Setiap angka di bawah dibaca langsung dari berkas run. Kolom *sumber* menyebut berkasnya.\n")
    P("## 0. Provenans dan pemeriksaan kesebangunan\n")
    P("| Metode | Seed | Berkas | mAP50 | mAP50-95 | Retensi bersih (400) |")
    P("|---|---|---|---|---|---|")
    for m in sorted(E):
        if m.startswith("_"):
            continue
        for e in sorted(E[m], key=lambda e: (e["seed"] is None, e["seed"])):
            P(f"| {m} | {e['seed']} | {e['file']} | {_f(e['mAP50'])} | {_f(e['mAP5095'])} | {_f(e.get('retensi'))} |")
    beku = _ms([e["mAP50"] for e in E.get("beku", [])])[0]
    br = (E.get("_beku_restorasi") or [None])[0]
    P("")
    if beku is not None:
        ok = abs(beku - NASKAH_R2["beku_mAP50"]) <= 0.002
        P(f"- Kontrol beku mAP50 = {beku:.4f} (naskah 0.5890): **{'SAMA' if ok else 'BEDA — hentikan, harness tidak sebangun'}**")
    if br:
        ok = abs(br["mAP50"] - NASKAH_R2["beku_restorasi_mAP50"]) <= 0.002
        P(f"- Beku + restorasi saat inferensi mAP50 = {br['mAP50']:.4f} / mAP50-95 = {br['mAP5095']:.4f} "
          f"(naskah 0.6476 / 0.4441): **{'SAMA' if ok else 'BEDA'}**")
    P("")

    # ------------------------------------------------------------------ U1: tabel perbandingan
    P("## 1. Perbandingan head-to-head (U1)\n")
    P("Dibuat oleh `pembanding.tabel` dari berkas yang sama; lihat juga `runs/pembanding/tabel_pembanding.md`.\n")
    from pembanding import tabel as T
    T.main(["--out-dir", a.pembanding])
    mdp = os.path.join(a.pembanding, "tabel_pembanding.md")
    if os.path.isfile(mdp):
        with open(mdp, encoding="utf-8") as f:
            P(f.read())

    # ------------------------------------------------------------------ U2: dekomposisi
    P("## 2. Dekomposisi gain dan baseline self-training dengan restorasi yang sama (U2)\n")
    ng50 = _per_seed(E, "ngabudi", "mAP50")
    ng95 = _per_seed(E, "ngabudi", "mAP5095")
    ngR = _per_seed(E, "ngabudi", "R")
    J["ngabudi_seeds"] = sorted(ng50)
    P("| Konfigurasi | Restorasi | n | P | R | mAP50 | mAP50-95 | Retensi bersih |")
    P("|---|---|---|---|---|---|---|---|")
    if "beku" in E:
        eb = E["beku"][0]
        P(f"| Frozen | tidak | 1 | {_f(eb['P'])} | {_f(eb['R'])} | {_f(eb['mAP50'])} | {_f(eb['mAP5095'])} | {_f(eb.get('retensi'))} |")
    if br:
        P(f"| Frozen + restorasi saat inferensi | saat inferensi | 1 | {_f(br['P'])} | {_f(br['R'])} | {_f(br['mAP50'])} | {_f(br['mAP5095'])} | - |")
    for m in MEMBANDING_R + ("ngabudi",):
        if m not in E:
            continue
        es = E[m]
        rest = "teacher (pseudo-label)" if m != "ngabudi" else "teacher/anchor (pseudo-label)"
        P(f"| {LABEL.get(m, (m,))[0]} | {rest} | {len(es)} | {_pm([e['P'] for e in es])} | "
          f"{_pm([e['R'] for e in es])} | {_pm([e['mAP50'] for e in es])} | "
          f"{_pm([e['mAP5095'] for e in es])} | {_pm([e['retensi'] for e in es if e.get('retensi') is not None])} |")
    P("")
    P("| Perbandingan | Metrik | Selisih (poin) [95% CI], p |")
    P("|---|---|---|")
    if ng50 and br:
        for nama, vals, c in (("mAP50", list(ng50.values()), br["mAP50"]),
                              ("mAP50-95", list(ng95.values()), br["mAP5095"]),
                              ("Recall", list(ngR.values()), br["R"])):
            d, ci, p = _satu_sampel(vals, c)
            P(f"| NGABUDI − (Frozen + restorasi saat inferensi) | {nama} | {_teks_uji(d, ci, p)} |")
            J[f"ngabudi_vs_restorasi_{nama}"] = [d, ci, p]
    if ng50 and "beku" in E:
        for nama, vals, c in (("mAP50", list(ng50.values()), E["beku"][0]["mAP50"]),
                              ("mAP50-95", list(ng95.values()), E["beku"][0]["mAP5095"])):
            d, ci, p = _satu_sampel(vals, c)
            P(f"| NGABUDI − Frozen | {nama} | {_teks_uji(d, ci, p)} |")
    for m in MEMBANDING_R:
        if m not in E or not ng50:
            continue
        for nama, kunci in (("mAP50", "mAP50"), ("mAP50-95", "mAP5095")):
            x = list(_per_seed(E, "ngabudi", kunci).values())
            y = list(_per_seed(E, m, kunci).values())
            d, ci, p, _ = welch(x, y)
            P(f"| NGABUDI − {LABEL.get(m, (m,))[0]} (Welch) | {nama} | {_teks_uji(d, ci, p)} |")
            pr = _berpasangan(_per_seed(E, "ngabudi", kunci), _per_seed(E, m, kunci))
            if pr and len(pr["seeds"]) >= 2:
                P(f"| NGABUDI − {LABEL.get(m, (m,))[0]} (berpasangan, seed {pr['seeds']}) | {nama} | "
                  f"{_teks_uji(pr['diff'], pr['ci'], pr['p'])} |")
    P("")

    # ------------------------------------------------------------------ U3: promosi
    P("## 3. Ablasi promosi student-only box, closed-loop (U3)\n")
    Ep = _baca(a.promo) if os.path.isdir(a.promo) else {}
    if Ep.get("ngabudi"):
        on50 = _per_seed(Ep, "ngabudi", "mAP50")
        on95 = _per_seed(Ep, "ngabudi", "mAP5095")
        onR = _per_seed(Ep, "ngabudi", "retensi")
        P("| Seed | Promosi | P | R | mAP50 | mAP50-95 | Retensi bersih | Berkas |")
        P("|---|---|---|---|---|---|---|---|")
        for s in sorted(set(on50) | set(ng50)):
            for nama, EE in (("OFF", E), ("ON", Ep)):
                e = next((x for x in EE.get("ngabudi", []) if x["seed"] == s), None)
                if e:
                    P(f"| {s} | {nama} | {_f(e['P'])} | {_f(e['R'])} | {_f(e['mAP50'])} | {_f(e['mAP5095'])} | "
                      f"{_f(e.get('retensi'))} | {e['file']} |")
        P("")
        for nama, x, y in (("mAP50", on50, ng50), ("mAP50-95", on95, ng95),
                           ("Retensi bersih", onR, _per_seed(E, "ngabudi", "retensi"))):
            pr = _berpasangan(x, y)
            if pr:
                P(f"- Promosi ON − OFF, {nama} (berpasangan, seed {pr['seeds']}): "
                  f"{_teks_uji(pr['diff'], pr['ci'], pr['p'])} poin; per seed "
                  + ", ".join(f"{d * 100:+.2f}" for d in pr["per_seed"]))
                J[f"promosi_{nama}"] = pr
    else:
        P(f"_Belum ada hasil di {a.promo}. Jalankan langkah E4 di PANDUAN_REVISI3.md._")
    P("")

    # ------------------------------------------------------------------ Tabel 8 baru
    P("## 4. Evaluasi lintas-kondisi pada subset 400 citra (pengganti Tabel 8)\n")
    fs = sorted(glob.glob(a.silang_glob))
    if fs:
        acc = {}
        for p in fs:
            o = _muat_json(p)
            if not o:
                continue
            for r in o.get("rows", []):
                acc.setdefault(r["variant"], {"base": [], "adapted": []})
                acc[r["variant"]]["base"].append(r["base"]["mAP"])
                acc[r["variant"]]["adapted"].append(r["adapted"]["mAP"])
        P(f"Sumber: {', '.join(os.path.basename(p) for p in fs)}\n")
        P("| Kondisi | Base | Adapted (mean ± SD) | Selisih [95% CI] |")
        P("|---|---|---|---|")
        for v, d in acc.items():
            diffs = [x - y for x, y in zip(d["adapted"], d["base"])]
            dd, ci, p = _satu_sampel(diffs, 0.0)
            P(f"| {v} | {_f(d['base'][0])} | {_pm(d['adapted'])} | {_teks_uji(dd, ci, p)} |")
    else:
        P(f"_Belum ada berkas {a.silang_glob}. Jalankan langkah lintas-kondisi di PANDUAN_REVISI3.md._")
    P("")

    # ------------------------------------------------------------------ T1 / T2
    P("## 5. Audit pseudo-label: T1 (penyebut) dan T2 (jumlah update)\n")
    rk = sorted(glob.glob(os.path.join(a.audit_dir, "*_pl_ringkasan.json")))
    for p in rk:
        o = _muat_json(p) or {}
        t = o.get("total", {})
        n = t.get("n_dipakai")
        semua, dinilai = t.get("n_tunggal_tinggi"), t.get("n_tunggal_tinggi_dinilai")
        P(f"**{os.path.basename(p)}** — frame dianalisis: {n}; student-only (skor ≥ 0.30) semua: {semua}; "
          f"dapat dinilai (di luar DontCare): {dinilai}; di DontCare: "
          f"{(semua - dinilai) if (semua is not None and dinilai is not None) else '-'}.")
        if n and semua is not None:
            P(f"- Laju semua box = {100 * semua / n:.1f} per 100 frame (angka Tabel 10); "
              f"laju box yang dapat dinilai = {100 * dinilai / n:.1f} per 100 frame (konsisten dengan Tabel 11).")
        J.setdefault("audit", {})[os.path.basename(p)] = {"n_dipakai": n, "tt_semua": semua, "tt_dinilai": dinilai}
    logs = sorted(glob.glob(os.path.join(a.audit_dir, "*.pl.jsonl")))
    for lp in logs:
        upd = []
        with open(lp, encoding="utf-8") as f:
            for line in f:
                try:
                    o = json.loads(line)
                except Exception:
                    continue
                if o.get("type") == "update":
                    upd.append(int(o["i"]))
        P(f"\n**{os.path.basename(lp)}** — {len(upd)} update tercatat.")
        P("| Gambar diproses | Update kumulatif run audit | Tabel 6 naskah R2 |")
        P("|---|---|---|")
        for k, v in NASKAH_R2["tabel6_update_per_titik"].items():
            P(f"| {k} | {sum(1 for i in upd if i < k)} | {v} |")
    s0 = next((e for e in E.get("ngabudi", []) if e["seed"] == 0), None)
    if s0:
        o = _muat_json(os.path.join(a.pembanding, s0["file"])) or {}
        rows = [r for r in o.get("rows", []) if not r.get("comparator") and r.get("frames")]
        if rows:
            P(f"\nRun NGABUDI seed 0 harness ({s0['file']}): "
              + "; ".join(f"{r['frames']} gambar → {r['updates']} update" for r in rows))
    aj = sorted(glob.glob(os.path.join(a.audit_dir, "*_audit.json")))
    for p in aj:
        o = _muat_json(p) or {}
        rows = [r for r in o.get("rows", []) if not r.get("comparator")]
        if rows:
            fin = rows[-1]
            P(f"\nRun audit ({os.path.basename(p)}): akhir {fin.get('frames')} gambar, {fin.get('updates')} update, "
              f"{fin.get('steps')} langkah, mAP50 {_f(fin.get('mAP'))}, mAP50-95 {_f(fin.get('mAP_50_95'))}.")
    P("")

    # ------------------------------------------------------------------ naskah R2 vs run
    P("## 6. Angka naskah Revisi 2 vs keluaran run (wajib dibaca sebelum menulis)\n")
    if ng50:
        P(f"- Tabel 7 naskah: {_pm(NASKAH_R2['tabel7_mAP50'])} mAP50 (5 seed). "
          f"Run harness: {_pm(list(ng50.values()))} (seed {sorted(ng50)}).")
        P(f"- Tabel 7 naskah: {_pm(NASKAH_R2['tabel7_mAP5095'])} mAP50-95. Run harness: {_pm(list(ng95.values()))}.")
    rr = [e.get("retensi") for e in E.get("ngabudi", []) if e.get("retensi") is not None]
    if rr:
        P(f"- Tabel 8 naskah: retensi bersih model teradaptasi 0.9267 (seed 0). Run harness: {_pm(rr)}.")
    P("- Gunakan angka run di naskah Revisi 3; angka naskah Revisi 2 yang tidak dapat ditelusuri ke berkas run harus diganti dan perubahannya disebutkan di response letter.")

    # ------------------------------------------------------------------ Tabel 6 (run utama)
    P("\n## 7. Tabel 6 — kurva run utama\n")
    u = _muat_json(a.utama)
    if u:
        P(f"Sumber: {a.utama} (versi {u.get('version')}, profil {(u.get('protokol') or {}).get('profile')}, "
          f"trigger {u.get('trigger_frames')}, n_stream {u.get('n_stream')}, n_eval {u.get('n_eval')})\n")
        P("| Baris | Gambar | Update | Langkah | P | R | mAP50 | mAP50-95 |")
        P("|---|---|---|---|---|---|---|---|")
        for r in u.get("rows", []):
            P(f"| {r.get('label')} | {r.get('frames')} | {r.get('updates')} | {r.get('steps')} | {_f(r.get('precision'))} | "
              f"{_f(r.get('recall'))} | {_f(r.get('mAP'))} | {_f(r.get('mAP_50_95'))} |")
        fin = [r for r in u.get("rows", []) if not r.get("comparator")][-1]
        beda = [abs(x - y) > 0.002 for x, y in zip((fin["precision"], fin["recall"], fin["mAP"], fin["mAP_50_95"]),
                                                    NASKAH_R2_T6_AKHIR)]
        P(f"\nBaris akhir run utama vs Tabel 6 naskah R2 {NASKAH_R2_T6_AKHIR}: "
          f"**{'BEDA' if any(beda) else 'SAMA'}**")
    else:
        P(f"_Tidak ada {a.utama}._")

    # ------------------------------------------------------------------ Ablasi
    P("\n## 8. Ablasi — keluaran tools.jalankan_ablasi vs Tabel 9 naskah R2\n")
    ab = _muat_json(a.ablasi)
    if ab and ab.get("hasil"):
        ref = ab.get("ref_mAP")
        P(f"Sumber: {a.ablasi} (baris penuh = run utama {ab.get('utama')}, mAP50 {_f(ref)})\n")
        P("| Baris | Run: P / R / mAP50 | Δ thd penuh (run) | Naskah R2: P / R / mAP50 | Status |")
        P("|---|---|---|---|---|")
        for nm, h in ab["hasil"].items():
            if "mAP" not in h:
                continue
            run = (h["precision"], h["recall"], h["mAP"])
            nk = NASKAH_R2_T9.get(nm)
            st = "-" if nk is None else ("SAMA" if all(abs(x - y) <= 0.002 for x, y in zip(run, nk)) else "**BEDA**")
            d = "-" if nm == "penuh" or ref is None else f"{h['mAP'] - ref:+.4f}"
            P(f"| {nm} | {run[0]:.4f} / {run[1]:.4f} / {run[2]:.4f} | {d} | "
              + ("-" if nk is None else f"{nk[0]:.4f} / {nk[1]:.4f} / {nk[2]:.4f}") + f" | {st} |")
    else:
        P(f"_Tidak ada {a.ablasi}._")

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    with open(os.path.splitext(a.out)[0] + ".json", "w", encoding="utf-8") as f:
        json.dump(J, f, indent=2, default=str)
    print("\n".join(L))
    print(f"\n-> {a.out}")
    if a.salin_ke:
        import shutil
        os.makedirs(a.salin_ke, exist_ok=True)
        for src in (a.out, os.path.splitext(a.out)[0] + ".json"):
            shutil.copyfile(src, os.path.join(a.salin_ke, os.path.basename(src)))
        print(f"-> salinan di {a.salin_ke}/ (commit + push folder ini untuk mengirim hasil)")


if __name__ == "__main__":
    main()
