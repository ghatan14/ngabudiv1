"""Satu perintah untuk seluruh tabel ablasi.

    # 1) jalankan tabel utama sekali, simpan JSON-nya
    python -m experiments.deploy_sim --weights runs/base/yolo26s_kitti.pt \
        --stream data/kitti/training/image_2 --eval-root data/kitti \
        --shift 0.4 --trigger-frames 20 --checkpoints 12 \
        --eval-restored --save-adapted runs/deploy/adapted.pt \
        --out runs/deploy/utama.json

    # 2) SATU perintah untuk semua baris ablasi
    python -m tools.jalankan_ablasi --utama runs/deploy/utama.json

Keluaran: `runs/ablasi/<nama>.json` per baris, plus `runs/ablasi/tabel_ablasi.md`
dan `.csv` yang siap disalin ke naskah.

=============================================================================
KENAPA PROTOKOLNYA DIBACA DARI JSON, BUKAN DIKETIK ULANG
=============================================================================
Ablasi hanya sah bila SEMUA hal selain komponen yang diablasikan identik. Ada
satu argumen yang jebakannya tidak kelihatan: `--checkpoints`. Ia bukan sekadar
jumlah titik evaluasi -- ia menentukan berapa segmen task yang dibuat, dan
lewat itu anggaran update per segmen serta masa tenggang rollback guard.
Menjalankan baris ablasi dengan `--checkpoints 1` (yang menggoda, karena hanya
angka akhir yang dibutuhkan) diam-diam mengubah perilaku guard, dan selisih
yang terukur bukan lagi milik komponen yang diablasikan.

Karena itu alat ini membaca blok `protokol` dari JSON run utama dan menyusun
ulang perintahnya, alih-alih meminta Anda mengetiknya kembali. Satu-satunya
yang berbeda antar baris adalah bendera ablasinya.

=============================================================================
CATATAN OPERASIONAL
=============================================================================
* Tiap baris dijalankan sebagai PROSES TERPISAH. Satu baris yang gagal atau
  kehabisan memori tidak menjatuhkan sisanya, dan tidak ada state CUDA maupun
  konfigurasi yang bocor antar baris.
* `--resume` (menyala secara default) melewati baris yang JSON-nya sudah ada,
  sehingga run yang terputus dapat dilanjutkan tanpa mengulang.
* Baris `kontrol` BUKAN ablasi. Ia protokol identik dengan pembaruan student
  dimatikan, dan hasilnya harus sama dengan baseline dalam batas derau. Baris
  itulah yang membuktikan protokol evaluasinya tidak bocor.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

ROOT = os.path.abspath(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

# nama -> (bendera tambahan, keterangan untuk tabel)
ABLASI: dict[str, tuple[list[str], str]] = {
    "no_cross_kd":  (["--no-cross-kd"],
                     "Tanpa penyelarasan lintas-domain"),
    "no_restore":   (["--no-restore"],
                     "Tanpa restorasi fotometrik"),
    "no_anchor":    (["--no-anchor"],
                     "Tanpa sumber jangkar"),
    "no_bn_adapt":  (["--no-bn-adapt"],
                     "Tanpa adaptasi statistik BatchNorm"),
    "no_replay":    (["--no-replay"],
                     "Tanpa memori AdaER"),
    "min_sources1": (["--min-sources", "1"],
                     "Tanpa gerbang dua sumber"),
    "lr_const":     (["--lr-schedule", "const"],
                     "Tanpa penjadwalan laju belajar"),
    "det_w_const":  (["--det-weight-final", "1.0"],
                     "Tanpa peluruhan bobot L_det"),
    "scope_head":   (["--adapt-scope", "head"],
                     "Lingkup adaptasi head (bukan backbone)"),
    "no_kd":        (["--no-kd"],
                     "Tanpa distilasi"),
    "no_guard":     (["--no-guard"],
                     "Tanpa rollback guard"),
    "no_ccmr":      (["--no-ccmr"],
                     "Tanpa seleksi C-CMR"),
    "kontrol":      (["--no-adapt"],
                     "KONTROL: pembaruan student dimatikan"),
}

# Urutan yang disarankan bila hanya sebagian dijalankan: empat komponen dengan
# dampak terbesar lebih dulu, kontrol selalu ikut karena ia tidak opsional.
INTI = ["no_cross_kd", "no_restore", "no_anchor", "no_replay", "kontrol"]


def base_cmd(u: dict, python: str, module: str) -> list[str]:
    """Susun ulang perintah run utama dari provenans protokolnya."""
    p = u.get("protokol") or {}
    if not p:
        raise SystemExit(
            "JSON run utama tidak memuat blok `protokol`. Berkas itu ditulis\n"
            "oleh versi lama. Jalankan ulang tabel utama dengan kode terbaru\n"
            "(v2.9.8+) supaya protokolnya tercatat, lalu ulangi perintah ini.")
    # Lebih baik berhenti dengan pesan yang bisa dibaca daripada KeyError di
    # tengah penyusunan perintah. Kunci-kunci ini wajib ada; ketiadaannya
    # berarti JSON-nya bukan keluaran deploy_sim atau sudah disunting.
    for k in ("weights", "stream", "shift", "trigger_frames", "passes"):
        if k not in u:
            raise SystemExit(
                f"JSON run utama tidak memuat kunci `{k}`. Berkas ini sepertinya\n"
                "bukan keluaran experiments.deploy_sim yang utuh. Tunjuk --utama\n"
                "ke JSON hasil run tabel utama, bukan ke berkas lain.")
    if "eval_split" not in p:
        raise SystemExit(
            "Blok `protokol` tidak lengkap (`eval_split` hilang). Jalankan ulang\n"
            "tabel utama dengan kode terbaru sebelum menjalankan ablasi.")
    c = [python, "-m", module,
         "--weights", u["weights"], "--stream", u["stream"],
         "--eval-split", p["eval_split"],
         "--shift", str(u["shift"]),
         "--trigger-frames", str(u["trigger_frames"]),
         "--passes", str(u["passes"]),
         "--checkpoints", str(p.get("checkpoints", 12)),
         "--profile", p.get("profile", "domain")]
    root = os.path.dirname(os.path.dirname(u["stream"]))
    if os.path.isdir(root):
        c += ["--eval-root", root]
    if p.get("val_list"):
        c += ["--val-list", p["val_list"]]
    for k, flag in (("max_eval", "--max-eval"), ("max_frames", "--max-frames")):
        if p.get(k):
            c += [flag, str(p[k])]
    if p.get("temporal"):
        c += ["--temporal"]
    if p.get("single_task"):
        c += ["--single-task"]
    if p.get("drift_early_frac"):
        c += ["--drift-early-frac", str(p["drift_early_frac"])]
    if p.get("replay_pool_random"):
        c += ["--replay-pool-random", str(p["replay_pool_random"])]
    return c


def final_row(path: str) -> dict | None:
    try:
        with open(path) as f:
            d = json.load(f)
    except Exception:
        return None
    rows = [r for r in d.get("rows", []) if not r.get("comparator")]
    if len(rows) < 2:
        return None
    return {"precision": rows[-1]["precision"], "recall": rows[-1]["recall"],
            "mAP": rows[-1]["mAP"], "mAP_50_95": rows[-1]["mAP_50_95"],
            "updates": rows[-1]["updates"], "steps": rows[-1]["steps"],
            "baseline_mAP": rows[0]["mAP"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--utama", default="runs/deploy/utama.json")
    ap.add_argument("--out-dir", default="runs/ablasi")
    ap.add_argument("--only", default=None,
                    help="daftar nama dipisah koma; 'inti' = lima baris "
                         f"terpenting ({', '.join(INTI)})")
    ap.add_argument("--skip", default=None)
    ap.add_argument("--no-resume", action="store_true",
                    help="jalankan ulang baris yang JSON-nya sudah ada")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--module", default="experiments.deploy_sim",
                    help="modul yang dijalankan tiap baris. Diubah hanya "
                         "untuk pengujian atau varian protokol.")
    # Bar progres tetap menyala secara bawaan: satu baris memakan puluhan
    # menit, dan tanpa bar tidak ada cara membedakan 'sedang bekerja' dari
    # 'menggantung'. Matikan hanya bila keluaran dialihkan ke berkas log
    # (nohup, tee), karena tqdm menulis ribuan baris ke berkas.
    ap.add_argument("--no-progress", action="store_true",
                    help="matikan bar progres di tiap baris; pakai bila "
                         "keluaran dialihkan ke berkas log")
    args = ap.parse_args()

    with open(args.utama) as f:
        u = json.load(f)

    from config.config_base import NGABUDI_VERSION
    if u.get("version") != NGABUDI_VERSION:
        print(f"[peringatan] run utama ditulis versi {u.get('version')}, "
              f"kode saat ini {NGABUDI_VERSION}. Baris ablasi akan memakai "
              f"kode SEKARANG, sehingga tidak sebanding dengan run utama.\n"
              f"             Jalankan ulang tabel utama sebelum melanjutkan.")

    if u.get("no_adapt"):
        raise SystemExit("--utama menunjuk ke run KONTROL (no_adapt=true), "
                         "bukan run penuh.")

    names = list(ABLASI)
    if args.only:
        names = (INTI if args.only.strip() == "inti"
                 else [n.strip() for n in args.only.split(",") if n.strip()])
    if args.skip:
        drop = {n.strip() for n in args.skip.split(",")}
        names = [n for n in names if n not in drop]
    bad = [n for n in names if n not in ABLASI]
    if bad:
        raise SystemExit(f"nama ablasi tidak dikenal: {bad}\n"
                         f"pilihan: {', '.join(ABLASI)}")

    os.makedirs(args.out_dir, exist_ok=True)
    cmd0 = base_cmd(u, args.python, args.module)

    print(f"[ablasi] {len(names)} baris, protokol disalin dari {args.utama}")
    print(f"[ablasi] protokol: shift={u['shift']} "
          f"trigger={u['trigger_frames']} checkpoints="
          f"{u['protokol']['checkpoints']} profil={u['protokol']['profile']}")
    print(f"[ablasi] baris penuh diambil dari run utama, tidak dijalankan ulang\n")

    hasil = {}
    full = final_row(args.utama)
    if full is None:
        raise SystemExit(f"tidak dapat membaca baris akhir dari {args.utama}")
    hasil["penuh"] = {"desc": "NGABUDI (penuh)", "flags": [], **full,
                      "status": "dari run utama"}

    durasi = []
    for i, nm in enumerate(names, 1):
        flags, desc = ABLASI[nm]
        out = os.path.join(args.out_dir, f"{nm}.json")
        cmd = cmd0 + flags + ["--out", out]
        if args.no_progress:
            cmd += ["--no-progress"]

        if args.dry_run:
            print(f"[{i}/{len(names)}] {nm}\n    {' '.join(cmd)}")
            continue
        if (not args.no_resume) and os.path.isfile(out):
            r = final_row(out)
            if r:
                print(f"[{i}/{len(names)}] {nm:<13} DILEWATI (sudah ada)  "
                      f"mAP50={r['mAP']:.4f}")
                hasil[nm] = {"desc": desc, "flags": flags, **r,
                             "status": "sudah ada"}
                continue

        eta = ""
        if durasi:
            sisa = (sum(durasi) / len(durasi)) * (len(names) - i + 1)
            eta = f"  (perkiraan sisa {sisa / 60:.0f} menit)"
        print(f"[{i}/{len(names)}] {nm:<13} {' '.join(flags):<26} "
              f"berjalan...{eta}", flush=True)

        t0 = time.time()
        proc = subprocess.run(cmd, cwd=ROOT)
        dt = time.time() - t0
        durasi.append(dt)

        r = final_row(out)
        if proc.returncode != 0 or r is None:
            print(f"    GAGAL (kode {proc.returncode}, {dt / 60:.1f} menit). "
                  f"Baris ini dilewati; sisanya tetap dijalankan.")
            hasil[nm] = {"desc": desc, "flags": flags,
                         "status": f"gagal (kode {proc.returncode})"}
            continue
        print(f"    selesai {dt / 60:.1f} menit  mAP50={r['mAP']:.4f}  "
              f"({r['mAP'] - hasil['penuh']['mAP']:+.4f} thd penuh)")
        hasil[nm] = {"desc": desc, "flags": flags, **r, "status": "ok"}

    if args.dry_run:
        return

    # ---------------- rangkum ----------------
    # Tabel selalu dirangkum dari SELURUH baris yang JSON-nya ada di --out-dir,
    # bukan hanya yang dijalankan pada invokasi ini. Tanpa ini, urutan yang
    # wajar -- `--only inti` dulu, sisanya kemudian -- menghasilkan tabel yang
    # hanya memuat batch terakhir, dan baris yang sudah dihitung terlihat
    # seolah hilang.
    for nm, (flags, desc) in ABLASI.items():
        if nm in hasil:
            continue
        r = final_row(os.path.join(args.out_dir, f"{nm}.json"))
        if r:
            hasil[nm] = {"desc": desc, "flags": flags, **r,
                         "status": "dari invokasi sebelumnya"}

    ref = hasil["penuh"]["mAP"]
    urut = [n for n in ABLASI if n in hasil]
    order = ["penuh"] + [n for n in urut if n != "kontrol"] + \
            (["kontrol"] if "kontrol" in hasil else [])

    lines = ["| Konfigurasi | Perintah | Precision | Recall | mAP50 | Δ mAP50 |",
             "|---|---|---|---|---|---|"]
    csv = ["nama,konfigurasi,perintah,precision,recall,mAP50,mAP50_95,"
           "delta_mAP50,update,langkah,status"]
    for nm in order:
        h = hasil[nm]
        fl = " ".join(h["flags"]) or "—"
        if "mAP" not in h:
            lines.append(f"| {h['desc']} | `{fl}` | — | — | — | {h['status']} |")
            csv.append(f"{nm},{h['desc']},{fl},,,,,,,,{h['status']}")
            continue
        d = "—" if nm == "penuh" else f"{h['mAP'] - ref:+.4f}"
        bold = "**" if nm == "penuh" else ""
        lines.append(f"| {bold}{h['desc']}{bold} | `{fl}` | {h['precision']:.4f} "
                     f"| {h['recall']:.4f} | {bold}{h['mAP']:.4f}{bold} | {d} |")
        csv.append(f"{nm},{h['desc']},{fl},{h['precision']},{h['recall']},"
                   f"{h['mAP']},{h['mAP_50_95']},"
                   f"{'' if nm == 'penuh' else round(h['mAP'] - ref, 4)},"
                   f"{h['updates']},{h['steps']},{h['status']}")

    md = os.path.join(args.out_dir, "tabel_ablasi.md")
    with open(md, "w") as f:
        f.write("**Tabel ablasi.** Seluruh baris memakai protokol, aliran "
                "adaptasi, himpunan evaluasi, dan anggaran optimisasi yang "
                "identik; hanya satu komponen dimatikan per baris.\n\n")
        f.write("\n".join(lines) + "\n")
    with open(os.path.join(args.out_dir, "tabel_ablasi.csv"), "w") as f:
        f.write("\n".join(csv) + "\n")
    with open(os.path.join(args.out_dir, "ablasi.json"), "w") as f:
        json.dump({"utama": args.utama, "ref_mAP": ref, "hasil": hasil},
                  f, indent=2)

    print("\n" + "=" * 74)
    print("\n".join(lines))
    print("=" * 74)
    print(f"-> {md}  (+ .csv, ablasi.json)")

    if "kontrol" in hasil and "mAP" in hasil["kontrol"]:
        k = hasil["kontrol"]
        b = k["baseline_mAP"]
        print(f"\nKONTROL: mAP50 {k['mAP']:.4f} vs baseline {b:.4f} "
              f"(selisih {k['mAP'] - b:+.4f})")
        print("  Harus mendekati nol. Kalau tidak, protokol evaluasinya bocor\n"
              "  dan seluruh tabel utama tidak dapat ditafsirkan.")
    else:
        print("\nPERINGATAN: baris kontrol belum dijalankan. Baris itu tidak\n"
              "opsional -- tanpa ia, pembaca tidak dapat membedakan 'adaptasi\n"
              "bekerja' dari 'protokol evaluasinya bocor'.")

    turun = sorted((h for n, h in hasil.items()
                    if n not in ("penuh", "kontrol") and "mAP" in h),
                   key=lambda h: h["mAP"])
    if turun:
        t = turun[0]
        print(f"\nPenurunan terbesar: {t['desc']} "
              f"({t['mAP'] - ref:+.4f} mAP50) -> penyumbang utama perolehan.")


if __name__ == "__main__":
    main()
