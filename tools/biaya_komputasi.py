"""Table 7 -- biaya komputasi dan kelayakan real-time.

    python -m tools.biaya_komputasi \
        --weights runs/base/yolo26s_kitti.pt \
        --adapted runs/deploy/adapted.pt \
        --stream data/kitti/training/image_2 \
        --utama runs/deploy/utama.json \
        --out runs/deploy/biaya.json

Keluaran: `runs/deploy/tabel_biaya.md` (+ `.csv`, `.json`).

=============================================================================
MODEL MANA YANG DIUKUR
=============================================================================
Keduanya, bila `--adapted` diberikan -- dan memang harus diberikan.

Adaptasi hanya mengubah NILAI bobot (backbone, neck, dan affine BN); ia tidak
mengubah arsitektur, jumlah parameter, maupun jumlah operasi. Secara teori
latensinya karena itu identik. Tetapi "secara teori identik" adalah klaim, dan
klaim yang tidak diukur adalah klaim yang tidak dapat dipertahankan. Mengukur
keduanya mengubahnya menjadi hasil: adaptasi tidak menambah biaya inferensi
sepeser pun, dan itu justru salah satu hal yang ingin Anda tunjukkan.

Angka yang dikutip di naskah sebagai kinerja sistem haruslah baris model
TERADAPTASI, karena itulah model yang di-deploy. Melaporkan model dasar berarti
melaporkan kecepatan model yang bukan kontribusi Anda.

=============================================================================
TOPOLOGI YANG DIUKUR: TERFUSI, BUKAN APA ADANYA
=============================================================================
`YOLO26Student` memanggil `disable_fusion()` pada model latih DAN model EMA,
karena Conv+BN yang sudah terfusi tidak bisa dilatih maupun di-EMA. Konsekuensi
yang tidak kelihatan: selama patch itu terpasang, inferensi berjalan pada
topologi LATIH -- 114 lapis BatchNorm masih berdiri sendiri.

Sistem yang benar-benar di-deploy tidak akan berjalan begitu; ia memfusikan
Conv+BN lebih dulu. Pengukuran mentah karena itu melaporkan angka yang lebih
lambat daripada yang dapat dicapai, dan reviewer yang membandingkannya dengan
angka FPS YOLO yang terbit akan menemukan sistem Anda tampak lambat tanpa
alasan.

Alat ini karena itu MEMFUSIKAN model lebih dulu (`--tanpa-fusi` untuk
mematikannya) dan menyebutkan topologinya di keterangan tabel. Fusi bersifat
in-place dan merusak kemampuan latih, jadi tiap varian dimuat dari checkpoint
yang segar -- alat ini tidak boleh dipakai menghasilkan model untuk dilatih
lagi.

=============================================================================
KENAPA ANGKA INI TIDAK DIAMBIL BEGITU SAJA DARI RUN ADAPTASI
=============================================================================
`deploy_sim` sudah mencetak blok BIAYA KOMPUTASI, dan angkanya benar untuk apa
yang diukurnya: RERATA sepanjang run. Untuk klaim real-time, rerata itu punya
tiga cacat yang semuanya mengarah ke sisi yang merugikan Anda bila ditanya
reviewer:

1. **Pemanasan ikut terhitung.** Puluhan frame pertama menanggung autotune
   cuDNN dan pertumbuhan alokator. Rerata sepanjang run karena itu lebih
   lambat daripada laju tunak yang sebenarnya.
2. **Ada perebutan GPU.** Pada run adaptasi, student diukur sementara teacher
   dan langkah pembaruan memakai GPU yang sama. Yang terukur bukan latensi
   jalur deployment, melainkan latensi jalur deployment di bawah beban latih.
3. **Rerata menyembunyikan ekor.** Sistem real-time gagal pada persentil
   ke-99, bukan pada reratanya. Tanpa p95/p99, "30 FPS" tidak berarti tenggat
   selalu terpenuhi.

Alat ini karena itu mengukur ULANG jalur persepsi secara terisolasi -- batch 1,
pemanasan dibuang, sinkronisasi CUDA per frame, dengan persentil -- dan
MENGAMBIL biaya jalur pembelajaran dari instrumentasi run sungguhan (`--utama`),
karena biaya itu memang teramortisasi dan reratanya sudah tepat.

=============================================================================
YANG SEBENARNYA DIKLAIM
=============================================================================
Klaim "efisiensi komputasi bagi aplikasi real-time" TIDAK berarti seluruh
sistem berjalan pada laju kamera. Yang harus memenuhi tenggat hanyalah JALUR
PERSEPSI: student memprediksi setiap frame. Teacher dan pembaruan bobot adalah
jalur PEMBELAJARAN -- ia jarang, teramortisasi, dan pada sistem nyata berjalan
di utas latar.

Alat ini melaporkan keduanya secara terpisah, plus laju efektif bila keduanya
dijalankan SEBARIS (seperti pada eksperimen ini) supaya perbedaannya tidak
tersembunyi. Menyebut angka gabungan sebagai "FPS sistem" akan salah; menyebut
angka persepsi tanpa menyebut biaya pembelajaran juga salah.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import statistics
import sys
import time

import numpy as np

ROOT = os.path.abspath(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from config.config_base import (NGABUDI_VERSION, default_config,  # noqa: E402
                                domain_adaptation_profile)
from core.progress import pbar  # noqa: E402
from core.types import Frame  # noqa: E402
from data.shift import PhotometricShift  # noqa: E402

IMG_EXT = (".png", ".jpg", ".jpeg")


# ------------------------------------------------------------------------- #
def _sync():
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.synchronize()
    except Exception:
        pass


def _now() -> float:
    _sync()
    return time.perf_counter()


def _ringkas(ms: list[float]) -> dict:
    """Ringkasan latensi. Persentil dibaca dari sampel, bukan diinterpolasi."""
    s = sorted(ms)
    n = len(s)

    def p(q: float) -> float:
        if n == 0:
            return float("nan")
        return s[min(n - 1, max(0, int(round(q * (n - 1)))))]

    return {"n": n,
            "mean": round(statistics.fmean(s), 3) if n else float("nan"),
            "sd": round(statistics.pstdev(s), 3) if n > 1 else 0.0,
            "min": round(s[0], 3) if n else float("nan"),
            "p50": round(p(0.50), 3), "p95": round(p(0.95), 3),
            "p99": round(p(0.99), 3),
            "max": round(s[-1], 3) if n else float("nan"),
            "fps_mean": round(1000.0 / max(statistics.fmean(s), 1e-6), 1) if n else 0.0,
            "fps_p99": round(1000.0 / max(p(0.99), 1e-6), 1) if n else 0.0}


def _platform() -> dict:
    """Latensi tak berarti tanpa menyebut perangkat kerasnya."""
    info = {"gpu": "cpu", "torch": "?", "cuda": "?"}
    try:
        import torch
        info["torch"] = torch.__version__
        if torch.cuda.is_available():
            info["gpu"] = torch.cuda.get_device_name(0)
            info["cuda"] = torch.version.cuda or "?"
            info["vram_total_gb"] = round(
                torch.cuda.get_device_properties(0).total_memory / 1024 ** 3, 1)
    except Exception:
        pass
    return info


def _kapasitas(student) -> dict:
    """Parameter, GFLOPs, presisi. Angka statis, bukan pengukuran."""
    out = {"imgsz": getattr(student, "imgsz", None)}
    try:
        net = student.yolo_ema.model
        out["params_M"] = round(sum(p.numel() for p in net.parameters()) / 1e6, 2)
        # Presisi dibaca dari bobot, tidak diasumsikan: menulis "FP32" pada
        # tabel sementara model berjalan half membuat angkanya tak dapat
        # direproduksi orang lain.
        out["presisi"] = str(next(net.parameters()).dtype).replace("torch.", "")
    except Exception:
        pass
    try:
        from ultralytics.utils.torch_utils import get_flops
        g = get_flops(student.yolo_ema.model, imgsz=student.imgsz)
        if g:
            out["gflops"] = round(float(g), 1)
    except Exception:
        pass
    return out


def _puncak_vram() -> float:
    try:
        import torch
        if torch.cuda.is_available():
            return round(torch.cuda.max_memory_allocated() / 1024 ** 2, 1)
    except Exception:
        pass
    return float("nan")


def _reset_vram():
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.empty_cache()
    except Exception:
        pass


def _n_bn(student) -> int:
    try:
        import torch.nn as nn
        return sum(1 for m in student.yolo_ema.model.modules()
                   if isinstance(m, nn.BatchNorm2d))
    except Exception:
        return -1


def _fusikan(student) -> bool:
    """Ubah ke topologi deployment: Conv+BN difusikan.

    Patch `disable_fusion` harus dilepas lebih dulu (ia membuat `fuse()` jadi
    no-op DAN `is_fused()` selalu True), dan predictor Ultralytics yang sudah
    ter-cache harus dibuang -- kalau tidak, panggilan berikutnya memakai
    backend lama dan fusinya tidak berpengaruh apa pun pada waktu terukur.
    """
    from core.torch_utils import without_fusion_patch
    net = student.yolo_ema.model
    try:
        with without_fusion_patch(net):
            net.fuse(verbose=False)
            student.yolo_ema.predictor = None
        return True
    except Exception as e:
        print(f"[biaya] fusi gagal ({type(e).__name__}: {e}); "
              f"diukur pada topologi latih.")
        return False


# ------------------------------------------------------------------------- #
def muat(cfg, weights: str):
    """Muat student SEGAR dari satu checkpoint.

    Tiap varian dimuat ulang karena fusi bersifat in-place: mengukur varian
    kedua pada objek yang sama akan mengukur model yang sudah difusikan varian
    pertama.
    """
    from student.yolo26_student import YOLO26Student
    import copy
    c = copy.deepcopy(cfg.student)
    c.weights = weights
    return YOLO26Student(c, cfg.student_classes)


def ukur_persepsi(student, imgs, warmup: int, no_progress: bool,
                  label: str) -> dict:
    for im in imgs[:warmup]:
        student.predict(im)
    _sync()
    _reset_vram()
    ms = []
    for im in pbar(imgs[warmup:], desc=label, disable=no_progress):
        t0 = _now()
        student.predict(im)
        ms.append(1000.0 * (_now() - t0))
    r = _ringkas(ms)
    r["puncak_vram_MB"] = _puncak_vram()
    return r


# ------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=None,
                    help="checkpoint model DASAR. Bawaan: dari --utama, atau config.")
    ap.add_argument("--adapted", default=None,
                    help="checkpoint model TERADAPTASI (keluaran --save-adapted). "
                         "Baris inilah yang dikutip sebagai kinerja sistem.")
    ap.add_argument("--stream", required=True,
                    help="folder citra untuk pengukuran (aliran adaptasi sudah cukup)")
    ap.add_argument("--utama", default=None,
                    help="JSON run utama; biaya jalur pembelajaran dan parameter "
                         "amortisasi dibaca dari sini")
    ap.add_argument("--frames", type=int, default=300,
                    help="jumlah frame yang diukur SETELAH pemanasan")
    ap.add_argument("--warmup", type=int, default=30,
                    help="frame pemanasan yang dibuang (autotune cuDNN, alokator)")
    ap.add_argument("--imgsz", type=int, default=0, help="0 = pakai config")
    ap.add_argument("--shift", type=float, default=0.0,
                    help="pergeseran fotometrik untuk pengukuran teacher; "
                         "restorasi hanya menyala pada citra tergeser")
    ap.add_argument("--tanpa-fusi", action="store_true",
                    help="ukur pada topologi LATIH (Conv+BN terpisah). Lebih "
                         "lambat dan bukan yang akan di-deploy; untuk pembanding.")
    ap.add_argument("--with-teacher", action="store_true",
                    help="ukur ulang jalur teacher juga (lambat, memuat VLOD)")
    ap.add_argument("--profile", default="domain")
    ap.add_argument("--out", default="runs/deploy/biaya.json")
    ap.add_argument("--no-progress", action="store_true")
    args = ap.parse_args()

    u = {}
    if args.utama:
        with open(args.utama) as f:
            u = json.load(f)
        if u.get("version") != NGABUDI_VERSION:
            print(f"[peringatan] run utama versi {u.get('version')}, kode "
                  f"{NGABUDI_VERSION}. Biaya pembelajaran diambil apa adanya.")

    cfg = default_config()
    if args.profile == "domain":
        domain_adaptation_profile(cfg)
    w_base = args.weights or u.get("weights") or cfg.student.weights
    if args.imgsz:
        cfg.student.imgsz = args.imgsz

    varian = [("dasar", w_base)]
    if args.adapted:
        varian.append(("teradaptasi", args.adapted))
    else:
        print("[catatan] --adapted tidak diberikan: yang terukur HANYA model\n"
              "          dasar. Angka yang dikutip di naskah sebagai kinerja\n"
              "          sistem seharusnya model teradaptasi. Berikan\n"
              "          --adapted runs/deploy/adapted.pt (keluaran\n"
              "          --save-adapted pada run utama).")

    for nama, path in varian:
        if not os.path.isfile(path):
            raise SystemExit(f"checkpoint '{nama}' tidak ditemukan: {path}")

    paths = sorted(q for q in glob.glob(os.path.join(args.stream, "*"))
                   if q.lower().endswith(IMG_EXT))
    if not paths:
        raise SystemExit(f"Tidak ada gambar di {args.stream}")
    need = args.warmup + args.frames
    if len(paths) < need:
        print(f"[catatan] hanya {len(paths)} gambar tersedia, diputar berulang "
              f"untuk mencapai {need} pengukuran.")
        paths = (paths * (need // len(paths) + 1))[:need]
    paths = paths[:need]

    import cv2

    print(f"[biaya] platform: {_platform()}")
    print(f"[biaya] topologi: "
          f"{'LATIH (Conv+BN terpisah)' if args.tanpa_fusi else 'DEPLOYMENT (terfusi)'}")

    shift = PhotometricShift(strength=args.shift) if args.shift > 0 else None

    # Citra dimuat dan didekode LEBIH DULU. Pembacaan berkas dan dekode
    # JPEG/PNG adalah biaya I/O; pada sistem nyata frame datang dari kamera,
    # bukan dari disk. Memasukkannya ke latensi inferensi akan mengukur
    # kecepatan disk, dan citra yang SAMA dipakai untuk semua varian supaya
    # perbandingannya adil.
    imgs = []
    for q in pbar(paths, desc="memuat", disable=args.no_progress):
        bgr = cv2.imread(q)
        if bgr is None:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        if shift is not None:
            rgb = shift(rgb)
        imgs.append(rgb)
    if len(imgs) < args.warmup + 10:
        raise SystemExit("Terlalu sedikit citra yang berhasil didekode.")

    hasil = {"version": NGABUDI_VERSION, "platform": _platform(),
             "protokol": {"frames": args.frames, "warmup": args.warmup,
                          "imgsz": cfg.student.imgsz, "batch": 1,
                          "shift": args.shift, "sumber": args.stream,
                          "io_dikecualikan": True, "sinkronisasi_cuda": True,
                          "topologi": ("latih" if args.tanpa_fusi
                                       else "deployment (terfusi)")},
             "persepsi": {}}

    # ---------------- jalur persepsi, per varian ----------------
    print("\n===== JALUR PERSEPSI (student, berjalan tiap frame) =====")
    for nama, path in varian:
        student = muat(cfg, path)
        bn_sebelum = _n_bn(student)
        terfusi = False if args.tanpa_fusi else _fusikan(student)
        r = ukur_persepsi(student, imgs, args.warmup, args.no_progress, nama)
        r.update({"weights": path, "terfusi": terfusi,
                  "batchnorm_sebelum": bn_sebelum, "batchnorm_sesudah": _n_bn(student)})
        kap = _kapasitas(student)
        hasil["persepsi"][nama] = r
        hasil.setdefault("model", {})[nama] = kap

        vram = r["puncak_vram_MB"]
        vram_txt = "—" if vram != vram else f"{vram:.0f} MB"
        print(f"  [{nama}] {os.path.basename(path)}")
        print(f"     rerata {r['mean']:.2f} ms ({r['fps_mean']:.1f} FPS)  "
              f"sd {r['sd']:.2f}   p50 {r['p50']:.2f}  p95 {r['p95']:.2f}  "
              f"p99 {r['p99']:.2f} ms ({r['fps_p99']:.1f} FPS pada p99)")
        print(f"     puncak VRAM {vram_txt}   parameter "
              f"{kap.get('params_M', '?')} M   GFLOPs {kap.get('gflops', '?')}   "
              f"presisi {kap.get('presisi', '?')}   BN {bn_sebelum}->{_n_bn(student)}")
        del student
        _reset_vram()

    # Varian yang dikutip sebagai kinerja sistem: yang teradaptasi bila ada.
    utama_nama = "teradaptasi" if "teradaptasi" in hasil["persepsi"] else "dasar"
    p = hasil["persepsi"][utama_nama]

    if len(varian) == 2:
        a, b = hasil["persepsi"]["dasar"], hasil["persepsi"]["teradaptasi"]
        d = b["mean"] - a["mean"]
        # Sebaran gabungan kedua pengukuran. Menyebut selisih sebagai "derau"
        # hanya sah bila ia memang berada di dalam sebaran itu; mencetak
        # kesimpulan yang sama apa pun datanya berarti kesimpulannya tidak
        # pernah diuji.
        sd_gab = ((a["sd"] ** 2 + b["sd"] ** 2) / 2) ** 0.5
        dalam_derau = abs(d) <= max(sd_gab, 1e-9)
        hasil["selisih_adaptasi_ms"] = round(d, 3)
        hasil["selisih_dalam_derau"] = bool(dalam_derau)
        hasil["sd_gabungan_ms"] = round(sd_gab, 3)
        print(f"\n  Selisih dasar vs teradaptasi: {d:+.2f} ms "
              f"({100 * d / max(a['mean'], 1e-6):+.1f}%), sd gabungan "
              f"{sd_gab:.2f} ms.")
        if dalam_derau:
            print("  Selisih berada DI DALAM sebaran pengukuran. Sesuai "
                  "harapan:\n  adaptasi mengubah nilai bobot, bukan arsitektur.")
        else:
            print("  Selisih MELEBIHI sebaran pengukuran. Arsitektur kedua "
                  "model\n  identik, jadi ini menandakan pengukurannya, bukan "
                  "modelnya:\n  perbesar --frames, tutup beban GPU lain, lalu "
                  "ulangi sebelum\n  angka ini dikutip.")

    # ---------------- jalur pembelajaran ----------------
    # Bawaan: diambil dari run sungguhan. Rerata memang metrik yang tepat di
    # sini -- biaya ini teramortisasi, bukan biaya yang harus memenuhi tenggat.
    bk = (u.get("biaya_komputasi") or {}) if u else {}
    belajar = {"sumber": args.utama if bk else None,
               "ms_teacher_per_frame": bk.get("ms_teacher_per_frame"),
               "ms_update_per_trigger": bk.get("ms_update_per_trigger"),
               "n_updates": bk.get("n_updates"), "n_frames": bk.get("n_frames")}

    if args.with_teacher:
        from teacher.teacher_subsystem import TeacherSubsystem
        student = muat(cfg, varian[-1][1])
        teacher = TeacherSubsystem(cfg)
        teacher.set_full_vocabulary()
        n_t = min(60, len(imgs) - args.warmup)
        for im in imgs[args.warmup:args.warmup + 5]:
            teacher.process(Frame(image=im, frame_id=0, source=""),
                            student=student)
        tms = []
        for i, im in enumerate(pbar(imgs[args.warmup:args.warmup + n_t],
                                    desc="teacher", disable=args.no_progress)):
            fr = Frame(image=im, frame_id=i, source="")
            sd = student.predict(im)
            t0 = _now()
            teacher.process(fr, student=student, student_dets=sd)
            tms.append(1000.0 * (_now() - t0))
        belajar["teacher_terukur"] = _ringkas(tms)
        belajar["ms_teacher_per_frame"] = belajar["teacher_terukur"]["mean"]
        del student, teacher
        _reset_vram()

    hasil["pembelajaran"] = belajar

    ms_t = belajar.get("ms_teacher_per_frame")
    ms_u = belajar.get("ms_update_per_trigger")
    trig = u.get("trigger_frames")
    if ms_t is not None:
        print("\n===== JALUR PEMBELAJARAN (jarang, dapat di latar) =====")
        # Pada implementasi ini teacher berjalan pada SETIAP frame aliran,
        # bukan hanya pada frame yang akhirnya dipakai melatih. Menyebutnya
        # "per frame yang dilabeli" membuat biayanya tampak lebih jarang
        # daripada kenyataan.
        print(f"   teacher   : {ms_t:8.2f} ms per frame aliran (berjalan tiap frame)")
        if ms_u is not None:
            print(f"   pembaruan : {ms_u:8.1f} ms per pemicuan"
                  + (f"  (pemicuan tiap {trig} frame)" if trig else ""))

    # ---------------- amortisasi ----------------
    if ms_t is not None and ms_u is not None and trig:
        per_frame_belajar = ms_t + ms_u / max(1, int(trig))
        sebaris = p["mean"] + per_frame_belajar
        hasil["amortisasi"] = {
            "varian": utama_nama, "trigger_frames": trig,
            "ms_belajar_per_frame_aliran": round(per_frame_belajar, 2),
            "ms_sebaris_per_frame": round(sebaris, 2),
            "fps_sebaris": round(1000.0 / max(sebaris, 1e-6), 1),
            "fps_persepsi": p["fps_mean"],
            "overhead_relatif": round(per_frame_belajar / max(p["mean"], 1e-6), 2)}
        a = hasil["amortisasi"]
        print("\n===== AMORTISASI =====")
        print(f"   biaya belajar teramortisasi : "
              f"{a['ms_belajar_per_frame_aliran']:.2f} ms per frame aliran "
              f"({a['overhead_relatif']:.1f}x biaya persepsi)")
        print(f"   laju bila SEBARIS           : {a['fps_sebaris']:.1f} FPS")
        print(f"   laju jalur persepsi saja    : {a['fps_persepsi']:.1f} FPS "
              f"(model {utama_nama})")
        print("   Baris kedua yang menopang klaim real-time; baris pertama\n"
              "   adalah biaya yang dipindahkan ke latar pada sistem nyata.")

    # ---------------- tabel ----------------
    baris = []
    for nama, _ in varian:
        r = hasil["persepsi"][nama]
        baris.append((f"Jalur persepsi -- model {nama} (tiap frame)",
                      f"{r['mean']:.2f}", f"{r['p95']:.2f}", f"{r['p99']:.2f}",
                      f"{r['fps_mean']:.1f}"))
    if ms_t is not None:
        tt = belajar.get("teacher_terukur")
        baris.append(("Jalur pembelajaran: teacher (per frame aliran)",
                      f"{ms_t:.2f}", f"{tt['p95']:.2f}" if tt else "—",
                      f"{tt['p99']:.2f}" if tt else "—", "—"))
    if ms_u is not None:
        baris.append(("Jalur pembelajaran: satu pembaruan bobot",
                      f"{ms_u:.1f}", "—", "—", "—"))

    kap = hasil["model"][utama_nama]
    presisi = {"float32": "FP32", "float16": "FP16"}.get(
        kap.get("presisi", "?"), kap.get("presisi", "?"))
    topo = ("topologi latih, Conv+BN terpisah" if args.tanpa_fusi
            else "topologi deployment, Conv+BN terfusi")
    md = ["**Table 7.** Biaya komputasi jalur persepsi dan jalur pembelajaran, "
          f"diukur pada {hasil['platform']['gpu']} dengan ukuran masukan "
          f"{cfg.student.imgsz}x{cfg.student.imgsz}, batch 1, presisi {presisi}, "
          f"{topo}. Latensi jalur persepsi diukur pada {p['n']} frame setelah "
          f"{args.warmup} frame pemanasan dibuang, dengan sinkronisasi "
          "perangkat dan tanpa biaya baca berkas.\n",
          "| Komponen | Rerata (ms) | p95 (ms) | p99 (ms) | FPS |",
          "|---|---|---|---|---|"]
    for r in baris:
        md.append("| " + " | ".join(r) + " |")
    if "selisih_adaptasi_ms" in hasil:
        if hasil.get("selisih_dalam_derau"):
            md.append(f"\nAdaptasi mengubah nilai bobot tanpa mengubah "
                      f"arsitektur, sehingga jumlah parameter dan operasi "
                      f"kedua model identik; selisih latensi terukur sebesar "
                      f"{hasil['selisih_adaptasi_ms']:+.2f} ms berada di dalam "
                      f"sebaran pengukuran (sd gabungan "
                      f"{hasil['sd_gabungan_ms']:.2f} ms).")
        else:
            # Kalimat ini sengaja tidak enak dibaca: ia menandai bahwa
            # angkanya belum layak dikutip.
            md.append(f"\n[PERIKSA ULANG] Selisih latensi terukur "
                      f"{hasil['selisih_adaptasi_ms']:+.2f} ms melebihi sebaran "
                      f"pengukuran (sd gabungan {hasil['sd_gabungan_ms']:.2f} "
                      f"ms), padahal arsitektur kedua model identik. Ulangi "
                      f"dengan --frames lebih besar tanpa beban GPU lain "
                      f"sebelum tabel ini dipakai.")
    if "amortisasi" in hasil:
        a = hasil["amortisasi"]
        md.append(f"\nBiaya pembelajaran teramortisasi pada pemicuan tiap "
                  f"{a['trigger_frames']} frame adalah "
                  f"{a['ms_belajar_per_frame_aliran']:.2f} ms per frame aliran. "
                  f"Dijalankan sebaris, laju keseluruhan menjadi "
                  f"{a['fps_sebaris']:.1f} FPS; jalur persepsi sendiri "
                  f"mempertahankan {a['fps_persepsi']:.1f} FPS.")
    vram = p["puncak_vram_MB"]
    md.append(f"\nParameter {kap.get('params_M', '?')} M, "
              f"{kap.get('gflops', '?')} GFLOPs"
              + (f", puncak memori GPU jalur persepsi {vram:.0f} MB."
                 if vram == vram else "."))

    out = args.out
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out, "w") as f:
        json.dump(hasil, f, indent=2)
    md_path = os.path.join(os.path.dirname(out) or ".", "tabel_biaya.md")
    with open(md_path, "w") as f:
        f.write("\n".join(md) + "\n")
    csv_path = os.path.splitext(md_path)[0] + ".csv"
    with open(csv_path, "w") as f:
        f.write("komponen,rerata_ms,p95_ms,p99_ms,fps\n")
        for r in baris:
            f.write(",".join(x.replace("—", "") for x in r) + "\n")

    print("\n" + "=" * 74)
    print("\n".join(md))
    print("=" * 74)
    print(f"-> {md_path}  (+ .csv, {out})")

    if ms_t is None:
        print("\nCATATAN: biaya jalur pembelajaran belum terisi. Berikan\n"
              "  --utama runs/deploy/utama.json  (diambil dari blok\n"
              "  biaya_komputasi run tersebut) atau tambahkan --with-teacher\n"
              "  untuk mengukurnya langsung.")


if __name__ == "__main__":
    main()
