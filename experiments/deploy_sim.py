"""Simulasi deployment: model penuh, latih otomatis tiap N gambar terkumpul,
evaluasi berkala pada SET EVALUASI TETAP dengan GT sungguhan.

    python -m experiments.deploy_sim \
        --weights runs/base/yolo26n_kitti.pt \
        --stream data/video_lab/frames \
        --eval-root data/kitti \
        --trigger-frames 100 --checkpoints 6

INILAH PERBANDINGAN UTAMANYA. Satu tabel, dua baris yang penting:

    model beku (tanpa adaptasi)  ->  mAP@0.5 = a
    setelah adaptasi             ->  mAP@0.5 = b

dengan set evaluasi, protokol, dan metrik yang sama persis di kedua baris.

=============================================================================
PERBEDAAN DARI lab_sim / video_lab
=============================================================================
* SET EVALUASI TETAP dan berlabel GT SUNGGUHAN (KITTI val), bukan
  pseudo-reference dan bukan potongan per-task. Angka mAP-nya sebanding
  dengan yang dilaporkan paper lain.
* Dievaluasi ULANG pada set yang SAMA di tiap titik pemeriksaan, sehingga
  kurvanya benar-benar "akurasi vs waktu adaptasi".
* Pelatihan dipicu oleh JUMLAH GAMBAR TERKUMPUL (default 100), meniru sistem
  nyata yang menyimpan hasil deteksi lalu melatih ulang secara batch --
  bukan oleh jadwal per-12-frame.

=============================================================================
DUA PENGAMAN YANG TIDAK BOLEH DILEWATI
=============================================================================
1. ANTI-BOCOR. Setiap stem yang muncul di set evaluasi DIBUANG dari aliran
   adaptasi, dan program berhenti bila ada irisan. Tanpa ini, "peningkatan"
   hanyalah hafalan atas gambar ujinya sendiri.

2. KONTROL `--no-adapt`. Protokol identik, pembaruan student dimatikan.
   Kurvanya HARUS datar. Jalankan ini SEBELUM mempercayai angka mana pun;
   kalau ia ikut naik, yang terukur adalah cacat protokol.

=============================================================================
DI MANA PENINGKATAN ITU MASUK AKAL
=============================================================================
Bila aliran adaptasi dan set evaluasi berasal dari distribusi yang SAMA dan
model dasar sudah dilatih penuh di sana, tidak ada ruang untuk membaik --
model itu sudah pas. Peningkatan hanya masuk akal bila ada JURANG DOMAIN:

  (a) `--stream` berisi rekaman Anda sendiri (kamera/lingkungan lain), atau
  (b) `--shift` memberi pergeseran fotometrik terkendali (gelap/kontras
      rendah/berderau) pada aliran DAN set evaluasi sekaligus.

Opsi (b) adalah demonstrasi terbersih yang bisa dilakukan dengan data yang
ada: jurangnya nyata dan terukur, GT-nya asli, dan batas atasnya jelas.
Jalankan `--shift-only-eval` sekali untuk mengukur besar jurangnya sebelum
adaptasi -- itu angka pembanding yang wajib ada di tabel.
"""

from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np

from config.config_base import (NGABUDI_VERSION, default_config,
                                domain_adaptation_profile)
from core.progress import pbar
from core.types import Frame
from data.kitti import parse_kitti_label
from data.restore import PhotometricRestore
from data.shift import PhotometricShift
from data.splits import base_train_val_stems
from eval.metrics import evaluate_detections, evaluate_detections_range
from eval.temporal import TemporalStability
from sacps.controller import SACPSController

IMG_EXT = (".png", ".jpg", ".jpeg")


# ------------------------------------------------------------------------- #
def _stem(p: str) -> str:
    return os.path.splitext(os.path.basename(p))[0]


def _list_images(d: str) -> list[str]:
    out: list[str] = []
    for e in IMG_EXT:
        out += glob.glob(os.path.join(d, f"*{e}"))
        out += glob.glob(os.path.join(d, f"*{e.upper()}"))
    return sorted(set(out))


def _kitti_paths(cfg, stem):
    base = os.path.join(cfg.dataset.root, cfg.dataset.split)
    ip = None
    for e in IMG_EXT:
        q = os.path.join(base, cfg.dataset.image_subdir, stem + e)
        if os.path.isfile(q):
            ip = q
            break
    return ip, os.path.join(base, cfg.dataset.label_subdir, stem + ".txt")


def evaluate_fixed(student, cfg, eval_stems, class_names, shift=None,
                   use_ema=None, restore=None, tag=""):
    """P/R/mAP pada set evaluasi tetap dengan GT sungguhan.

    `restore` HANYA dipakai untuk baris pembanding "beku + restorasi saat
    inferensi". Baris utama TIDAK memakainya: student harus terbukti bekerja
    pada frame mentah, karena itulah yang dijalankan saat deploy.
    """
    import cv2

    class_index = {c: i for i, c in enumerate(class_names)}
    preds, gts = [], []
    for s in pbar(eval_stems, desc=f"    eval {tag}" if tag else "    eval",
                  leave=False, unit="img"):
        ip, lp = _kitti_paths(cfg, s)
        if ip is None:
            continue
        bgr = cv2.imread(ip)
        if bgr is None:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        if shift is not None and not shift.is_identity:
            rgb = shift.apply(rgb)
        if restore is not None:
            rgb = restore(rgb)
        preds.append(student.predict_for_eval(rgb, use_ema=use_ema))
        gts.append(parse_kitti_label(lp, class_index))
    if not preds:
        return {"mAP": 0.0, "mAP_50_95": 0.0, "precision": 0.0, "recall": 0.0,
                "f1": 0.0, "per_class": {}}
    return evaluate_detections_range(preds, gts, len(class_names), class_names)


def _row(label, frames, updates, steps, res, extra=None):
    r = {"label": label, "frames": frames, "updates": updates, "steps": steps,
         "precision": res.get("precision", 0.0), "recall": res.get("recall", 0.0),
         "f1": res.get("f1", 0.0),
         "mAP": res["mAP"], "mAP_50_95": res["mAP_50_95"],
         "per_class": {n: v["ap"] for n, v in res["per_class"].items()},
         "per_class_full": res["per_class"]}
    if extra:
        r.update(extra)
    return r


def _fmt_table(rows, class_names=None, keep=None):
    head = (f"  {'titik':<24}{'frame':>7}{'upd':>5}{'langkah':>8}"
            f"{'P':>9}{'R':>9}{'mAP50':>9}{'mAP50-95':>11}")
    lines = [head, "  " + "-" * (len(head) - 2)]
    for r in rows:
        lines.append(
            f"  {r['label']:<24}{r['frames']:>7}{r['updates']:>5}"
            f"{r['steps']:>8}{r['precision']:>9.4f}{r['recall']:>9.4f}"
            f"{r['mAP']:>9.4f}{r['mAP_50_95']:>11.4f}")
    return "\n".join(lines)


def _fmt_per_class(base_pc, final_pc, class_names, keep):
    head = (f"    {'kelas':<16}{'n_gt':>7}{'P_0':>8}{'P_1':>8}"
            f"{'R_0':>8}{'R_1':>8}{'AP_0':>8}{'AP_1':>8}{'dAP':>9}")
    lines = [head, "    " + "-" * (len(head) - 4)]
    for c in keep:
        n = class_names[c]
        a, b = base_pc[n], final_pc[n]
        lines.append(
            f"    {n:<16}{a['n_gt']:>7}{a['precision']:>8.3f}{b['precision']:>8.3f}"
            f"{a['recall']:>8.3f}{b['recall']:>8.3f}"
            f"{a['ap']:>8.4f}{b['ap']:>8.4f}{b['ap'] - a['ap']:>+9.4f}")
    return "\n".join(lines)


# ------------------------------------------------------------------------- #
def main():
    p = argparse.ArgumentParser(description="Simulasi deployment NGABUDI")
    p.add_argument("--weights", required=True,
                   help="checkpoint base SELURUH kelas (bukan varian --classes)")
    p.add_argument("--stream", required=True,
                   help="folder gambar aliran adaptasi (frame video atau "
                        "gambar KITTI). Labelnya TIDAK dipakai.")
    p.add_argument("--eval-root", default=None, help="root dataset KITTI")
    p.add_argument("--eval-split", default="training")
    p.add_argument("--val-list", default=None,
                   help="berkas berisi stem val (satu per baris). Pakai ini "
                        "untuk memakai pembelahan standar yang dipakai paper "
                        "lain; tanpa ini dipakai pembelahan prepare_kitti.py.")
    p.add_argument("--max-eval", type=int, default=0, help="0 = semua")
    p.add_argument("--trigger-frames", type=int, default=100,
                   help="latih otomatis setiap N gambar berlabel-semu terkumpul")
    p.add_argument("--passes", type=int, default=1,
                   help="berapa kali seluruh gambar terkumpul dilewati")
    p.add_argument("--checkpoints", type=int, default=6,
                   help="jumlah titik evaluasi di sepanjang aliran")
    p.add_argument("--max-frames", type=int, default=0, help="0 = semua")
    p.add_argument("--shift", type=float, default=0.0,
                   help="keparahan pergeseran fotometrik 0..1 pada aliran DAN "
                        "set evaluasi (menciptakan jurang domain terkendali)")
    p.add_argument("--shift-only-eval", action="store_true",
                   help="hanya ukur jurang domain: evaluasi model beku dengan "
                        "dan tanpa shift, lalu berhenti")
    p.add_argument("--no-adapt", action="store_true", help="KONTROL")
    p.add_argument("--eval-raw", action="store_true")
    p.add_argument("--temporal", action="store_true",
                   help="nyalakan gerbang konsistensi temporal (SAH hanya bila "
                        "--stream berisi frame video berurutan)")
    p.add_argument("--no-replay", action="store_true")
    p.add_argument("--no-kd", action="store_true")
    p.add_argument("--no-fusion", action="store_true")
    p.add_argument("--no-guard", action="store_true")
    # --- ablasi v2.9 ---
    p.add_argument("--no-restore", action="store_true",
                   help="ABLASI: matikan restorasi fotometrik di jalur teacher")
    p.add_argument("--no-anchor", action="store_true",
                   help="ABLASI: matikan sumber pseudo-label jangkar")
    p.add_argument("--no-bn-adapt", action="store_true",
                   help="ABLASI: matikan adaptasi statistik BatchNorm")
    p.add_argument("--kd-anchor", choices=("base", "task"), default=None,
                   help="jangkar distilasi: 'base' dipaku ke bobot dasar "
                        "(adaptasi domain), 'task' di-refresh tiap segmen "
                        "(class-incremental)")
    p.add_argument("--profile", choices=("domain", "class-il"), default="domain",
                   help="'domain' = adaptasi domain (head DIBEKUKAN, affine BN "
                        "dilatih, student-only jadi IGNORE, ambang adaptif "
                        "mati). 'class-il' = default repo lama (head terbuka, "
                        "lr head 5x) -- benar hanya bila ada kelas BARU yang "
                        "harus diperoleh.")
    p.add_argument("--adapt-scope", choices=("stem", "head", "all"), default=None,
                   help="timpa lingkup adaptasi dari profil")
    p.add_argument("--no-cross-kd", action="store_true",
                   help="ABLASI TERPENTING: kembalikan L_KD ke LwF klasik "
                        "(snapshot melihat citra yang SAMA dengan student). "
                        "Suku itu lalu murni rem, dan satu-satunya sinyal "
                        "belajar tersisa adalah kotak pseudo-label.")
    p.add_argument("--optimizer", choices=("sgd", "adamw"), default=None)
    p.add_argument("--kd-weight", type=float, default=None)
    p.add_argument("--lr-schedule", choices=("const", "cosine"), default=None,
                   help="ABLASI: 'const' mematikan peluruhan lr")
    p.add_argument("--det-weight-final", type=float, default=None,
                   help="ABLASI: 1.0 = bobot L_det tidak meluruh")
    p.add_argument("--min-sources", type=int, default=None,
                   help="ABLASI: 1 = gerbang dua-sumber VRU dimatikan")
    p.add_argument("--no-progress", action="store_true",
                   help="matikan bilah progres (untuk log CI / nohup)")
    p.add_argument("--save-adapted", default=None,
                   help="simpan bobot student HASIL ADAPTASI (model EMA -- yang "
                        "dipakai seluruh evaluasi) ke berkas ini. Wajib bila "
                        "ingin membandingkannya dengan model dasar lewat "
                        "tools/perbandingan_shift.py.")
    p.add_argument("--student-positive", action="store_true",
                   help="ABLASI: izinkan kotak yang HANYA dari student menjadi "
                        "POSITIF (confirmation bias dinyalakan kembali)")
    p.add_argument("--eval-restored", action="store_true",
                   help="tambahkan BARIS PEMBANDING: model beku dievaluasi "
                        "pada gambar yang direstorasi saat inferensi. Ini "
                        "batas atas yang jujur -- laporkan bersama baris "
                        "utama, jangan disembunyikan.")
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--replay-frac", type=float, default=None)
    p.add_argument("--drift-early-frac", type=float, default=0.0,
                   help="ABLASI SACPS: bila drift terdeteksi dan gambar "
                        "terkumpul sudah mencapai fraksi ini dari ambang, "
                        "latih lebih awal. 0 = murni 'tiap N gambar'.")
    p.add_argument("--single-task", action="store_true",
                   help="perlakukan seluruh aliran sebagai SATU task. "
                        "Default: tiap segmen = satu task temporal, supaya "
                        "komponen R_t AdaER punya kelompok untuk dibedakan.")
    p.add_argument("--replay-pool-random", type=int, default=0,
                   help="ABLASI AdaER: sampel ACAK tambahan di kolam replay. "
                        "0 = murni R_e+R_t+R_c.")
    p.add_argument("--batch-cap", type=int, default=None)
    # --- kendali memori GPU ---
    p.add_argument("--train-imgsz", type=int, default=None,
                   help="ukuran citra saat pelatihan (default 640). 512 "
                        "memangkas memori aktivasi ~36%%.")
    p.add_argument("--ccmr-cap", type=int, default=None,
                   help="batas gambar pada virtual-update C-CMR (default 8). "
                        "Inilah jalur yang menyebabkan CUDA OOM sebelum "
                        "v2.9.1 karena menerima SELURUH B_t.")
    p.add_argument("--no-ccmr", action="store_true",
                   help="ABLASI / hemat memori: recall AdaER tanpa skor "
                        "interferensi C-CMR")
    p.add_argument("--out", default=None)
    args = p.parse_args()

    import cv2

    cfg = default_config()
    if args.profile == "domain":
        domain_adaptation_profile(cfg)
    if args.adapt_scope:
        cfg.trainer.adapt_scope = args.adapt_scope
    if args.student_positive:
        cfg.fusion.student_only_as_ignore = False
    if args.no_cross_kd:
        cfg.trainer.kd_cross_domain = False
    if args.optimizer:
        cfg.trainer.optimizer = args.optimizer
    if args.kd_weight is not None:
        cfg.trainer.kd_weight = float(args.kd_weight)
    if args.lr_schedule:
        cfg.trainer.lr_schedule = args.lr_schedule
    if args.det_weight_final is not None:
        cfg.trainer.det_weight_final = float(args.det_weight_final)
    if args.min_sources is not None:
        cfg.fusion.min_sources_positive = int(args.min_sources)
    cfg.student.weights = args.weights
    if args.eval_root:
        cfg.dataset.root = args.eval_root
    cfg.dataset.split = args.eval_split
    if args.no_replay:
        cfg.adaer.capacity = 0
    if args.no_kd:
        cfg.trainer.kd_weight = 0.0
    if args.no_fusion:
        cfg.fusion.enabled = False
    if args.no_guard:
        cfg.trainer.guard_enabled = False
    if args.no_restore:
        cfg.restore.enabled = False
    if args.no_anchor:
        cfg.fusion.anchor_enabled = False
    if args.no_bn_adapt:
        cfg.trainer.bn_adapt_enabled = False
        cfg.sacps.bn_adapt_on_context = False
    if args.kd_anchor:
        cfg.trainer.kd_anchor_mode = args.kd_anchor
    cfg.filter.temporal_enabled = bool(args.temporal)
    if args.lr is not None:
        cfg.trainer.lr = float(args.lr); cfg.trainer.lr_min = float(args.lr) / 10
    if args.replay_frac is not None:
        cfg.trainer.replay_frac = float(args.replay_frac)
    if args.batch_cap is not None:
        cfg.trainer.batch_cap = int(args.batch_cap)
    if args.train_imgsz is not None:
        cfg.trainer.train_imgsz = int(args.train_imgsz)
    if args.ccmr_cap is not None:
        cfg.trainer.ccmr_bt_cap = int(args.ccmr_cap)
    if args.no_ccmr:
        cfg.trainer.use_interference = False

    # --- pemicu berbasis jumlah gambar terkumpul ---
    n_trig = max(1, int(args.trigger_frames))
    cfg.sacps.update_on_pending_frames = n_trig
    cfg.sacps.passes_per_trigger = max(1, int(args.passes))
    cfg.trainer.passes_per_trigger = cfg.sacps.passes_per_trigger
    # WAJIB: deque pending harus muat sebanyak ambangnya, kalau tidak frame
    # terlama dibuang sebelum ambang tercapai dan pemicunya tidak pernah nyala.
    cfg.sacps.max_pending_frames = max(cfg.sacps.max_pending_frames, n_trig)
    cfg.sacps.drift_early_fraction = float(args.drift_early_frac)
    cfg.trainer.replay_pool_random = int(args.replay_pool_random)

    class_names = cfg.student_classes
    shift = (PhotometricShift(gamma=1.0 + 1.6 * args.shift,
                              alpha=1.0 - 0.30 * args.shift,
                              beta=-35.0 * args.shift,
                              noise_std=12.0 * args.shift, seed=42)
             if args.shift > 0 else PhotometricShift())

    print(f"[ngabudi] v{NGABUDI_VERSION}  deploy-sim  "
          f"pemicu={n_trig} gambar  passes={cfg.sacps.passes_per_trigger}  "
          f"lr={cfg.trainer.lr:.1e}  batch_cap={cfg.trainer.batch_cap}  "
          f"replay_frac={cfg.trainer.replay_frac}  "
          f"adapt={'OFF (KONTROL)' if args.no_adapt else 'ON'}"
          + (f"  shift={args.shift}" if args.shift > 0 else ""))
    from student.incremental_trainer import _free_cuda, cuda_mem_report
    print(f"[memori] batch_cap={cfg.trainer.batch_cap} "
          f"train_imgsz={cfg.trainer.train_imgsz} "
          f"ccmr_cap={cfg.trainer.ccmr_bt_cap} "
          f"C-CMR={'ON' if cfg.trainer.use_interference else 'OFF'}  |  "
          + cuda_mem_report("awal"))
    print(f"[belajar] L_KD={'LINTAS-DOMAIN (mesin)' if cfg.trainer.kd_cross_domain else 'LwF (rem)'}"
          f"  bobot={cfg.trainer.kd_weight} conf={cfg.trainer.kd_conf}  |  "
          f"optimizer={cfg.trainer.optimizer} lr={cfg.trainer.lr:.1e}")
    print(f"[profil] {args.profile}: lingkup={cfg.trainer.adapt_scope} "
          f"head_lr_mult={cfg.trainer.head_lr_mult} "
          f"affine-BN={'beku' if cfg.trainer.freeze_bn_affine else 'dilatih'} "
          f"student-only={'IGNORE' if cfg.fusion.student_only_as_ignore else 'POSITIF'} "
          f"ambang-adaptif={'ON' if cfg.filter.adaptive_thresh else 'OFF'} "
          f"pos_thresh={cfg.filter.pos_thresh} anchor_conf={cfg.fusion.anchor_conf}")
    print(f"[v2.9] restorasi-teacher={'ON' if cfg.restore.enabled else 'OFF'}  "
          f"jangkar={'ON' if cfg.fusion.anchor_enabled else 'OFF'}  "
          f"BN-adapt={'ON' if cfg.trainer.bn_adapt_enabled else 'OFF'}  "
          f"jangkar-KD={cfg.trainer.kd_anchor_mode}  "
          f"student_conf_fusi={cfg.fusion.student_conf}")
    print(f"[komponen] SACPS: Monitor+Cognition+Configuration AKTIF "
          f"(pemicu-dini-drift={'ON' if args.drift_early_frac > 0 else 'OFF'})  |  "
          f"AdaER: C-CMR={'ON' if cfg.trainer.use_interference else 'OFF'} "
          f"E-BRS=ON kapasitas={cfg.adaer.capacity} "
          f"k_e={cfg.adaer.k_e} k_t={cfg.adaer.k_t} k_c={cfg.adaer.k_c} "
          f"acak={cfg.trainer.replay_pool_random} "
          f"task={'tunggal' if args.single_task else 'per-segmen'}  |  "
          f"KD={'ON' if cfg.trainer.kd_weight > 0 else 'OFF'} "
          f"fusi={'ON' if cfg.fusion.enabled else 'OFF'} "
          f"guard={'ON' if cfg.trainer.guard_enabled else 'OFF'}")

    # ---------------- set evaluasi tetap ----------------
    if args.val_list:
        with open(args.val_list) as f:
            eval_stems = [ln.strip() for ln in f if ln.strip()]
        src = f"daftar {args.val_list}"
    else:
        _, eval_stems = base_train_val_stems(cfg)
        src = f"pembelahan prepare_kitti (seed={cfg.dataset.seed}, "\
              f"ratio={cfg.dataset.val_ratio})"
    if args.max_eval > 0:
        eval_stems = eval_stems[: args.max_eval]
    print(f"[eval] {len(eval_stems)} gambar evaluasi TETAP, GT sungguhan, {src}")

    # ---------------- aliran adaptasi + anti-bocor ----------------
    stream_paths = _list_images(args.stream)
    if not stream_paths:
        raise FileNotFoundError(f"Tidak ada gambar di {args.stream}")
    eset = set(eval_stems)
    before = len(stream_paths)
    stream_paths = [q for q in stream_paths if _stem(q) not in eset]
    dropped = before - len(stream_paths)
    if dropped:
        print(f"[bocor] {dropped} gambar dibuang dari aliran karena juga ada "
              f"di set evaluasi (ANTI-BOCOR)")
    if not stream_paths:
        raise SystemExit("Seluruh aliran beririsan dengan set evaluasi.")
    if args.max_frames > 0:
        stream_paths = stream_paths[: args.max_frames]
    print(f"[stream] {len(stream_paths)} gambar adaptasi dari {args.stream}")

    controller = SACPSController.from_config(cfg)
    controller.teacher.set_full_vocabulary()

    # HIMPUNAN PANTAU: beberapa frame ALIRAN (bukan set evaluasi), dibekukan.
    # L_align di atasnya adalah satu angka tanpa label yang menjawab "apakah
    # student benar-benar belajar?" -- dan karena tidak memakai label, memantau
    # dengannya tidak sama dengan mengintip set uji.
    if not args.no_adapt:
        probe_imgs = []
        for q in stream_paths[:: max(1, len(stream_paths) // 8)][:8]:
            bgr = cv2.imread(q)
            if bgr is None:
                continue
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            if not shift.is_identity:
                rgb = shift.apply(rgb)
            probe_imgs.append(rgb)
        n_probe = controller.trainer.set_probe(probe_imgs)
        print(f"[pantau] {n_probe} frame aliran dibekukan sebagai himpunan "
              f"pantau L_align (tanpa label)")

    eval_restore = PhotometricRestore(cfg.restore)

    # ---------------- ukur jurang domain ----------------
    ctx_rows = []
    clean = None
    if args.shift > 0 or args.shift_only_eval:
        clean = evaluate_fixed(controller.student, cfg, eval_stems, class_names)
        dark = evaluate_fixed(controller.student, cfg, eval_stems, class_names,
                              shift=shift)
        rest = evaluate_fixed(controller.student, cfg, eval_stems, class_names,
                              shift=shift, restore=eval_restore)
        print("\n===== JURANG DOMAIN (model beku) =====")
        hdr = f"   {'kondisi':<28}{'P':>9}{'R':>9}{'mAP50':>9}{'mAP50-95':>11}"
        print(hdr)
        print("   " + "-" * (len(hdr) - 3))
        for nm, r in (("tanpa shift (bersih)", clean),
                      ("dengan shift (mentah)", dark),
                      ("dengan shift + restorasi", rest)):
            print(f"   {nm:<28}{r['precision']:>9.4f}{r['recall']:>9.4f}"
                  f"{r['mAP']:>9.4f}{r['mAP_50_95']:>11.4f}")
            ctx_rows.append({"kondisi": nm, **{k: r[k] for k in
                             ("precision", "recall", "mAP", "mAP_50_95")}})
        print(f"\n   jurang shift        : {dark['mAP'] - clean['mAP']:+.4f} mAP@.5")
        print(f"   dipulihkan restorasi: {rest['mAP'] - dark['mAP']:+.4f} mAP@.5")
        print("   Baris ketiga adalah kualitas sinyal yang diterima teacher, "
              "\n   sekaligus batas atas yang wajar bagi student. LAPORKAN.")
        if args.shift_only_eval:
            return

    # ---------------- baseline ----------------
    print("\n===== BASELINE (model beku, tanpa adaptasi, frame MENTAH) =====")
    base = evaluate_fixed(controller.student, cfg, eval_stems, class_names,
                          shift=shift)
    keep = [c for c, n in enumerate(class_names)
            if base["per_class"].get(n, {}).get("n_gt", 0) > 0]
    print(f"   P = {base['precision']:.4f}   R = {base['recall']:.4f}   "
          f"mAP50 = {base['mAP']:.4f}   mAP50-95 = {base['mAP_50_95']:.4f}")
    for c in keep:
        d = base["per_class"][class_names[c]]
        print(f"       {class_names[c]:<16} AP={d['ap']:.4f}  P={d['precision']:.3f}"
              f"  R={d['recall']:.3f}  n_gt={d['n_gt']}")

    # ================================================================== #
    # SUSUNAN BARIS -- mana yang "baseline", dan mana yang bukan.
    # ================================================================== #
    # Baris rujukan DOMAIN SUMBER (tanpa shift) ikut dicetak supaya tabelnya
    # berdiri sendiri. Ia BUKAN baseline yang harus dilampaui: ia diukur pada
    # SET GAMBAR YANG BERBEDA (bersih), sedangkan model teradaptasi diukur pada
    # gambar tergeser. Membandingkan keduanya berarti membandingkan dua
    # himpunan uji yang berbeda -- persis cacat protokol yang seluruh
    # deploy_sim dirancang untuk menghindarinya.
    #
    # Baseline yang benar adalah model BEKU pada gambar TERGESER: itulah yang
    # Anda dapat kalau menerjunkan model tanpa adaptasi ke lingkungan yang
    # sudah berubah. Pertanyaan papernya "apakah adaptasi memperbaiki keadaan
    # itu?", bukan "apakah lingkungan yang rusak bisa disamakan dengan
    # lingkungan yang bersih?" -- yang jawabannya jelas tidak, karena
    # shift-nya memotong informasi secara permanen.
    rows = []
    if clean is not None:
        rows.append(_row("[rujukan] domain sumber", 0, 0, 0, clean,
                         {"comparator": True}))
    rows.append(_row("beku (baseline)", 0, 0, 0, base))

    if args.eval_restored:
        br = evaluate_fixed(controller.student, cfg, eval_stems, class_names,
                            shift=shift, restore=eval_restore)
        rows.append(_row("beku + restorasi", 0, 0, 0, br,
                         {"comparator": True}))
        print(f"   [pembanding] beku + restorasi saat inferensi: "
              f"mAP50 = {br['mAP']:.4f}  (+{br['mAP'] - base['mAP']:.4f})")

    # Anggaran update per segmen -- dipakai guard untuk menghitung masa
    # tenggang. Tanpa ini, `guard_grace_updates` yang lebih besar dari jumlah
    # update per segmen membuat rollback tidak pernah menyala (cacat v2.8).
    try:
        est_updates = max(1, len(stream_paths) // max(1, n_trig))
        controller.trainer.updates_per_segment = max(
            1, est_updates // max(1, args.checkpoints))
        # ANGGARAN UPDATE. Dipakai jadwal cosine lr dan peluruhan bobot L_det.
        # Diturunkan dari panjang aliran, BUKAN dari melihat kurva mAP --
        # memilih titik henti dengan mengintip set uji tidak sah.
        controller.trainer.total_updates = est_updates
        controller.trainer.show_progress = not args.no_progress
        print(f"[anggaran] perkiraan {est_updates} update total, "
              f"{controller.trainer.updates_per_segment} per segmen | "
              f"masa tenggang guard {controller.trainer._grace_budget()} | "
              f"lr {cfg.trainer.lr:.1e}->{cfg.trainer.lr_min:.1e} "
              f"({cfg.trainer.lr_schedule}) | "
              f"w_det {cfg.trainer.det_weight}->{cfg.trainer.det_weight_final}")
    except Exception:
        pass

    # ---------------- jadwal titik pemeriksaan ----------------
    K = max(1, args.checkpoints)
    every = max(1, len(stream_paths) // K)
    # SATU TASK PER SEGMEN.
    #
    # Instrumentasi menunjukkan R_t AdaER selalu 0 bila seluruh aliran memakai
    # task_id yang sama: `exclude_current_in_rt` membuang semua sampel karena
    # semuanya milik task berjalan. R_t (task-conflicting) baru bermakna kalau
    # ada kelompok yang bisa dibedakan. Pada aliran streaming, kelompok yang
    # alami adalah SEGMEN WAKTU -- R_t lalu berarti "putar ulang eksemplar dari
    # periode sebelumnya", yang persis maksudnya di AdaER.
    seg_id = 0
    controller.begin_task(task_id=seg_id)
    stab = TemporalStability()
    total_steps = 0
    temporal_log = []
    n_drift = 0
    adaer_log = []

    stream_bar = pbar(total=len(stream_paths), desc="  aliran", unit="frame")
    last_map = base["mAP"]
    for i, path in enumerate(stream_paths):
        stream_bar.update(1)
        if (i % 10) == 0:
            st_ = controller.state
            try:
                stream_bar.set_postfix_str(
                    f"upd={st_.n_updates} langkah={total_steps} "
                    f"ctx={st_.context} restorasi={'ON' if st_.restore_on else 'off'} "
                    f"mAP50@titik={last_map:.4f}")
            except Exception:
                pass
        bgr = cv2.imread(path)
        if bgr is None:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        if not shift.is_identity:
            rgb = shift.apply(rgb)
        frame = Frame(image=rgb, frame_id=i, source=path)

        if args.no_adapt:
            stab.observe(controller.student.predict(rgb))
        else:
            rec = controller.process_frame(frame)
            n_drift += int(bool(rec["plan"]["drift"]))
            u = rec["event"].get("update")
            if u and "n_steps" in u:
                total_steps += int(u["n_steps"])
                a = u.get("adaer") or {}
                adaer_log.append(a)
                print(f"    [{i}] PELATIHAN dipicu ({rec['plan']['reason']}) "
                      f"gambar={u.get('n_bt')} potongan={u.get('n_chunks')} "
                      f"langkah={u.get('n_steps')} det={u.get('det_loss')} "
                      f"kd={u.get('kd_loss')} lr={u.get('lr'):.2e} "
                      f"guard={(u.get('guard') or {}).get('status')}"
                      + (f" | OOM: {u.get('n_oom_skipped')} batch dilewati, "
                         f"batch_cap={u.get('batch_cap')}"
                         if (u.get('n_oom_skipped') or u.get('oom_shrinks'))
                         else ""))
                # BUKTI PELATIHAN. Tanpa baris ini tidak ada cara membedakan
                # "belajar ke arah salah" dari "tidak belajar sama sekali".
                it = u.get("det_items") or {}
                pr = u.get("probe") or {}
                print(f"          gradien: |g|={u.get('grad_norm')} "
                      f"|dtheta|={u.get('delta_norm')} "
                      f"L_det={it} x{u.get('det_weight')}  "
                      f"L_KD({u.get('kd_mode')})={u.get('kd_loss')}  "
                      f"[{100 * (u.get('progress') or 0):.0f}% anggaran]")
                if pr:
                    print(f"          PANTAU (tanpa label): L_align="
                          f"{pr.get('L_align')} (awal {pr.get('awal')}, "
                          f"turun {pr.get('turun%')}%) n={pr.get('n')}")
                print(f"          AdaER: C-CMR={a.get('ccmr')} "
                      f"R_e={a.get('R_e')} R_t={a.get('R_t')} R_c={a.get('R_c')} "
                      f"acak={a.get('random')} | buffer={u.get('size')} "
                      f"entropi_kelas={u.get('class_entropy')} "
                      f"n_task={u.get('n_tasks')}")
            stab.observe(controller.student.predict(rgb))

        if (i + 1) % every == 0 or (i + 1) == len(stream_paths):
            res = evaluate_fixed(controller.student, cfg, eval_stems,
                                 class_names, shift=shift,
                                 tag=f"titik {len(rows)}")
            last_map = res["mAP"]
            st = stab.summary(); st["frames"] = i + 1
            temporal_log.append(st)
            row = _row(f"setelah {i + 1} gambar", i + 1,
                       controller.state.n_updates, total_steps, res)
            if args.eval_raw:
                raw = evaluate_fixed(controller.student, cfg, eval_stems,
                                     class_names, shift=shift, use_ema=False)
                row["mAP_raw"] = raw["mAP"]
            rows.append(row)
            fl = "n/a" if st["flicker_rate"] is None else f"{st['flicker_rate']:.4f}"
            print(f"\n== Titik {len(rows)-1}: {i+1} gambar, "
                  f"{controller.state.n_updates} pelatihan, {total_steps} langkah ==")
            line = (f"   P = {res['precision']:.4f} ({res['precision'] - base['precision']:+.4f})"
                    f"   R = {res['recall']:.4f} ({res['recall'] - base['recall']:+.4f})"
                    f"   mAP50 = {res['mAP']:.4f} ({res['mAP'] - base['mAP']:+.4f})"
                    f"   mAP50-95 = {res['mAP_50_95']:.4f} "
                    f"({res['mAP_50_95'] - base['mAP_50_95']:+.4f})")
            if args.eval_raw:
                line += f"\n   [mentah@.5={row['mAP_raw']:.4f}]"
            print(line)
            for c in keep:
                d = res["per_class"][class_names[c]]
                b0 = base["per_class"][class_names[c]]["ap"]
                print(f"       {class_names[c]:<16} AP={d['ap']:.4f} "
                      f"({d['ap'] - b0:+.4f})  P={d['precision']:.3f} "
                      f"R={d['recall']:.3f}  n_gt={d['n_gt']}")
            print(f"   temporal: kedip={fl}  det/frame={st['det_per_frame']}  "
                  f"conf={st['mean_conf']}")
            _free_cuda()
            print("   " + cuda_mem_report(f"titik {len(rows) - 1}"))
            if not args.no_adapt:
                aa = adaer_log[-1] if adaer_log else {}
                stt = controller.state
                print(f"   SACPS: konteks='{stt.context}' "
                      f"restorasi={'ON' if stt.restore_on else 'OFF'} "
                      f"(pindah konteks={stt.n_context_switch}, "
                      f"BN-adapt={stt.n_bn_adapt}) | drift={n_drift} | "
                      f"AdaER terakhir: R_e={aa.get('R_e')} R_t={aa.get('R_t')} "
                      f"R_c={aa.get('R_c')}")
                try:
                    print(f"   restorasi: {controller.teacher.restore.stats_summary()}")
                except Exception:
                    pass
            stab = TemporalStability()
            if not args.single_task and (i + 1) < len(stream_paths):
                seg_id += 1
                controller.begin_task(task_id=seg_id)

    stream_bar.close()

    # ---------------- biaya komputasi ----------------
    # Dipisah menjadi jalur PERSEPSI (yang berjalan saat deployment) dan jalur
    # PEMBELAJARAN (yang pada sistem nyata berjalan di latar). Menggabungkannya
    # akan menutupi perbedaan yang justru menopang klaim real-time.
    tm = dict(getattr(controller, "timing", {}) or {})
    if tm.get("n_frames"):
        nf, nu = tm["n_frames"], max(1, tm["n_updates"])
        ms_s = 1000.0 * tm["student"] / nf
        ms_t = 1000.0 * tm["teacher"] / nf
        ms_u = 1000.0 * tm["update"] / nu
        tot = tm["student"] + tm["teacher"] + tm["update"]
        tm.update({"ms_student_per_frame": round(ms_s, 3),
                   "ms_teacher_per_frame": round(ms_t, 3),
                   "ms_update_per_trigger": round(ms_u, 1),
                   "fps_student": round(1000.0 / max(ms_s, 1e-6), 1),
                   "frac_student": round(tm["student"] / max(tot, 1e-9), 4),
                   "frac_teacher": round(tm["teacher"] / max(tot, 1e-9), 4),
                   "frac_update": round(tm["update"] / max(tot, 1e-9), 4)})
        print("\n===== BIAYA KOMPUTASI =====")
        print(f"   persepsi  (student, jalur deployment) : {ms_s:8.2f} ms/frame "
              f"= {1000.0 / max(ms_s, 1e-6):.1f} FPS")
        print(f"   pembelajaran: teacher (per frame)     : {ms_t:8.2f} ms/frame")
        print(f"   pembelajaran: pembaruan (per pemicuan): {ms_u:8.1f} ms  "
              f"x {tm['n_updates']} pemicuan")
        print(f"   porsi waktu: student {100 * tm['frac_student']:.1f}%  "
              f"teacher {100 * tm['frac_teacher']:.1f}%  "
              f"pembaruan {100 * tm['frac_update']:.1f}%")
        print("   Catatan: waktu diukur dengan sinkronisasi CUDA. Hanya baris\n"
              "   pertama yang berjalan saat deployment; dua lainnya adalah\n"
              "   biaya pembelajaran yang dapat dijalankan di latar.")

    # ---------------- tabel utama ----------------
    print("\n" + "=" * 72)
    print("TABEL UTAMA -- set evaluasi TETAP, GT sungguhan, metrik identik")
    print("=" * 72)
    print(_fmt_table(rows))
    print("\n  Baris [rujukan] diukur pada GAMBAR BERSIH -- himpunan uji yang\n"
          "  BERBEDA. Ia bukan angka yang harus dilampaui, melainkan penanda\n"
          "  seberapa jauh domain sasaran menyimpang dari domain sumber.\n"
          "  BASELINE yang dilampaui adalah 'beku (baseline)': model yang sama,\n"
          "  gambar yang sama dengan seluruh baris di bawahnya.")

    final = rows[-1]
    d50 = final["mAP"] - base["mAP"]
    d95 = final["mAP_50_95"] - base["mAP_50_95"]
    dp = final["precision"] - base["precision"]
    dr = final["recall"] - base["recall"]
    print(f"\n  DELTA AKHIR:  P {dp:+.4f}   R {dr:+.4f}   "
          f"mAP50 {d50:+.4f}   mAP50-95 {d95:+.4f}")
    print("\n  Per kelas (indeks 0 = beku, 1 = setelah adaptasi):")
    print(_fmt_per_class(base["per_class"], final["per_class_full"],
                         class_names, keep))

    if args.no_adapt:
        # Baris pembanding (--eval-restored) BUKAN titik pada kurva: ia model
        # yang sama diberi masukan berbeda. Mengikutkannya akan membuat kontrol
        # tampak "bocor" padahal tidak.
        curve = [r["mAP"] for r in rows if not r.get("comparator")]
        span = max(curve) - min(curve)
        print(f"\n  KONTROL (--no-adapt): rentang mAP = {span:.4f}")
        print("  Harus mendekati nol. Kalau tidak, protokolnya bocor.")
    elif d50 <= 0:
        print("\n  Adaptasi belum meningkatkan mAP. Urutan pemeriksaan:")
        print("   1) Apakah baris 'shift + restorasi' di blok JURANG DOMAIN "
              "jauh di atas baris 'shift (mentah)'? Kalau tidak, restorasi "
              "belum menutup jurangnya dan teacher tetap lebih buruk dari "
              "student -- turunkan --shift atau perkuat cfg.restore.")
        print("   1b) Cek 'restorasi: frac_applied'. Kalau ~0, Cognition tidak "
              "menganggap frame di luar pita: bandingkan luma di log dengan "
              "ctx_luma_lo.")
        print("   2) Berapa langkah gradien yang benar-benar terjadi "
              f"({total_steps})? Naikkan --passes atau turunkan --trigger-frames.")
        print("   3) Cek kolom det/frame: kalau runtuh, ini keruntuhan.")

    # Bobot hasil adaptasi. Yang disimpan adalah model EMA, karena itulah yang
    # dipakai SELURUH baris evaluasi di tabel; menyimpan bobot mentah akan
    # menghasilkan berkas yang angkanya tidak pernah dilaporkan.
    if args.save_adapted and not args.no_adapt:
        os.makedirs(os.path.dirname(args.save_adapted) or ".", exist_ok=True)
        controller.student.save(args.save_adapted, ema=True)
        print(f"\n[simpan] bobot hasil adaptasi (EMA) -> {args.save_adapted}")

    out = args.out or (f"runs/deploy/{'control' if args.no_adapt else 'adapt'}"
                       f"{'_shift' if args.shift > 0 else ''}.json")
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out, "w") as f:
        json.dump({"version": NGABUDI_VERSION, "weights": args.weights,
                   "stream": args.stream, "n_stream": len(stream_paths),
                   "n_eval": len(eval_stems), "trigger_frames": n_trig,
                   "passes": cfg.sacps.passes_per_trigger,
                   "shift": args.shift, "no_adapt": args.no_adapt,
                   # PROVENANS PROTOKOL. Dicatat supaya baris ablasi dapat
                   # meniru run ini PERSIS. `--checkpoints` khususnya bukan
                   # sekadar jumlah titik evaluasi: ia menentukan jumlah segmen
                   # task, dan lewat itu anggaran update per segmen serta masa
                   # tenggang rollback guard. Menjalankan ablasi dengan nilai
                   # berbeda diam-diam mengubah lebih dari yang diablasikan.
                   "protokol": {
                       "eval_split": args.eval_split,
                       "val_list": args.val_list,
                       "max_eval": args.max_eval,
                       "max_frames": args.max_frames,
                       "checkpoints": args.checkpoints,
                       "profile": args.profile,
                       "adapt_scope": cfg.trainer.adapt_scope,
                       "optimizer": cfg.trainer.optimizer,
                       "lr": cfg.trainer.lr,
                       "lr_schedule": cfg.trainer.lr_schedule,
                       "kd_weight": cfg.trainer.kd_weight,
                       "det_weight_final": cfg.trainer.det_weight_final,
                       "min_sources_positive": cfg.fusion.min_sources_positive,
                       "batch_cap": cfg.trainer.batch_cap,
                       "train_imgsz": cfg.trainer.train_imgsz,
                       "ccmr_bt_cap": cfg.trainer.ccmr_bt_cap,
                       "temporal": bool(args.temporal),
                       "drift_early_frac": args.drift_early_frac,
                       "single_task": bool(args.single_task),
                       "replay_pool_random": args.replay_pool_random,
                   },
                   "ablasi": {"restore": cfg.restore.enabled,
                              "anchor": cfg.fusion.anchor_enabled,
                              "bn_adapt": cfg.trainer.bn_adapt_enabled,
                              "kd_anchor_mode": cfg.trainer.kd_anchor_mode,
                              "kd": cfg.trainer.kd_weight > 0,
                              "replay": cfg.adaer.capacity > 0,
                              "fusion": cfg.fusion.enabled,
                              "guard": cfg.trainer.guard_enabled},
                   "jurang_domain": ctx_rows,
                   "biaya_komputasi": tm,
                   "sacps": {"context": controller.state.context,
                             "n_context_switch": controller.state.n_context_switch,
                             "n_bn_adapt": controller.state.n_bn_adapt,
                             "n_drifts": n_drift,
                             "restore": (controller.teacher.restore.stats_summary()
                                         if hasattr(controller.teacher, "restore")
                                         else {})},
                   "rows": rows, "temporal": temporal_log}, f, indent=2)
    print(f"\n-> {out}")


if __name__ == "__main__":
    main()
