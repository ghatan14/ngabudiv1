"""Gambar bukti: dari deteksi teacher menjadi pseudo-label yang dilatihkan.

    python -m tools.gambar_pseudolabel \
        --weights runs/base/yolo26s_kitti.pt \
        --image data/kitti/training/image_2/000123.png \
        --shift 0.6 --out figs/pseudolabel

Menjalankan JALUR SUNGGUHAN, bukan tiruan: VLOD multi-view + WBF, filter tiga
tingkat, model jangkar, fusi, gerbang dua-sumber, dan gerbang kualitas frame --
persis kode yang dipakai `deploy_sim`. Butuh bobot student dan bobot VLOD
(`yolov8m-worldv2.pt`), jadi dijalankan di mesin yang punya keduanya.

Lima panel:

  (a) frame TERGESER + deteksi student        -- apa yang student lihat & yakini
  (b) frame TERESTORASI + deteksi VLOD mentah -- apa yang teacher lihat & usulkan
  (c) frame TERESTORASI + deteksi JANGKAR     -- bobot dasar beku, sumber kedua
  (d) frame TERGESER + PSEUDO-LABEL AKHIR     -- yang benar-benar dilatihkan
  (e) frame TERGESER + anotasi GT             -- pembanding (bila label ada)

Panel (d) adalah intinya. Kotak BIRU = POSITIF, dilatihkan sebagai objek.
Kotak ORANYE putus-putus = IGNORE: loss di sana diredam, TIDAK diperlakukan
sebagai latar. Perbedaan itulah yang mencegah objek terlewat menghapus kelasnya
sendiri dari head.

Perhatikan latar panel (d): ia frame TERGESER, bukan yang terestorasi.
Restorasi hanya menyentuh jalur teacher; student dilatih dan diinferensikan
pada frame mentah.
"""

from __future__ import annotations

import argparse
import os
import sys

ROOT = os.path.abspath(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

import cv2  # noqa: E402
import numpy as np  # noqa: E402

# Palet tervalidasi (RGB).
COL = {
    "student": (237, 161, 0),      # kuning  - slot 4
    "teacher": (27, 175, 122),     # aqua    - slot 3
    "anchor": (74, 58, 167),       # violet  - slot 7
    "pos": (42, 120, 214),         # biru    - slot 1
    "ignore": (235, 104, 52),      # oranye  - slot 2
    "gt": (11, 11, 11),            # tinta
}


def dashed_rect(img, p1, p2, color, thick=2, dash=9, gap=6):
    x1, y1 = p1
    x2, y2 = p2
    for (ax, ay, bx, by) in ((x1, y1, x2, y1), (x2, y1, x2, y2),
                             (x2, y2, x1, y2), (x1, y2, x1, y1)):
        n = int(max(abs(bx - ax), abs(by - ay)))
        if n == 0:
            continue
        step = dash + gap
        for t in range(0, n, step):
            t2 = min(t + dash, n)
            cv2.line(img,
                     (int(ax + (bx - ax) * t / n), int(ay + (by - ay) * t / n)),
                     (int(ax + (bx - ax) * t2 / n), int(ay + (by - ay) * t2 / n)),
                     color, thick, cv2.LINE_AA)


def _overlaps(a, boxes):
    ax1, ay1, ax2, ay2 = a
    for bx1, by1, bx2, by2 in boxes:
        if ax1 < bx2 and bx1 < ax2 and ay1 < by2 and by1 < ay2:
            return True
    return False


def draw(img, dets, color, dashed=False, tag="", show_score=True):
    """Gambar kotak + keping label. Identitas dibawa warna DAN teks, tidak
    pernah warna saja.

    Keping label yang bertabrakan digeser ke bawah sampai bebas. Pada adegan
    berkendara objek sering berkerumun di garis cakrawala, dan keping yang
    saling menimpa membuat kelas serta skornya tidak terbaca -- justru dua hal
    yang ingin ditunjukkan gambar ini.
    """
    out = img.copy()
    h, w = out.shape[:2]
    taken: list[tuple[int, int, int, int]] = []
    dets = sorted(dets, key=lambda d: -float(d.score))
    for d in dets:
        x1, y1, x2, y2 = [int(round(v)) for v in np.asarray(d.bbox).tolist()]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w - 1, x2), min(h - 1, y2)
        if x2 <= x1 or y2 <= y1:
            continue
        if dashed:
            dashed_rect(out, (x1, y1), (x2, y2), color, 2)
        else:
            cv2.rectangle(out, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)
        txt = d.class_name if not show_score else f"{d.class_name} {d.score:.2f}"
        if tag:
            txt += f" [{tag}]"
        (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
        ch = th + 5
        ty = y1 - ch if y1 - ch > 0 else y2 + 2
        for _ in range(6):                       # geser turun sampai bebas
            chip = (x1, ty, x1 + tw + 6, ty + ch)
            if not _overlaps(chip, taken) and ty + ch < h:
                break
            ty += ch + 2
        ty = min(ty, h - ch - 1)
        taken.append((x1, ty, x1 + tw + 6, ty + ch))
        cv2.rectangle(out, (x1, ty), (x1 + tw + 6, ty + ch), color, -1)
        cv2.putText(out, txt, (x1 + 3, ty + th + 1), cv2.FONT_HERSHEY_SIMPLEX,
                    0.42, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def prop_to_dets(proposal, prompt_to_class, class_names, conf=0.05):
    from core.types import Detection
    out = []
    b = np.asarray(proposal.boxes, np.float32).reshape(-1, 4)
    s = np.asarray(proposal.scores, np.float32).reshape(-1)
    c = np.asarray(proposal.class_ids, np.int64).reshape(-1)
    for i in range(len(b)):
        cid = prompt_to_class.get(int(c[i]))
        if cid is None or s[i] < conf:
            continue
        out.append(Detection(bbox=b[i], score=float(s[i]), class_id=cid,
                             class_name=class_names[cid], origin="teacher"))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--weights", required=True)
    p.add_argument("--image", required=True)
    p.add_argument("--label", default=None,
                   help="berkas label KITTI untuk panel GT; otomatis dicari di "
                        "../label_2/<stem>.txt bila tidak diisi")
    p.add_argument("--shift", type=float, default=0.6)
    p.add_argument("--out", default="figs/pseudolabel")
    p.add_argument("--width", type=float, default=7.0)
    p.add_argument("--device", default="auto")
    args = p.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from config.config_base import default_config, domain_adaptation_profile
    from core.types import Frame
    from data.kitti import parse_kitti_label
    from data.shift import PhotometricShift
    from sacps.controller import SACPSController

    cfg = domain_adaptation_profile(default_config())
    cfg.student.weights = args.weights
    cfg.student.device = args.device

    bgr = cv2.imread(args.image)
    if bgr is None:
        raise FileNotFoundError(args.image)
    rgb0 = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    s = float(args.shift)
    sh = (PhotometricShift(gamma=1.0 + 1.6 * s, alpha=1.0 - 0.30 * s,
                           beta=-35.0 * s, noise_std=12.0 * s, seed=42)
          if s > 0 else PhotometricShift())
    rgb = sh.apply(rgb0) if not sh.is_identity else rgb0

    ctrl = SACPSController.from_config(cfg)
    ctrl.teacher.set_full_vocabulary()
    ctrl.teacher.set_restoration(True)          # aksi Configuration, dipaksa

    names = cfg.student_classes
    student_dets = ctrl.student.predict(rgb)

    # jalur teacher: citra terestorasi
    t_img = ctrl.teacher.restore(rgb)
    vlod_prop = ctrl.teacher.vlod.predict_multiview(t_img)
    vlod_dets = prop_to_dets(vlod_prop, ctrl.teacher.filter.prompt_to_class,
                             names, conf=cfg.filter.ignore_thresh)
    anchor_dets = (ctrl.teacher.anchor.predict(t_img,
                                               conf=cfg.fusion.anchor_ignore_conf)
                   if ctrl.teacher.anchor is not None else [])

    # jalur lengkap -> pseudo-label final
    frame = Frame(image=rgb, frame_id=0, source=args.image)
    pls = ctrl.teacher.process(frame, student=ctrl.student,
                               student_dets=student_dets)
    ctx = pls.context

    lab = args.label
    if lab is None:
        stem = os.path.splitext(os.path.basename(args.image))[0]
        cand = os.path.join(os.path.dirname(os.path.dirname(args.image)),
                            "label_2", stem + ".txt")
        lab = cand if os.path.isfile(cand) else None
    gts = parse_kitti_label(lab, {c: i for i, c in enumerate(names)}) if lab else []

    panels = [
        (f"(a) SHIFTED frame + student detections  ({len(student_dets)} boxes, "
         f"conf>={cfg.student.conf})",
         draw(rgb, student_dets, COL["student"])),
        (f"(b) RESTORED frame + raw VLOD proposals  "
         f"({len(vlod_dets)} boxes after WBF)",
         draw(t_img, vlod_dets, COL["teacher"])),
        (f"(c) RESTORED frame + ANCHOR model (frozen base weights)  "
         f"({len(anchor_dets)} boxes)",
         draw(t_img, anchor_dets, COL["anchor"])),
        (f"(d) FINAL PSEUDO-LABELS over the SHIFTED frame  —  "
         f"{len(pls.detections)} POSITIVE (blue), "
         f"{len(pls.ignore_regions)} IGNORE (dashed orange)",
         draw(draw(rgb, pls.ignore_regions, COL["ignore"], dashed=True),
              pls.detections, COL["pos"])),
    ]
    if gts:
        panels.append((f"(e) ground-truth annotations (reference, NOT used for training)  "
                       f"({len(gts)} objects)",
                       draw(rgb, gts, COL["gt"], show_score=False)))

    ar = rgb.shape[0] / rgb.shape[1]
    fig, axes = plt.subplots(len(panels), 1,
                             figsize=(args.width,
                                      len(panels) * (args.width * ar + 0.30)))
    fig.patch.set_facecolor("white")
    for ax, (title, im) in zip(np.atleast_1d(axes), panels):
        ax.imshow(im)
        ax.set_title(title, fontsize=8, color="#0b0b0b", loc="left", pad=3)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_color("#e7e6e2")
    fig.tight_layout(pad=0.5, h_pad=0.9)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(f"{args.out}.{ext}", dpi=220, bbox_inches="tight",
                    facecolor="white")
    print(f"-> {args.out}.png / .pdf")

    print("\nrantai keputusan pada frame ini:")
    print(f"  usulan VLOD mentah (setelah WBF)   : {len(vlod_dets)}")
    print(f"  lolos filter tiga tingkat -> POSITIF: "
          f"{ctx.get('n_pseudo_labels')}")
    print(f"  ditambahkan model jangkar          : {ctx.get('n_anchor_added')}")
    print(f"  ditambahkan student                : {ctx.get('n_student_added')} "
          f"(mode: {'IGNORE saja' if cfg.fusion.student_only_as_ignore else 'boleh POSITIF'})")
    print(f"  diturunkan gerbang >=2 sumber      : "
          f"{ctx.get('n_demoted_min_src', 0)}  "
          f"(kelas: {', '.join(cfg.fusion.min_sources_classes) or 'semua'})")
    print(f"  TOTAL POSITIF (dilatihkan)         : {len(pls.detections)}")
    print(f"  TOTAL IGNORE (loss diredam)        : {len(pls.ignore_regions)}")
    print(f"  frame diterima gerbang kualitas    : {pls.accepted}"
          + (f"  (alasan: {ctx.get('gate_reason')})" if not pls.accepted else ""))
    if gts:
        print(f"  objek GT sesungguhnya              : {len(gts)}  "
              f"-> recall POSITIF kasar "
              f"{len(pls.detections) / max(1, len(gts)):.2f}")
    print(f"  restorasi diterapkan               : {ctx.get('restored')}  "
          f"{ctx.get('restore_params')}")


if __name__ == "__main__":
    main()
