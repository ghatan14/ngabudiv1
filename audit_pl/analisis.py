"""Audit kualitas pseudo-label terhadap GT KITTI yang DITAHAN.

    python -m audit_pl.analisis --log runs/audit_pl/ngabudi_s0_audit.pl.jsonl --eval-root data/kitti --eval-split training

GT hanya dibaca di sini, setelah run selesai; ia tidak pernah masuk ke run.
GT dibaca dengan `data.kitti.parse_kitti_label` -- fungsi yang sama dengan
evaluasi mAP naskah (8 kelas student, DontCare dibuang). Kotak DontCare dibaca
terpisah hanya untuk mengecualikan pseudo-label yang jatuh di wilayah itu.

Definisi (IoU 0.5, sama dengan mAP50):
  * Positif benar (TP): cocok dengan GT kelas sama yang belum terpakai
    (rakus menurut skor).
  * Salah kelas: IoU >= 0.5 dengan GT kelas lain.
  * Lokasi/duplikat: IoU 0.1-0.5 dengan GT kelas sama, atau GT-nya sudah dipakai.
  * Latar: tidak menyentuh GT mana pun.
  * DontCare: >= 50% luasnya di dalam kotak DontCare -> tidak dihitung.
  * Presisi = TP / (positif - DontCare); recall = GT yang tertutup positif / GT.
  * GT "terlindung" = tidak tertutup positif tetapi IoU >= 0.5 dengan wilayah
    IGNORE (di sana L_KD ke model sumber beku selalu aktif, bobot x3); GT
    "terlewat" = tidak tertutup keduanya (hanya menjadi latar bagi loss deteksi).
  * Konflik teacher-student = deteksi student yang tumpang tindih (IoU >= agree_iou)
    dengan label positif berkelas lain.
  * Kotak student "tunggal tinggi" = deteksi student tanpa pasangan dengan skor
    >= student_conf. Pada profil 'domain' kotak ini menjadi IGNORE; hanya
    --student-positive yang akan menjadikannya positif. Presisinya terhadap GT
    menunjukkan apa yang akan ditambahkan aturan promosi.
Interval: bootstrap per-frame (1000 ulangan), 95%.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys

import numpy as np

IOU_THR = 0.5


# --------------------------------------------------------------------------- #
def _iou(a, b):
    a = np.asarray(a, np.float64).reshape(-1, 4)
    b = np.asarray(b, np.float64).reshape(-1, 4)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    aa = np.clip(a[:, 2] - a[:, 0], 0, None) * np.clip(a[:, 3] - a[:, 1], 0, None)
    ab = np.clip(b[:, 2] - b[:, 0], 0, None) * np.clip(b[:, 3] - b[:, 1], 0, None)
    return inter / np.maximum(aa[:, None] + ab[None, :] - inter, 1e-9)


def _ioa(a, b):
    """Bagian luas a yang berada di dalam b."""
    a = np.asarray(a, np.float64).reshape(-1, 4)
    b = np.asarray(b, np.float64).reshape(-1, 4)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    aa = np.clip(a[:, 2] - a[:, 0], 0, None) * np.clip(a[:, 3] - a[:, 1], 0, None)
    return inter / np.maximum(aa[:, None], 1e-9)


def _dontcare(path):
    out = []
    if not os.path.isfile(path):
        return out
    with open(path) as f:
        for line in f:
            p = line.split()
            if len(p) >= 8 and p[0] == "DontCare":
                out.append([float(v) for v in p[4:8]])
    return out


def cocokkan(boxes, cls, scores, gt_b, gt_c, dc_b):
    """Status tiap kotak + indeks GT yang tertutup. Rakus menurut skor."""
    n = len(boxes)
    status = [""] * n
    lawan = [-1] * n                     # kelas GT pada salah kelas
    used = np.zeros(len(gt_b), bool)
    iou = _iou(boxes, gt_b) if n and len(gt_b) else np.zeros((n, len(gt_b)))
    ioa_dc = _ioa(boxes, dc_b) if n and len(dc_b) else np.zeros((n, 0))
    gt_c = np.asarray(gt_c, np.int64)
    for p in np.argsort(-np.asarray(scores, np.float64), kind="stable"):
        c = int(cls[p])
        if len(gt_b):
            same = (gt_c == c) & ~used
            if same.any():
                cand = np.where(same)[0]
                j = int(cand[np.argmax(iou[p, cand])])
                if iou[p, j] >= IOU_THR:
                    used[j] = True
                    status[p] = "TP"
                    continue
            other = np.where(gt_c != c)[0]
            if len(other) and iou[p, other].max() >= IOU_THR:
                status[p] = "salah_kelas"
                lawan[p] = int(gt_c[other[np.argmax(iou[p, other])]])
                continue
            samec = np.where(gt_c == c)[0]
            if len(samec) and iou[p, samec].max() >= 0.1:
                status[p] = "lokasi"
                continue
        if ioa_dc.shape[1] and ioa_dc[p].max() >= 0.5:
            status[p] = "dontcare"
            continue
        status[p] = "latar"
    return status, lawan, used


# --------------------------------------------------------------------------- #
def _baca_log(path):
    meta, frames, upd = {}, [], []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                o = json.loads(line)
            except Exception:
                continue
            t = o.get("type")
            if t == "meta":
                meta = o
            elif t == "frame":
                frames.append(o)
            elif t == "update":
                upd.append(o)
    frames.sort(key=lambda o: o["i"])
    return meta, frames, upd


def _boot(num, den, B=1000, seed=0):
    """CI 95% rasio sum(num)/sum(den), resampling frame."""
    num = np.asarray(num, np.float64)
    den = np.asarray(den, np.float64)
    if den.sum() <= 0 or len(den) < 2:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(den), size=(B, len(den)))
    s_den = den[idx].sum(1)
    r = np.where(s_den > 0, num[idx].sum(1) / np.maximum(s_den, 1e-12), np.nan)
    lo, hi = np.nanpercentile(r, [2.5, 97.5])
    return float(num.sum() / den.sum()), float(lo), float(hi)


def _boot_beda(n1, d1, n2, d2, B=1000, seed=1):
    """CI 95% selisih rasio (jendela 2 - jendela 1)."""
    n1, d1, n2, d2 = (np.asarray(x, np.float64) for x in (n1, d1, n2, d2))
    if d1.sum() <= 0 or d2.sum() <= 0 or len(d1) < 2 or len(d2) < 2:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    i1 = rng.integers(0, len(d1), size=(B, len(d1)))
    i2 = rng.integers(0, len(d2), size=(B, len(d2)))
    r1 = n1[i1].sum(1) / np.maximum(d1[i1].sum(1), 1e-12)
    r2 = n2[i2].sum(1) / np.maximum(d2[i2].sum(1), 1e-12)
    lo, hi = np.percentile(r2 - r1, [2.5, 97.5])
    return float(n2.sum() / d2.sum() - n1.sum() / d1.sum()), float(lo), float(hi)


def _fmt(x, nd=3):
    return "–" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{nd}f}"


def _fmt_ci(t):
    m, lo, hi = t
    if np.isnan(m):
        return "–"
    return f"{m:.3f} [{lo:.3f}, {hi:.3f}]"


# --------------------------------------------------------------------------- #
def main(argv=None):
    ap = argparse.ArgumentParser(description="Audit pseudo-label vs GT KITTI")
    ap.add_argument("--log", required=True)
    ap.add_argument("--eval-root", default="data/kitti")
    ap.add_argument("--eval-split", default="training")
    ap.add_argument("--label-subdir", default="label_2")
    ap.add_argument("--jendela", type=int, default=6)
    ap.add_argument("--semua-frame", action="store_true",
                    help="ikutkan frame yang ditolak gerbang kualitas "
                         "(bawaan: hanya frame yang masuk antrean pelatihan)")
    ap.add_argument("--out-prefix", default=None)
    a = ap.parse_args(argv)

    try:
        sys.stdout.reconfigure(errors="replace")
    except Exception:
        pass

    from config.config_base import STUDENT_CLASSES
    from data.kitti import parse_kitti_label

    names = list(STUDENT_CLASSES)
    class_index = {c: i for i, c in enumerate(names)}
    C = len(names)
    try:
        from config.config_base import default_config
        _cfg = default_config()
        agree_iou = float(_cfg.fusion.agree_iou)
        vru = {class_index[c] for c in _cfg.operational.vulnerable_classes
               if c in class_index}
    except Exception:
        agree_iou = 0.55
        vru = {class_index[c] for c in ("Pedestrian", "Person_sitting", "Cyclist")}
    meta, frames, upd = _baca_log(a.log)
    if not frames:
        raise SystemExit(f"Tidak ada rekaman frame di {a.log}")
    prefix = a.out_prefix or os.path.splitext(a.log)[0].replace(".pl", "") + "_pl"
    label_dir = os.path.join(a.eval_root, a.eval_split, a.label_subdir)

    n_all = len(frames)
    n_frames_total = max(o["i"] for o in frames) + 1
    K = max(1, int(a.jendela))
    edges = np.linspace(0, n_frames_total, K + 1).round().astype(int)
    upd_i = np.array([u["i"] for u in upd], np.int64)
    upd_steps = np.array([u["n_steps"] for u in upd], np.int64)

    # per-frame tallies
    F = []
    cls_tp = np.zeros(C)
    cls_pos = np.zeros(C)
    cls_gt = np.zeros(C)
    cls_gt_hit = np.zeros(C)
    cls_err = {k: np.zeros(C) for k in ("salah_kelas", "lokasi", "latar")}
    conf_mat = np.zeros((C, C), np.int64)   # [kelas GT, kelas pseudo-label]
    src_stat = {}
    konflik_hasil = {"student_benar": 0, "label_benar": 0, "keduanya_salah": 0}
    stu_tt_cls_tp = np.zeros(C)
    stu_tt_cls_n = np.zeros(C)
    n_missing_label = 0

    for o in frames:
        if not a.semua_frame and not o.get("acc", True):
            F.append(None)
            continue
        lp = os.path.join(label_dir, o["stem"] + ".txt")
        if not os.path.isfile(lp):
            n_missing_label += 1
            F.append(None)
            continue
        gts = parse_kitti_label(lp, class_index)
        gt_b = np.array([d.bbox for d in gts], np.float64).reshape(-1, 4)
        gt_c = np.array([d.class_id for d in gts], np.int64)
        dc_b = np.array(_dontcare(lp), np.float64).reshape(-1, 4)

        pos = o.get("pos") or []
        pb = np.array([r[:4] for r in pos], np.float64).reshape(-1, 4)
        pc = np.array([r[4] for r in pos], np.int64)
        ps = np.array([r[5] for r in pos], np.float64)
        st, lw, used = cocokkan(pb, pc, ps, gt_b, gt_c, dc_b)

        ign = o.get("ign") or []
        ib = np.array([r[:4] for r in ign], np.float64).reshape(-1, 4)
        gt_ign = np.zeros(len(gt_b), bool)
        if len(ib) and len(gt_b):
            gt_ign = (_iou(gt_b, ib).max(1) >= IOU_THR) & ~used

        rec = {"i": o["i"], "tp": 0, "npos": 0, "dc": 0, "gt": len(gt_b),
               "gt_hit": int(used.sum()), "gt_ign": int(gt_ign.sum()),
               "gt_miss": int(len(gt_b) - used.sum() - gt_ign.sum()),
               "salah_kelas": 0, "lokasi": 0, "latar": 0,
               "n_pos_all": len(pos), "n_ign": len(ign),
               "s_sepakat": 0, "s_konflik": 0, "s_tt": 0, "s_tr": 0,
               "s_tt_tp": 0, "s_tt_n": 0,
               "v_n": 0, "v_tp": 0, "vb_n": 0, "vb_tp": 0}
        for k, s in enumerate(st):
            c = int(pc[k])
            org = str(pos[k][6]) if len(pos[k]) > 6 else ""
            nsrc = int(pos[k][7]) if len(pos[k]) > 7 else 1
            grp = ">=2 sumber" if nsrc >= 2 else (org or "?")
            ss = src_stat.setdefault(grp, {"n": 0, "tp": 0})
            if s == "dontcare":
                rec["dc"] += 1
                continue
            rec["npos"] += 1
            cls_pos[c] += 1
            ss["n"] += 1
            if s == "TP":
                rec["tp"] += 1
                cls_tp[c] += 1
                ss["tp"] += 1
            else:
                rec[s] += 1
                cls_err[s][c] += 1
                if s == "salah_kelas" and lw[k] >= 0:
                    conf_mat[lw[k], c] += 1
        for c in gt_c:
            cls_gt[int(c)] += 1
        for j in np.where(used)[0]:
            cls_gt_hit[int(gt_c[j])] += 1

        stu = o.get("stu")
        if isinstance(stu, list) and stu:
            cats = [r[6] for r in stu]
            rec["s_sepakat"] = cats.count("sepakat")
            rec["s_konflik"] = cats.count("konflik")
            rec["s_tt"] = cats.count("tunggal_tinggi")
            rec["s_tr"] = cats.count("tunggal_rendah")
            # presisi kotak tunggal-tinggi (apa yang akan dipromosikan)
            tt = [r for r in stu if r[6] == "tunggal_tinggi"]
            if tt:
                tb = np.array([r[:4] for r in tt], np.float64)
                tc = np.array([r[4] for r in tt], np.int64)
                ts = np.array([r[5] for r in tt], np.float64)
                st2, _, _ = cocokkan(tb, tc, ts, gt_b, gt_c, dc_b)
                for k, s in enumerate(st2):
                    if s == "dontcare":
                        continue
                    rec["s_tt_n"] += 1
                    stu_tt_cls_n[int(tc[k])] += 1
                    if s == "TP":
                        rec["s_tt_tp"] += 1
                        stu_tt_cls_tp[int(tc[k])] += 1
            # siapa yang benar pada konflik
            kf = [r for r in stu if r[6] == "konflik"]
            for r in kf:
                if len(gt_b):
                    io = _iou([r[:4]], gt_b)[0]
                    j = int(np.argmax(io))
                    if io[j] >= IOU_THR and int(gt_c[j]) == int(r[4]):
                        konflik_hasil["student_benar"] += 1
                    elif io[j] >= IOU_THR and int(gt_c[j]) == int(r[7]):
                        konflik_hasil["label_benar"] += 1
                    else:
                        konflik_hasil["keduanya_salah"] += 1
                else:
                    konflik_hasil["keduanya_salah"] += 1
            # jalur umpan balik yang tersisa: suara student pada label positif
            sp = [r for r in stu if r[6] == "sepakat"]
            if sp and len(pb):
                sb = np.array([r[:4] for r in sp], np.float64)
                sc = np.array([r[4] for r in sp], np.int64)
                io = _iou(pb, sb)
                for k in range(len(pb)):
                    if st[k] == "dontcare":
                        continue
                    hit = (io[k] >= agree_iou) & (sc == int(pc[k]))
                    if not hit.any():
                        continue
                    rec["v_n"] += 1
                    rec["v_tp"] += int(st[k] == "TP")
                    nsrc = int(pos[k][7]) if len(pos[k]) > 7 else 1
                    if int(pc[k]) in vru and nsrc == 2:
                        rec["vb_n"] += 1
                        rec["vb_tp"] += int(st[k] == "TP")
        F.append(rec)

    # ---------------- jendela ----------------
    rows = []
    win_arrays = []
    for w in range(K):
        lo, hi = int(edges[w]), int(edges[w + 1])
        R = [r for r, o in zip(F, frames) if lo <= o["i"] < hi]
        n_frame_w = sum(1 for o in frames if lo <= o["i"] < hi)
        Rv = [r for r in R if r is not None]
        g = lambda k: np.array([r[k] for r in Rv], np.float64)  # noqa: E731
        prec = _boot(g("tp"), g("npos"), seed=10 + w)
        rec_ = _boot(g("gt_hit"), g("gt"), seed=20 + w)
        tt_p = _boot(g("s_tt_tp"), g("s_tt_n"), seed=30 + w)
        nf = max(1, len(Rv))
        cum_upd = int((upd_i < hi).sum())
        cum_steps = int(upd_steps[upd_i < hi].sum()) if len(upd_i) else 0
        row = {
            "jendela": w + 1, "frame_awal": lo, "frame_akhir": hi - 1,
            "n_frame": n_frame_w, "n_dipakai": len(Rv),
            "frac_diterima": len(Rv) / max(1, n_frame_w) if not a.semua_frame else None,
            "pembaruan_kumulatif": cum_upd, "langkah_kumulatif": cum_steps,
            "positif_per_frame": g("npos").sum() / nf,
            "presisi": prec[0], "presisi_lo": prec[1], "presisi_hi": prec[2],
            "recall": rec_[0], "recall_lo": rec_[1], "recall_hi": rec_[2],
            "frac_salah_kelas": g("salah_kelas").sum() / max(1, g("npos").sum()),
            "frac_lokasi": g("lokasi").sum() / max(1, g("npos").sum()),
            "frac_latar": g("latar").sum() / max(1, g("npos").sum()),
            "gt_terlindung": g("gt_ign").sum() / max(1, g("gt").sum()),
            "gt_terlewat": g("gt_miss").sum() / max(1, g("gt").sum()),
            "konflik_per_100_frame": 100 * g("s_konflik").sum() / nf,
            "frac_frame_konflik": float((g("s_konflik") > 0).mean()) if len(Rv) else float("nan"),
            "sepakat_per_frame": g("s_sepakat").sum() / nf,
            "tunggal_tinggi_per_100_frame": 100 * g("s_tt").sum() / nf,
            "presisi_tunggal_tinggi": tt_p[0], "presisi_tt_lo": tt_p[1],
            "presisi_tt_hi": tt_p[2],
        }
        rows.append(row)
        win_arrays.append({k: g(k) for k in ("tp", "npos", "gt_hit", "gt")})

    Rall = [r for r in F if r is not None]
    G = lambda k: np.array([r[k] for r in Rall], np.float64)  # noqa: E731
    tot = {
        "n_frame_rekaman": n_all, "n_dipakai": len(Rall),
        "n_tanpa_label": n_missing_label,
        "presisi": _boot(G("tp"), G("npos"), seed=101),
        "recall": _boot(G("gt_hit"), G("gt"), seed=102),
        "presisi_tunggal_tinggi": _boot(G("s_tt_tp"), G("s_tt_n"), seed=103),
        "n_positif": int(G("npos").sum()), "n_dontcare": int(G("dc").sum()),
        "n_gt": int(G("gt").sum()),
        "frac_salah_kelas": G("salah_kelas").sum() / max(1, G("npos").sum()),
        "frac_lokasi": G("lokasi").sum() / max(1, G("npos").sum()),
        "frac_latar": G("latar").sum() / max(1, G("npos").sum()),
        "gt_terlindung": G("gt_ign").sum() / max(1, G("gt").sum()),
        "gt_terlewat": G("gt_miss").sum() / max(1, G("gt").sum()),
        "n_konflik": int(G("s_konflik").sum()),
        "konflik_per_100_frame": 100 * G("s_konflik").sum() / max(1, len(Rall)),
        "frac_frame_konflik": float((G("s_konflik") > 0).mean()) if Rall else float("nan"),
        "n_sepakat": int(G("s_sepakat").sum()),
        "n_tunggal_tinggi": int(G("s_tt").sum()),
        "n_tunggal_rendah": int(G("s_tr").sum()),
        "n_tunggal_tinggi_dinilai": int(G("s_tt_n").sum()),
        "n_tunggal_tinggi_benar": int(G("s_tt_tp").sum()),
        "konflik_hasil": konflik_hasil,
        "positif_dengan_suara_student": _boot(G("v_tp"), G("v_n"), seed=104),
        "n_positif_dengan_suara_student": int(G("v_n").sum()),
        "positif_vru_bergantung_student": _boot(G("vb_tp"), G("vb_n"), seed=105),
        "n_positif_vru_bergantung_student": int(G("vb_n").sum()),
        "pembaruan": int(len(upd)), "langkah": int(upd_steps.sum()) if len(upd) else 0,
    }
    if K >= 2:
        w1, w2 = win_arrays[0], win_arrays[-1]
        tot["beda_presisi_akhir_awal"] = _boot_beda(w1["tp"], w1["npos"],
                                                    w2["tp"], w2["npos"], seed=201)
        tot["beda_recall_akhir_awal"] = _boot_beda(w1["gt_hit"], w1["gt"],
                                                   w2["gt_hit"], w2["gt"], seed=202)

    per_kelas = []
    for c in range(C):
        if cls_gt[c] == 0 and cls_pos[c] == 0:
            continue
        top = ""
        if cls_err["salah_kelas"][c] > 0:
            j = int(np.argmax(conf_mat[:, c]))
            top = f"{names[j]} ({int(conf_mat[j, c])})"
        per_kelas.append({
            "kelas": names[c], "n_gt": int(cls_gt[c]), "n_positif": int(cls_pos[c]),
            "presisi": cls_tp[c] / cls_pos[c] if cls_pos[c] else float("nan"),
            "recall": cls_gt_hit[c] / cls_gt[c] if cls_gt[c] else float("nan"),
            "salah_kelas": int(cls_err["salah_kelas"][c]),
            "lokasi": int(cls_err["lokasi"][c]), "latar": int(cls_err["latar"][c]),
            "salah_kelas_terbanyak_dari_gt": top,
            "student_tt_n": int(stu_tt_cls_n[c]),
            "student_tt_presisi": (stu_tt_cls_tp[c] / stu_tt_cls_n[c]
                                   if stu_tt_cls_n[c] else float("nan")),
        })
    per_sumber = [{"sumber": k, "n": v["n"],
                   "presisi": v["tp"] / v["n"] if v["n"] else float("nan")}
                  for k, v in sorted(src_stat.items(), key=lambda kv: -kv[1]["n"])]

    # ---------------- tulis ----------------
    os.makedirs(os.path.dirname(os.path.abspath(prefix)), exist_ok=True)
    with open(prefix + "_jendela.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow(r)
    with open(prefix + "_ringkasan.json", "w", encoding="utf-8") as f:
        json.dump({"meta": meta, "total": tot, "jendela": rows,
                   "per_kelas": per_kelas, "per_sumber": per_sumber,
                   "matriks_salah_kelas": {"baris_gt": names, "kolom_pl": names,
                                           "nilai": conf_mat.tolist()}},
                  f, indent=2, default=float)

    L = []
    L.append(f"# Audit pseudo-label NGABUDI (seed {meta.get('seed', '?')})\n")
    L.append(f"Frame direkam: {n_all}; dinilai: {len(Rall)} "
             f"({'semua frame' if a.semua_frame else 'hanya frame yang masuk antrean pelatihan'}); "
             f"pembaruan: {tot['pembaruan']}, langkah gradien: {tot['langkah']}. "
             f"IoU 0.5; interval = bootstrap per-frame 95%.\n")
    L.append("## Ringkasan seluruh aliran\n")
    L.append("| Ukuran | Nilai |")
    L.append("|---|---|")
    L.append(f"| Presisi pseudo-label positif | {_fmt_ci(tot['presisi'])} |")
    L.append(f"| Recall pseudo-label positif | {_fmt_ci(tot['recall'])} |")
    L.append(f"| Positif dinilai / di DontCare | {tot['n_positif']} / {tot['n_dontcare']} |")
    L.append(f"| Galat: salah kelas / lokasi-duplikat / latar | "
             f"{_fmt(tot['frac_salah_kelas'])} / {_fmt(tot['frac_lokasi'])} / {_fmt(tot['frac_latar'])} |")
    L.append(f"| GT terlindung IGNORE / GT terlewat | {_fmt(tot['gt_terlindung'])} / {_fmt(tot['gt_terlewat'])} |")
    L.append(f"| Konflik teacher-student (per 100 frame; frame berkonflik) | "
             f"{_fmt(tot['konflik_per_100_frame'], 1)}; {_fmt(tot['frac_frame_konflik'])} |")
    kh = tot["konflik_hasil"]
    nk = max(1, sum(kh.values()))
    L.append(f"| Hasil konflik: student benar / label benar / keduanya salah | "
             f"{kh['student_benar']} / {kh['label_benar']} / {kh['keduanya_salah']} "
             f"({kh['student_benar'] / nk:.2f} / {kh['label_benar'] / nk:.2f} / {kh['keduanya_salah'] / nk:.2f}) |")
    L.append(f"| Kotak student: sepakat / konflik / tunggal tinggi / tunggal rendah | "
             f"{tot['n_sepakat']} / {tot['n_konflik']} / {tot['n_tunggal_tinggi']} / {tot['n_tunggal_rendah']} |")
    L.append(f"| Presisi kotak student tunggal tinggi (yang akan dipromosikan) | "
             f"{_fmt_ci(tot['presisi_tunggal_tinggi'])} "
             f"({tot['n_tunggal_tinggi_benar']} benar dari {tot['n_tunggal_tinggi_dinilai']}) |")
    L.append(f"| Positif yang didukung suara student: n / presisi | "
             f"{tot['n_positif_dengan_suara_student']} / "
             f"{_fmt_ci(tot['positif_dengan_suara_student'])} |")
    L.append(f"| Positif VRU yang lolos gerbang dua sumber berkat suara student: n / presisi | "
             f"{tot['n_positif_vru_bergantung_student']} / "
             f"{_fmt_ci(tot['positif_vru_bergantung_student'])} |")
    if "beda_presisi_akhir_awal" in tot:
        L.append(f"| Δ presisi, jendela terakhir − pertama | {_fmt_ci(tot['beda_presisi_akhir_awal'])} |")
        L.append(f"| Δ recall, jendela terakhir − pertama | {_fmt_ci(tot['beda_recall_akhir_awal'])} |")
    L.append("")
    L.append("## Evolusi sepanjang aliran\n")
    L.append("| Jendela | Frame | Diterima | Pembaruan kumulatif | Positif/frame | Presisi [95% CI] | Recall [95% CI] | Salah kelas | GT terlewat | Konflik/100 frame | Student tunggal tinggi/100 frame | Presisi tunggal tinggi |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        L.append(f"| {r['jendela']} | {r['frame_awal']}–{r['frame_akhir']} | "
                 f"{_fmt(r['frac_diterima'], 2) if r['frac_diterima'] is not None else '–'} | "
                 f"{r['pembaruan_kumulatif']} | {_fmt(r['positif_per_frame'], 2)} | "
                 f"{_fmt_ci((r['presisi'], r['presisi_lo'], r['presisi_hi']))} | "
                 f"{_fmt_ci((r['recall'], r['recall_lo'], r['recall_hi']))} | "
                 f"{_fmt(r['frac_salah_kelas'])} | {_fmt(r['gt_terlewat'])} | "
                 f"{_fmt(r['konflik_per_100_frame'], 1)} | "
                 f"{_fmt(r['tunggal_tinggi_per_100_frame'], 1)} | "
                 f"{_fmt(r['presisi_tunggal_tinggi'])} |")
    L.append("")
    L.append("## Per kelas\n")
    L.append("| Kelas | GT | Positif | Presisi | Recall | Salah kelas | Lokasi | Latar | Salah kelas terbanyak (GT sebenarnya) | Student tunggal tinggi: n / presisi |")
    L.append("|---|---|---|---|---|---|---|---|---|---|")
    for r in per_kelas:
        L.append(f"| {r['kelas']} | {r['n_gt']} | {r['n_positif']} | {_fmt(r['presisi'])} | "
                 f"{_fmt(r['recall'])} | {r['salah_kelas']} | {r['lokasi']} | {r['latar']} | "
                 f"{r['salah_kelas_terbanyak_dari_gt'] or '–'} | "
                 f"{r['student_tt_n']} / {_fmt(r['student_tt_presisi'])} |")
    L.append("")
    L.append("## Per sumber label positif\n")
    L.append("| Sumber | n | Presisi |")
    L.append("|---|---|---|")
    for r in per_sumber:
        L.append(f"| {r['sumber']} | {r['n']} | {_fmt(r['presisi'])} |")
    L.append("")
    md = "\n".join(L)
    with open(prefix + "_ringkasan.md", "w", encoding="utf-8") as f:
        f.write(md + "\n")
    print("\n" + md)
    print(f"-> {prefix}_ringkasan.md | {prefix}_jendela.csv | {prefix}_ringkasan.json")
    return {"total": tot, "jendela": rows, "per_kelas": per_kelas,
            "per_sumber": per_sumber}


if __name__ == "__main__":
    main()
