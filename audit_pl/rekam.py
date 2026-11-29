"""Perekam pseudo-label NGABUDI yang PASIF.

Dua kait dipasang pada `teacher.teacher_subsystem.TeacherSubsystem`, dan satu
pada `sacps.controller.SACPSController`. Ketiganya memanggil fungsi aslinya
tanpa mengubah argumen maupun keluarannya; yang ditambahkan hanya penulisan
salinan ke berkas JSONL.

  * `_fuse_source(origin="student")`: setiap deteksi student diklasifikasi
    terhadap label positif yang ada SAAT ITU, dengan aturan dan ambang yang
    sama persis dengan fungsi aslinya:
        sepakat         IoU >= agree_iou, kelas sama   -> menambah satu sumber
        konflik         IoU >= agree_iou, kelas beda   -> IGNORE
        tunggal_tinggi  tanpa pasangan, skor >= pos_conf
                        -> IGNORE pada profil 'domain'; POSITIF hanya bila
                           --student-positive (aturan promosi)
        tunggal_rendah  tanpa pasangan, skor < pos_conf -> IGNORE apa pun profilnya
  * `process()`: label akhir frame (positif, ignore, asal sumber, n_src,
    accepted, quality) disalin ke JSONL.
  * `process_frame()`: setiap pemicuan pembaruan dicatat (frame, langkah).

GT TIDAK dibaca di modul ini. Perbandingan dengan GT dilakukan setelah run oleh
`audit_pl.analisis`.
"""

from __future__ import annotations

import json
import os

import numpy as np

_S = {"fh": None, "stu": None, "n": 0, "pasang": False, "asli": {}}

CTX_KEYS = ("n_anchor_added", "anchor_conflict", "anchor_to_ignore",
            "anchor_agree", "n_student_added", "student_conflict",
            "student_to_ignore", "student_agree", "n_demoted_min_src",
            "n_pseudo_labels", "restored")


def _box(d) -> list:
    b = np.asarray(d.bbox, dtype=np.float64).reshape(-1)[:4]
    return [round(float(x), 1) for x in b]


def _aman(v):
    if isinstance(v, (bool, int, float, str)) or v is None:
        return v
    try:
        return float(v)
    except Exception:
        return str(v)


def _klasifikasi_student(fcfg, pls, dets, ignore_conf, pos_conf) -> list:
    """Salinan logika `_fuse_source` untuk sumber student -- hanya membaca."""
    from core.fusion import iou_matrix_np

    ignore_conf = float(ignore_conf if ignore_conf is not None else 0.0)
    pos_conf = float(pos_conf if pos_conf is not None else 1.0)
    dets = [d for d in (dets or []) if d.score >= ignore_conf]
    t_dets = list(pls.detections)
    iou = t_cls = None
    if dets and t_dets:
        tb = np.array([d.bbox for d in t_dets], np.float32).reshape(-1, 4)
        sb = np.array([d.bbox for d in dets], np.float32).reshape(-1, 4)
        iou = iou_matrix_np(sb, tb)
        t_cls = np.array([d.class_id for d in t_dets], np.int64)
    out = []
    for i, sd in enumerate(dets):
        overlap = -1
        if iou is not None:
            cand = np.where(iou[i] >= fcfg.agree_iou)[0]
            if len(cand):
                overlap = int(cand[np.argmax(iou[i][cand])])
        if overlap >= 0 and int(t_cls[overlap]) == int(sd.class_id):
            cat, lawan = "sepakat", int(t_cls[overlap])
        elif overlap >= 0:
            cat, lawan = "konflik", int(t_cls[overlap])
        elif sd.score >= pos_conf:
            cat, lawan = "tunggal_tinggi", -1
        else:
            cat, lawan = "tunggal_rendah", -1
        out.append(_box(sd) + [int(sd.class_id), round(float(sd.score), 4),
                               cat, lawan])
    return out


def _tulis(obj: dict) -> None:
    fh = _S["fh"]
    if fh is None:
        return
    fh.write(json.dumps(obj) + "\n")
    _S["n"] += 1
    if _S["n"] % 200 == 0:
        fh.flush()


def pasang(path: str, meta: dict | None = None) -> None:
    """Pasang kait perekam. Aman dipanggil sekali per proses."""
    import sacps.controller as SC
    import teacher.teacher_subsystem as TS

    if _S["pasang"]:
        return
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    _S["fh"] = open(path, "w", encoding="utf-8")
    _tulis({"type": "meta", **(meta or {})})

    asli_fuse = TS.TeacherSubsystem._fuse_source
    asli_proc = TS.TeacherSubsystem.process
    asli_frame = SC.SACPSController.process_frame
    _S["asli"] = {"fuse": asli_fuse, "proc": asli_proc, "frame": asli_frame}

    def fuse(self, pls, dets, *args, **kwargs):
        origin = kwargs.get("origin", args[0] if len(args) > 0 else None)
        if origin == "student":
            try:
                pos_conf = kwargs.get("pos_conf", args[1] if len(args) > 1 else None)
                ign_conf = kwargs.get("ignore_conf", args[2] if len(args) > 2 else None)
                _S["stu"] = _klasifikasi_student(self.cfg.fusion, pls, dets,
                                                 ign_conf, pos_conf)
            except Exception as e:                       # rekaman tak boleh
                _S["stu"] = {"galat": repr(e)}           # menghentikan run
        return asli_fuse(self, pls, dets, *args, **kwargs)

    def process(self, frame, student=None, student_dets=None):
        _S["stu"] = None
        pls = asli_proc(self, frame, student=student, student_dets=student_dets)
        try:
            _tulis({
                "type": "frame",
                "i": int(frame.frame_id),
                "stem": os.path.splitext(os.path.basename(str(frame.source)))[0],
                "acc": bool(pls.accepted),
                "q": round(float(pls.quality), 4),
                "pos": [_box(d) + [int(d.class_id), round(float(d.score), 4),
                                   str(getattr(d, "origin", "")),
                                   int(getattr(d, "n_src", 1) or 1)]
                        for d in pls.detections],
                "ign": [_box(d) + [int(d.class_id), round(float(d.score), 4),
                                   str(getattr(d, "origin", ""))]
                        for d in pls.ignore_regions],
                "stu": _S["stu"],
                "ctx": {k: _aman(pls.context.get(k)) for k in CTX_KEYS
                        if k in pls.context},
            })
        except Exception as e:
            _tulis({"type": "galat", "i": int(getattr(frame, "frame_id", -1)),
                    "galat": repr(e)})
        return pls

    def process_frame(self, frame, *args, **kwargs):
        rec = asli_frame(self, frame, *args, **kwargs)
        try:
            u = (rec.get("event") or {}).get("update")
            if u and "n_steps" in u:
                _tulis({"type": "update", "i": int(frame.frame_id),
                        "n_steps": int(u.get("n_steps") or 0)})
        except Exception:
            pass
        return rec

    TS.TeacherSubsystem._fuse_source = fuse
    TS.TeacherSubsystem.process = process
    SC.SACPSController.process_frame = process_frame
    _S["pasang"] = True


def tutup() -> int:
    """Lepas kait dan tutup berkas. Mengembalikan jumlah baris tertulis."""
    import sacps.controller as SC
    import teacher.teacher_subsystem as TS

    if _S["pasang"]:
        TS.TeacherSubsystem._fuse_source = _S["asli"]["fuse"]
        TS.TeacherSubsystem.process = _S["asli"]["proc"]
        SC.SACPSController.process_frame = _S["asli"]["frame"]
        _S["pasang"] = False
    if _S["fh"] is not None:
        _S["fh"].flush()
        _S["fh"].close()
        _S["fh"] = None
    return _S["n"]
