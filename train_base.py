"""Latih base student KITTI.

Tambahan v2: `--classes`. Ini yang membuat skenario class-incremental sejati
mungkin dilakukan.

Head tetap punya 8 slot kelas KITTI, tapi hanya kelas yang disebutkan yang
diberi label saat pelatihan dasar. Slot lainnya benar-benar kosong. Dengan
begitu, ketika lab_sim memperkenalkan Pedestrian di task 1, pertanyaannya jadi
bermakna: bisakah NGABUDI MEMPEROLEH kelas yang belum pernah dilihatnya, murni
dari pseudo-label? Pada setup v1 (base dilatih semua kelas sekaligus), task 1
tidak pernah mengukur pemerolehan -- hanya mengukur seberapa cepat loop
menghancurkan kelas yang sudah ada.

Contoh:
    # base untuk class_incremental: hanya kelas task-0
    python train_base.py --data kitti.yaml --classes Car,Cyclist,Tram \
        --out runs/base/yolo26n_kitti_task0.pt

    # base untuk vocabulary_expansion: seluruh kelas
    python train_base.py --data kitti.yaml --out runs/base/yolo26n_kitti_full.pt
"""

from __future__ import annotations

import argparse
import os
import shutil
import tempfile


def _make_progress_cb():
    def _cb(trainer):
        try:
            e = getattr(trainer, "epoch", None)
            E = getattr(trainer, "epochs", "?")
            ep = (int(e) + 1) if isinstance(e, int) else "?"
            m = getattr(trainer, "metrics", {}) or {}
            parts = [f"epoch {ep}/{E}"]
            for key, label in (("metrics/precision(B)", "P"),
                               ("metrics/recall(B)", "R"),
                               ("metrics/mAP50(B)", "mAP50"),
                               ("metrics/mAP50-95(B)", "mAP50-95")):
                if m.get(key) is not None:
                    parts.append(f"{label}={m[key]:.4f}")
            print("[train] " + "  ".join(parts), flush=True)
        except Exception:
            pass
    return _cb


def _filter_dataset(data_yaml: str, keep_ids: set[int]) -> str:
    """
    Salin dataset YOLO ke direktori sementara, buang baris label untuk kelas
    yang tidak dipertahankan. class_id TIDAK diubah -- head tetap 8 kelas,
    hanya sebagian yang punya contoh.
    """
    import yaml

    with open(data_yaml) as f:
        spec = yaml.safe_load(f)

    root = spec.get("path") or os.path.dirname(os.path.abspath(data_yaml))
    tmp = tempfile.mkdtemp(prefix="kitti_subset_")

    for split_key in ("train", "val"):
        rel = spec.get(split_key)
        if not rel:
            continue
        src_img = rel if os.path.isabs(rel) else os.path.join(root, rel)
        src_lbl = src_img.replace(os.sep + "images", os.sep + "labels")
        dst_img = os.path.join(tmp, split_key, "images")
        dst_lbl = os.path.join(tmp, split_key, "labels")
        os.makedirs(dst_img, exist_ok=True)
        os.makedirs(dst_lbl, exist_ok=True)

        for name in sorted(os.listdir(src_img)):
            stem, ext = os.path.splitext(name)
            if ext.lower() not in (".png", ".jpg", ".jpeg"):
                continue
            lp = os.path.join(src_lbl, stem + ".txt")
            kept = []
            if os.path.isfile(lp):
                with open(lp) as f:
                    for line in f:
                        parts = line.split()
                        if parts and int(float(parts[0])) in keep_ids:
                            kept.append(line.rstrip("\n"))
            if not kept:
                continue                      # lewati gambar tanpa kelas target
            try:
                os.symlink(os.path.join(src_img, name), os.path.join(dst_img, name))
            except (OSError, NotImplementedError):
                shutil.copy2(os.path.join(src_img, name), os.path.join(dst_img, name))
            with open(os.path.join(dst_lbl, stem + ".txt"), "w") as f:
                f.write("\n".join(kept) + "\n")

    new_spec = dict(spec)
    new_spec["path"] = tmp
    new_spec["train"] = os.path.join("train", "images")
    new_spec["val"] = os.path.join("val", "images")
    out_yaml = os.path.join(tmp, "data.yaml")
    with open(out_yaml, "w") as f:
        yaml.safe_dump(new_spec, f)
    print(f"[train] dataset tersaring -> {out_yaml}")
    return out_yaml


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--model", default="yolo26s.pt")
    p.add_argument("--classes", default=None,
                   help="daftar nama kelas dipisah koma; kosong = semua")
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--device", default=None)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--cache", default="False")
    p.add_argument("--out", default="runs/base/yolo26n_kitti.pt")
    args = p.parse_args()

    from ultralytics import YOLO

    from config.config_base import STUDENT_CLASSES

    data = args.data
    if args.classes:
        names = [c.strip() for c in args.classes.split(",") if c.strip()]
        unknown = [c for c in names if c not in STUDENT_CLASSES]
        if unknown:
            raise ValueError(f"Kelas tidak dikenal: {unknown}. "
                             f"Pilihan: {STUDENT_CLASSES}")
        keep = {STUDENT_CLASSES.index(c) for c in names}
        print(f"[train] base terbatas pada {names} (id={sorted(keep)})")
        data = _filter_dataset(args.data, keep)

    model = YOLO(args.model)
    model.add_callback("on_fit_epoch_end", _make_progress_cb())
    cache = args.cache if args.cache.lower() not in ("false", "0", "none") else False

    model.train(data=data, epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
                device=args.device, workers=args.workers, cache=cache,
                project="runs/base", name="train", verbose=True, plots=True)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    model.save(args.out)
    print(f"[train] selesai -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
