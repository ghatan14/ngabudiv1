# NGABUDI: Neural Guided Adaptive Bootstrapped Unsupervised Driving Intelligence

This repository contains the code, the outputs of every reported run, and the checksums of the released checkpoints for the paper "NGABUDI: Neural Guided Adaptive Bootstrapped Unsupervised Driving Intelligence" by Aradea, Rianto, Zeni Muhamad Noer, Ghatan Fauzi Nugraha, and Pandu Pangestu, submitted to the *International Journal of Intelligent Engineering and Systems* (IJIES). Table and figure numbers refer to the revised manuscript (Revision 3).

NGABUDI adapts a YOLO26s student detector to an unlabeled, photometrically shifted KITTI stream. Pseudo-labels come from an open-vocabulary teacher (YOLO-World) and from the frozen source detector applied to photometrically restored frames. The student is updated with Adaptive Experience Replay (AdaER) under a Self-Adaptive Cyber-Physical System (SACPS) control loop. The repository also contains our YOLO26s re-implementations of the seven adaptation methods compared in the paper.

Code comments and console messages are partly in Indonesian.

## Repository layout

| Path | Contents |
|---|---|
| `config/` | Configuration. `domain_adaptation_profile()` is the configuration used in all reported runs. |
| `data/` | KITTI conversion, train/validation split, photometric shift (Eq. 13), and photometric restoration |
| `teacher/`, `student/`, `sacps/`, `core/` | NGABUDI components |
| `experiments/deploy_sim.py` | Adaptation protocol used for all NGABUDI runs |
| `pembanding/` | Adaptation baselines (AdaBN/NORM, TENT, Mean Teacher, CoTTA, Simple-SFOD, WHW, RT-SFOD) and the comparison driver |
| `audit_pl/` | Pseudo-label audit against withheld KITTI labels |
| `tools/` | Ablations, cross-condition evaluation, figures, and tests |
| `revisi3/` | Scripts that run the Revision 3 experiments and regenerate all tables |
| `eval/` | Evaluation code |
| `runs/` | JSON outputs of the reported runs (checkpoints are on Zenodo) |
| `splits/` | KITTI image identifiers of the adaptation stream, the evaluation set, and the 400-image subset |
| `checkpoints/` | SHA-256 checksums and manifest of the released checkpoints |
| `ENVIRONMENT.md`, `requirements.txt`, `requirements-lock.txt` | Software environment of the reported runs |

## Installation

```bash
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu130
```

`requirements.txt` pins PyTorch 2.9.0 built for CUDA 13.0 and Ultralytics 8.4.107. If your system needs a different CUDA build, install the matching PyTorch first. `ENVIRONMENT.md` and `requirements-lock.txt` record the exact environment of the reported runs.

## Data

KITTI is not redistributed in this repository; its license (CC BY-NC-SA 3.0) applies.

1. Download the left color images (`data_object_image_2.zip`) and the training labels (`data_object_label_2.zip`) of the KITTI 2D object detection benchmark from the official website: https://www.cvlibs.net/datasets/kitti/eval_object.php?obj_benchmark=2d
2. Extract them so that `data/kitti/training/image_2/` and `data/kitti/training/label_2/` exist.
3. Convert the data to YOLO format and create the 80/20 split (seed 42):

   ```bash
   python prepare_kitti.py
   ```

The split is deterministic. The files in `splits/` list its result: 5,985 training images, which form the adaptation stream, 1,496 validation images, which form the evaluation set, and the first 400 validation images, which form the cross-condition subset.

## Checkpoints

Download `ngabudi_checkpoints.zip` from Zenodo (10.5281/zenodo.24653660), extract it in the repository root, and verify the files:

```bash
unzip ngabudi_checkpoints.zip
sha256sum -c checkpoints/SHA256SUMS.txt
```

The archive keeps the original paths. For example, `runs/base/yolo26s_kitti.pt` is the source detector, and `runs/pembanding/ngabudi_s<seed>_adapted.pt` are the adapted students of Table 7. `checkpoints/MANIFEST.csv` lists every file. Ultralytics downloads the YOLO-World teacher (`yolov8m-worldv2.pt`) and the COCO-pretrained `yolo26s.pt` automatically.

## Reproducing the paper

Run all commands from the repository root. One NGABUDI run takes about 14 minutes of adaptation on our GPU (Table 13), plus evaluation time.

| Paper item | Command | Output |
|---|---|---|
| Source detector (Table 4, Fig. 2) | `python train_base.py --data data/kitti_yolo/data.yaml --model yolo26s.pt --epochs 60 --imgsz 640 --workers 8 --out runs/base/yolo26s_kitti.pt` | `runs/base/yolo26s_kitti.pt` |
| Main run (Table 6) | `python -m experiments.deploy_sim --weights runs/base/yolo26s_kitti.pt --stream data/kitti/training/image_2 --eval-root data/kitti --shift 0.4 --trigger-frames 20 --checkpoints 12 --eval-restored --save-adapted runs/deploy/adapted.pt --out runs/deploy/utama.json` | `runs/deploy/utama.json` |
| Ablations (Table 9, Fig. 5) | `python -m tools.jalankan_ablasi --utama runs/deploy/utama.json` | `runs/ablasi/` |
| Seeds 0–2 and adaptation baselines (Tables 7 and 13) | `python -m pembanding.driver --weights runs/base/yolo26s_kitti.pt --stream data/kitti/training/image_2 --eval-root data/kitti --shift 0.4 --seeds 0,1,2 --sapu-lr --ngabudi` | `runs/pembanding/` |
| Seeds 3–4 (Table 7) | `python -m pembanding.driver --weights runs/base/yolo26s_kitti.pt --stream data/kitti/training/image_2 --eval-root data/kitti --shift 0.4 --metode beku --seeds 3,4 --ngabudi --out-dir runs/pembanding` | `runs/pembanding/` |
| Promotion ablation (Table 12) | `python -m pembanding.driver --weights runs/base/yolo26s_kitti.pt --stream data/kitti/training/image_2 --eval-root data/kitti --shift 0.4 --metode beku --seeds 0,1,2 --ngabudi "--ngabudi-extra=--trigger-frames 20 --checkpoints 12 --eval-restored --student-positive" --out-dir runs/revisi3/promo` | `runs/revisi3/promo/` |
| Cross-condition evaluation (Table 8, Fig. 4) | `python -m tools.perbandingan_shift --base runs/base/yolo26s_kitti.pt --adapted runs/pembanding/ngabudi_s<seed>_adapted.pt --eval-root data/kitti --shift 0.4 --max-eval 400 --out runs/revisi3/silang_s<seed>` | `runs/revisi3/silang_s<seed>.json` |
| Pseudo-label audit (Tables 10 and 11) | `python -m audit_pl.jalankan_audit --seed 0 -- --weights runs/base/yolo26s_kitti.pt --stream data/kitti/training/image_2 --eval-root data/kitti --eval-split training --shift 0.4 --trigger-frames 20 --checkpoints 12 --eval-restored --no-progress --out runs/audit_pl/ngabudi_s0_audit.json`, then `python -m audit_pl.analisis --log runs/audit_pl/ngabudi_s0_audit.pl.jsonl --eval-root data/kitti --eval-split training` | `runs/audit_pl/` |

`bash revisi3/jalankan_revisi3.sh --seed34` runs the promotion ablation, seeds 3–4, the cross-condition evaluation, and the table summary in one command.

### Regenerating the tables from the released outputs

```bash
python -m revisi3.rangkum
```

This command reads the JSON files in `runs/` and writes `runs/revisi3/TABEL_REVISI3.md`, which contains every value of Tables 6–9, 12, and 13, together with the statistical tests (section headings are in Indonesian). Sections 6 and 8 compare the regenerated values with those of the previous revision of the manuscript. No GPU or dataset is needed for this step.

## Notes on the evaluation

- **Metric.** All adaptation results use all-point (VOC-style) AP interpolation. These values are not directly comparable with the 101-point Ultralytics validation used in Tables 3 and 4.
- **Precision and recall.** P and R are taken at the maximum-F1 operating point of each class and averaged over classes, following the Ultralytics convention. Repeated evaluations of the same model can therefore differ slightly in P and R.
- **Non-determinism.** Runs with the same seed are not bit-identical on GPU. For example, seed 0 ended at 64.67% mAP50 in Table 7 and at 65.92% in the audit run.
- **Stream.** The adaptation stream consists of photometrically shifted versions of the images used to train the source detector (see the limitations in the paper).

## Provenance of the results

The values of WOG-YOLO, SNCE-YOLO, and DCW-YOLO in Table 3 are taken from their publications. All other results in the paper were produced with this code, and their outputs are in `runs/`.

## License

The code is released under the GNU Affero General Public License v3.0, because it builds on Ultralytics (AGPL-3.0). The checkpoints were trained on KITTI and are released on Zenodo for non-commercial research under [[LISENSI_CHECKPOINT]].

## Citation

Please cite the software as described in `CITATION.cff`. The paper reference will be added after publication.

## Contact

Aradea (corresponding author): aradea@unsil.ac.id
