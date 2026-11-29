<div align="center">

# NGABUDI

### Neural Guided Adaptive Bootstrapped Unsupervised Driving Intelligence

Label-free online adaptation of a deployed YOLO26 detector to photometric domain shift,<br/>guided by an open-vocabulary teacher

Aradea<sup>1</sup> · Rianto<sup>1</sup> · Zeni Muhamad Noer<sup>2</sup> · Ghatan Fauzi Nugraha<sup>3</sup> · Pandu Pangestu<sup>1</sup>

<sub><sup>1</sup>University of Siliwangi, Tasikmalaya &nbsp;·&nbsp; <sup>2</sup>STMIK DCI, Tasikmalaya &nbsp;·&nbsp; <sup>3</sup>Jakarta State University</sub>

<br/>

[![Paper](https://img.shields.io/badge/paper-IJIES%20%C2%B7%20under%20review-1f6feb)](#-citation)
[![Checkpoints DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24653660.svg)](https://doi.org/10.5281/zenodo.24653660)
[![Code license](https://img.shields.io/badge/code-AGPL--3.0-blue)](LICENSE)
[![Checkpoint license](https://img.shields.io/badge/checkpoints-CC%20BY--NC--SA%204.0-lightgrey)](https://creativecommons.org/licenses/by-nc-sa/4.0/)
<br/>
[![Python](https://img.shields.io/badge/Python-3.8-3776AB?logo=python&logoColor=white)](ENVIRONMENT.md)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.4.1-EE4C2C?logo=pytorch&logoColor=white)](ENVIRONMENT.md)
[![Ultralytics](https://img.shields.io/badge/Ultralytics-8.4.126-0B23A9)](https://github.com/ultralytics/ultralytics)
[![KITTI](https://img.shields.io/badge/data-KITTI%202D%20object-F28C28)](https://www.cvlibs.net/datasets/kitti/eval_object.php?obj_benchmark=2d)

[**Quick start**](#-quick-start) &nbsp;·&nbsp; [**Usage guide**](#-usage-guide) &nbsp;·&nbsp; [**Reproduce the paper**](#-reproducing-the-paper) &nbsp;·&nbsp; [**Checkpoints**](#-checkpoints) &nbsp;·&nbsp; [**Citation**](#-citation)

</div>

<br/>

> [!NOTE]
> This repository accompanies a manuscript under review at the *International Journal of Intelligent Engineering and Systems* (IJIES). Table and figure numbers refer to the revised manuscript (Revision 3, November 2026). Code comments and console messages are partly in Indonesian; the [glossary](#glossary-of-indonesian-names) translates the common terms.

## ✨ Overview

**NGABUDI** adapts a deployed YOLO26s detector to an unlabeled, photometrically shifted driving stream while the stream is running. An open-vocabulary teacher (YOLO-World) and the frozen source detector label photometrically restored copies of the incoming frames. The student learns from these pseudo-labels and from distillation towards the source detector, using Adaptive Experience Replay (AdaER) under a Self-Adaptive Cyber-Physical System (SACPS) control loop. At inference, the student remains a single forward pass on the raw frame.

**This repository contains**

- 🔁 **The full pipeline** (teacher, pseudo-label fusion, AdaER, SACPS) and the exact configuration of every reported run: `domain_adaptation_profile()` in [`config/config_base.py`](config/config_base.py).
- 🆚 **Seven baselines** re-implemented for YOLO26s under one matched protocol: AdaBN/NORM, TENT, CoTTA, WHW, Mean Teacher, Simple-SFOD, and RT-SFOD.
- 🧾 **The outputs of every run in the paper** in [`runs/`](runs), and a script that rebuilds all tables from them without a GPU.
- 💾 **All checkpoints** on [Zenodo](https://doi.org/10.5281/zenodo.24653660), with SHA-256 checksums.
- 🔍 **A pseudo-label audit** against withheld KITTI labels.

## 🧭 How it works

```mermaid
flowchart TB
    X(["Unlabeled frame x_t<br/>photometrically shifted"])
    SACPS{{"SACPS control loop<br/>monitor, cognition,<br/>configuration"}}

    subgraph FAST["Fast path · deployed"]
        ST["Student YOLO26s<br/>EMA weights"]
        OUT(["Detections<br/>one forward pass"])
    end

    subgraph SLOW["Slow path · pseudo-labels"]
        RES["Photometric restoration<br/>gamma · CLAHE · bilateral"]
        TEA["YOLO-World teacher<br/>multi-view + WBF"]
        ANC["Frozen source detector<br/>anchor"]
        FUS["Fusion<br/>positives + ignore set"]
    end

    subgraph LEARN["Update · every 20 pseudo-labelled frames"]
        MEM[("AdaER memory<br/>E-BRS · C-CMR")]
        UPD["Train backbone + neck<br/>L_det + cross-domain L_KD<br/>rollback guard · EMA"]
    end

    X --> ST --> OUT
    X --> RES
    RES --> TEA & ANC
    TEA & ANC --> FUS
    ST -. votes .-> FUS
    FUS --> UPD
    ANC -. KD target .-> UPD
    MEM <--> UPD
    UPD == updated weights ==> ST
    SACPS -.-> RES
    SACPS -.-> UPD
```

- **Fast path (deployed).** The student runs on every raw frame. Its detections are the output of the system, and they also vote on pseudo-labels.
- **Slow path (pseudo-labels).** Frames with out-of-range brightness or contrast are photometrically restored (adaptive gamma, CLAHE, bilateral filtering). YOLO-World and the frozen source detector (the *anchor*) propose boxes on the restored frame. Fusion keeps confident boxes as positives, requiring two agreeing sources for pedestrians, sitting persons, and cyclists. Uncertain and student-only boxes go to an ignore set that is excluded from the loss.
- **Update.** After every 20 pseudo-labelled frames, the backbone and neck of the student are trained on the new batch and on exemplars recalled from AdaER memory. The loss combines an ignore-masked detection loss, whose weight decays from 1 to 0, with distillation towards the frozen source detector applied to the restored frame. A rollback guard and an exponential moving average (EMA) of the weights protect the deployed model.

## 📊 Results at a glance

KITTI validation split (1,496 images) under the photometric shift of severity s = 0.4. VOC all-point AP, in %.

| Model | Input at inference | mAP50 | mAP50-95 |
|:--|:--|:-:|:-:|
| Source detector, clean images *(reference)* | clean | 91.79 | 70.72 |
| Source detector, no adaptation | shifted | 58.90 | 39.46 |
| Source detector + restoration at inference | shifted, then restored | 64.76 | 44.41 |
| **NGABUDI** (mean&nbsp;±&nbsp;SD, 5 seeds) | shifted | **64.34&nbsp;±&nbsp;0.47** | **41.28&nbsp;±&nbsp;0.39** |

- NGABUDI gains **+5.44 mAP50 points** over the unadapted detector (95% CI 4.86–6.03), learned from 5,985 unlabeled frames in a single pass.
- It matches restoration at inference in mAP50 (−0.42 points, 95% CI −1.00 to +0.17) without preprocessing at inference, but it is lower in mAP50-95 (−3.12 points).
- Under the same protocol, several established test-time and source-free methods reach a higher accuracy (table below), and adaptation lowers the accuracy on clean images by 6.35 points (Table 8). The paper discusses these limitations.

<details>
<summary><b>Comparison with seven adaptation methods (Table 13)</b></summary>

<br/>

| Method | Category | mAP50 | mAP50-95 | Clean mAP50 |
|:--|:--|:-:|:-:|:-:|
| Frozen source model | – | 58.90 | 39.46 | 92.72 |
| AdaBN / NORM | TTA | 67.47 | 43.58 | 91.47 |
| TENT | TTA | 69.65&nbsp;±&nbsp;0.12 | 45.84&nbsp;±&nbsp;0.14 | 90.64 |
| CoTTA | Continual TTA | 78.20&nbsp;±&nbsp;0.33 | 53.45&nbsp;±&nbsp;0.39 | 91.57 |
| WHW | Continual TTA | 63.65&nbsp;±&nbsp;0.11 | 41.47&nbsp;±&nbsp;0.06 | 92.29 |
| Mean Teacher | Source-free self-training | 77.79&nbsp;±&nbsp;1.27 | 52.83&nbsp;±&nbsp;1.01 | 89.63 |
| Mean Teacher + R | Source-free self-training | 75.95&nbsp;±&nbsp;0.46 | 50.31&nbsp;±&nbsp;0.78 | 86.74 |
| Simple-SFOD | Source-free self-training | 78.85&nbsp;±&nbsp;0.39 | 53.22&nbsp;±&nbsp;0.22 | 92.04 |
| RT-SFOD | Source-free self-training | 81.20&nbsp;±&nbsp;0.40 | 56.09&nbsp;±&nbsp;0.37 | 89.99 |
| RT-SFOD + R | Source-free self-training | 77.89&nbsp;±&nbsp;0.61 | 51.31&nbsp;±&nbsp;0.43 | 86.38 |
| **NGABUDI** | Open-vocabulary self-learning | 64.34&nbsp;±&nbsp;0.47 | 41.28&nbsp;±&nbsp;0.39 | 86.37 |

TTA: test-time adaptation. Means ± SD over three seeds for the baselines and five seeds for NGABUDI. Clean mAP50 is measured on the 400 clean images of Table 8. +R: teacher input restored as in NGABUDI. The baselines are our re-implementations for YOLO26s; their learning rates were selected on the evaluation set, which favours the baselines.

</details>

## 📦 Installation

### Requirements

- Linux and one NVIDIA GPU. All reported runs used an RTX 4090 (24 GB).
- Python 3.8, PyTorch 2.4.1 with CUDA 12.1, and Ultralytics 8.4.126, the environment of the reported runs ([`ENVIRONMENT.md`](ENVIRONMENT.md)).
- About 25 GB of free disk space while setting up KITTI (the 12 GB archive plus the extracted images); the archive can be deleted afterwards.
- Internet access on the first run, when Ultralytics downloads the YOLO-World teacher and its text encoder.

### Install

```bash
git clone https://github.com/ghatan14/ngabudiv1.git
cd ngabudiv1

conda create -n ngabudi python=3.8 -y
conda activate ngabudi

# PyTorch build of the reported runs (CUDA 12.1)
pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu121

# Ultralytics and the remaining packages
pip install ultralytics==8.4.126 numpy==1.24.4 opencv-python==5.0.0.93

# Text encoder of the YOLO-World teacher (otherwise installed by Ultralytics on first use)
pip install git+https://github.com/ultralytics/CLIP.git
```

> [!TIP]
> For another CUDA version, install the matching PyTorch build from [pytorch.org](https://pytorch.org/get-started/locally/) first and keep the other commands.

`requirements.txt` pins a newer stack (Python ≥ 3.11, PyTorch 2.9 with CUDA 13.0, Ultralytics 8.4.107) that was not used for the reported runs. `requirements-lock.txt` is the complete `pip freeze` of the run environment. It is kept as a record and cannot be installed with pip, because it contains local conda paths.

### Check the installation (optional)

```bash
python -m tools.test_v29          # unit tests; no GPU, dataset, or weights needed
python -m tools.e2e_deploy_smoke  # whole pipeline on synthetic images, on the CPU
```

Neither command produces results for the paper. The smoke test writes temporary files to `data/kitti_smoke/` and `runs/`.

## 🚗 Data preparation

KITTI is not redistributed here; its license (CC BY-NC-SA 3.0) applies.

1. Register on the [KITTI 2D object benchmark](https://www.cvlibs.net/datasets/kitti/eval_object.php?obj_benchmark=2d) and download the **left color images** (`data_object_image_2.zip`, 12 GB) and the **training labels** (`data_object_label_2.zip`, 5 MB).
2. Extract both into `data/kitti/`:

   ```bash
   mkdir -p data/kitti
   unzip data_object_image_2.zip -d data/kitti
   unzip data_object_label_2.zip -d data/kitti
   ```

   ```text
   data/kitti/
   ├── training/
   │   ├── image_2/    7,481 images
   │   └── label_2/    7,481 label files
   └── testing/        not used
   ```

This is all the adaptation experiments need. They read `data/kitti/` directly and rebuild the same split on the fly (seed 42, 20% validation): 5,985 stream images and 1,496 evaluation images. At start-up, `deploy_sim` prints `[eval] 1496 gambar evaluasi …` and `[stream] 5985 gambar adaptasi …`. The image lists are in [`splits/`](splits).

3. *Only to retrain the source detector:* convert KITTI to YOLO format with the same split.

   ```bash
   python prepare_kitti.py --symlink   # writes data/kitti_yolo/ and data/kitti_yolo/kitti.yaml
   ```

   `--symlink` links the images instead of copying them. The eight classes are Car, Van, Truck, Pedestrian, Person_sitting, Cyclist, Tram, and Misc; DontCare boxes are dropped.

## 💾 Checkpoints

Download `ngabudi_checkpoints.zip` (≈ 325 MB) from Zenodo, **[doi:10.5281/zenodo.24653660](https://doi.org/10.5281/zenodo.24653660)**. Extract it in the repository root and verify the checksums:

```bash
unzip -n ngabudi_checkpoints.zip
sha256sum -c checkpoints/SHA256SUMS.txt
```

| File | Contents | Paper |
|:--|:--|:--|
| `runs/base/yolo26s_kitti.pt` | YOLO26s source detector trained on KITTI; the starting point of every adaptation run | Tables 4, 6–13 |
| `runs/base/yolo{5,8,9,10,11,12}s_kitti.pt` | The other detectors of the YOLO comparison, trained on KITTI | Table 4 |
| `runs/deploy/adapted.pt` | Student after the main run | Tables 6 and 9 |
| `runs/pembanding/ngabudi_s{0..4}_adapted.pt` | Students after the five seeded runs | Tables 7, 8, and 13 |
| `runs/revisi3/promo/ngabudi_s{0..2}_adapted.pt` | Students after the runs with promotion of student-only boxes | Table 12 |
| `runs/base/yolo26s.pt` | COCO-pretrained YOLO26s released by Ultralytics, used to initialize training | – |
| `runs/base/yolo26n_kitti.pt` | YOLO26n trained on KITTI | – |

Adapted checkpoints contain the EMA weights, which are the weights that were evaluated. [`checkpoints/MANIFEST.csv`](checkpoints/MANIFEST.csv) lists every file with its size and SHA-256. The YOLO-World teacher (`yolov8m-worldv2.pt`) is not included; Ultralytics downloads it automatically.

## 🚀 Quick start

These steps assume the installation, `data/kitti/`, and the extracted checkpoints. Run all commands from the repository root.

**1. Measure the domain gap** of the frozen source detector (a few minutes):

```bash
python -m experiments.deploy_sim \
    --weights runs/base/yolo26s_kitti.pt \
    --stream data/kitti/training/image_2 \
    --eval-root data/kitti \
    --shift 0.4 --shift-only-eval
```

Expected output, matching Table 6. The rows are clean images, shifted images, and shifted images restored before inference (*jurang domain* = domain gap, *model beku* = frozen model).

```text
===== JURANG DOMAIN (model beku) =====
   kondisi                             P        R    mAP50   mAP50-95
   ------------------------------------------------------------------
   tanpa shift (bersih)           0.9318   0.8499   0.9179     0.7072
   dengan shift (mentah)          0.7525   0.5552   0.5890     0.3946
   dengan shift + restorasi       0.7692   0.6064   0.6476     0.4441
```

**2. Adapt with NGABUDI** (about 40 minutes on an RTX 4090):

```bash
python -m experiments.deploy_sim \
    --weights runs/base/yolo26s_kitti.pt \
    --stream data/kitti/training/image_2 \
    --eval-root data/kitti \
    --shift 0.4 --trigger-frames 20 --checkpoints 12 --eval-restored \
    --save-adapted runs/my_run/adapted.pt \
    --out runs/my_run/result.json
```

This is the configuration of every NGABUDI run in the paper. The student is evaluated 12 times along the stream, and the run ends with a table like this one from the main run (*setelah N gambar* = after N images, *upd* = updates, *langkah* = gradient steps):

```text
  titik                     frame  upd langkah        P        R    mAP50   mAP50-95
  ----------------------------------------------------------------------------------
  [rujukan] domain sumber       0    0       0   0.9318   0.8499   0.9179     0.7072
  beku (baseline)               0    0       0   0.7525   0.5552   0.5890     0.3946
  beku + restorasi              0    0       0   0.7692   0.6064   0.6476     0.4441
  setelah 498 gambar          498   23      70   0.7700   0.6007   0.6463     0.4124
  setelah 996 gambar          996   46     139   0.7615   0.5931   0.6402     0.4073
  ...
  setelah 5985 gambar        5985  281     844   0.7939   0.5769   0.6506     0.4130
```

GPU runs are not bit-identical; over five seeds, the final mAP50 was 0.6434 ± 0.0047.

**3. Use the adapted detector.** Every checkpoint is a standard Ultralytics file:

```python
from ultralytics import YOLO

model = YOLO("runs/my_run/adapted.pt")   # or a released file, e.g. runs/pembanding/ngabudi_s0_adapted.pt
model.predict("path/to/images", imgsz=640, conf=0.25, save=True)
```

**4. Compare it with the source detector** under each component of the shift (as in Table 8):

```bash
python -m tools.perbandingan_shift \
    --base runs/base/yolo26s_kitti.pt --adapted runs/my_run/adapted.pt \
    --eval-root data/kitti --shift 0.4 --max-eval 400 --out runs/my_run/silang
```

## 🧰 Usage guide

### The adaptation protocol: `experiments.deploy_sim`

Every NGABUDI run in the paper uses this script. It builds the fixed evaluation set (the KITTI validation split with its ground truth), removes evaluation images from the stream, applies the same photometric shift to both, adapts the student online, and evaluates it at evenly spaced checkpoints. Pseudo-labels never use ground truth; it is read only for evaluation.

<details open>
<summary><b>Main options</b></summary>

<br/>

| Option | Paper | Description |
|:--|:--|:--|
| `--weights PATH` | `runs/base/yolo26s_kitti.pt` | Source detector to adapt (required) |
| `--stream DIR` | `data/kitti/training/image_2` | Folder of adaptation images; their labels are not used (required) |
| `--eval-root DIR` | `data/kitti` | KITTI root of the evaluation set |
| `--shift S` | `0.4` | Shift severity for stream and evaluation set: γ = 1 + 1.6S, α = 1 − 0.3S, b = −35S, σ = 12S |
| `--trigger-frames N` | `20` | Update after every N pseudo-labelled frames (default 100) |
| `--checkpoints K` | `12` | Evaluation points along the stream, which also define the task segments (default 6) |
| `--eval-restored` | on | Add the reference row "frozen model + restoration at inference" |
| `--save-adapted PATH` | – | Save the adapted student (EMA weights, the evaluated model) |
| `--out PATH` | – | Output JSON file |
| `--shift-only-eval` | – | Measure the domain gap and stop |
| `--no-adapt` | – | Control run without updates; its curve must stay flat |
| `--val-list FILE` | – | Read the evaluation stems from a file, e.g. `splits/kitti_eval_val_1496.txt` |
| `--max-frames N`, `--max-eval N` | – | Shorter stream or smaller evaluation set for quick tests |
| `--temporal` | off | Temporal-consistency gate for pseudo-labels; valid only for consecutive video frames |
| `--profile {domain,class-il}` | `domain` | `domain` is the configuration of the paper; `class-il` is a class-incremental configuration that the paper does not evaluate |

</details>

> [!IMPORTANT]
> Keep `--checkpoints` the same in all runs you compare. It also sets the number of task segments, and with it the update budget per segment and the grace period of the rollback guard.

<details>
<summary><b>Component switches (Tables 9 and 12)</b></summary>

<br/>

| Flag | What changes | Row in the paper |
|:--|:--|:--|
| `--no-anchor` | No anchor source; positives come from the teacher only | w/o anchor source |
| `--no-restore` | Teacher, anchor, and distillation target use the unrestored frame | w/o photometric restoration |
| `--no-kd` | λ_KD = 0 | w/o distillation |
| `--no-cross-kd` | Distillation target computed on the same raw frame as the student | w/o cross-domain input to L_KD |
| `--det-weight-final 1.0` | λ_det stays at 1 | w/o L_det decay |
| `--adapt-scope head` | Only the detection head is trained | Adaptation scope: head only |
| `--min-sources 1` | One source suffices for all classes | w/o two-source gating |
| `--no-guard` | Rollback guard disabled | w/o rollback guard |
| `--no-bn-adapt` | BatchNorm statistics are not re-estimated | w/o BN statistics adaptation |
| `--no-ccmr` | Memory recall without the C-CMR interference score | w/o C-CMR selection |
| `--no-replay` | Memory capacity 0 | w/o AdaER memory |
| `--lr-schedule const` | Constant learning rate | w/o learning-rate schedule |
| `--no-adapt` | No student updates | Control |
| `--student-positive` | Student-only boxes can become positives (promotion on) | Table 12 |

`python -m tools.jalankan_ablasi --utama <main-run JSON>` runs every row of Table 9 with the protocol copied from the main run.

</details>

<details>
<summary><b>GPU memory</b></summary>

<br/>

| Option | Effect |
|:--|:--|
| `--train-imgsz 512` | Train at 512 px instead of 640 (about 36% less activation memory) |
| `--ccmr-cap N` | Number of images in the C-CMR virtual update (default 8) |
| `--batch-cap N` | Upper limit of the training batch |
| `--no-ccmr` | Skip the C-CMR interference score (an ablation; changes the method) |

All four options change the run, so the results will differ from the paper. Setting `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` reduces memory fragmentation without changing the run.

</details>

### Fixed seeds

`deploy_sim` has no `--seed` option. `pembanding.ngabudi_seed` seeds Python, NumPy, PyTorch, and the AdaER sampler, then calls `deploy_sim` with everything after `--`. The stream, the evaluation set, the noise seed of the shift (42), and all hyperparameters stay the same.

```bash
python -m pembanding.ngabudi_seed --seed 1 -- \
    --weights runs/base/yolo26s_kitti.pt --stream data/kitti/training/image_2 \
    --eval-root data/kitti --shift 0.4 --trigger-frames 20 --checkpoints 12 --eval-restored \
    --save-adapted runs/seeds/ngabudi_s1_adapted.pt --out runs/seeds/ngabudi_s1.json
```

### Baselines

The baselines run on the same protocol as NGABUDI: the same source detector, split, stream order, shift, and evaluation function. One method and seed:

```bash
python -m pembanding.jalankan --metode tent --seed 0 --lr 3e-4 \
    --weights runs/base/yolo26s_kitti.pt --stream data/kitti/training/image_2 \
    --eval-root data/kitti --shift 0.4 --out runs/baselines/tent_s0.json
```

| `--metode` | Method | Learning rate selected for the paper |
|:--|:--|:--|
| `beku` | Frozen source model (control) | – |
| `adabn` | AdaBN / NORM | – (no gradient updates) |
| `tent` | TENT | 3 × 10⁻⁴ |
| `cotta` | CoTTA | 3 × 10⁻⁴ |
| `whw` | WHW | 1 × 10⁻⁴ |
| `mt` / `mt_r` | Mean Teacher / with restored teacher input | 3 × 10⁻⁵ |
| `sfod_fixed` | Simple-SFOD | 3 × 10⁻⁵ |
| `rtsfod` / `rtsfod_r` | RT-SFOD / with restored teacher input | 3 × 10⁻⁵ |
| `sfod_fixed_r` | Simple-SFOD with restored teacher input | not used in the paper |
| `muat` | Evaluate a saved checkpoint (`--ckpt PATH`) | – |

All methods, seeds, and NGABUDI in one command:

```bash
python -m pembanding.driver --weights runs/base/yolo26s_kitti.pt \
    --stream data/kitti/training/image_2 --eval-root data/kitti --shift 0.4 \
    --seeds 0,1,2 --sapu-lr --ngabudi --out-dir runs/baselines
```

The driver first runs the frozen control and stops if its mAP50 differs from 0.5890 by more than 0.002. It then selects each method's learning rate on the first seed (`--sapu-lr`), runs every method and seed, runs NGABUDI for each seed, and writes `tabel_pembanding.md`. Runs whose JSON file already exists are skipped, so an interrupted driver can simply be started again.

### Adapting to your own images

```bash
mkdir -p frames
ffmpeg -i drive.mp4 -vf fps=10 frames/drive_%06d.jpg   # optional: frames from a video

python -m experiments.deploy_sim \
    --weights runs/base/yolo26s_kitti.pt \
    --stream frames --eval-root data/kitti \
    --trigger-frames 20 --checkpoints 12 --temporal \
    --save-adapted runs/custom/adapted.pt --out runs/custom/result.json
```

> [!WARNING]
> - The paper does not evaluate this use.
> - Without `--shift`, the evaluation rows measure the accuracy on clean KITTI images, that is, how much source-domain accuracy is retained, not the accuracy on your images. KITTI must still be prepared.
> - The leak check removes stream images whose file name equals a KITTI evaluation image (for example `000006.png`). Give your frames a prefix, as above.
> - Use `--temporal` only for consecutive video frames.

### Other tools

| Command | What it does |
|:--|:--|
| `python -m tools.perbandingan_shift --base B --adapted A --shift 0.4 --max-eval 400 --out PREFIX` | Source vs. adapted detector under each shift component and the combined shift (Table 8); writes `PREFIX.json`, `PREFIX.csv`, and figures |
| `python -m audit_pl.jalankan_audit --seed 0 -- <deploy_sim options>` | NGABUDI run with per-frame pseudo-label logging, followed by the audit against withheld labels (Tables 10 and 11) |
| `python -m tools.sapu_shift --weights W --sev 0.2,0.3,0.4,0.6` | Domain gap and effect of restoration at several severities |
| `python -m tools.biaya_komputasi --weights W --adapted A --stream S --out FILE` | Latency of the student, the teacher, and an update |
| `python -m tools.plot_kurva --json runs/deploy/utama.json --out figs/kurva` | Plot of the adaptation curve |
| `python -m tools.gambar_shift --image IMG --shift 0.4 --out figs/shift` | Figure of the shift components |
| `python -m tools.gambar_pseudolabel --weights W --image IMG --shift 0.4 --out figs/pseudolabel` | Figure from teacher proposals to the final pseudo-labels |
| `python run_eval.py --weights W --iou-range` | Quick evaluation on the clean validation images at the operational confidence threshold (0.25); its mAP is lower than with the evaluation threshold (0.001) of the paper |
| `python run_online.py --source DIR_OR_VIDEO --weights W` | Experimental online loop on a folder, video, or camera, without evaluation, in the class-incremental default configuration; not used in the paper |

## 🔁 Reproducing the paper

### Rebuild every table from the released outputs (no GPU)

```bash
python -m revisi3.rangkum --salin-ke ""
diff runs/revisi3/TABEL_REVISI3.md revisi3/hasil/TABEL_REVISI3.md && echo "identical"
```

`revisi3.rangkum` reads only the JSON files in `runs/` and needs nothing beyond the Python standard library. It writes every value of Tables 6–13, the statistical tests, and the source file of each number (section headings are in Indonesian).

### Re-run the experiments

> [!IMPORTANT]
> The released outputs are already in `runs/`, and the scripts skip every run whose output file exists. The commands below therefore write to a new folder, `runs_repro/`.

```bash
W=runs/base/yolo26s_kitti.pt    # released source detector
S=data/kitti/training/image_2   # stream (evaluation images are removed automatically)
E=data/kitti                    # KITTI root of the evaluation set
O=runs_repro                    # new output folder
```

| Step | Paper item | GPU work |
|:-:|:--|:--|
| 1 | Source detector (Table 4, Fig. 2), optional | 60 training epochs |
| 2 | Main run (Table 6) | 1 NGABUDI run, about 40 min |
| 3 | Ablations (Table 9) | 13 NGABUDI runs |
| 4 | Seeds and baselines (Tables 7 and 13) | 5 NGABUDI runs, 9 baselines × 3 seeds, learning-rate sweep |
| 5 | Promotion of student-only boxes (Table 12) | 3 NGABUDI runs |
| 6 | Cross-condition evaluation (Table 8) | 5 evaluations |
| 7 | Pseudo-label audit (Tables 10 and 11) | 1 NGABUDI run |

**1. Source detector.** The trained detector is released; a retrained one differs slightly, and all adaptation results use the released file.

```bash
python prepare_kitti.py --symlink
python train_base.py --data data/kitti_yolo/kitti.yaml --model yolo26s.pt \
    --epochs 60 --imgsz 640 --workers 8 --out $O/base/yolo26s_kitti.pt
```

**2. Main run**, also the reference row of Table 9:

```bash
python -m experiments.deploy_sim --weights $W --stream $S --eval-root $E --shift 0.4 \
    --trigger-frames 20 --checkpoints 12 --eval-restored \
    --save-adapted $O/deploy/adapted.pt --out $O/deploy/utama.json
```

**3. Ablations**, with the protocol read from the main run:

```bash
python -m tools.jalankan_ablasi --utama $O/deploy/utama.json --out-dir $O/ablasi
```

**4. Five seeds and the baselines:**

```bash
python -m pembanding.driver --weights $W --stream $S --eval-root $E --shift 0.4 \
    --seeds 0,1,2 --sapu-lr --ngabudi --out-dir $O/pembanding
python -m pembanding.driver --weights $W --stream $S --eval-root $E --shift 0.4 \
    --metode beku --seeds 3,4 --ngabudi --out-dir $O/pembanding
```

**5. Promotion of student-only boxes:**

```bash
python -m pembanding.driver --weights $W --stream $S --eval-root $E --shift 0.4 \
    --metode beku --seeds 0,1,2 --ngabudi \
    "--ngabudi-extra=--trigger-frames 20 --checkpoints 12 --eval-restored --student-positive" \
    --out-dir $O/promo
```

**6. Cross-condition evaluation** of the five seeded checkpoints:

```bash
for s in 0 1 2 3 4; do
  python -m tools.perbandingan_shift --base $W --adapted $O/pembanding/ngabudi_s${s}_adapted.pt \
      --eval-root $E --shift 0.4 --max-eval 400 --out $O/silang_s${s}
done
```

**7. Pseudo-label audit.** The audit runs automatically after the run; ground truth is read only at that point.

```bash
python -m audit_pl.jalankan_audit --seed 0 -- --weights $W --stream $S --eval-root $E \
    --eval-split training --shift 0.4 --trigger-frames 20 --checkpoints 12 --eval-restored \
    --no-progress --out $O/audit_pl/ngabudi_s0_audit.json
```

**8. Tables** from the new outputs:

```bash
python -m revisi3.rangkum --pembanding $O/pembanding --promo $O/promo \
    --silang-glob "$O/silang_s*.json" --audit-dir $O/audit_pl \
    --utama $O/deploy/utama.json --ablasi $O/ablasi/ablasi.json \
    --out $O/TABEL_REVISI3.md --salin-ke ""
```

## 📁 Repository layout

```text
ngabudiv1/
├── config/config_base.py      all settings; domain_adaptation_profile() is the configuration of the paper
├── data/                      KITTI parsing and split, photometric shift (Eq. 13) and restoration
├── teacher/                   YOLO-World teacher, three-tier pseudo-label filter, teacher–student fusion
├── student/                   YOLO26 student, incremental trainer, distillation, AdaER memory
├── sacps/                     SACPS control loop: monitor, cognition, configuration, controller
├── core/                      data types, weighted box fusion, geometry, utilities
├── eval/                      VOC-style AP evaluation
├── experiments/deploy_sim.py  adaptation protocol of every NGABUDI run
├── pembanding/                baselines and their driver
├── audit_pl/                  pseudo-label audit against withheld labels
├── tools/                     ablation runner, cross-condition evaluation, figures, tests
├── revisi3/                   Revision 3 run script (jalankan_revisi3.sh) and table summary (rangkum.py)
├── runs/                      JSON outputs of every reported run
├── splits/                    image IDs of the stream (5,985), evaluation set (1,496), and subset (400)
├── checkpoints/               SHA-256 checksums and manifest of the Zenodo checkpoints
├── prepare_kitti.py           KITTI to YOLO format with the fixed split
├── train_base.py              training of the source detector
└── ENVIRONMENT.md             software and hardware of the reported runs
```

Inside `runs/`:

- `deploy/`: main run (`utama.json`), control runs, computational cost, and severity sweep
- `ablasi/`: one JSON file per row of Table 9, and `tabel_ablasi.md`
- `pembanding/`: baselines and NGABUDI seeds, learning-rate sweep (`sapu/`), and `tabel_pembanding.md`
- `revisi3/`: promotion runs (`promo/`), cross-condition results (`silang_s*.json`), and the table summary
- `audit_pl/`: per-frame pseudo-label log and audit summaries

### Glossary of Indonesian names

<details>
<summary>Terms used in file names, JSON keys, and console messages</summary>

<br/>

| Indonesian | English |
|:--|:--|
| `pembanding` | comparator, baseline |
| `beku` | frozen |
| `jalankan` | run |
| `rangkum` | summarize |
| `hasil` | results |
| `utama` | main |
| `ablasi` | ablation |
| `kontrol` | control |
| `silang` | cross (condition) |
| `sapu`, `sapuan` | sweep |
| `muat` | load |
| `promo`, `promosi` | promotion |
| `pilihan_lr` | selected learning rate |
| `jurang domain` | domain gap |
| `biaya komputasi` | computational cost |
| `restorasi` | restoration |
| `jangkar` | anchor |
| `pemicu` | trigger |
| `langkah` | (gradient) steps |
| `gambar` | image; figure |
| `kurva` | curve |
| `retensi bersih` | retention on clean images |
| `tanpa shift (bersih)` | without shift (clean) |
| `dengan shift (mentah)` | with shift (raw) |
| `setelah N gambar` | after N images |
| `bocor` | leak |
| `PERINGATAN`, `BERHENTI`, `selesai` | warning, stop, done |

</details>

## 📏 Notes on the evaluation

- **Metric.** All adaptation results use VOC-style all-point AP (`eval/metrics.py`) with an evaluation confidence threshold of 0.001. They are not directly comparable with the 101-point interpolation of Ultralytics `val` used in Tables 3 and 4: the source detector scores 91.79% mAP50 here and 91.9% in Table 4.
- **Precision and recall** are taken at the maximum-F1 point of each class and averaged over classes, following the Ultralytics convention. Two evaluations of the same model can therefore differ slightly in P and R.
- **Non-determinism.** GPU runs with the same seed are not bit-identical. Seed 0 ended at 64.67% mAP50 in Table 7 and at 65.92% in the audit run.
- **No leakage.** Evaluation images are removed from the stream before adaptation.
- **Stream.** The stream consists of shifted versions of the images used to train the source detector (see the limitations in the paper).

## ❓ Troubleshooting

<details>
<summary><b>CUDA out of memory</b></summary>

<br/>

Set `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` first. If that is not enough, use the options under [GPU memory](#the-adaptation-protocol-experimentsdeploy_sim), keeping in mind that they change the run.

</details>

<details>
<summary><b>The frozen model does not reach 0.5890 mAP50</b></summary>

<br/>

Check that `sha256sum -c checkpoints/SHA256SUMS.txt` passes, that you use `--weights runs/base/yolo26s_kitti.pt`, `--shift 0.4`, and `--eval-root data/kitti`, that `data/kitti/training/image_2` holds all 7,481 images, and that `--max-eval` and `--max-frames` are not set. The start-up lines must report 1,496 evaluation images and 5,985 stream images.

</details>

<details>
<summary><b>The numbers differ from <code>yolo val</code></b></summary>

<br/>

The two use different AP interpolations; see [Notes on the evaluation](#-notes-on-the-evaluation).

</details>

<details>
<summary><b>The first run fails while loading the teacher</b></summary>

<br/>

On the first run, Ultralytics downloads `yolov8m-worldv2.pt` and the CLIP text encoder. The machine needs internet access and `git`. Installing CLIP beforehand (see [Installation](#-installation)) avoids the automatic installation.

</details>

<details>
<summary><b>My own frames disappear from the stream</b></summary>

<br/>

The leak check removes stream images whose file name equals a KITTI evaluation image. Rename your frames with a prefix, for example `drive_000001.jpg`.

</details>

## 📝 Citation

If you use this code, please cite the paper:

```bibtex
@article{aradea2026ngabudi,
  title   = {{NGABUDI}: Neural Guided Adaptive Bootstrapped Unsupervised Driving Intelligence},
  author  = {{Aradea} and {Rianto} and Noer, Zeni Muhamad and Nugraha, Ghatan Fauzi and Pangestu, Pandu},
  journal = {International Journal of Intelligent Engineering and Systems},
  year    = {2026},
  note    = {Under review}
}
```

To cite this software release and the checkpoints, use the **Cite this repository** button on GitHub, which reads [`CITATION.cff`](CITATION.cff), or the Zenodo record [doi:10.5281/zenodo.24653660](https://doi.org/10.5281/zenodo.24653660).

## 📜 License

- **Code:** GNU Affero General Public License v3.0 ([`LICENSE`](LICENSE)), because it builds on Ultralytics (AGPL-3.0).
- **Checkpoints:** CC BY-NC-SA 4.0 (Zenodo). They were trained on KITTI and are intended for non-commercial research.
- **KITTI** is not redistributed; its own license (CC BY-NC-SA 3.0) applies.

## 🙏 Acknowledgements

This work builds on the [KITTI Vision Benchmark Suite](https://www.cvlibs.net/datasets/kitti/), [Ultralytics](https://github.com/ultralytics/ultralytics) (YOLO26 and the YOLO-World implementation), and [YOLO-World](https://github.com/AILab-CVC/YOLO-World). The baselines in `pembanding/` are our re-implementations for YOLO26s and may differ from the original code of their authors.

## 📬 Contact

- **Aradea** (corresponding author): aradea@unsil.ac.id
- Questions about the code: please open an [issue](https://github.com/ghatan14/ngabudiv1/issues).

<p align="right"><a href="#ngabudi">Back to top ↑</a></p>
