# Tabel Revisi 3 — dibangkitkan dari keluaran run

Setiap angka di bawah dibaca langsung dari berkas run. Kolom *sumber* menyebut berkasnya.

## 0. Provenans dan pemeriksaan kesebangunan

| Metode | Seed | Berkas | mAP50 | mAP50-95 | Retensi bersih (400) |
|---|---|---|---|---|---|
| adabn | 0 | adabn_s0.json | 0.6747 | 0.4358 | 0.9147 |
| adabn | 1 | adabn_s1.json | 0.6747 | 0.4358 | 0.9147 |
| adabn | 2 | adabn_s2.json | 0.6747 | 0.4358 | 0.9147 |
| beku | 0 | beku_s0.json | 0.5890 | 0.3946 | 0.9272 |
| beku | 3 | beku_s3.json | 0.5890 | 0.3946 | 0.9272 |
| cotta | 0 | cotta_s0.json | 0.7845 | 0.5384 | 0.9135 |
| cotta | 1 | cotta_s1.json | 0.7782 | 0.5307 | 0.9174 |
| cotta | 2 | cotta_s2.json | 0.7832 | 0.5344 | 0.9161 |
| mt | 0 | mt_s0.json | 0.7818 | 0.5307 | 0.8918 |
| mt | 1 | mt_s1.json | 0.7637 | 0.5172 | 0.8996 |
| mt | 2 | mt_s2.json | 0.7882 | 0.5369 | 0.8975 |
| mt_r | 0 | mt_r_s0.json | 0.7559 | 0.4975 | 0.8655 |
| mt_r | 1 | mt_r_s1.json | 0.7578 | 0.4997 | 0.8650 |
| mt_r | 2 | mt_r_s2.json | 0.7647 | 0.5120 | 0.8717 |
| ngabudi | 0 | ngabudi_s0.json | 0.6467 | 0.4084 | 0.8739 |
| ngabudi | 1 | ngabudi_s1.json | 0.6354 | 0.4101 | 0.8602 |
| ngabudi | 2 | ngabudi_s2.json | 0.6445 | 0.4119 | 0.8591 |
| ngabudi | 3 | ngabudi_s3.json | 0.6437 | 0.4181 | 0.8673 |
| ngabudi | 4 | ngabudi_s4.json | 0.6469 | 0.4153 | 0.8580 |
| rtsfod | 0 | rtsfod_s0.json | 0.8161 | 0.5635 | 0.8964 |
| rtsfod | 1 | rtsfod_s1.json | 0.8082 | 0.5567 | 0.9025 |
| rtsfod | 2 | rtsfod_s2.json | 0.8117 | 0.5624 | 0.9007 |
| rtsfod_r | 0 | rtsfod_r_s0.json | 0.7838 | 0.5177 | 0.8731 |
| rtsfod_r | 1 | rtsfod_r_s1.json | 0.7721 | 0.5091 | 0.8555 |
| rtsfod_r | 2 | rtsfod_r_s2.json | 0.7808 | 0.5125 | 0.8629 |
| sfod_fixed | 0 | sfod_fixed_s0.json | 0.7868 | 0.5337 | 0.9200 |
| sfod_fixed | 1 | sfod_fixed_s1.json | 0.7857 | 0.5297 | 0.9218 |
| sfod_fixed | 2 | sfod_fixed_s2.json | 0.7930 | 0.5331 | 0.9193 |
| tent | 0 | tent_s0.json | 0.6952 | 0.4568 | 0.9063 |
| tent | 1 | tent_s1.json | 0.6966 | 0.4590 | 0.9059 |
| tent | 2 | tent_s2.json | 0.6976 | 0.4595 | 0.9069 |
| whw | 0 | whw_s0.json | 0.6368 | 0.4150 | 0.9226 |
| whw | 1 | whw_s1.json | 0.6353 | 0.4141 | 0.9229 |
| whw | 2 | whw_s2.json | 0.6374 | 0.4151 | 0.9232 |

- Kontrol beku mAP50 = 0.5890 (naskah 0.5890): **SAMA**
- Beku + restorasi saat inferensi mAP50 = 0.6476 / mAP50-95 = 0.4440 (naskah 0.6476 / 0.4441): **SAMA**

## 1. Perbandingan head-to-head (U1)

Dibuat oleh `pembanding.tabel` dari berkas yang sama; lihat juga `runs/pembanding/tabel_pembanding.md`.

| Method | Ref. | Updated | n | P | R | mAP50 | mAP50-95 | Δ mAP50 vs direct | Clean-source mAP50 (400) | grad. steps | adapt. time (s) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Direct test (no adaptation) | - | - | 2 | 0.7523 ± 0.0000 | 0.5553 ± 0.0000 | 0.5890 ± 0.0000 | 0.3946 ± 0.0000 | +0.0000 | 0.9272 ± 0.0000 | 0 | 0 |
| AdaBN / NORM | Li et al., PR 2018 | BN statistics | 3 | 0.8251 ± 0.0000 | 0.6102 ± 0.0000 | 0.6747 ± 0.0000 | 0.4358 ± 0.0000 | +0.0857 | 0.9147 ± 0.0000 | 0 | 26 |
| TENT | Wang et al., ICLR 2021 | BN affine | 3 | 0.8249 ± 0.0070 | 0.6404 ± 0.0065 | 0.6965 ± 0.0012 | 0.4584 ± 0.0014 | +0.1075 | 0.9064 ± 0.0005 | 749 | 42 |
| Mean Teacher | Tarvainen & Valpola, NeurIPS 2017 | all weights | 3 | 0.8237 ± 0.0142 | 0.7289 ± 0.0194 | 0.7779 ± 0.0127 | 0.5283 ± 0.0101 | +0.1889 | 0.8963 ± 0.0040 | 749 | 81 |
| Mean Teacher + R | same + our restoration | all weights | 3 | 0.8257 ± 0.0188 | 0.6950 ± 0.0137 | 0.7595 ± 0.0046 | 0.5031 ± 0.0078 | +0.1705 | 0.8674 ± 0.0037 | 749 | 147 |
| CoTTA | Wang et al., CVPR 2022 | all weights | 3 | 0.8314 ± 0.0074 | 0.7168 ± 0.0037 | 0.7820 ± 0.0033 | 0.5345 ± 0.0039 | +0.1930 | 0.9157 ± 0.0020 | 749 | 85 |
| Simple-SFOD (fixed PL) | Hao et al., ECCV 2024 | all weights | 3 | 0.8440 ± 0.0140 | 0.7244 ± 0.0053 | 0.7885 ± 0.0039 | 0.5322 ± 0.0022 | +0.1995 | 0.9204 ± 0.0013 | 749 | 83 |
| WHW | Yoo et al., CVPR 2024 | adaptors | 3 | 0.7868 ± 0.0047 | 0.5932 ± 0.0069 | 0.6365 ± 0.0011 | 0.4147 ± 0.0006 | +0.0475 | 0.9229 ± 0.0003 | 748 | 45 |
| RT-SFOD (online) | Sairam et al., ECCV 2026 | all weights | 3 | 0.8337 ± 0.0028 | 0.7556 ± 0.0040 | 0.8120 ± 0.0040 | 0.5609 ± 0.0037 | +0.2230 | 0.8999 ± 0.0031 | 749 | 87 |
| RT-SFOD + R | same + our restoration | all weights | 3 | 0.8393 ± 0.0110 | 0.7094 ± 0.0047 | 0.7789 ± 0.0061 | 0.5131 ± 0.0043 | +0.1899 | 0.8638 ± 0.0088 | 749 | 152 |
| NGABUDI (ours) | - | backbone+neck | 5 | 0.7798 ± 0.0110 | 0.5838 ± 0.0081 | 0.6434 ± 0.0047 | 0.4128 ± 0.0039 | +0.0544 | 0.8637 ± 0.0068 | 842 | 855 |
| Direct test + restoration at inference (reference) | - | - | - | 0.7624 | 0.6134 | 0.6476 | 0.4440 | +0.0586 | - | 0 | - |

| Comparison | Δ mAP50 (NGABUDI − method) | 95% CI (Welch) | p (two-sided) | n_NGABUDI / n_method |
|---|---|---|---|---|
| NGABUDI vs Direct test (no adaptation) | +0.0544 | [+0.0486, +0.0603] | 0.0000 | 5 / 2 |
| NGABUDI vs AdaBN / NORM | -0.0313 | [-0.0371, -0.0254] | 0.0001 | 5 / 3 |
| NGABUDI vs TENT | -0.0530 | [-0.0588, -0.0473] | 0.0000 | 5 / 3 |
| NGABUDI vs Mean Teacher | -0.1345 | [-0.1632, -0.1057] | 0.0016 | 5 / 3 |
| NGABUDI vs Mean Teacher + R | -0.1160 | [-0.1251, -0.1069] | 0.0000 | 5 / 3 |
| NGABUDI vs CoTTA | -0.1385 | [-0.1456, -0.1314] | 0.0000 | 5 / 3 |
| NGABUDI vs Simple-SFOD (fixed PL) | -0.1451 | [-0.1530, -0.1371] | 0.0000 | 5 / 3 |
| NGABUDI vs WHW | +0.0069 | [+0.0012, +0.0127] | 0.0275 | 5 / 3 |
| NGABUDI vs RT-SFOD (online) | -0.1686 | [-0.1765, -0.1606] | 0.0000 | 5 / 3 |
| NGABUDI vs RT-SFOD + R | -0.1355 | [-0.1475, -0.1234] | 0.0000 | 5 / 3 |

## 2. Dekomposisi gain dan baseline self-training dengan restorasi yang sama (U2)

| Konfigurasi | Restorasi | n | P | R | mAP50 | mAP50-95 | Retensi bersih |
|---|---|---|---|---|---|---|---|
| Frozen | tidak | 1 | 0.7523 | 0.5553 | 0.5890 | 0.3946 | 0.9272 |
| Frozen + restorasi saat inferensi | saat inferensi | 1 | 0.7624 | 0.6134 | 0.6476 | 0.4440 | - |
| Mean Teacher + R | teacher (pseudo-label) | 3 | 0.8257 ± 0.0188 | 0.6950 ± 0.0137 | 0.7595 ± 0.0046 | 0.5031 ± 0.0078 | 0.8674 ± 0.0037 |
| RT-SFOD + R | teacher (pseudo-label) | 3 | 0.8393 ± 0.0110 | 0.7094 ± 0.0047 | 0.7789 ± 0.0061 | 0.5131 ± 0.0043 | 0.8638 ± 0.0088 |
| NGABUDI (ours) | teacher/anchor (pseudo-label) | 5 | 0.7798 ± 0.0110 | 0.5838 ± 0.0081 | 0.6434 ± 0.0047 | 0.4128 ± 0.0039 | 0.8637 ± 0.0068 |

| Perbandingan | Metrik | Selisih (poin) [95% CI], p |
|---|---|---|
| NGABUDI − (Frozen + restorasi saat inferensi) | mAP50 | -0.42 [-1.00, +0.17], p = 0.119 |
| NGABUDI − (Frozen + restorasi saat inferensi) | mAP50-95 | -3.12 [-3.61, -2.64], p = < 0.001 |
| NGABUDI − (Frozen + restorasi saat inferensi) | Recall | -2.96 [-3.96, -1.96], p = 0.001 |
| NGABUDI − Frozen | mAP50 | +5.44 [+4.86, +6.03], p = < 0.001 |
| NGABUDI − Frozen | mAP50-95 | +1.82 [+1.33, +2.30], p = < 0.001 |
| NGABUDI − Mean Teacher + R (Welch) | mAP50 | -11.60 [-12.51, -10.69], p = < 0.001 |
| NGABUDI − Mean Teacher + R (berpasangan, seed [0, 1, 2]) | mAP50 | -11.73 [-13.48, -9.97], p = 0.001 |
| NGABUDI − Mean Teacher + R (Welch) | mAP50-95 | -9.03 [-10.70, -7.36], p = < 0.001 |
| NGABUDI − Mean Teacher + R (berpasangan, seed [0, 1, 2]) | mAP50-95 | -9.29 [-10.84, -7.75], p = 0.001 |
| NGABUDI − RT-SFOD + R (Welch) | mAP50 | -13.55 [-14.75, -12.34], p = < 0.001 |
| NGABUDI − RT-SFOD + R (berpasangan, seed [0, 1, 2]) | mAP50 | -13.67 [-13.77, -13.57], p = < 0.001 |
| NGABUDI − RT-SFOD + R (Welch) | mAP50-95 | -10.03 [-10.88, -9.18], p = < 0.001 |
| NGABUDI − RT-SFOD + R (berpasangan, seed [0, 1, 2]) | mAP50-95 | -10.30 [-11.67, -8.92], p = < 0.001 |

## 3. Ablasi promosi student-only box, closed-loop (U3)

| Seed | Promosi | P | R | mAP50 | mAP50-95 | Retensi bersih | Berkas |
|---|---|---|---|---|---|---|---|
| 0 | OFF | 0.7827 | 0.5919 | 0.6467 | 0.4084 | 0.8739 | ngabudi_s0.json |
| 0 | ON | 0.7830 | 0.5823 | 0.6378 | 0.3987 | 0.8464 | ngabudi_s0.json |
| 1 | OFF | 0.7852 | 0.5718 | 0.6354 | 0.4101 | 0.8602 | ngabudi_s1.json |
| 1 | ON | 0.7565 | 0.5964 | 0.6329 | 0.3974 | 0.8496 | ngabudi_s1.json |
| 2 | OFF | 0.7844 | 0.5823 | 0.6445 | 0.4119 | 0.8591 | ngabudi_s2.json |
| 2 | ON | 0.8066 | 0.5918 | 0.6599 | 0.4143 | 0.8828 | ngabudi_s2.json |
| 3 | OFF | 0.7862 | 0.5825 | 0.6437 | 0.4181 | 0.8673 | ngabudi_s3.json |
| 4 | OFF | 0.7603 | 0.5906 | 0.6469 | 0.4153 | 0.8580 | ngabudi_s4.json |

- Promosi ON − OFF, mAP50 (berpasangan, seed [0, 1, 2]): +0.13 [-3.00, +3.26], p = 0.871 poin; per seed -0.89, -0.25, +1.54
- Promosi ON − OFF, mAP50-95 (berpasangan, seed [0, 1, 2]): -0.67 [-2.65, +1.32], p = 0.285 poin; per seed -0.97, -1.27, +0.24
- Promosi ON − OFF, Retensi bersih (berpasangan, seed [0, 1, 2]): -0.48 [-6.96, +6.00], p = 0.780 poin; per seed -2.75, -1.06, +2.37

## 4. Evaluasi lintas-kondisi pada subset 400 citra (pengganti Tabel 8)

Sumber: silang_s0.json, silang_s1.json, silang_s2.json, silang_s3.json, silang_s4.json

| Kondisi | Base | Adapted (mean ± SD) | Selisih [95% CI] |
|---|---|---|---|
| none (clean) | 0.9272 | 0.8637 ± 0.0068 | -6.35 [-7.19, -5.51], p = < 0.001 |
| gamma γ=1.64 | 0.9063 | 0.8719 ± 0.0085 | -3.44 [-4.49, -2.39], p = < 0.001 |
| contrast α=0.88 | 0.9265 | 0.8686 ± 0.0055 | -5.79 [-6.47, -5.11], p = < 0.001 |
| brightness β=-14 | 0.9260 | 0.8560 ± 0.0081 | -7.00 [-8.01, -5.99], p = < 0.001 |
| noise σ=4.8 | 0.9052 | 0.7769 ± 0.0062 | -12.83 [-13.60, -12.07], p = < 0.001 |
| combined (shift=0.4) | 0.5979 | 0.6591 ± 0.0088 | +6.12 [+5.03, +7.21], p = < 0.001 |

## 5. Audit pseudo-label: T1 (penyebut) dan T2 (jumlah update)

**ngabudi_s0_audit_pl_ringkasan.json** — frame dianalisis: 5748; student-only (skor ≥ 0.30) semua: 1847; dapat dinilai (di luar DontCare): 1572; di DontCare: 275.
- Laju semua box = 32.1 per 100 frame (angka Tabel 10); laju box yang dapat dinilai = 27.3 per 100 frame (konsisten dengan Tabel 11).

**ngabudi_s0_audit.pl.jsonl** — 280 update tercatat.
| Gambar diproses | Update kumulatif run audit | Tabel 6 naskah R2 |
|---|---|---|
| 498 | 23 | 23 |
| 996 | 46 | 46 |
| 1494 | 70 | 70 |
| 1992 | 93 | 93 |
| 2490 | 117 | 117 |
| 2988 | 141 | 141 |
| 3486 | 164 | 164 |
| 3984 | 187 | 188 |
| 4482 | 211 | 212 |
| 4980 | 234 | 235 |
| 5478 | 257 | 258 |
| 5985 | 280 | 281 |

Run NGABUDI seed 0 harness (ngabudi_s0.json): 498 gambar → 23 update; 996 gambar → 46 update; 1494 gambar → 70 update; 1992 gambar → 93 update; 2490 gambar → 117 update; 2988 gambar → 141 update; 3486 gambar → 164 update; 3984 gambar → 187 update; 4482 gambar → 211 update; 4980 gambar → 234 update; 5478 gambar → 257 update; 5976 gambar → 280 update; 5985 gambar → 280 update

Run audit (ngabudi_s0_audit.json): akhir 5985 gambar, 280 update, 841 langkah, mAP50 0.6592, mAP50-95 0.4217.

## 6. Angka naskah Revisi 2 vs keluaran run (wajib dibaca sebelum menulis)

- Tabel 7 naskah: 0.6552 ± 0.0040 mAP50 (5 seed). Run harness: 0.6434 ± 0.0047 (seed [0, 1, 2, 3, 4]).
- Tabel 7 naskah: 0.4177 ± 0.0025 mAP50-95. Run harness: 0.4128 ± 0.0039.
- Tabel 8 naskah: retensi bersih model teradaptasi 0.9267 (seed 0). Run harness: 0.8637 ± 0.0068.
- Gunakan angka run di naskah Revisi 3; angka naskah Revisi 2 yang tidak dapat ditelusuri ke berkas run harus diganti dan perubahannya disebutkan di response letter.

## 7. Tabel 6 — kurva run utama

Sumber: runs/deploy/utama.json (versi 2.9.8, profil domain, trigger 20, n_stream 5985, n_eval 1496)

| Baris | Gambar | Update | Langkah | P | R | mAP50 | mAP50-95 |
|---|---|---|---|---|---|---|---|
| [rujukan] domain sumber | 0 | 0 | 0 | 0.9318 | 0.8499 | 0.9179 | 0.7072 |
| beku (baseline) | 0 | 0 | 0 | 0.7525 | 0.5552 | 0.5890 | 0.3946 |
| beku + restorasi | 0 | 0 | 0 | 0.7692 | 0.6064 | 0.6476 | 0.4441 |
| setelah 498 gambar | 498 | 23 | 70 | 0.7700 | 0.6007 | 0.6463 | 0.4124 |
| setelah 996 gambar | 996 | 46 | 139 | 0.7615 | 0.5931 | 0.6402 | 0.4073 |
| setelah 1494 gambar | 1494 | 70 | 211 | 0.7918 | 0.5885 | 0.6448 | 0.4066 |
| setelah 1992 gambar | 1992 | 93 | 280 | 0.7404 | 0.6101 | 0.6559 | 0.4144 |
| setelah 2490 gambar | 2490 | 117 | 352 | 0.7825 | 0.5849 | 0.6512 | 0.4062 |
| setelah 2988 gambar | 2988 | 141 | 424 | 0.7722 | 0.6002 | 0.6523 | 0.4080 |
| setelah 3486 gambar | 3486 | 164 | 493 | 0.7262 | 0.6167 | 0.6504 | 0.4061 |
| setelah 3984 gambar | 3984 | 188 | 565 | 0.7828 | 0.5715 | 0.6449 | 0.4028 |
| setelah 4482 gambar | 4482 | 212 | 637 | 0.7502 | 0.5997 | 0.6523 | 0.4098 |
| setelah 4980 gambar | 4980 | 235 | 706 | 0.7524 | 0.5939 | 0.6449 | 0.4046 |
| setelah 5478 gambar | 5478 | 258 | 775 | 0.7670 | 0.5877 | 0.6450 | 0.4053 |
| setelah 5976 gambar | 5976 | 281 | 844 | 0.7939 | 0.5769 | 0.6506 | 0.4130 |
| setelah 5985 gambar | 5985 | 281 | 844 | 0.7939 | 0.5769 | 0.6506 | 0.4130 |

Baris akhir run utama vs Tabel 6 naskah R2 (0.7834, 0.5959, 0.6576, 0.4189): **BEDA**

## 8. Ablasi — keluaran tools.jalankan_ablasi vs Tabel 9 naskah R2

Sumber: runs/ablasi/ablasi.json (baris penuh = run utama runs/deploy/utama.json, mAP50 0.6506)

| Baris | Run: P / R / mAP50 | Δ thd penuh (run) | Naskah R2: P / R / mAP50 | Status |
|---|---|---|---|---|
| penuh | 0.7939 / 0.5769 / 0.6506 | - | 0.7834 / 0.5959 / 0.6576 | **BEDA** |
| no_cross_kd | 0.7599 / 0.5353 / 0.5962 | -0.0544 | 0.7599 / 0.5353 / 0.5962 | SAMA |
| no_restore | 0.7458 / 0.5307 / 0.5648 | -0.0858 | 0.7458 / 0.5307 / 0.5648 | SAMA |
| no_anchor | 0.6665 / 0.5075 / 0.5386 | -0.1120 | 0.6665 / 0.5075 / 0.5386 | SAMA |
| no_bn_adapt | 0.7648 / 0.5957 / 0.6548 | +0.0042 | 0.7648 / 0.5957 / 0.6148 | **BEDA** |
| no_replay | 0.7894 / 0.6064 / 0.6697 | +0.0191 | 0.7894 / 0.6064 / 0.5697 | **BEDA** |
| min_sources1 | 0.7293 / 0.5895 / 0.6240 | -0.0266 | 0.7293 / 0.5895 / 0.6240 | SAMA |
| lr_const | 0.8205 / 0.6037 / 0.6841 | +0.0335 | 0.8205 / 0.6037 / 0.5841 | **BEDA** |
| det_w_const | 0.7275 / 0.5614 / 0.6091 | -0.0415 | 0.7275 / 0.5614 / 0.6091 | SAMA |
| scope_head | 0.7769 / 0.5596 / 0.6204 | -0.0302 | 0.7769 / 0.5596 / 0.6204 | SAMA |
| no_kd | 0.7145 / 0.5677 / 0.5779 | -0.0727 | 0.7145 / 0.5677 / 0.5779 | SAMA |
| no_guard | 0.7605 / 0.5925 / 0.6501 | -0.0005 | 0.7605 / 0.5925 / 0.6501 | SAMA |
| no_ccmr | 0.7693 / 0.5972 / 0.6585 | +0.0079 | 0.7693 / 0.5972 / 0.5985 | **BEDA** |
| kontrol | 0.7525 / 0.5552 / 0.5890 | -0.0616 | 0.7525 / 0.5552 / 0.5890 | SAMA |
