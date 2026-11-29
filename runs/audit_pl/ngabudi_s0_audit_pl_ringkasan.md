# Audit pseudo-label NGABUDI (seed 0)

Frame direkam: 5985; dinilai: 5748 (hanya frame yang masuk antrean pelatihan); pembaruan: 280, langkah gradien: 841. IoU 0.5; interval = bootstrap per-frame 95%.

## Ringkasan seluruh aliran

| Ukuran | Nilai |
|---|---|
| Presisi pseudo-label positif | 0.890 [0.886, 0.894] |
| Recall pseudo-label positif | 0.707 [0.700, 0.713] |
| Positif dinilai / di DontCare | 25462 / 564 |
| Galat: salah kelas / lokasi-duplikat / latar | 0.056 / 0.045 / 0.008 |
| GT terlindung IGNORE / GT terlewat | 0.184 / 0.110 |
| Konflik teacher-student (per 100 frame; frame berkonflik) | 34.0; 0.256 |
| Hasil konflik: student benar / label benar / keduanya salah | 1504 / 393 / 56 (0.77 / 0.20 / 0.03) |
| Kotak student: sepakat / konflik / tunggal tinggi / tunggal rendah | 23877 / 1953 / 1847 / 395 |
| Presisi kotak student tunggal tinggi (yang akan dipromosikan) | 0.700 [0.680, 0.721] (1101 benar dari 1572) |
| Positif yang didukung suara student: n / presisi | 22785 / 0.940 [0.937, 0.943] |
| Positif VRU yang lolos gerbang dua sumber berkat suara student: n / presisi | 597 / 0.905 [0.881, 0.925] |
| Δ presisi, jendela terakhir − pertama | -0.017 [-0.031, -0.003] |
| Δ recall, jendela terakhir − pertama | -0.018 [-0.041, 0.007] |

## Evolusi sepanjang aliran

| Jendela | Frame | Diterima | Pembaruan kumulatif | Positif/frame | Presisi [95% CI] | Recall [95% CI] | Salah kelas | GT terlewat | Konflik/100 frame | Student tunggal tinggi/100 frame | Presisi tunggal tinggi |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 0–997 | 0.95 | 46 | 4.42 | 0.897 [0.888, 0.906] | 0.713 [0.698, 0.730] | 0.050 | 0.104 | 29.5 | 38.3 | 0.670 |
| 2 | 998–1994 | 0.96 | 93 | 4.37 | 0.889 [0.880, 0.898] | 0.703 [0.686, 0.719] | 0.058 | 0.116 | 34.2 | 31.5 | 0.695 |
| 3 | 1995–2991 | 0.97 | 141 | 4.32 | 0.894 [0.884, 0.903] | 0.699 [0.682, 0.716] | 0.058 | 0.112 | 35.1 | 29.8 | 0.739 |
| 4 | 2992–3989 | 0.96 | 187 | 4.50 | 0.886 [0.877, 0.895] | 0.712 [0.696, 0.727] | 0.057 | 0.109 | 38.3 | 34.6 | 0.689 |
| 5 | 3990–4987 | 0.96 | 234 | 4.58 | 0.895 [0.886, 0.904] | 0.715 [0.699, 0.732] | 0.057 | 0.106 | 33.1 | 27.3 | 0.732 |
| 6 | 4988–5984 | 0.96 | 280 | 4.40 | 0.880 [0.870, 0.890] | 0.696 [0.680, 0.711] | 0.058 | 0.110 | 33.7 | 31.4 | 0.694 |

## Per kelas

| Kelas | GT | Positif | Presisi | Recall | Salah kelas | Lokasi | Latar | Salah kelas terbanyak (GT sebenarnya) | Student tunggal tinggi: n / presisi |
|---|---|---|---|---|---|---|---|---|---|
| Car | 22796 | 19126 | 0.939 | 0.787 | 117 | 952 | 106 | Van (102) | 1221 / 0.671 |
| Van | 2318 | 2635 | 0.590 | 0.671 | 1008 | 29 | 43 | Car (991) | 141 / 0.738 |
| Truck | 870 | 960 | 0.673 | 0.743 | 281 | 8 | 25 | Van (196) | 56 / 0.786 |
| Pedestrian | 3474 | 1640 | 0.937 | 0.442 | 15 | 71 | 17 | Cyclist (15) | 52 / 0.827 |
| Person_sitting | 169 | 50 | 0.960 | 0.284 | 0 | 2 | 0 | – | 1 / 1.000 |
| Cyclist | 1283 | 567 | 0.827 | 0.366 | 12 | 83 | 3 | Pedestrian (10) | 37 / 0.892 |
| Tram | 399 | 162 | 0.957 | 0.388 | 2 | 2 | 3 | Misc (2) | 24 / 0.917 |
| Misc | 769 | 322 | 0.941 | 0.394 | 1 | 11 | 7 | Car (1) | 40 / 0.875 |

## Per sumber label positif

| Sumber | n | Presisi |
|---|---|---|
| >=2 sumber | 23051 | 0.945 |
| teacher | 1518 | 0.197 |
| anchor | 893 | 0.641 |

