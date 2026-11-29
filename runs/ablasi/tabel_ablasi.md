**Tabel ablasi.** Seluruh baris memakai protokol, aliran adaptasi, himpunan evaluasi, dan anggaran optimisasi yang identik; hanya satu komponen dimatikan per baris.

| Konfigurasi | Perintah | Precision | Recall | mAP50 | Δ mAP50 |
|---|---|---|---|---|---|
| **NGABUDI (penuh)** | `—` | 0.7939 | 0.5769 | **0.6506** | — |
| Tanpa penyelarasan lintas-domain | `--no-cross-kd` | 0.7599 | 0.5353 | 0.5962 | -0.0544 |
| Tanpa restorasi fotometrik | `--no-restore` | 0.7458 | 0.5307 | 0.5648 | -0.0858 |
| Tanpa sumber jangkar | `--no-anchor` | 0.6665 | 0.5075 | 0.5386 | -0.1120 |
| Tanpa adaptasi statistik BatchNorm | `--no-bn-adapt` | 0.7648 | 0.5957 | 0.6548 | +0.0042 |
| Tanpa memori AdaER | `--no-replay` | 0.7894 | 0.6064 | 0.6697 | +0.0191 |
| Tanpa gerbang dua sumber | `--min-sources 1` | 0.7293 | 0.5895 | 0.6240 | -0.0266 |
| Tanpa penjadwalan laju belajar | `--lr-schedule const` | 0.8205 | 0.6037 | 0.6841 | +0.0335 |
| Tanpa peluruhan bobot L_det | `--det-weight-final 1.0` | 0.7275 | 0.5614 | 0.6091 | -0.0415 |
| Lingkup adaptasi head (bukan backbone) | `--adapt-scope head` | 0.7769 | 0.5596 | 0.6204 | -0.0302 |
| Tanpa distilasi | `--no-kd` | 0.7145 | 0.5677 | 0.5779 | -0.0727 |
| Tanpa rollback guard | `--no-guard` | 0.7605 | 0.5925 | 0.6501 | -0.0005 |
| Tanpa seleksi C-CMR | `--no-ccmr` | 0.7693 | 0.5972 | 0.6585 | +0.0079 |
| KONTROL: pembaruan student dimatikan | `--no-adapt` | 0.7525 | 0.5552 | 0.5890 | -0.0616 |
