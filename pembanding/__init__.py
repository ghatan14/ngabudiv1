"""Harness pembanding NGABUDI (respons reviewer: perbandingan head-to-head).

Seluruh metode pembanding dijalankan pada protokol yang SAMA dengan
`experiments/deploy_sim.py`:

  * detektor sama  : checkpoint YOLO26s dasar yang sama (`--weights`)
  * split sama     : set evaluasi = pembelahan prepare_kitti (seed 42, 20%)
  * aliran sama    : citra KITTI training minus stem evaluasi (anti-bocor),
                     urutan terurut, satu lintasan, pergeseran Pers. (13)
                     dengan keparahan dan seed derau yang sama (seed=42)
  * metrik sama    : `experiments.deploy_sim.evaluate_fixed` -- fungsi yang
                     SAMA PERSIS yang mencetak baris NGABUDI di naskah

Modul ini tidak mengubah satu baris pun kode NGABUDI yang sudah ada; ia hanya
mengimpornya.
"""

PEMBANDING_VERSION = "1.0.0"
