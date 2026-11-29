"""Audit kualitas pseudo-label NGABUDI dengan GT yang ditahan.

Paket ini TIDAK mengubah satu baris pun kode NGABUDI. Ia hanya memasang kait
perekam pasif pada TeacherSubsystem selama satu run deploy_sim, lalu
membandingkan rekaman itu dengan label KITTI SETELAH run selesai.

    rekam.py           kait perekam (tanpa GT)
    jalankan_audit.py  satu run NGABUDI + rekaman + analisis
    analisis.py        perbandingan rekaman dengan GT KITTI
"""

AUDIT_VERSION = "1.0.0"
