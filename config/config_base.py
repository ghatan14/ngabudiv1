"""
NGABUDI v2 -- konfigurasi sistem.

Perubahan besar vs v1:
  * Prompt open-vocabulary MULTI-FRASA per kelas (recall teacher naik drastis).
  * Ambang pseudo-label TIGA TINGKAT: positive / ignore / background.
  * Parameter anti-forgetting: EMA, distilasi (LwF), freeze backbone+BN,
    grad-clip, rollback guard.
  * AdaER diperluas dengan buffer class-balanced (R_c) dan seeding GT.
"""

from __future__ import annotations

from dataclasses import dataclass, field

# Dinaikkan setiap kali ada perubahan yang mengubah PERILAKU eksperimen.
# lab_sim mencetaknya di baris pertama supaya selisih versi antara salinan
# repo ketahuan seketika, bukan setelah satu run selesai. Kejadian nyata:
# satu run 30 menit terbuang karena mesin yang menjalankannya masih memakai
# lr=2e-4 sementara perbaikannya sudah 5e-4 di salinan lain.
NGABUDI_VERSION = "2.9.8"

# v2.9.8 -- PENGUKURAN BIAYA KOMPUTASI. Pendahuluan naskah mengklaim efisiensi
# untuk aplikasi real-time, tetapi tidak ada satu pun angka waktu di seluruh
# eksperimen. `SACPSController` kini mencatat waktu jalur persepsi (student),
# jalur teacher, dan pembaruan bobot secara terpisah -- dengan sinkronisasi
# CUDA, supaya yang terukur waktu komputasi dan bukan waktu antrean.
# `deploy_sim` mencetaknya sebagai blok BIAYA KOMPUTASI dan menyimpannya di
# kunci `biaya_komputasi` pada berkas JSON.

# v2.9.7 -- CHECKPOINT HASIL ADAPTASI RUSAK SAAT DISIMPAN. `disable_fusion`
# memasang metode terikat pada INSTANS model; torch.save memickle-nya lewat
# nama, dan pemuatan berikutnya gagal dengan "'DetectionModel' object has no
# attribute '<lambda>'". Kegagalannya muncul saat MEMUAT, bukan saat menyimpan,
# jadi berkasnya tampak sehat sampai dipakai. `YOLO26Student.save()` kini
# melepas patch lebih dulu, dan `tolerant_unpickle()` menyelamatkan berkas yang
# terlanjur ditulis sehingga run adaptasi tidak perlu diulang.

# v2.9.6 -- baris rujukan DOMAIN SUMBER (tanpa shift) ikut dicetak di tabel
# utama, bertanda [rujukan] dan dikecualikan dari DELTA AKHIR. Ia diukur pada
# HIMPUNAN GAMBAR YANG BERBEDA (bersih), jadi ia bukan baseline yang harus
# dilampaui -- ia penanda seberapa jauh domain sasaran menyimpang. Baseline
# yang benar tetap 'beku (baseline)': model yang sama, gambar yang sama.

# v2.9.5 -- PELURUHAN SETELAH PUNCAK. Run KITTI yolo26s membuktikan metodenya
# BEKERJA: mAP50 0.5890 -> 0.6459 pada langkah 70, yaitu 99.7% dari plafon
# restorasi (0.6476). Masalahnya bukan "tidak bisa naik" melainkan "tidak
# berhenti": 792 langkah berikutnya meluruhkannya ke 0.5731. Empat rem, semua
# DIJADWALKAN dari panjang aliran (bukan dipilih dengan melihat mAP berlabel):
# lr cosine -> lr_min, bobot L_det -> 0, EMA memanjang -> 0.999, dan positif
# kelas VRU menuntut 2 sumber sepakat. Ditambah bilah progres di seluruh
# loop panjang -- sebelumnya run 40 menit tidak mencetak apa pun di antara
# titik pemeriksaan.

# v2.9.4 -- L_KD LINTAS-DOMAIN. Sampai versi ini, snapshot KD menerima citra
# yang SAMA dengan student, sehingga L_KD berbunyi "tetaplah memprediksi
# seperti model dasar pada citra gelap ini" -- yaitu tetaplah buruk. Suku
# terpadat di dalam loss adalah REM. Satu-satunya sinyal belajar tersisa
# adalah ~5 kotak pseudo-label berderau per frame. Sinyal kecil x rem besar =
# kurva yang hanya bisa datar atau turun.
# Sekarang snapshot menerima citra TERESTORASI: L_KD menjadi target
# penyelarasan domain yang padat (ribuan anchor) dan bebas derau label.
# Diverifikasi tools/bukti_kd.py (model dilatih sungguhan, bukan bobot acak):
#   beku 0.0000 -> KD lintas-domain 0.3110 mAP50; ablasi LwF hanya 0.1392.

# v2.9.3 -- PROFIL ADAPTASI DOMAIN. Default repo dirancang untuk
# class-incremental: head terbuka, lr head 5x, ambang pseudo-label diturunkan
# adaptif untuk kelas langka. Semuanya salah arah pada adaptasi domain, dan
# terukur: run --shift 0.6 membuat Presisi jatuh 0.6594 -> 0.5284 sementara
# Recall datar (Person_sitting P 0.636 -> 0.051), padahal Car -- kelas dengan
# label paling andal -- justru NAIK AP +0.0678. Lihat domain_adaptation_profile().

# v2.9.2 -- URUTAN KANAL. Predictor Ultralytics menganggap masukan NUMPY
# sebagai BGR dan membaliknya (`BasePredictor.preprocess`: im[..., ::-1]),
# sementara seluruh NGABUDI memakai konvensi RGB. Jalur PELATIHAN membangun
# tensornya sendiri sehingga menerima RGB yang benar; jalur INFERENSI lewat
# predictor menerima kanal tertukar. Student karena itu dilatih pada RGB dan
# dievaluasi pada BGR. Terukur: mAP50 0.7846 vs 0.919 pada `yolo val`.
# Diperbaiki lewat core.fusion.to_predictor_input di student dan VLOD.

# v2.9.1 -- CUDA OOM. `_interference()` (virtual update C-CMR) menerima
# SELURUH B_t: pada `--trigger-frames 100` itu satu forward+backward atas 100
# gambar 640x640 sekaligus. Masukannya saja 491 MB, aktivasi backward-nya
# belasan GB, dan kebutuhannya tumbuh linear terhadap --trigger-frames. Semua
# jalur lain sudah dibatasi `batch_cap`; hanya jalur ini yang lolos, sehingga
# cacatnya tidak terlihat sampai ambang pemicu dinaikkan ke 100.
# Sekarang dibatasi `ccmr_bt_cap`, plus retry ber-susut saat OOM, salinan
# rollback dipindah ke CPU, dan kembaran latih model jangkar tidak menahan VRAM.

# v2.9 -- PERUBAHAN PERILAKU BESAR. Tiga cacat yang membuat adaptasi MENURUNKAN
# mAP pada run `--shift 0.6` (0.1940 -> 0.1153) diperbaiki:
#
#   (1) Teacher menerima frame yang sama gelapnya dengan student, sehingga
#       sumber label lebih buruk daripada yang dilatihnya. Ditambahkan
#       RestoreConfig: jalur teacher menerima frame yang dinormalkan secara
#       fotometrik (bebas label), student tetap belajar pada frame mentah.
#   (2) Jangkar distilasi di-refresh dari EMA di SETIAP batas segmen, jadi ia
#       melorot bersama model yang rusak dan anti-forgetting menjadi no-op.
#       TrainerConfig.kd_anchor_mode = "base" memakukannya ke bobot dasar.
#   (3) guard_grace_updates=20 sementara satu segmen hanya berisi ~8 update:
#       rollback guard berada dalam masa tenggang sepanjang run dan TIDAK
#       PERNAH menyala. Sekarang masa tenggang dihitung dari anggaran update
#       yang sebenarnya dan `_guard_best` tidak lagi di-reset per segmen.

# --------------------------------------------------------------------------- #
# Ruang kelas kanonik student -- KITTI
# --------------------------------------------------------------------------- #
STUDENT_CLASSES: list[str] = [
    "Car",
    "Van",
    "Truck",
    "Pedestrian",
    "Person_sitting",
    "Cyclist",
    "Tram",
    "Misc",
]

# --------------------------------------------------------------------------- #
# Prompt open-vocabulary: BANYAK frasa per kelas.
#
# Ini salah satu perbaikan berdampak terbesar. Di v1 tiap kelas hanya punya satu
# frasa ("van", "tram", ...) sehingga recall teacher pada kelas langka nyaris
# nol -- dan pseudo-label yang recall-nya bocor akan MENGHAPUS kelas itu dari
# student (objek tak berlabel = background pada loss YOLO).
# --------------------------------------------------------------------------- #
CLASS_PROMPTS_MULTI: dict[str, list[str]] = {
    "Car": [
        "car", "sedan", "hatchback car", "station wagon",
        "parked car", "car on the road",
    ],
    "Van": [
        "van", "minivan", "delivery van", "cargo van", "passenger van",
    ],
    "Truck": [
        "truck", "lorry", "semi truck", "pickup truck", "garbage truck",
    ],
    "Pedestrian": [
        "pedestrian", "person walking", "man walking on the street",
        "woman walking on the sidewalk", "person standing on the street",
    ],
    "Person_sitting": [
        "person sitting", "seated person", "person sitting on a bench",
    ],
    "Cyclist": [
        "cyclist", "person riding a bicycle", "bicyclist", "person on a bike",
    ],
    "Tram": [
        "tram", "streetcar", "trolley", "light rail vehicle",
    ],
    # "Misc" sengaja kosong: tidak ada frasa open-vocab yang bermakna untuknya.
    # Kelas ini dikecualikan dari pembelajaran online (lihat excluded_classes).
    "Misc": [],
}


def build_prompt_tables(classes: list[str],
                        prompt_map: dict[str, list[str]] | None = None):
    """
    Bangun (daftar prompt datar, peta indeks-prompt -> class_id student).

    Teacher menerima daftar prompt datar; hasil deteksinya memakai indeks pada
    daftar itu, lalu dipetakan balik ke ruang kelas student.
    """
    prompt_map = prompt_map or CLASS_PROMPTS_MULTI
    prompts: list[str] = []
    prompt_to_class: dict[int, int] = {}
    for cid, cname in enumerate(classes):
        for phrase in prompt_map.get(cname, []):
            prompt_to_class[len(prompts)] = cid
            prompts.append(phrase)
    return prompts, prompt_to_class


# Dipertahankan demi kompatibilitas impor lama.
CLASS_PROMPTS: list[str] = build_prompt_tables(STUDENT_CLASSES)[0]
KITTI_CLASS_MAP: dict[str, str] = {
    p: c for c, ps in CLASS_PROMPTS_MULTI.items() for p in ps
}


# --------------------------------------------------------------------------- #
@dataclass
class StreamConfig:
    source: str = "data/kitti/training/image_2"
    fps_limit: float = 0.0
    resize_to: tuple[int, int] | None = None
    loop: bool = False


@dataclass
class DatasetConfig:
    name: str = "kitti"
    root: str = "data/kitti"
    split: str = "training"
    image_subdir: str = "image_2"
    label_subdir: str = "label_2"
    val_ratio: float = 0.2
    seed: int = 42
    yolo_out: str = "data/kitti_yolo"


# --------------------------------------------------------------------------- #
# Teacher
# --------------------------------------------------------------------------- #
@dataclass
class VLODConfig:
    weights: str = "yolov8m-worldv2.pt"
    imgsz: int = 640
    conf: float = 0.03              # sengaja RENDAH: proposal padat untuk fusi
    iou: float = 0.7                # NMS internal longgar; fusi asli pakai WBF
    max_det: int = 300
    device: str = "auto"
    prompts: list[str] = field(default_factory=lambda: list(CLASS_PROMPTS))

    # --- Multi-view TTA (inferensi, bukan gradien) ---
    # Setiap view dijalankan terpisah lalu digabung dengan Weighted Box Fusion.
    # Kotak yang disetujui banyak view = pseudo-label berkualitas tinggi.
    views_hflip: bool = True
    views_scales: tuple[float, ...] = (1.0, 1.25)
    # Peredaman skor WBF berdasarkan fraksi view yang setuju.
    # 0.0 = tidak ada peredaman (skor = rata-rata anggota klaster).
    # v2.5 memakai 0.5, sehingga kotak yang hanya muncul di 1 dari 4 view
    # kehilangan 37.5% skornya SEBELUM dibandingkan dengan pos_thresh yang
    # tidak ikut diturunkan -- hukuman ganda yang mematikan kelas langka.
    # Keandalan multi-view sudah dinyatakan lewat `votes` + `min_view_votes`.
    wbf_vote_damping: float = 0.0


@dataclass
class VLODTTAConfig:
    """Adaptasi gradien online teacher (entropi berbobot-IoU)."""
    enabled: bool = True
    lr: float = 5e-5
    steps: int = 1
    iou_cluster_thresh: float = 0.5
    tune_scope: str = "norm"        # "norm" (affine BN/LN) | "all"
    reset_every: int = 0
    entropy_weight: float = 1.0
    max_grad_norm: float = 5.0
    # Pengaman: bila loss TTA meledak, kembalikan bobot awal.
    divergence_factor: float = 5.0


@dataclass
class PseudoLabelFilterConfig:
    """
    Ambang TIGA TINGKAT -- inti perbaikan kualitas pseudo-label.

        score >= pos_thresh                  -> POSITIF (dilatih sebagai objek)
        ignore_thresh <= score < pos_thresh  -> IGNORE  (loss diredam, tidak
                                                dianggap background)
        score <  ignore_thresh               -> background biasa
    """
    pos_thresh: float = 0.40
    ignore_thresh: float = 0.15

    # Ambang adaptif per-kelas: pos_thresh efektif ditarik ke kuantil skor
    # historis kelas tsb, supaya kelas langka tidak kelaparan label.
    adaptive_thresh: bool = True
    adaptive_quantile: float = 0.65
    adaptive_min: float = 0.25
    adaptive_warmup: int = 40       # jumlah observasi sebelum adaptif aktif

    # Weighted Box Fusion antar view
    wbf_iou: float = 0.55
    min_view_votes: int = 1         # kotak harus muncul di >= N view

    nms_iou: float = 0.60
    min_box_area: float = 96.0      # piksel^2 (BUG v1: slicing kolom salah)
    min_box_side: float = 6.0
    max_aspect_ratio: float = 8.0   # buang kotak sangat pipih/gepeng
    max_per_frame: int = 60

    # Prior geometri adegan berkendara: buang kotak yang seluruhnya berada di
    # sepertiga atas frame (langit) kecuali kelas tinggi seperti Tram.
    sky_prior: bool = True
    sky_frac: float = 0.28
    sky_exempt_classes: tuple[str, ...] = ("Tram", "Truck")

    # Konsistensi temporal: deteksi harus muncul di >= min_hits dari
    # window frame terakhir untuk dipromosikan ke POSITIF.
    #
    # DEFAULT DIUBAH KE False di v2.6. Gerbang ini SAH untuk aliran video
    # (KITTI raw / tracking), tetapi SALAH TOTAL untuk KITTI object detection
    # -- frame di sana bukan urutan waktu, jadi kotak yang sama tidak pernah
    # muncul di 2 dari 3 frame sebelumnya. Satu-satunya jalan lolos menjadi
    # `skor >= thr + 0.25`, yang praktis mustahil bagi deteksi open-vocab pada
    # objek kecil. Diukur pada repro: hanya 0.1% deteksi kelas baru menjadi
    # POSITIF; 99.9% turun ke IGNORE, dan IGNORE = background bagi loss YOLO.
    # Nyalakan HANYA bila `--scenario` memakai aliran frame berurutan.
    temporal_enabled: bool = False
    temporal_window: int = 3
    temporal_min_hits: int = 2
    temporal_iou: float = 0.45
    # Jalan pintas skor untuk melewati gerbang temporal (thr + margin).
    temporal_bypass_margin: float = 0.15

    # Gerbang kualitas frame: buang seluruh frame yang mencurigakan.
    frame_gate_enabled: bool = True
    frame_gate_max_boxes: int = 60
    frame_gate_min_mean_score: float = 0.30

    excluded_classes: tuple[str, ...] = ("Misc",)


@dataclass
class RestoreConfig:
    """Restorasi fotometrik BEBAS-LABEL di jalur teacher (lihat data/restore.py).

    Seluruh parameter diturunkan dari statistik frame itu sendiri. Tidak ada
    ground truth, gambar bersih pembanding, maupun parameter `PhotometricShift`
    yang dibocorkan ke sini.
    """
    enabled: bool = True

    # Pita operasi "normal". Frame di dalam pita ini DILEWATKAN apa adanya,
    # sehingga modul aman menyala terus dan ablasi --no-restore bermakna.
    # Luminans adalah diskriminator yang andal untuk pergeseran ini; kontras
    # RMS TIDAK. Diukur pada adegan sintetis bergaya KITTI: bersih 0.151 vs
    # shift-0.6 0.147 -- gamma menggelapkan sekaligus memampatkan, sehingga
    # simpangan bakunya nyaris tidak berubah. Ambang kontras karena itu dipasang
    # rendah (0.11) supaya ia hanya menjaring kabut/kontras yang benar-benar
    # runtuh, bukan salah menyalakan restorasi pada frame bersih.
    luma_lo: float = 0.30
    luma_hi: float = 0.68
    contrast_lo: float = 0.110

    # Auto-gamma
    target_luma: float = 0.45
    gamma_min: float = 0.30
    gamma_max: float = 1.60

    # CLAHE (kanal L pada LAB)
    clahe_enabled: bool = True
    clahe_tiles: int = 8
    clahe_clip_base: float = 1.6
    clahe_clip_gain: float = 2.4
    clahe_clip_max: float = 4.0
    target_contrast: float = 0.20

    # Denoise bilateral ringan; hanya bila derau tertaksir (setelah penguatan
    # gamma) melewati ambang.
    denoise_enabled: bool = True
    denoise_sigma_thresh: float = 0.030
    denoise_d: int = 5
    denoise_color_mult: float = 2.5
    denoise_space: float = 7.0

    # Jalankan teacher DUA KALI (mentah + terestorasi) lalu gabungkan hasilnya.
    # Lebih mahal, tapi kotak yang hanya terlihat di satu versi tetap terjaring.
    dual_view: bool = False


@dataclass
class FusionConfig:
    """Penggabungan label teacher dengan prediksi student sendiri.

    Ini penangkal utama 'penghapusan kelas': objek yang teacher lewatkan tapi
    student masih yakini tetap dilabeli, sehingga tidak didorong ke background.

    v2.9: ditambahkan SUMBER JANGKAR. Salinan beku bobot dasar dijalankan pada
    frame TERESTORASI. Di domain tergeser, jangkar ini adalah sumber label
    terkuat yang tersedia tanpa ground truth -- ia adalah model yang sama yang
    mencetak baris baseline, hanya diberi masukan yang sudah dinormalkan.
    Tidak ada informasi label yang masuk lewat jalur ini.
    """
    enabled: bool = True
    # v2.9: 0.45 -> 0.30. Pada frame gelap skor student sendiri jatuh, sehingga
    # ambang 0.45 membuat fusi nyaris tidak pernah menyelamatkan kotak apa pun
    # -- persis saat ia paling dibutuhkan.
    student_conf: float = 0.30      # ambang student untuk ikut melabeli
    agree_iou: float = 0.55
    agree_bonus: float = 0.15       # bonus skor bila teacher & student setuju
    student_only_as_ignore: bool = False  # False = student-only jadi POSITIF

    # --- sumber jangkar (bobot dasar beku pada frame terestorasi) ---
    anchor_enabled: bool = True
    anchor_conf: float = 0.35        # >= ini -> kandidat POSITIF
    anchor_ignore_conf: float = 0.10  # >= ini tapi < anchor_conf -> IGNORE
    anchor_bonus: float = 0.15       # bonus bila jangkar & teacher setuju

    # Union berambang-rendah -> IGNORE. Setiap kotak dari sumber mana pun yang
    # skornya di atas lantai ignore TIDAK BOLEH menjadi background. Inilah
    # penangkal langsung "objek terlewat = background" pada loss YOLO.
    low_conf_union_ignore: bool = True
    student_ignore_conf: float = 0.08

    # JUMLAH SUMBER MINIMUM untuk sebuah kotak menjadi POSITIF.
    # Sumbernya tiga dan saling bebas: teacher open-vocab (pada citra
    # terestorasi), model jangkar (bobot dasar beku, citra terestorasi), dan
    # student sendiri (citra mentah). 1 = perilaku lama.
    #
    # 2 = kotak harus disepakati SETIDAKNYA DUA sumber, dengan KELAS YANG SAMA.
    # Kotak yang hanya dilihat satu sumber turun ke IGNORE -- tetap terlindung
    # dari perlakuan background, tetapi tidak dilatihkan.
    #
    # Ini penangkal kebingungan kelas antar kategori yang mirip. Pada run
    # KITTI, Cyclist runtuh (P 0.747 -> 0.265) karena frasa open-vocab
    # "cyclist" / "person riding a bicycle" dan "pedestrian" / "person walking"
    # saling tertukar di frame gelap. Model jangkar TIDAK membuat kekeliruan
    # yang sama -- ia dilatih pada label KITTI sungguhan -- jadi menuntut
    # kesepakatan menyaring persis kekeliruan itu.
    min_sources_positive: int = 1
    # Kelas mana yang tunduk pada aturan itu. Kosong = SEMUA kelas.
    #
    # Menerapkannya ke semua kelas mengeringkan antrean: frame tanpa positif
    # ditolak gerbang kualitas, pemicu tidak pernah penuh, dan jumlah update
    # anjlok. Terukur pada uji sintetis: 11 update -> 4 update, dan gain
    # ikut anjlok bersamanya.
    #
    # Kekeliruan yang ingin disaring bersifat SPESIFIK: frasa open-vocab
    # "pedestrian" / "person walking", "cyclist" / "person riding a bicycle",
    # dan "person sitting" semuanya cocok dengan seorang manusia, jadi ketiga
    # kelas itu saling tertukar di frame gelap. Kendaraan tidak punya masalah
    # itu. Daftarnya sama dengan `OperationalConfig.vulnerable_classes` --
    # kelompok yang berbagi prior visual "manusia".
    min_sources_classes: tuple[str, ...] = ()


# --------------------------------------------------------------------------- #
# Memori AdaER
# --------------------------------------------------------------------------- #
@dataclass
class AdaERConfig:
    capacity: int = 600
    k_e: int = 6                 # |R_e| example-interfered
    k_t: int = 4                 # |R_t| task-associated
    k_c: int = 6                 # |R_c| class-balanced (BARU)
    store_max_side: int = 640    # kecilkan gambar di memori (hemat RAM)
    exclude_current_in_rt: bool = True
    seed: int = 42
    # Sampel yang dilindungi dari eviction (seed GT / anchor pengetahuan awal).
    protect_seeded: bool = True
    min_labels_to_store: int = 1


# --------------------------------------------------------------------------- #
# Student
# --------------------------------------------------------------------------- #
@dataclass
class StudentConfig:
    weights: str = "runs/base/yolo26n_kitti.pt"
    fallback_weights: str = "yolo26n.pt"
    strict_weights: bool = True   # True = GAGAL keras bila checkpoint hilang
    imgsz: int = 640
    conf: float = 0.25            # ambang deteksi operasional
    eval_conf: float = 0.001      # ambang evaluasi mAP (v1 salah pakai 0.25)
    eval_max_det: int = 300
    device: str = "auto"
    use_ema_for_inference: bool = True


@dataclass
class TrainerConfig:
    # --- optimisasi ---
    # lr. v2.5 memakai 2e-4 sebagai reaksi atas keruntuhan v1 (1e-3 tanpa
    # pengaman apa pun). Setelah KD, replay, dan guard benar-benar bekerja,
    # 2e-4 justru terlalu kecil: run oracle menunjukkan 1629 label Pedestrian
    # SEMPURNA selama 101 update hanya menaikkan skor puncak kelas itu ke
    # 0.0061 (logit ~ -5.1). Untuk terdeteksi secara berarti dibutuhkan sekitar
    # 5 nat lagi; dengan laju sekarang itu perlu ribuan update.
    # "sgd" | "adamw". SGD adalah warisan pelatihan penuh Ultralytics. Untuk
    # penyelarasan lintas-domain (gradien padat, magnitudo kecil, hanya
    # backbone+neck yang bergerak), AdamW jauh lebih cepat konvergen pada
    # anggaran ratusan langkah.
    optimizer: str = "sgd"

    # JADWAL lr. "const" = perilaku lama. "cosine" = meluruh ke `lr_min`
    # sepanjang anggaran update yang diharapkan (`trainer.total_updates`,
    # dipasang protokol eksperimen dari panjang aliran).
    #
    # Ini penangkal langsung PELURUHAN SETELAH PUNCAK. Diukur pada run KITTI
    # `yolo26s`: mAP50 mencapai 0.6459 pada langkah 70 -- 99.7% dari plafon
    # restorasi 0.6476 -- lalu luruh ke 0.5731 selama 792 langkah berikutnya.
    # Penyelarasan domain sudah SELESAI di langkah 70; sisa langkahnya hanya
    # mencocokkan derau pseudo-label. Dengan lr yang meluruh, langkah-langkah
    # akhir menjadi sangat kecil dan model mengendap di dekat puncaknya.
    lr_schedule: str = "const"
    lr: float = 5.0e-4
    lr_min: float = 5.0e-5        # LANTAI lr. v2.5 tidak punya lantai: 24
                                  # rollback -> lr 1.2e-11, sistem membeku.
    # Porsi maksimum batch yang boleh diisi replay. v2.7-awal mengisi SISA
    # batch dengan replay, sehingga Bt=4/R=16 menghasilkan 12:4 -- sinyal kelas
    # baru tenggelam. 0.5 menyeimbangkannya.
    replay_frac: float = 0.5
    momentum: float = 0.9
    weight_decay: float = 0.0
    warmup_updates: int = 20
    grad_clip: float = 10.0
    inner_steps: int = 1
    train_imgsz: int = 640
    batch_cap: int = 16           # batas ukuran batch gabungan (R + B_t)

    # --- APA YANG BOLEH BERGERAK ---
    #
    #   "head" : bekukan `freeze_backbone_layers` layer pertama, latih sisanya
    #            termasuk head. BENAR untuk class-incremental: kelas baru harus
    #            menempuh jarak logit terjauh, jadi head-lah yang harus bergerak.
    #
    #   "stem" : BEKUKAN HEAD DETEKSI, latih backbone + neck + affine BN.
    #            BENAR untuk adaptasi domain fotometrik. Jurangnya ada di
    #            statistik citra tingkat rendah -- tepi, kontras, derau -- bukan
    #            di semantik kelas. Head-nya sudah benar; yang salah adalah
    #            fitur yang masuk ke sana.
    #
    #            Memakai "head" untuk adaptasi domain adalah kebalikan dari yang
    #            dibutuhkan, dan terukur: run --shift 0.6 dengan head terbuka
    #            (head_lr_mult=5) membuat Presisi jatuh 0.6594 -> 0.5284
    #            sementara Recall datar. Person_sitting: P 0.636 -> 0.051.
    #            Head bergerak 5x lebih cepat dari neck sambil menerima label
    #            kelas berderau -> kebingungan kelas disuntikkan langsung.
    #
    #   "all"  : semuanya terbuka.
    adapt_scope: str = "head"

    # --- stabilitas ---
    freeze_bn: bool = True        # kunci STATISTIK running BN saat langkah gradien
    # Parameter AFFINE BN (weight/bias). None = ikut `freeze_bn` (perilaku lama).
    # False = boleh dilatih: untuk pergeseran kovariat fotometrik, affine BN
    # adalah parameter paling murah dan paling tepat sasaran (TENT).
    freeze_bn_affine: bool | None = None
    freeze_backbone_layers: int = 10   # bekukan N layer pertama; 0 = tidak
    # EMA. 0.999 adalah nilai untuk pelatihan puluhan ribu langkah; di sini
    # satu task hanya ~100 update, sehingga tetapan waktunya 10x lebih panjang
    # dari seluruh task dan hanya ~10% pembelajaran sampai ke model yang
    # dievaluasi. 0.98 -> tetapan waktu ~50 update, sepadan dengan ukuran task.
    ema_decay: float = 0.98
    # EMA yang MEMANJANG seiring anggaran terpakai. Model yang dievaluasi
    # adalah EMA, jadi memanjangkan tetapan waktunya di akhir run berarti
    # langkah-langkah terakhir -- yang paling banyak mencocokkan derau --
    # hanya masuk sebagai pecahan kecil. Rem ketiga terhadap peluruhan
    # setelah puncak, dan seperti dua lainnya ia DIJADWALKAN, bukan dipilih
    # dengan melihat mAP berlabel. None = tetap `ema_decay`.
    ema_decay_final: float | None = None
    ema_warmup: int = 20               # dihitung PER TASK (bukan kumulatif)
    # Perbesar lr khusus cabang klasifikasi head. Kelas baru harus menempuh
    # jarak logit terjauh (-9 -> ~0), sementara neck hanya perlu penyesuaian
    # kecil; satu lr untuk keduanya memaksa kompromi yang merugikan keduanya.
    head_lr_mult: float = 5.0

    # --- anti-forgetting ---
    # JANGKAR DISTILASI. v2.8 me-refresh snapshot dari EMA di setiap batas
    # segmen (`on_task_boundary`). Pada deploy_sim, `--checkpoints 6` memanggil
    # begin_task() enam kali, jadi jangkar anti-forgetting ikut melorot
    # bersama model yang sedang rusak: setelah segmen 1 ia mendistilasi model
    # yang sudah lebih buruk ke dirinya sendiri. Tidak ada gaya yang menarik
    # balik ke bobot dasar, dan kurvanya turun monoton.
    #
    #   "base" -- snapshot DIPAKU ke bobot dasar selamanya (benar untuk
    #             adaptasi domain: himpunan kelas tidak berubah).
    #   "task" -- perilaku v2.8 (benar untuk class-incremental, di mana
    #             pengetahuan task sebelumnya memang perlu dijangkarkan).
    kd_anchor_mode: str = "base"

    # =================================================================== #
    # KD LINTAS-DOMAIN -- ini yang mengubah L_KD dari REM menjadi MESIN.
    # =================================================================== #
    # False (LwF klasik): snapshot menerima citra yang SAMA dengan student.
    #   L_KD lalu berbunyi "student, tetaplah memprediksi seperti model dasar
    #   pada citra gelap ini" -- yaitu TETAPLAH BURUK. Sukunya murni rem;
    #   gradiennya nol saat student = snapshot dan selalu menarik balik ke
    #   perilaku terdegradasi. Inilah kenapa run sebelumnya hanya bisa turun:
    #   satu-satunya sumber sinyal BELAJAR adalah ~5 kotak pseudo-label per
    #   frame yang berderau, sementara suku terpadat justru menahan.
    #
    # True (lintas-domain): snapshot menerima citra TERESTORASI, student
    #   menerima citra MENTAH. L_KD berbunyi "pada frame gelap ini, prediksilah
    #   apa yang model dasar prediksi ketika ia melihat versi yang sudah
    #   dinormalkan". Itu tujuan penyelarasan domain, dan sifatnya:
    #     * PADAT   -- ribuan anchor per citra, bukan 5 kotak
    #     * TANPA LABEL -- tidak ada kelas diskret yang bisa salah
    #     * TANPA DERAU LABEL -- targetnya keluaran lunak model dasar sendiri
    #     * BEBAS masalah "objek terlewat = background"
    #   Langit-langitnya adalah kinerja model dasar pada citra terestorasi.
    kd_cross_domain: bool = False
    kd_weight: float = 1.0        # bobot distilasi dari snapshot lama (LwF)

    # BOBOT L_det (loss deteksi atas pseudo-label). Ini satu-satunya suku yang
    # membawa DERAU LABEL. `det_weight_final` membuatnya meluruh linear
    # sepanjang anggaran update: di awal, kotak pseudo-label memberi sinyal
    # lokalisasi yang tidak dimiliki L_KD; di akhir, yang tersisa hanya
    # derautnya. Nilai akhir 0.0 berarti langkah-langkah terakhir murni
    # penyelarasan lintas-domain -- bebas label, bebas derau kelas.
    #
    # Inilah penyebab langsung runtuhnya Cyclist (AP 0.4644 -> 0.1756,
    # P 0.747 -> 0.265) pada run KITTI: prompt open-vocab "cyclist" dan
    # "pedestrian" saling tertukar di frame gelap, dan 862 langkah cukup untuk
    # memahat kekeliruan itu ke dalam fitur.
    det_weight: float = 1.0
    det_weight_final: float | None = None   # None = tidak meluruh
    kd_conf: float = 0.25         # hanya distilasi di anchor yang lama yakin
    kd_ignore_gain: float = 3.0   # penguatan KD di dalam region IGNORE
    kd_strict: bool = True        # True = GAGAL KERAS bila L_KD tak bisa
                                  # dihitung. v2.5 melapor 'unavailable' lalu
                                  # jalan terus dengan L_KD = 0 selama 238
                                  # update tanpa ada yang menyadarinya.
    l2sp_weight: float = 0.0      # regularisasi ||theta - theta_base||^2

    # --- C-CMR ---
    virtual_lr: float = 1.0e-3
    interference_candidates: int = 24   # 48 -> ~100 forward pass per update
    use_interference: bool = True       # False = recall tanpa virtual update
    # BATAS UKURAN BATCH VIRTUAL-UPDATE C-CMR.
    #
    # Ini penyebab CUDA OOM pada mode deployment. `_interference()` menerima
    # SELURUH B_t -- pada `--trigger-frames 100` itu 100 gambar -- lalu
    # menjalankan satu forward+backward penuh atas semuanya sekaligus. Masukan
    # saja sudah 100x3x640x640x4 B = 491 MB, dan aktivasi backward-nya belasan
    # GB. Semua jalur lain sudah dibatasi `batch_cap`; hanya jalur ini yang
    # tidak, sehingga kebutuhan memorinya tumbuh linear terhadap
    # `--trigger-frames` dan tidak terlihat sampai ambangnya dinaikkan.
    #
    # Skor interferensi adalah PERKIRAAN arah gradien B_t; sampel wakil
    # berukuran batch_cap sudah cukup untuk itu.
    ccmr_bt_cap: int = 8
    # Bila satu batch tetap OOM, batch_cap diturunkan otomatis (separuh) dan
    # dilaporkan, bukan membuat run mati di menit ke-20.
    oom_autoshrink: bool = True
    min_batch_cap: int = 2
    # Sampel ACAK tambahan di kolam replay mini-epoch. 0 = MURNI AdaER
    # (R_e+R_t+R_c saja). Naikkan hanya untuk ablasi 'C-CMR vs acak'.
    replay_pool_random: int = 0
    eval_chunk: int = 8

    # --- rollback guard ---
    # Guard adalah JARING PENGAMAN DIVERGENSI, bukan pengendali laju belajar.
    # Nilai v2.5 (toleransi 0.15, tanpa masa tenggang, tanpa lantai lr)
    # membuatnya melarang pemerolehan kelas baru; lihat incremental_trainer.py.
    guard_enabled: bool = True
    guard_size: int = 24          # ukuran sanity-set dari buffer (dibekukan)
    guard_tolerance: float = 0.35 # toleransi kenaikan loss relatif
    guard_patience: int = 2
    guard_lr_decay: float = 0.5
    # MASA TENGGANG. Nilai 20 adalah cacat langsung pada run deployment: 48
    # update dibagi 6 segmen = 8 update per segmen, jadi guard berada dalam
    # masa tenggang SEPANJANG RUN dan tidak pernah sekali pun rollback.
    # Sekarang 0 secara default, dan `guard_grace_frac` memberi masa tenggang
    # PROPORSIONAL terhadap anggaran update per segmen (bila diketahui).
    guard_grace_updates: int = 0
    guard_grace_frac: float = 0.25
    # Pada mode "base" (adaptasi domain), `_guard_best` dan `_last_good_state`
    # TIDAK di-reset di batas segmen: yang dijaga adalah kualitas global, bukan
    # kualitas relatif terhadap awal segmen ini.
    guard_reset_on_task: bool = False

    # --- adaptasi statistik BatchNorm (bebas gradien) ---
    # Untuk pergeseran kovariat fotometrik, memperbarui running mean/var BN
    # pada aliran sasaran memulihkan sebagian besar jurang TANPA satu pun
    # langkah gradien (AdaBN). Ia dijalankan sebagai aksi Configuration ketika
    # Cognition menyimpulkan konteks berubah, dan dilaporkan terpisah supaya
    # kontribusinya bisa dipisahkan dari kontribusi self-training.
    bn_adapt_enabled: bool = True
    bn_adapt_momentum: float = 0.05
    bn_adapt_max_images: int = 64
    bn_adapt_batch: int = 8


@dataclass
class OperationalConfig:
    vulnerable_classes: list[str] = field(
        default_factory=lambda: ["Pedestrian", "Person_sitting", "Cyclist"])
    warn_height_frac: float = 0.35
    danger_height_frac: float = 0.55
    ego_x_band: tuple[float, float] = (0.30, 0.70)
    speak: bool = False


@dataclass
class SACPSConfig:
    warmup_frames: int = 32
    update_interval: int = 12
    min_pseudo_labels: int = 8
    min_frames_in_batch: int = 4
    max_pending_frames: int = 32   # BUG v1: pending tumbuh tanpa batas
    match_iou: float = 0.5

    # --- Pemicu berbasis JUMLAH GAMBAR TERKUMPUL (mode "deployment") ---
    # 0 = mati (pakai update_interval + drift seperti biasa).
    # > 0 = student dilatih setiap N gambar berlabel-semu terkumpul, meniru
    # sistem nyata yang menyimpan hasil deteksi lalu melatih ulang secara
    # batch. Bila diaktifkan, `max_pending_frames` OTOMATIS dinaikkan minimal
    # sebesar N -- kalau tidak, deque akan membuang frame paling awal sebelum
    # ambangnya tercapai dan pemicunya tidak akan pernah menyala.
    update_on_pending_frames: int = 0
    # Berapa kali seluruh gambar terkumpul dilewati saat pemicu menyala.
    passes_per_trigger: int = 1
    # Pemicu DINI berbasis konteks (kontribusi Cognition SACPS).
    # 0.0 = mati -> murni "latih tiap N gambar", persis seperti dispesifikasikan.
    # >0 = bila Page-Hinkley mendeteksi drift DAN gambar terkumpul sudah
    # mencapai fraksi ini dari ambang, pelatihan dipicu lebih awal. Inilah
    # perbedaan "aksi sebab-akibat" (hitung sampai 100) dengan "aksi berdasarkan
    # pengetahuan dari analisis konteks" (lingkungan berubah, jangan tunggu
    # penuh). Biarkan 0.0 untuk baris utama tabel, nyalakan untuk baris ablasi
    # yang menunjukkan nilai tambah Cognition.
    drift_early_fraction: float = 0.0

    # --- KONTEKS FOTOMETRIK (Monitoring -> Cognition -> Configuration) ---
    #
    # Pada aliran yang tergeser sejak frame pertama, Page-Hinkley TIDAK akan
    # menyala: tidak ada titik-ubah, karena EWMA baseline langsung terbentuk di
    # atas frame gelap. Menggantungkan restorasi pada `drift` berarti ia tidak
    # pernah menyala. Karena itu Cognition juga menilai konteks secara ABSOLUT
    # dari statistik fotometrik -- inilah "aksi berdasarkan pengetahuan dari
    # hasil analisis konteks", bukan reaksi atas titik-ubah.
    context_enabled: bool = True
    ctx_luma_lo: float = 0.30         # rerata luminans di bawah ini = gelap
    ctx_luma_hi: float = 0.68         # di atas ini = silau / over-exposed
    ctx_contrast_lo: float = 0.110    # kontras RMS di bawah ini = kontras rendah
    ctx_noise_hi: float = 0.030       # sigma derau di atas ini = berderau
    ctx_hysteresis: int = 8           # frame berturut sebelum konteks berpindah
    # Jalankan adaptasi statistik BN sekali saat konteks berpindah ke abnormal.
    bn_adapt_on_context: bool = True

    ph_delta: float = 0.005
    ph_lambda: float = 0.50

    w_disagreement: float = 1.0
    w_conf_drop: float = 0.5
    w_rate_change: float = 0.3
    ewma_alpha: float = 0.1

    drift_inner_steps: int = 2
    # DEFAULT DIUBAH KE False di v2.6.
    # `Configuration.apply` menerjemahkan flag ini menjadi `teacher.tta.reset()`
    # -- yakni MENGEMBALIKAN bobot teacher ke keadaan awal. Itu aksi STABILITAS,
    # bukan adaptasi. Pada run class-incremental Anda, drift memicu hampir
    # setiap update di task 2, sehingga TTA teacher di-reset terus-menerus dan
    # menjadi no-op yang tetap membayar satu forward+backward per frame.
    adapt_teacher_on_drift: bool = False
    # PENTING: v1 menaikkan task_id setiap drift sehingga task_id meledak
    # (5, 11, 16) dan R_t AdaER bekerja di atas ID semu. Sekarang task_id HANYA
    # berubah lewat begin_task() dari protokol eksperimen.
    new_task_on_drift: bool = False
    log_path: str = "runs/sacps/run_log.jsonl"


# --------------------------------------------------------------------------- #
@dataclass
class SystemConfig:
    stream: StreamConfig = field(default_factory=StreamConfig)
    dataset: DatasetConfig = field(default_factory=DatasetConfig)
    vlod: VLODConfig = field(default_factory=VLODConfig)
    tta: VLODTTAConfig = field(default_factory=VLODTTAConfig)
    filter: PseudoLabelFilterConfig = field(default_factory=PseudoLabelFilterConfig)
    fusion: FusionConfig = field(default_factory=FusionConfig)
    restore: RestoreConfig = field(default_factory=RestoreConfig)
    adaer: AdaERConfig = field(default_factory=AdaERConfig)
    student: StudentConfig = field(default_factory=StudentConfig)
    trainer: TrainerConfig = field(default_factory=TrainerConfig)
    operational: OperationalConfig = field(default_factory=OperationalConfig)
    sacps: SACPSConfig = field(default_factory=SACPSConfig)

    student_classes: list[str] = field(default_factory=lambda: list(STUDENT_CLASSES))
    pseudo_label_out: str = "runs/pseudo_labels"

    def prompt_tables(self):
        return build_prompt_tables(self.student_classes)


def default_config() -> SystemConfig:
    cfg = SystemConfig()
    prompts, _ = cfg.prompt_tables()
    cfg.vlod.prompts = prompts
    return cfg


def domain_adaptation_profile(cfg: SystemConfig) -> SystemConfig:
    """Setelan untuk ADAPTASI DOMAIN (himpunan kelas TETAP).

    Default repo dirancang untuk skenario CLASS-INCREMENTAL: head dibuka lebar,
    lr head 5x, ambang pseudo-label diturunkan adaptif supaya kelas langka tidak
    kelaparan label. Semuanya benar di sana -- dan semuanya salah arah di sini.
    Pada adaptasi domain tidak ada kelas baru yang harus diperoleh; yang rusak
    adalah fitur tingkat rendah. Membuka head lebar-lebar sambil memberinya
    label kelas berderau hanya menyuntikkan kebingungan kelas.

    Diukur pada run `--shift 0.6` dengan profil class-IL:

        P 0.6594 -> 0.5284 (-0.131)   R 0.3155 -> 0.3178 (datar)
        Car AP +0.0678 (label andal)  Person_sitting P 0.636 -> 0.051

    Presisi runtuh sementara recall diam: model memuntahkan lebih banyak kotak
    salah, bukan menemukan lebih banyak objek. Itu tanda label kelas berderau
    yang masuk ke head, bukan tanda fitur yang membaik.

    Empat perubahan, masing-masing dengan alasannya:
    """
    # 1. Bekukan head. Jurangnya di fitur, bukan di semantik.
    cfg.trainer.adapt_scope = "stem"
    cfg.trainer.head_lr_mult = 1.0
    cfg.trainer.freeze_backbone_layers = 0
    # 2. Affine BN boleh dilatih -- parameter paling tepat sasaran untuk
    #    pergeseran kovariat fotometrik. Statistik running tetap dikunci saat
    #    langkah gradien (itu tugas adapt_bn, bukan batch mikro).
    cfg.trainer.freeze_bn_affine = False
    # 3. JANGAN melatih diri sendiri. Kotak yang HANYA berasal dari student
    #    menjadi IGNORE, bukan POSITIF: ia tetap terlindung dari perlakuan
    #    background, tetapi tidak lagi memperkuat tebakan student sendiri.
    #    Inilah confirmation bias dalam bentuknya yang paling murni.
    cfg.fusion.student_only_as_ignore = True
    cfg.fusion.anchor_conf = 0.45
    # 4. Matikan ambang adaptif. Ia MENURUNKAN ambang untuk kelas langka --
    #    obat yang benar untuk pemerolehan kelas, racun untuk adaptasi domain:
    #    Person_sitting mendapat ambang 0.25 dan menerima label sampah.
    cfg.filter.adaptive_thresh = False
    cfg.filter.pos_thresh = 0.45

    # 5. YANG PALING MENENTUKAN: L_KD lintas-domain.
    #    Snapshot melihat citra TERESTORASI, student melihat citra MENTAH.
    #    Suku yang tadinya rem ("tetaplah seperti dirimu di kegelapan")
    #    menjadi mesin ("jadilah seperti dirimu di terang"). Padat, tanpa
    #    label, tanpa derau kelas.
    cfg.trainer.kd_cross_domain = True
    cfg.trainer.kd_weight = 3.0      # ini sekarang sinyal belajar UTAMA
    cfg.trainer.kd_conf = 0.15       # lebih banyak anchor ikut -> gradien padat
    cfg.trainer.kd_strict = True
    #    Gradien penyelarasan padat tetapi kecil; AdamW mencapai konvergensi
    #    yang berarti dalam ratusan langkah, SGD butuh puluhan ribu.
    cfg.trainer.optimizer = "adamw"
    cfg.trainer.lr = 1.0e-4
    cfg.trainer.lr_min = 1.0e-6
    cfg.trainer.warmup_updates = 5

    # 6. HENTIKAN PELURUHAN SETELAH PUNCAK.
    #    Run KITTI yolo26s: mAP50 0.5890 -> 0.6459 pada langkah 70 (99.7% dari
    #    plafon restorasi 0.6476), lalu luruh ke 0.5731 pada langkah 862.
    #    Penyelarasan sudah selesai jauh sebelum aliran habis; 792 langkah
    #    sisanya hanya memahat derau pseudo-label ke dalam fitur.
    #
    #    Tiga pengereman, semuanya dijadwalkan -- bukan dipilih dengan melihat
    #    mAP berlabel, yang berarti mengintip set uji:
    cfg.trainer.lr_schedule = "cosine"    # lr -> lr_min sepanjang anggaran
    cfg.trainer.det_weight = 1.0
    cfg.trainer.det_weight_final = 0.0    # akhir run = KD murni, bebas derau
    cfg.fusion.min_sources_positive = 2   # positif butuh 2 sumber sepakat
    #    ...tetapi HANYA untuk kelompok yang berbagi prior visual "manusia".
    #    Menerapkannya ke semua kelas mengeringkan antrean pelatihan.
    cfg.fusion.min_sources_classes = tuple(cfg.operational.vulnerable_classes)
    cfg.trainer.ema_decay_final = 0.999   # EMA memanjang -> ujung run teredam
    return cfg
