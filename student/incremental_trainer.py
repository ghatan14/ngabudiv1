"""Mesin belajar-mandiri student.

Satu `step()` = satu pemicuan "Update Student" dari SACPS. Urutannya:

    1. Susun B_t dari pseudo-label yang lolos gerbang kualitas.
    2. Hitung skor interferensi C-CMR lewat virtual update.
    3. Recall R = R_e + R_t + R_c dari memori AdaER.
    4. Update nyata pada (R + B_t) dengan:
         L = L_det(pseudo-label)  +  kd_weight * L_KD(snapshot lama)
                                  +  l2sp_weight * ||theta - theta_base||^2
    5. Perbarui EMA; jalankan rollback guard.
    6. E-BRS: masukkan B_t ke memori.

=============================================================================
PERBAIKAN v2.6 -- ROLLBACK GUARD YANG TIDAK MEMBUNUH PEMBELAJARAN
=============================================================================

Guard versi sebelumnya adalah penyebab langsung hasil "Gain vs baseline
negatif, kelas baru 0.0000" pada run class-incremental. Tiga cacat, semuanya
sudah direproduksi:

  (1) lr TIDAK PERNAH DIPULIHKAN. `self._lr *= 0.5` di setiap rollback dan
      `on_task_boundary()` tidak me-reset-nya. Log Anda mencatat 24 rollback di
      task 1 -> lr = 2e-4 * 0.5^24 = 1.2e-11, lalu 30 rollback lagi di task 2
      -> 1.1e-20. Setelah itu update tidak mengubah bobot sama sekali. Itulah
      sebabnya mAP task 0 tercatat 0.5501 SETELAH TASK 1 DAN SETELAH TASK 2 --
      identik sampai empat desimal.

  (2) SANITY-SET BERISI KELAS LAMA SAJA. `class_diverse_subset` mengurutkan
      dengan kunci (-seeded, ...) sementara ada 64 sampel GT seed dari task 0,
      jadi himpunan uji praktis selalu frame Car/Van. Kriteria guard menjadi
      "jangan biarkan loss Car/Van naik >15%". Mempelajari Truck, Tram, atau
      Pedestrian PASTI menaikkannya. Guard, sebagaimana ditulis, secara
      matematis melarang pemerolehan kelas baru.

  (3) SANITY-SET BERUBAH-UBAH. Ia diambil ulang dari buffer setiap update,
      sedangkan buffer berubah setiap update (E-BRS). `cur` dan `_guard_best`
      karena itu diukur pada sampel yang berbeda -- yang dibandingkan bukan
      "model membaik/memburuk" melainkan "sampel ini lebih sulit/mudah".

Perbaikannya:
  * Sanity-set DIBEKUKAN di batas task (`self._sanity`) sehingga perbandingan
    sah, dan disusun dari sampel kelas LAMA maupun BARU bila tersedia.
  * `lr` dipulihkan ke `cfg.lr` di setiap batas task dan tidak boleh jatuh di
    bawah `cfg.lr_min`.
  * MASA TENGGANG (`guard_grace_updates`): di awal setiap task, kenaikan loss
    pada kelas lama adalah harga wajar untuk mempelajari kelas baru, jadi
    rollback dinonaktifkan sementara.
  * Toleransi dilonggarkan; guard kembali menjadi jaring pengaman untuk
    divergensi, bukan pengendali laju belajar.

Pengaman lain yang dipertahankan dari v2:
  * FREEZE BN untuk batch mikro online; FREEZE backbone.
  * Loss dinormalisasi + grad clip + warmup.
  * EMA -> bobot yang di-deploy tidak pernah bobot mentah pasca-update.
  * SNAPSHOT distilasi hanya di-refresh di batas task.
"""

from __future__ import annotations

import copy
import random

import numpy as np
import torch
import torch.nn as nn

from config.config_base import AdaERConfig, TrainerConfig
from core.types import PseudoLabelSet
from student.adaer import AdaERBuffer, MemorySample
from student.distill import distillation_loss, l2sp_penalty
from student.yolo26_student import _disable_fusion


def _is_oom(e: BaseException) -> bool:
    """True bila `e` adalah kehabisan memori GPU.

    Diperiksa lewat pesan, bukan hanya kelas: nama kelasnya berpindah antar
    versi torch (`torch.cuda.OutOfMemoryError` -> `torch.OutOfMemoryError`),
    dan beberapa jalur cuDNN/cuBLAS melempar RuntimeError biasa.
    """
    cls = getattr(torch, "OutOfMemoryError", None) or ()
    if cls and isinstance(e, cls):
        return True
    return isinstance(e, RuntimeError) and (
        "out of memory" in str(e).lower() or "cuda_error_out_of_memory" in str(e).lower())


def _free_cuda() -> None:
    """Kembalikan blok yang sudah tidak dirujuk ke allocator.

    Dipanggil di batas fase (setelah C-CMR, setelah OOM). Bukan obat kebocoran
    -- ia hanya melawan fragmentasi antara fase dengan pola alokasi yang sangat
    berbeda (batch besar sesaat vs banyak batch kecil)."""
    try:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def cuda_mem_report(tag: str = "") -> str:
    try:
        if not torch.cuda.is_available():
            return "cuda: tidak tersedia"
        free, total = torch.cuda.mem_get_info()
        used = (total - free) / 2 ** 30
        return (f"[vram{(' ' + tag) if tag else ''}] terpakai {used:.2f} GiB / "
                f"{total / 2 ** 30:.2f} GiB  "
                f"(proses ini: {torch.cuda.memory_allocated() / 2 ** 30:.2f} GiB "
                f"dialokasikan, {torch.cuda.memory_reserved() / 2 ** 30:.2f} GiB "
                f"dicadangkan)")
    except Exception as e:
        return f"cuda: {type(e).__name__}"


@torch.no_grad()
def _safe_copy_state(module, state: dict) -> int:
    """Salin tensor yang cocok saja -- topologi bisa berbeda bila ada fusi."""
    own = module.state_dict()
    n = 0
    for k, v in own.items():
        src = state.get(k)
        if src is None or src.shape != v.shape:
            continue
        v.copy_(src.to(v.device))
        n += 1
    return n


class IncrementalTrainer:
    def __init__(self, student, buffer: AdaERBuffer, cfg: TrainerConfig,
                 adaer_cfg: AdaERConfig, device: str):
        self.student = student
        self.buffer = buffer
        self.cfg = cfg
        self.adaer_cfg = adaer_cfg
        self.device = device
        self.rng = random.Random(adaer_cfg.seed)

        self._n_updates = 0
        self._updates_in_task = 0
        self._steps_in_task = 0
        self._lr = cfg.lr
        self._guard_best: float | None = None
        self._guard_bad = 0
        self._last_good_state: dict | None = None
        self._sanity: list[MemorySample] = []
        self._kd_mode: str | None = None
        self._kd_reported = False
        self._ccmr_oom = 0
        self._oom_shrinks = 0
        self._kd_restore = None       # fungsi citra->citra untuk masukan snapshot
        self._track_delta = True      # catat |Δθ| tiap langkah (murah)
        self._probe: list = []        # citra aliran beku untuk pemantauan
        self._probe_ref: float | None = None
        self._det_w = float(getattr(cfg, "det_weight", 1.0))
        self._ema_now = float(cfg.ema_decay)
        self.total_updates = 0        # anggaran update; dipasang protokol
        self.updates_per_segment = 0
        self.show_progress = True     # bilah progres per langkah gradien

        self._apply_freezing()
        self._optim = self._build_optimizer()

        # Snapshot pengetahuan lama (sumber distilasi) + jangkar L2-SP.
        #
        # v2.9: pada mode "base" snapshot ini DIPAKU ke bobot dasar untuk
        # seluruh run. Pada v2.8 ia di-refresh dari EMA di setiap batas segmen,
        # sehingga jangkar anti-forgetting ikut melorot bersama model yang
        # sedang rusak -- setelah segmen pertama, L_KD hanya mendistilasi model
        # buruk ke dirinya sendiri dan tidak ada gaya yang menarik balik.
        self.snapshot = copy.deepcopy(self.student.model).eval()
        _disable_fusion(self.snapshot)
        for p in self.snapshot.parameters():
            p.requires_grad_(False)
        self._kd_anchor_mode = str(getattr(cfg, "kd_anchor_mode", "base"))
        print(f"[trainer] jangkar distilasi: mode={self._kd_anchor_mode}"
              + ("  (dipaku ke bobot dasar sepanjang run)"
                 if self._kd_anchor_mode == "base" else
                 "  (di-refresh tiap batas task)"))
        self._base_state = ({k: v.detach().clone().cpu()
                             for k, v in self.student.model.state_dict().items()}
                            if cfg.l2sp_weight > 0 else {})

        # Gagal cepat: hitung satu loss sintetis sekarang.
        try:
            probe = self.student.smoke_test_loss(self.device)
            print(f"[trainer] uji-asap loss: ok={probe['ok']} "
                  f"nilai={probe['loss']:.4f}")
            if not probe["ok"]:
                print("[trainer] PERINGATAN: loss tidak finit pada batch "
                      "sintetis; pelatihan kemungkinan akan divergen.")
        except Exception as e:
            raise RuntimeError(
                f"[trainer] uji-asap loss GAGAL: {type(e).__name__}: {e}\n"
                f"Loss deteksi tidak dapat dihitung, jadi student tidak akan "
                f"pernah belajar. Perbaiki ini sebelum menjalankan simulasi."
            ) from e

        self._probe_kd()

    # ------------------------------------------------------------------ #
    def _probe_kd(self):
        """Uji-asap distilasi: pastikan L_KD hidup SEBELUM ribuan frame diproses.

        Di v2.5 KD diam-diam melapor `unavailable` di setiap update sehingga
        anti-forgetting tidak pernah berjalan, dan itu baru terlihat sebagai
        satu baris log yang mudah terlewat. Sekarang kegagalan terjadi keras.
        """
        if self.cfg.kd_weight <= 0:
            print("[trainer] distilasi: DIMATIKAN lewat konfigurasi (kd_weight=0)")
            return
        import types as _types

        from core.types import Detection
        sample = _types.SimpleNamespace(
            image=np.full((375, 1242, 3), 114, np.uint8),
            labels=[Detection(np.array([400., 150., 560., 260.], np.float32),
                              0.9, 0, self.student.class_names[0])],
            ignore=[Detection(np.array([700., 160., 860., 300.], np.float32),
                              0.3, 0, self.student.class_names[0])])
        was_training = self.student.model.training
        try:
            batch = self.student.build_batch([sample], self.device,
                                             self.cfg.train_imgsz)
            self.student.model.train()
            self._set_bn_eval()      # jangan cemari statistik BN demi satu probe
            with torch.no_grad():
                preds = self.student.model(batch["img"])
                preds_old = self.snapshot(batch["img"])
            rep: dict = {}
            distillation_loss(preds, preds_old, model_for_meta=self.student.model,
                              conf_thresh=self.cfg.kd_conf,
                              ignore_boxes=batch["ignore_boxes"],
                              imgsz=batch["imgsz"],
                              ignore_gain=self.cfg.kd_ignore_gain, report=rep)
        finally:
            self.student.model.zero_grad(set_to_none=True)
            if not was_training:
                self.student.model.eval()

        self._kd_mode = rep.get("kd_mode")
        print(f"[trainer] uji-asap distilasi: mode={self._kd_mode} "
              f"cabang={rep.get('kd_branches_new')} level={rep.get('kd_levels')}")
        if self._kd_mode == "unavailable":
            msg = ("[trainer] L_KD tidak dapat dihitung untuk head ini "
                   f"(cabang student={rep.get('kd_branches_new')}, "
                   f"snapshot={rep.get('kd_branches_old')}, nc={rep.get('kd_nc')}). "
                   "Anti-forgetting via distilasi TIDAK akan berjalan.")
            if self.cfg.kd_strict:
                raise RuntimeError(msg + " Set trainer.kd_strict=False untuk "
                                         "tetap lanjut tanpa distilasi.")
            print(msg)

    # ------------------------------------------------------------------ #
    # Pembekuan parameter
    # ------------------------------------------------------------------ #
    def _apply_freezing(self):
        model = self.student.model
        for p in model.parameters():
            p.requires_grad_(True)

        scope = str(getattr(self.cfg, "adapt_scope", "head"))

        if scope == "stem":
            # ADAPTASI DOMAIN: bekukan HEAD, latih backbone + neck.
            # Jurang fotometrik ada di fitur tingkat rendah; head-nya sudah
            # benar. Membiarkannya bergerak sambil menerima label kelas
            # berderau adalah cara tercepat merusak presisi.
            try:
                head = model.model[-1]
                for p in head.parameters():
                    p.requires_grad_(False)
            except Exception:
                print("[trainer] PERINGATAN: head tidak dapat dibekukan; "
                      "adapt_scope='stem' tidak berlaku penuh.")
        elif scope == "head":
            n_freeze = self.cfg.freeze_backbone_layers
            if n_freeze > 0 and hasattr(model, "model"):
                for i, layer in enumerate(model.model):
                    if i >= n_freeze:
                        break
                    for p in layer.parameters():
                        p.requires_grad_(False)
        # scope == "all": tidak ada yang dibekukan

        # Parameter AFFINE BatchNorm. `freeze_bn` mengunci STATISTIK running
        # (lihat _set_bn_eval); ini mengunci bobotnya. Dipisah karena untuk
        # pergeseran kovariat, affine BN justru parameter yang paling ingin
        # digerakkan sementara statistiknya tetap tidak boleh dicemari batch
        # mikro.
        fba = getattr(self.cfg, "freeze_bn_affine", None)
        if fba is None:
            fba = self.cfg.freeze_bn
        if fba:
            for m in model.modules():
                if isinstance(m, nn.BatchNorm2d):
                    for p in m.parameters(recurse=False):
                        p.requires_grad_(False)

        n_tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
        n_all = sum(p.numel() for p in model.parameters())
        print(f"[trainer] lingkup adaptasi='{scope}'  "
              f"parameter dilatih {n_tr / 1e6:.2f}M / {n_all / 1e6:.2f}M "
              f"({100 * n_tr / max(1, n_all):.1f}%)  "
              f"affine-BN={'beku' if fba else 'dilatih'}")

    def _set_bn_eval(self):
        """Kunci statistik running BN meski model dalam train mode."""
        if not self.cfg.freeze_bn:
            return
        for m in self.student.model.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.eval()

    def _head_cls_param_ids(self) -> set[int]:
        """Parameter cabang klasifikasi head (cv3 / one2one_cv3)."""
        try:
            head = self.student.model.model[-1]
        except Exception:
            return set()
        ids = set()
        for br in ("cv3", "one2one_cv3"):
            m = getattr(head, br, None)
            if m is None:
                continue
            for p in m.parameters():
                ids.add(id(p))
        return ids

    # ------------------------------------------------------------------ #
    # KD lintas-domain + pemantauan
    # ------------------------------------------------------------------ #
    def set_kd_restore(self, fn) -> None:
        """Pasang transformasi citra->citra untuk masukan snapshot KD.

        Dengan ini terpasang dan `cfg.kd_cross_domain=True`, snapshot menerima
        versi TERESTORASI dari frame yang sama dan L_KD berhenti menjadi rem:
        ia menjadi target penyelarasan domain yang padat dan bebas label.
        """
        self._kd_restore = fn
        mode = "lintas-domain" if self._kd_teacher_fn() else "LwF (masukan sama)"
        print(f"[trainer] mode L_KD: {mode}  bobot={self.cfg.kd_weight} "
              f"conf={self.cfg.kd_conf}")

    def _kd_teacher_fn(self):
        if not getattr(self.cfg, "kd_cross_domain", False):
            return None
        if self.cfg.kd_weight <= 0 or self._kd_restore is None:
            return None
        return self._kd_restore

    def set_probe(self, images, max_n: int = 8) -> int:
        """Bekukan sejumlah frame ALIRAN sebagai himpunan pantau.

        Dipakai untuk satu angka yang menjawab "apakah student benar-benar
        belajar?" TANPA menyentuh label apa pun: L_align pada himpunan tetap
        ini. Ia turun bila student makin mendekati perilaku model dasar pada
        citra terestorasi -- yaitu persis tujuan optimasinya. Memakai mAP
        berlabel untuk memantau akan berarti memilih titik henti dengan
        mengintip set uji.
        """
        self._probe = [np.ascontiguousarray(im) for im in list(images)[:max_n]]
        self._probe_ref = None
        return len(self._probe)

    @torch.no_grad()
    def probe(self) -> dict:
        """L_align pada himpunan pantau. Turun = student makin selaras."""
        if not self._probe:
            return {}
        fn = self._kd_teacher_fn()
        import types as _types

        samples = [_types.SimpleNamespace(image=im, labels=[], ignore=[])
                   for im in self._probe]
        was_training = self.student.model.training
        self.student.model.train()          # head YOLO26 -> dict keluaran mentah
        self._set_bn_eval()
        try:
            batch = self.student.build_batch(samples, self.device,
                                             self.cfg.train_imgsz, teacher_fn=fn)
            imgs = batch["img"]
            imgs_kd = batch.get("img_teacher")
            if imgs_kd is None:
                imgs_kd = imgs
            preds = self.student.model(imgs)
            preds_old = self.snapshot(imgs_kd)
            rep: dict = {}
            val = float(distillation_loss(
                preds, preds_old, model_for_meta=self.student.model,
                conf_thresh=self.cfg.kd_conf, ignore_boxes=None,
                imgsz=self.cfg.train_imgsz, ignore_gain=1.0, report=rep))
        except Exception as e:
            return {"error": f"{type(e).__name__}: {e}"}
        finally:
            self.student.model.train(was_training)
            self.student.model.zero_grad(set_to_none=True)

        if self._probe_ref is None:
            self._probe_ref = val
        rel = 100.0 * (self._probe_ref - val) / max(self._probe_ref, 1e-9)
        return {"L_align": round(val, 5), "awal": round(self._probe_ref, 5),
                "turun%": round(rel, 2), "n": len(self._probe)}

    # ------------------------------------------------------------------ #
    def _build_optimizer(self):
        params = [p for p in self.student.model.parameters() if p.requires_grad]
        if not params:
            # Jaring pengaman: sesuatu di luar trainer mematikan requires_grad
            # (predictor Ultralytics melakukannya pada model yang dipakainya).
            # Pasang ulang pembekuan lalu coba sekali lagi sebelum menyerah.
            self._apply_freezing()
            params = [p for p in self.student.model.parameters() if p.requires_grad]
            if params:
                print("[trainer] requires_grad dipulihkan "
                      f"({len(params)} parameter); pembekuan dipasang ulang.")
        if not params:
            raise RuntimeError(
                "Tidak ada parameter trainable. Penyebab lazim: (a) "
                "freeze_backbone_layers >= jumlah layer, (b) freeze_bn "
                "mematikan seluruh parameter, atau (c) inferensi dijalankan "
                "pada MODEL LATIH lewat predictor Ultralytics, yang memanggil "
                "requires_grad_(False) pada seluruh model.")
        mult = max(1.0, float(getattr(self.cfg, "head_lr_mult", 1.0)))
        groups = [{"params": params, "lr": self._lr, "lr_mult": 1.0}]
        if mult > 1.0:
            hid = self._head_cls_param_ids()
            head_p = [p for p in params if id(p) in hid]
            rest_p = [p for p in params if id(p) not in hid]
            if head_p:
                groups = [{"params": rest_p, "lr": self._lr, "lr_mult": 1.0},
                          {"params": head_p, "lr": self._lr * mult,
                           "lr_mult": mult}]

        name = str(getattr(self.cfg, "optimizer", "sgd")).lower()
        if name == "adamw":
            # Gradien penyelarasan lintas-domain padat tetapi magnitudonya
            # kecil dan skalanya sangat berbeda antar layer. SGD momentum
            # membutuhkan puluhan ribu langkah untuk itu; anggaran di sini
            # ratusan. AdamW menormalkan per-parameter dan sampai jauh lebih
            # cepat pada anggaran sekecil ini.
            return torch.optim.AdamW(groups, lr=self._lr,
                                     betas=(0.9, 0.999),
                                     weight_decay=self.cfg.weight_decay)
        return torch.optim.SGD(groups, lr=self._lr,
                               momentum=self.cfg.momentum,
                               weight_decay=self.cfg.weight_decay)

    def _progress(self) -> float:
        """Posisi 0..1 di dalam anggaran update yang diharapkan."""
        tot = int(getattr(self, "total_updates", 0) or 0)
        if tot <= 0:
            return 0.0
        return min(1.0, self._n_updates / float(tot))

    def _current_lr(self) -> float:
        if self.cfg.warmup_updates > 0 and self._n_updates < self.cfg.warmup_updates:
            return self._lr * (self._n_updates + 1) / self.cfg.warmup_updates
        if str(getattr(self.cfg, "lr_schedule", "const")) == "cosine":
            t = self._progress()
            if t > 0.0:
                import math
                lo = float(self.cfg.lr_min)
                return lo + 0.5 * (self._lr - lo) * (1.0 + math.cos(math.pi * t))
        return self._lr

    def _current_det_weight(self) -> float:
        """Bobot L_det saat ini; meluruh linear bila `det_weight_final` diisi.

        Di awal, kotak pseudo-label memberi sinyal LOKALISASI yang tidak
        dimiliki L_KD. Di akhir, yang tersisa dari mereka hanya derau kelas.
        """
        w0 = float(getattr(self.cfg, "det_weight", 1.0))
        w1 = getattr(self.cfg, "det_weight_final", None)
        if w1 is None:
            return w0
        return w0 + (float(w1) - w0) * self._progress()

    # ------------------------------------------------------------------ #
    # Evaluasi loss (dibatch -- v2.5 memproses satu sampel per forward,
    # yang berarti ~120 forward pass per update hanya untuk C-CMR + guard)
    # ------------------------------------------------------------------ #
    def _eval_losses(self, samples, chunk: int | None = None) -> np.ndarray:
        chunk = chunk or self.cfg.eval_chunk
        self.student.eval_mode()
        out = []
        with torch.no_grad():
            for i in range(0, len(samples), max(1, chunk)):
                grp = samples[i:i + max(1, chunk)]
                for s in grp:
                    batch = self.student.build_batch([s], self.device,
                                                     self.cfg.train_imgsz)
                    loss, _ = self.student.compute_loss(batch)
                    out.append(float(loss.detach().cpu()))
        return np.array(out, dtype=np.float64)

    @torch.no_grad()
    def _peak_scores(self, preds) -> dict:
        """Skor tertinggi per kelas pada batch pelatihan ini.

        KURVA PEMEROLEHAN. Setelah run oracle, gejalanya bukan lagi "kelas baru
        tidak pernah dilatih" melainkan "logitnya bergerak terlalu lambat":
        1629 label Pedestrian sempurna selama 101 update hanya membawa skor
        puncak ke 0.0061. Angka ini nyaris gratis dihitung dari `preds` yang
        sudah ada, dan menjawab langsung apakah tambahan anggaran optimisasi
        (lr, inner_steps, update_interval) menggerakkannya -- tanpa perlu
        menunggu evaluasi mAP di akhir task.
        """
        from student.distill import head_streams
        try:
            streams = head_streams(preds, len(self.student.class_names))
            b, s, _ = streams.get("one2one") or next(iter(streams.values()))
            p = torch.sigmoid(s.detach())                 # (B, nc, A)
            mx = p.amax(dim=(0, 2))
            return {i: round(float(v), 5) for i, v in enumerate(mx)}
        except Exception:
            return {}

    def _interference(self, bt_samples) -> np.ndarray | None:
        buf = self.buffer
        n = len(buf.samples)
        if n == 0:
            return None

        k = self.cfg.interference_candidates
        cand = (list(range(n)) if k <= 0 or n <= k
                else sorted(self.rng.sample(range(n), k)))
        cand_samples = [buf.samples[i] for i in cand]

        # BATASI UKURAN BATCH VIRTUAL-UPDATE.
        #
        # Sebelum v2.9.1, seluruh B_t masuk ke satu forward+backward. Dengan
        # `--trigger-frames 100` itu berarti batch 100 gambar 640x640 --
        # belasan GB aktivasi, dan CUDA OOM di update pertama. Setiap jalur
        # lain sudah dibatasi `batch_cap`; hanya jalur ini yang lolos.
        cap = int(getattr(self.cfg, "ccmr_bt_cap", 0) or self.cfg.batch_cap)
        if len(bt_samples) > cap:
            pick = sorted(self.rng.sample(range(len(bt_samples)), cap))
            probe = [bt_samples[i] for i in pick]
        else:
            probe = list(bt_samples)

        loss_before = self._eval_losses(cand_samples)

        trainable = [p for p in self.student.model.parameters() if p.requires_grad]
        snap = [p.detach().clone() for p in trainable]

        self.student.eval_mode()
        self.student.model.zero_grad(set_to_none=True)
        try:
            bt_batch = self.student.build_batch(probe, self.device,
                                                self.cfg.train_imgsz)
            loss, _ = self.student.compute_loss(bt_batch)
            loss.backward()
        except RuntimeError as e:
            # C-CMR adalah penaksir prioritas replay, bukan jalur wajib.
            # Kehabisan memori di sini tidak boleh mematikan run: kembalikan
            # None, dan recall berjalan tanpa skor interferensi.
            if not _is_oom(e):
                raise
            self.student.model.zero_grad(set_to_none=True)
            del snap
            _free_cuda()
            self._ccmr_oom += 1
            print(f"[trainer] C-CMR dilewati (CUDA OOM, batch={len(probe)}). "
                  f"Turunkan trainer.ccmr_bt_cap atau train_imgsz. "
                  f"Total dilewati: {self._ccmr_oom}")
            return None
        with torch.no_grad():
            for p in trainable:
                if p.grad is not None:
                    p.sub_(self.cfg.virtual_lr * p.grad)

        loss_after = self._eval_losses(cand_samples)

        with torch.no_grad():
            for p, s in zip(trainable, snap):
                p.copy_(s)
        self.student.model.zero_grad(set_to_none=True)
        del snap
        _free_cuda()

        s_cand = AdaERBuffer.interference_from_losses(loss_before, loss_after)
        inter_full = np.array([s.importance for s in buf.samples], dtype=np.float64)
        for idx, c in enumerate(cand):
            inter_full[c] = s_cand[idx]
        return inter_full

    # ------------------------------------------------------------------ #
    # Update nyata
    # ------------------------------------------------------------------ #
    def step(self, pls_batch: list[PseudoLabelSet], task_id: int,
             inner_steps: int | None = None) -> dict:
        inner_steps = inner_steps or self.cfg.inner_steps

        bt_samples = [
            MemorySample.from_pseudo_labels(p, task_id,
                                            max_side=self.adaer_cfg.store_max_side)
            for p in pls_batch if p.accepted and len(p) > 0
        ]
        if not bt_samples:
            return {"skipped": "no_usable_pseudo_labels",
                    "n_candidates": len(pls_batch)}

        # ---- AdaER: C-CMR (interferensi -> recall) ----
        R: list[MemorySample] = []
        parts = {"R_e": 0, "R_t": 0, "R_c": 0}
        inter = self._interference(bt_samples) if self.cfg.use_interference else None
        used_ccmr = inter is not None
        if inter is not None:
            R, parts = self.buffer.recall(inter, current_task=task_id,
                                          return_parts=True)
        elif len(self.buffer):
            R, parts = self.buffer.recall(
                np.zeros(len(self.buffer.samples)), current_task=task_id,
                return_parts=True)

        # Komposisi batch. v2.7-awal memakai `keep_bt = bt[:cap//2]` lalu
        # mengisi SISANYA dengan replay, sehingga saat |B_t| kecil (log Anda:
        # Bt=4, R=16) batch menjadi 12 frame lama : 4 frame baru. Diukur pada
        # tingkat OBJEK ketimpangannya lebih parah lagi, karena buffer sendiri
        # didominasi Car (2174 : 479 Pedestrian). Sinyal kelas baru tinggal
        # sekitar sepersepuluh batch -- itu sebabnya logit-nya hampir tak
        # bergerak meski labelnya sempurna.
        #
        # `replay_frac` sekarang membatasi PORSI replay, bukan menjadikannya
        # pengisi sisa.
        cap = self.cfg.batch_cap
        max_r = int(round(cap * float(self.cfg.replay_frac)))
        n_new = max(1, cap - max_r)

        # MINI-EPOCH ATAS SELURUH GAMBAR TERKUMPUL.
        #
        # Pada mode deployment ("latih setiap 100 gambar terkumpul"), versi
        # sebelumnya akan memotong 100 gambar itu menjadi SATU batch berisi
        # ~8 gambar dan membuang 92 sisanya. Klaim "dilatih atas 100 gambar"
        # menjadi tidak benar, dan 92% sinyalnya hilang.
        #
        # Sekarang B_t dipecah menjadi potongan seukuran slot data-baru, dan
        # setiap potongan mendapat satu langkah gradien. `passes` mengulang
        # seluruh himpunan bila diminta.
        chunks = [bt_samples[i:i + n_new] for i in range(0, len(bt_samples), n_new)]

        # Kolam replay untuk potongan-potongan mini-epoch.
        #
        # DEFAULT: MURNI AdaER. Kolamnya persis R = R_e + R_t + R_c, dirotasi
        # antar potongan. Ini penting untuk kejujuran klaim: kalau kolam
        # ditambahi sampel acak, yang diuji bukan lagi mekanisme seleksi C-CMR
        # melainkan campuran C-CMR + replay acak, dan ablasi AdaER kehilangan
        # maknanya.
        #
        # `replay_pool_random > 0` menambahkan sampel acak SECARA EKSPLISIT
        # untuk keperluan ablasi ("apakah seleksi C-CMR lebih baik daripada
        # acak?"), dan jumlahnya dilaporkan di keluaran step().
        R_pool: list[MemorySample] = list(R)
        n_rand = 0
        n_extra = int(getattr(self.cfg, "replay_pool_random", 0) or 0)
        if n_extra > 0 and len(self.buffer):
            extra = self.buffer.sample_random(min(len(self.buffer), n_extra))
            seen_ids = {id(s) for s in R_pool}
            add = [s for s in extra if id(s) not in seen_ids]
            R_pool += add
            n_rand = len(add)

        self.student.train_mode()
        self._set_bn_eval()

        lr = self._current_lr()
        self._det_w = self._current_det_weight()
        e1 = getattr(self.cfg, "ema_decay_final", None)
        self._ema_now = (self.cfg.ema_decay if e1 is None else
                         self.cfg.ema_decay
                         + (float(e1) - self.cfg.ema_decay) * self._progress())
        for g in self._optim.param_groups:
            g["lr"] = lr * float(g.get("lr_mult", 1.0))

        passes = max(1, int(getattr(self.cfg, "passes_per_trigger", 1)))
        det_losses, kd_losses = [], []
        gnorms, dnorms, last_items = [], [], None
        kd_active = False
        cls_peak = None
        n_steps = 0
        batches: list[list[MemorySample]] = []
        for _p in range(passes):
            for ci, chunk in enumerate(chunks):
                if R_pool and max_r > 0:
                    off = ((_p * len(chunks) + ci) * max_r) % len(R_pool)
                    rc = (R_pool + R_pool)[off:off + min(max_r, cap - len(chunk))]
                else:
                    rc = []
                batches.append(list(rc) + list(chunk))

        n_oom_skipped = 0
        # Bilah progres langkah gradien. Satu pemicuan bisa berisi belasan
        # langkah dan berjalan puluhan detik; tanpa ini tidak ada bedanya
        # antara "sedang melatih" dan "menggantung".
        bar = None
        if self.show_progress and len(batches) > 1:
            from core.progress import pbar
            bar = pbar(total=len(batches), leave=False, unit="langkah",
                       desc=f"    latih u{self._n_updates + 1} "
                            f"(lr={lr:.2e} w_det={self._det_w:.2f})")
        for _bi in range(len(batches)):
            train_samples = batches[_bi]
            # RETRY BER-SUSUT SAAT OOM.
            #
            # Satu batch yang kehabisan memori tidak boleh mematikan run yang
            # sudah berjalan 20 menit. Batch dipotong separuh -- sampel BARU
            # berada di ekor dan dipertahankan, replay-lah yang dibuang lebih
            # dulu -- lalu dicoba lagi. `batch_cap` ikut turun permanen supaya
            # pemicuan berikutnya tidak mengulangi kesalahan yang sama.
            attempt = 0
            while True:
                try:
                    _res = self._train_one_batch(train_samples, cls_peak is None)
                except RuntimeError as e:
                    if not _is_oom(e):
                        raise
                    self._optim.zero_grad(set_to_none=True)
                    self.student.model.zero_grad(set_to_none=True)
                    _free_cuda()
                    attempt += 1
                    floor = int(getattr(self.cfg, "min_batch_cap", 2))
                    if (not getattr(self.cfg, "oom_autoshrink", True)
                            or len(train_samples) <= floor or attempt > 4):
                        n_oom_skipped += 1
                        print(f"[trainer] batch dilewati (CUDA OOM, "
                              f"n={len(train_samples)}). {cuda_mem_report()}")
                        break
                    new_n = max(floor, len(train_samples) // 2)
                    train_samples = train_samples[-new_n:]   # sampel baru di ekor
                    self.cfg.batch_cap = min(self.cfg.batch_cap, new_n)
                    self._oom_shrinks += 1
                    print(f"[trainer] CUDA OOM -> batch dipotong ke {new_n}, "
                          f"batch_cap turun ke {self.cfg.batch_cap} "
                          f"(penyusutan ke-{self._oom_shrinks})")
                    continue
                if _res is None:
                    return {"skipped": "non_finite_loss", "task_id": task_id}
                n_steps += 1
                if _res["cls_peak"] is not None:
                    cls_peak = _res["cls_peak"]
                det_losses.append(_res["det"])
                if _res["kd"] is not None:
                    kd_losses.append(_res["kd"])
                if _res.get("grad_norm") is not None:
                    gnorms.append(_res["grad_norm"])
                if _res.get("delta_norm") is not None:
                    dnorms.append(_res["delta_norm"])
                last_items = _res.get("det_items") or last_items
                kd_active = kd_active or _res["kd_active"]
                if bar is not None:
                    bar.update(1)
                    try:
                        bar.set_postfix_str(
                            f"L_det={_res['det']:.3f} "
                            f"L_KD={_res['kd'] if _res['kd'] is None else round(_res['kd'], 3)} "
                            f"|g|={_res.get('grad_norm')}")
                    except Exception:
                        pass
                break
        if bar is not None:
            bar.close()

        self._n_updates += 1
        self._updates_in_task += 1
        _free_cuda()
        info = self._finish_step(task_id, lr, det_losses, kd_losses, kd_active,
                                 cls_peak, R, parts, R_pool, n_rand, bt_samples,
                                 chunks, n_steps, train_samples, used_ccmr,
                                 n_oom_skipped)
        info["grad_norm"] = (round(float(np.mean(gnorms)), 5) if gnorms else None)
        info["delta_norm"] = (round(float(np.sum(dnorms)), 6) if dnorms else None)
        info["det_items"] = last_items          # [box, cls, dfl]
        info["kd_mode"] = ("lintas-domain" if self._kd_teacher_fn() else "lwf")
        info["det_weight"] = round(self._det_w, 4)
        info["progress"] = round(self._progress(), 4)
        info["probe"] = self.probe()
        return info

    # ------------------------------------------------------------------ #
    def _train_one_batch(self, train_samples, want_peak: bool):
        """Satu langkah gradien. Melempar RuntimeError(OOM) untuk ditangani
        pemanggil; mengembalikan None bila loss tidak finit."""
        cls_peak = None
        kd_active = False
        if True:
            batch = self.student.build_batch(train_samples, self.device,
                                             self.cfg.train_imgsz,
                                             teacher_fn=self._kd_teacher_fn())
            imgs = batch["img"]
            # Masukan snapshot. Pada mode lintas-domain ini adalah citra
            # TERESTORASI; pada LwF klasik ia sama dengan `imgs`.
            imgs_kd = batch.get("img_teacher")
            if imgs_kd is None:
                imgs_kd = imgs

            preds = self.student.forward_raw(imgs)
            loss_det, det_items = self.student.compute_loss(batch, preds)
            if want_peak:
                cls_peak = self._peak_scores(preds)

            loss = self._det_w * loss_det
            kd_val = None
            if self.cfg.kd_weight > 0:
                with torch.no_grad():
                    preds_old = self.snapshot(imgs_kd)
                try:
                    rep: dict = {}
                    loss_kd = distillation_loss(
                        preds, preds_old,
                        model_for_meta=self.student.model,
                        conf_thresh=self.cfg.kd_conf,
                        ignore_boxes=batch.get("ignore_boxes"),
                        imgsz=batch.get("imgsz", self.cfg.train_imgsz),
                        ignore_gain=self.cfg.kd_ignore_gain,
                        report=rep)
                    if torch.isfinite(loss_kd):
                        loss = loss + self.cfg.kd_weight * loss_kd
                        kd_val = float(loss_kd.detach().cpu())
                        kd_active = rep.get("kd_mode") != "unavailable"
                    if not self._kd_reported:
                        self._kd_reported = True
                        print(f"[trainer] distilasi berjalan: mode="
                              f"{rep.get('kd_mode')} cabang={rep.get('kd_levels')}")
                except Exception as e:
                    kd_val = float("nan")
                    if not self._kd_reported:
                        self._kd_reported = True
                        print(f"[trainer] distilasi dinonaktifkan: "
                              f"{type(e).__name__}: {e}")

            if self.cfg.l2sp_weight > 0:
                loss = loss + l2sp_penalty(self.student.model, self._base_state,
                                           self.cfg.l2sp_weight)

            if not torch.isfinite(loss):
                return None

            self._optim.zero_grad(set_to_none=True)
            loss.backward()
            trainable = [p for p in self.student.model.parameters()
                         if p.requires_grad]
            gnorm = float(torch.nn.utils.clip_grad_norm_(
                trainable, self.cfg.grad_clip if self.cfg.grad_clip > 0
                else float("inf")))
            # Bukti bahwa optimizer benar-benar menggerakkan bobot. Tanpa ini
            # tidak ada cara membedakan "belajar tapi salah arah" dari
            # "tidak belajar sama sekali" -- dua kegagalan dengan obat berbeda.
            with torch.no_grad():
                before = [p.detach().clone() for p in trainable] \
                    if self._track_delta else None
            self._optim.step()
            dnorm = None
            if before is not None:
                with torch.no_grad():
                    dnorm = float(torch.sqrt(sum(
                        ((p - b) ** 2).sum() for p, b in zip(trainable, before))))
                del before

            # EMA diperbarui per LANGKAH GRADIEN, bukan per pemicuan.
            # Dengan mini-epoch, satu pemicuan bisa berisi belasan langkah;
            # memperbarui EMA sekali saja per pemicuan mengembalikan persis
            # kelambatan yang sudah kita bongkar sebelumnya.
            self._steps_in_task += 1
            ns = self._steps_in_task
            target = self._ema_now
            decay = (target if ns > self.cfg.ema_warmup
                     else min(target, (1.0 + ns) / (2.0 + ns)))
            self.student.update_ema(decay)

            # Rincian L_det per komponen [box, cls, dfl]. Bentuk `loss_items`
            # berbeda antar head Ultralytics (tensor, tuple, atau list), jadi
            # dinormalkan di sini alih-alih diasumsikan.
            # Rincian L_det per komponen. Bentuk `loss_items` berbeda antar
            # head Ultralytics: YOLO26 mengembalikan DICT
            # {'box_loss','cls_loss','l1_loss'}, head lama mengembalikan tensor
            # (box, cls, dfl). Dinormalkan di sini alih-alih diasumsikan --
            # asumsi tensor-lah yang membuat baris ini tercetak kosong.
            items = None
            try:
                v = det_items
                if isinstance(v, dict):
                    items = {k: round(float(x), 4) for k, x in v.items()}
                else:
                    if isinstance(v, (list, tuple)):
                        v = torch.as_tensor([float(x) for x in v])
                    if torch.is_tensor(v) and v.numel() >= 1:
                        names = ("box", "cls", "dfl", "extra")
                        items = {names[i]: round(float(x), 4) for i, x in
                                 enumerate(v.detach().flatten()[:4].cpu())}
            except Exception:
                items = None

            return {"det": float(loss_det.detach().cpu()), "kd": kd_val,
                    "kd_active": kd_active, "cls_peak": cls_peak,
                    "grad_norm": round(gnorm, 5),
                    "delta_norm": (round(dnorm, 6) if dnorm is not None else None),
                    "det_items": items,
                    "n_kd_pair": int(imgs_kd.shape[0]) if imgs_kd is not imgs else 0}

    # ------------------------------------------------------------------ #
    def _finish_step(self, task_id, lr, det_losses, kd_losses, kd_active,
                     cls_peak, R, parts, R_pool, n_rand, bt_samples, chunks,
                     n_steps, train_samples, used_ccmr, n_oom_skipped) -> dict:
        # EMA: warmup dihitung PER TASK, bukan kumulatif.
        #
        # v2.5/v2.6-awal memakai `self._n_updates` (kumulatif) dengan
        # ema_warmup=100 dan decay 0.999. Akibatnya, dengan ~75-100 update per
        # task, hanya task 0 yang menikmati fase tracking cepat:
        #
        #     task 0 (update   1- 74) -> 98.7% pembelajaran sampai ke EMA
        #     task 1 (update  75-150) -> 29.4%
        #     task 2 (update 151-252) ->  9.7%
        #
        # Karena evaluasi memakai model EMA (`use_ema_for_inference=True`),
        # kelas yang diperkenalkan paling akhir adalah yang paling tidak
        # sampai ke model yang dinilai. Logit kelas baru bergerak dari -9 ke
        # sekitar -3 pada model mentah, tetapi EMA hanya ikut 9.7% -> -8.4,
        # yaitu p = 2e-4, DI BAWAH eval_conf = 0.001 -> mAP tepat 0.0000.
        # Bias sistematis ini menghukum persis kelas yang ingin diukur.
        guard = self._run_guard()

        for s in bt_samples:
            self.buffer.update(s)

        # Histogram kelas B_t: tanpa ini tidak ada cara membedakan
        # "student tidak belajar kelas baru" dari "kelas baru tidak pernah
        # muncul di batch pelatihan".
        bt_classes: dict[int, int] = {}
        for s in bt_samples:
            for d in s.labels:
                bt_classes[int(d.class_id)] = bt_classes.get(int(d.class_id), 0) + 1

        return {
            "task_id": task_id,
            "lr": round(lr, 10),
            "n_oom_skipped": n_oom_skipped,
            "oom_shrinks": self._oom_shrinks,
            "batch_cap": self.cfg.batch_cap,
            "det_loss": (round(float(np.mean(det_losses)), 4)
                         if det_losses else None),
            "kd_loss": (round(float(np.nanmean(kd_losses)), 4) if kd_losses else None),
            "kd_active": kd_active,
            "n_replay": len(R),
            "adaer": {**parts, "ccmr": used_ccmr,
                      "pool": len(R_pool), "random": n_rand},
            "n_bt": len(bt_samples),
            "n_chunks": len(chunks),
            "n_steps": n_steps,
            "batch": len(train_samples),
            "bt_classes": bt_classes,
            "cls_peak": cls_peak or {},
            "guard": guard,
            **self.buffer.stats(),
        }

    # ------------------------------------------------------------------ #
    # Rollback guard
    # ------------------------------------------------------------------ #
    def _refresh_sanity(self, reset_best: bool = True):
        """Bekukan sanity-set untuk task ini.

        Dibekukan karena guard membandingkan `cur` dengan `_guard_best`; kalau
        himpunannya berubah tiap update (buffer berubah tiap update lewat
        E-BRS), yang terukur adalah kesulitan sampel, bukan kualitas model.

        v2.9: `reset_best=False` pada mode adaptasi domain. Me-reset
        `_guard_best` di setiap batas segmen membuat guard hanya menjaga
        kualitas RELATIF terhadap awal segmen ini -- model boleh memburuk
        terus-menerus asal penurunannya dicicil per segmen. Yang ingin dijaga
        adalah kualitas GLOBAL.
        """
        self._sanity = self.buffer.class_diverse_subset(self.cfg.guard_size,
                                                        strict_size=True)
        if reset_best:
            self._guard_best = None
            self._guard_bad = 0

    def _grace_budget(self) -> int:
        """Masa tenggang efektif.

        `guard_grace_updates=20` pada v2.8 adalah cacat yang mematikan guard
        sepenuhnya di mode deployment: 48 update dibagi 6 segmen = 8 update per
        segmen, jadi setiap update selalu berada di dalam masa tenggang dan
        rollback TIDAK PERNAH terjadi. Sekarang masa tenggang dihitung sebagai
        fraksi anggaran update per segmen bila anggaran itu diketahui.
        """
        base = int(getattr(self.cfg, "guard_grace_updates", 0) or 0)
        frac = float(getattr(self.cfg, "guard_grace_frac", 0.0) or 0.0)
        budget = int(getattr(self, "updates_per_segment", 0) or 0)
        if frac > 0 and budget > 0:
            return max(base, int(round(frac * budget)))
        return base

    def _run_guard(self) -> dict:
        if not self.cfg.guard_enabled or len(self.buffer) < 4:
            return {"active": False, "status": "off"}
        if not self._sanity:
            self._refresh_sanity(reset_best=True)
        if not self._sanity:
            return {"active": False, "status": "no_sanity_set"}

        cur = float(np.mean(self._eval_losses(self._sanity)))
        info = {"active": True, "sanity_loss": round(cur, 4),
                "sanity_n": len(self._sanity)}

        if self._guard_best is None or cur <= self._guard_best:
            self._guard_best = cur
            self._guard_bad = 0
            # Disimpan di CPU. Satu salinan penuh state_dict di VRAM adalah
            # memori yang hanya dipakai saat rollback -- yaitu hampir tidak
            # pernah -- sementara ia bersaing dengan aktivasi backward
            # sepanjang run. `load_into_model` sudah memindahkannya kembali.
            self._last_good_state = {
                k: v.detach().to("cpu", copy=True)
                for k, v in self.student.model.state_dict().items()}
            info["status"] = "improved"
            return info

        # MASA TENGGANG: di awal task, loss kelas lama MEMANG naik saat kelas
        # baru dipelajari. Menghukumnya di sini sama dengan melarang belajar.
        grace = self._grace_budget()
        if grace > 0 and self._updates_in_task <= grace:
            info["status"] = "grace"
            info["grace"] = grace
            return info

        if cur > self._guard_best * (1.0 + self.cfg.guard_tolerance):
            self._guard_bad += 1
            info["bad_streak"] = self._guard_bad
            if self._guard_bad >= self.cfg.guard_patience and self._last_good_state:
                self.student.load_into_model(self._last_good_state)
                self.student.sync_ema_from_model()
                # lr diberi LANTAI: tanpa ini, rollback beruntun membuat lr
                # meluncur ke 1e-20 dan sistem membeku permanen (v2.5).
                self._lr = max(self._lr * self.cfg.guard_lr_decay, self.cfg.lr_min)
                self._optim = self._build_optimizer()
                self._guard_bad = 0
                info["status"] = "rolled_back"
                info["new_lr"] = self._lr
                return info
        else:
            self._guard_bad = 0

        info["status"] = "watch"
        return info

    # ------------------------------------------------------------------ #
    # Batas task
    # ------------------------------------------------------------------ #
    def on_task_boundary(self, refresh_snapshot: bool = True):
        """
        Dipanggil saat task baru dimulai.

        Snapshot distilasi di-refresh DI SINI, bukan tiap update, supaya suku
        KD menahan model terhadap kondisi terbaiknya di akhir task sebelumnya.

        `lr` DIPULIHKAN di sini. Di v2.5 ia tidak pernah dipulihkan sehingga
        peluruhan akibat rollback bersifat permanen lintas task.
        """
        self._updates_in_task = 0
        self._steps_in_task = 0
        self._lr = self.cfg.lr
        self._optim = self._build_optimizer()

        # MODE "base": jangkar TIDAK di-refresh. Lihat catatan di __init__ --
        # me-refresh-nya di sini adalah penyebab langsung kurva menurun monoton
        # pada run adaptasi domain.
        if refresh_snapshot and self._kd_anchor_mode != "base":
            self.student.sync_ema_from_model()
            _safe_copy_state(self.snapshot, self.student.model_ema.state_dict())
            self.snapshot.eval()
            for p in self.snapshot.parameters():
                p.requires_grad_(False)

        reset = bool(getattr(self.cfg, "guard_reset_on_task", True))
        if reset or not self._sanity:
            self._refresh_sanity(reset_best=reset)
        if reset:
            self._last_good_state = None

    # ------------------------------------------------------------------ #
    # Adaptasi statistik BatchNorm -- BEBAS GRADIEN
    # ------------------------------------------------------------------ #
    @torch.no_grad()
    def _sync_bn_buffers_to_ema(self) -> int:
        """Salin running mean/var BN ke model EMA APA ADANYA.

        Perlu karena `update_ema` memperlakukan buffer float seperti bobot:
        ia mencampurnya dengan decay 0.98, sehingga statistik baru butuh
        puluhan langkah untuk sampai ke model yang dievaluasi. Statistik BN
        bukan parameter yang dipelajari -- ia deskripsi distribusi masukan, dan
        begitu distribusinya berubah, versi lamanya salah, bukan "lebih tua".
        """
        msd = self.student.model.state_dict()
        n = 0
        for k, v in self.student.model_ema.state_dict().items():
            if not (k.endswith("running_mean") or k.endswith("running_var")
                    or k.endswith("num_batches_tracked")):
                continue
            src = msd.get(k)
            if src is None or src.shape != v.shape:
                continue
            v.copy_(src)
            n += 1
        return n

    @torch.no_grad()
    def adapt_bn(self, images, momentum: float | None = None,
                 max_images: int | None = None) -> dict:
        """Perbarui running mean/var BatchNorm pada aliran sasaran (AdaBN).

        Untuk pergeseran KOVARIAT fotometrik -- gelap, kontras rendah, berderau
        -- sebagian besar kerusakan berasal dari statistik aktivasi yang tidak
        lagi cocok dengan statistik yang tersimpan di BN saat pelatihan dasar.
        Memperbaruinya tidak memerlukan satu pun label maupun langkah gradien,
        dan efeknya terpisah dari self-training sehingga bisa diablasi sendiri.

        `freeze_bn=True` tetap berlaku untuk PELATIHAN (batch mikro online
        memang tidak boleh menggerakkan statistik BN); fungsi ini adalah jalur
        terpisah yang dipanggil Configuration saat konteks berpindah.
        """
        if not getattr(self.cfg, "bn_adapt_enabled", False):
            return {"ok": False, "reason": "disabled"}
        imgs = [im for im in (images or []) if im is not None]
        if not imgs:
            return {"ok": False, "reason": "no_images"}

        from core.fusion import letterbox_square

        mom = float(momentum if momentum is not None
                    else self.cfg.bn_adapt_momentum)
        cap = int(max_images if max_images is not None
                  else self.cfg.bn_adapt_max_images)
        imgs = imgs[:max(1, cap)]
        bs = max(1, int(self.cfg.bn_adapt_batch))
        imgsz = self.cfg.train_imgsz

        model = self.student.model
        bns = [m for m in model.modules() if isinstance(m, nn.BatchNorm2d)]
        if not bns:
            return {"ok": False, "reason": "no_batchnorm"}

        was_training = model.training
        old_mode = [m.training for m in bns]
        old_mom = [m.momentum for m in bns]

        model.eval()
        for m in bns:
            m.train()
            m.momentum = mom

        n_seen = 0
        try:
            for i in range(0, len(imgs), bs):
                grp = imgs[i:i + bs]
                tens = []
                for im in grp:
                    canvas, _, _, _ = letterbox_square(im, imgsz)
                    tens.append(torch.from_numpy(np.ascontiguousarray(canvas))
                                .permute(2, 0, 1).float() / 255.0)
                x = torch.stack(tens).to(self.device)
                model(x)
                n_seen += len(grp)
        finally:
            for m, tr, mo in zip(bns, old_mode, old_mom):
                m.train(tr)
                m.momentum = mo
            model.train(was_training)
            model.zero_grad(set_to_none=True)

        n_sync = self._sync_bn_buffers_to_ema()
        return {"ok": True, "n_images": n_seen, "momentum": mom,
                "n_bn": len(bns), "n_sync": n_sync}

    # ------------------------------------------------------------------ #
    def seed_buffer_from_gt(self, images_and_labels, task_id: int = 0) -> int:
        """Isi memori dengan eksemplar berlabel benar (jangkar replay)."""
        n = 0
        for image, dets in images_and_labels:
            if not dets:
                continue
            s = MemorySample.from_ground_truth(
                image, dets, task_id, max_side=self.adaer_cfg.store_max_side)
            self.buffer.update(s)
            n += 1
        return n
