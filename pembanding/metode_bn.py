"""Pembanding berbasis normalisasi: kontrol beku, AdaBN, dan TENT.

Ketiganya adalah pembanding KLASIK (pra-2024) yang dipakai sebagai baris
rujukan oleh hampir semua makalah CTTA deteksi 2024-2026 (WHW CVPR'24
memakai NORM/DUA, AMROD ESWA'26 dan SGP CVPR'25 memakai TENT-style). Tanpa
baris-baris ini reviewer tidak dapat menilai seberapa besar perolehan sebuah
metode berasal dari sekadar memperbarui statistik BatchNorm.
"""

from __future__ import annotations

from pembanding.umum import MetodeDasar, Optimasi, adabn, ke_tensor, lapisan_bn


class Beku(MetodeDasar):
    """Kontrol: model dasar tanpa adaptasi (harus = baris 'beku' naskah)."""

    nama = "beku"
    label = "Direct test (no adaptation)"
    rujukan = "-"
    yang_diperbarui = "tidak ada"
    tanpa_aliran = True


class Muat(Beku):
    """Evaluasi checkpoint tersimpan (mis. bobot EMA hasil NGABUDI).

    Dipakai untuk mengukur RETENSI domain sumber model NGABUDI dengan fungsi
    evaluasi yang sama dengan pembanding lain.
    """

    nama = "muat"
    label = "Checkpoint tersimpan"


class AdaBNOnline(MetodeDasar):
    """AdaBN / NORM: statistik BN diestimasi ulang secara kumulatif pada aliran.

    Bebas gradien dan bebas label. Ini juga komponen "AdaBN warm start" pada
    Simple-SFOD (ECCV'24) dan RT-SFOD (ECCV'26), sehingga baris ini memisahkan
    kontribusi statistik BN dari kontribusi self-training.
    """

    nama = "adabn"
    label = "AdaBN / NORM"
    rujukan = "Li et al., Pattern Recognit. 2018"
    yang_diperbarui = "statistik BN (tanpa gradien)"

    def __init__(self, student, cfg, args):
        super().__init__(student, cfg, args)
        self._reset = True

    def adaptasi(self, rgbs) -> None:
        n = adabn(self.student.model, [rgbs], self.device, self.imgsz,
                  reset=self._reset)
        self._reset = False
        self.biaya.n_forward += n
        self.n_update += 1

    def siapkan_evaluasi(self) -> None:
        # Bobot tidak berubah; yang berubah hanya buffer BN -> salin semua.
        self.student.sync_ema_from_model()


class Tent(MetodeDasar):
    """TENT (Wang dkk., ICLR'21) diadaptasikan ke detektor YOLO26.

    * Parameter: affine (weight, bias) SELURUH lapisan BN; sisanya beku.
    * BN memakai statistik batch saat adaptasi, dan statistik running ikut
      diperbarui (momentum bawaan Ultralytics 0.03) karena evaluasi/deploy
      memproses satu frame dengan statistik running.
    * Loss: entropi biner probabilitas kelas MAKSIMUM pada anchor kandidat
      cabang one2many (p_max >= tau). Cabang one2one YOLO26 menerima fitur
      yang di-detach, jadi gradiennya tidak sampai ke backbone.
    """

    nama = "tent"
    label = "TENT (detection)"
    rujukan = "Wang et al., ICLR 2021"
    yang_diperbarui = "affine BN"
    lr_bawaan = 1e-4
    lr_grid = (3e-5, 1e-4, 3e-4)

    def __init__(self, student, cfg, args, tau: float = 0.10):
        super().__init__(student, cfg, args)
        self.tau = tau
        m = self.student.model
        for p in m.parameters():
            p.requires_grad_(False)
        self.params = []
        for bn in lapisan_bn(m):
            for p in (bn.weight, bn.bias):
                if p is not None:
                    p.requires_grad_(True)
                    self.params.append(p)
        self.opt = None

    def mulai(self, stream_paths, shift) -> None:
        self.opt = Optimasi(self.params, nama="adamw", lr=self.lr,
                            total=self.total_langkah)

    def adaptasi(self, rgbs) -> None:
        m = self.student.model
        m.train()                          # head -> dict; BN -> statistik batch
        x = ke_tensor(rgbs, self.imgsz, self.device)
        preds = m(x)
        s = preds["one2many"]["scores"] if isinstance(preds, dict) else None
        if s is None:
            raise RuntimeError("Keluaran head tak dikenal untuk TENT.")
        p = s.sigmoid()
        pmax = p.max(dim=1).values                     # (B, A)
        sel = pmax >= self.tau
        self.biaya.n_forward += len(rgbs)
        if not bool(sel.any()):
            self.biaya.n_skip += 1
            return
        q = pmax[sel].clamp(1e-6, 1 - 1e-6)
        ent = -(q * q.log() + (1 - q) * (1 - q).log())
        loss = ent.mean()
        g = self.opt.langkah(loss)
        if g is not None:
            self.biaya.n_backward += 1
            self.n_step += 1
        self.n_update += 1

    def siapkan_evaluasi(self) -> None:
        self.student.sync_ema_from_model()

    def info(self) -> dict:
        return {"tau": self.tau, "n_param_dilatih": int(sum(p.numel() for p in self.params))}
