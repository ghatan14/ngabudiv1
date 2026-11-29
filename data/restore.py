"""Restorasi fotometrik BEBAS-LABEL untuk jalur teacher.

=============================================================================
MENGAPA MODUL INI ADA
=============================================================================
Self-training hanya bisa menaikkan akurasi bila sumber label LEBIH BAIK dari
student di domain sasaran. Pada run `--shift 0.6`, teacher open-vocabulary dan
student sama-sama menerima frame yang digelapkan, sehingga teacher justru lebih
buruk: recall-nya runtuh, objek yang terlewat menjadi background pada loss
YOLO, dan setiap langkah gradien mengajarkan "tidak ada objek di sini".

Modul ini menciptakan ASIMETRI yang sah. Teacher menerima frame yang sudah
dinormalkan secara fotometrik; student tetap belajar pada frame MENTAH. Ini
persis pola weak-augment-teacher / strong-augment-student pada mean teacher,
dan pengetahuan yang dipindahkan akhirnya berada di dalam bobot student --
sehingga saat deploy hanya perlu SATU forward pass pada frame mentah, tanpa
biaya restorasi per frame.

=============================================================================
KEJUJURAN: APA YANG BOLEH DAN TIDAK BOLEH DIPAKAI
=============================================================================
Seluruh parameter restorasi diturunkan HANYA dari statistik frame itu sendiri:
rerata luminans, kontras RMS, dan taksiran derau Immerkaer. Tidak ada ground
truth, tidak ada gambar bersih pembanding, tidak ada parameter shift yang
dibocorkan dari `PhotometricShift`. Modul ini tidak tahu -- dan tidak boleh
tahu -- bahwa `gamma=1.96, beta=-21` yang dipakai merusak gambarnya.

Konsekuensinya restorasi TIDAK membalik shift secara persis; ia hanya membawa
statistik frame kembali ke pita operasi normal. Itu memang yang bisa dilakukan
sistem nyata yang tidak pernah melihat versi bersih dari apa yang dilihatnya.

=============================================================================
PERAN DALAM SACPS
=============================================================================
    Monitoring    -> mengukur luma/kontras/derau tiap frame (`analyze`)
    Cognition     -> menilai konteks: "adegan gelap / kontras rendah"
    Configuration -> menyalakan restorasi di jalur teacher (`set_enabled`)

Inilah aksi berbasis-pengetahuan yang dijanjikan MCC: bukan reaksi sebab-akibat
atas hitungan frame, melainkan keputusan atas hasil analisis konteks.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


# --------------------------------------------------------------------------- #
# Statistik fotometrik
# --------------------------------------------------------------------------- #
def _luma(img_rgb: np.ndarray) -> np.ndarray:
    """Luminans BT.601 dalam [0,1]. Disubsampel supaya murah."""
    x = img_rgb
    if x.shape[0] > 240:
        step = max(1, x.shape[0] // 240)
        x = x[::step, ::step]
    x = x.astype(np.float32)
    return (0.299 * x[..., 0] + 0.587 * x[..., 1] + 0.114 * x[..., 2]) / 255.0


def estimate_noise(img_rgb: np.ndarray) -> float:
    """Taksiran sigma derau (skala 0..1) -- Immerkaer (1996).

    sigma = sqrt(pi/2) / (6 (W-2)(H-2)) * sum |I * M|,
    M = [[1,-2,1],[-2,4,-2],[1,-2,1]]

    Estimator ini tahan terhadap tepi karena mask-nya membatalkan gradien
    orde-satu; yang tersisa didominasi derau.
    """
    import cv2

    g = _luma(img_rgb) * 255.0
    h, w = g.shape
    if h < 5 or w < 5:
        return 0.0
    m = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float32)
    conv = cv2.filter2D(g, -1, m, borderType=cv2.BORDER_REPLICATE)
    s = float(np.sum(np.abs(conv[1:-1, 1:-1])))
    sigma = s * np.sqrt(np.pi / 2.0) / (6.0 * (w - 2) * (h - 2))
    return float(sigma / 255.0)


def analyze(img_rgb: np.ndarray, with_noise: bool = True) -> dict:
    """Statistik fotometrik satu frame. Semua ternormalisasi ke [0,1]."""
    y = _luma(img_rgb)
    out = {
        "luma_mean": float(y.mean()),
        "luma_p05": float(np.percentile(y, 5)),
        "luma_p95": float(np.percentile(y, 95)),
        "rms_contrast": float(y.std()),
        "noise_sigma": estimate_noise(img_rgb) if with_noise else 0.0,
    }
    out["dynamic_range"] = out["luma_p95"] - out["luma_p05"]
    return out


# --------------------------------------------------------------------------- #
@dataclass
class RestoreParams:
    """Parameter yang benar-benar dipakai pada satu frame -- untuk logging."""
    gamma: float = 1.0
    clip_limit: float = 0.0
    denoise: bool = False
    applied: bool = False


class PhotometricRestore:
    """Normalisasi fotometrik adaptif per frame.

    Tiga tahap, seluruhnya diparameteri oleh frame itu sendiri:

      1. AUTO-GAMMA. gamma = log(target_luma) / log(luma_mean) membawa rerata
         luminans ke pita operasi. Diterapkan lewat LUT 256-entri (murah).
      2. CLAHE pada kanal L (LAB). clipLimit naik ketika kontras RMS rendah;
         tile lokal mencegah langit ikut terangkat berlebihan.
      3. DENOISE opsional. Gamma < 1 memperkuat derau seiring dengan sinyal;
         bila sigma tertaksir dikali penguatannya melewati ambang, satu
         bilateral filter ringan dijalankan (tepi tetap tajam).

    Frame yang statistiknya sudah berada di pita normal dilewatkan APA ADANYA
    (`applied=False`), sehingga modul ini aman dinyalakan terus-menerus dan
    ablasi `--no-restore` benar-benar mengukur kontribusinya.
    """

    def __init__(self, cfg=None):
        from config.config_base import RestoreConfig
        self.cfg = cfg or RestoreConfig()
        self._lut_cache: dict[int, np.ndarray] = {}
        self.last: RestoreParams = RestoreParams()
        self.n_applied = 0
        self.n_seen = 0

    # ------------------------------------------------------------------ #
    def _gamma_lut(self, gamma: float) -> np.ndarray:
        key = int(round(gamma * 200))
        lut = self._lut_cache.get(key)
        if lut is None:
            g = key / 200.0
            x = np.arange(256, dtype=np.float32) / 255.0
            lut = np.clip(np.power(x, g) * 255.0, 0, 255).astype(np.uint8)
            self._lut_cache[key] = lut
        return lut

    # ------------------------------------------------------------------ #
    def needs_restoration(self, stats: dict) -> bool:
        c = self.cfg
        return (stats["luma_mean"] < c.luma_lo
                or stats["luma_mean"] > c.luma_hi
                or stats["rms_contrast"] < c.contrast_lo)

    # ------------------------------------------------------------------ #
    def __call__(self, img_rgb: np.ndarray, stats: dict | None = None
                 ) -> np.ndarray:
        import cv2

        c = self.cfg
        self.n_seen += 1
        st = stats if stats is not None else analyze(img_rgb)
        self.last = RestoreParams()

        if not self.needs_restoration(st):
            return img_rgb

        out = img_rgb

        # -- 1) auto-gamma --------------------------------------------------
        m = float(np.clip(st["luma_mean"], 1e-3, 0.999))
        gamma = float(np.log(c.target_luma) / np.log(m))
        gamma = float(np.clip(gamma, c.gamma_min, c.gamma_max))
        if abs(gamma - 1.0) > 0.02:
            out = cv2.LUT(out, self._gamma_lut(gamma))
        self.last.gamma = round(gamma, 4)

        # -- 2) CLAHE pada kanal L -----------------------------------------
        if c.clahe_enabled:
            deficit = max(0.0, c.target_contrast - st["rms_contrast"])
            clip = float(np.clip(c.clahe_clip_base
                                 + c.clahe_clip_gain * deficit / max(c.target_contrast, 1e-6),
                                 1.0, c.clahe_clip_max))
            lab = cv2.cvtColor(out, cv2.COLOR_RGB2LAB)
            cl = cv2.createCLAHE(clipLimit=clip,
                                 tileGridSize=(c.clahe_tiles, c.clahe_tiles))
            lab[..., 0] = cl.apply(lab[..., 0])
            out = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
            self.last.clip_limit = round(clip, 3)

        # -- 3) denoise ringan ---------------------------------------------
        # Gamma < 1 memperkuat derau kira-kira sebesar d/dx x^g pada level
        # sinyal rata-rata; itulah faktor penguatan yang dipakai di sini.
        if c.denoise_enabled:
            amp = float(gamma * np.power(m, gamma - 1.0)) if gamma < 1.0 else 1.0
            sigma_eff = st["noise_sigma"] * max(1.0, amp)
            if sigma_eff >= c.denoise_sigma_thresh:
                s_color = float(np.clip(sigma_eff * 255.0 * c.denoise_color_mult,
                                        10.0, 90.0))
                out = cv2.bilateralFilter(out, c.denoise_d, s_color,
                                          float(c.denoise_space))
                self.last.denoise = True

        self.last.applied = True
        self.n_applied += 1
        return out

    # ------------------------------------------------------------------ #
    def stats_summary(self) -> dict:
        return {"n_seen": self.n_seen, "n_applied": self.n_applied,
                "frac_applied": round(self.n_applied / max(1, self.n_seen), 4)}
