from __future__ import annotations

from dataclasses import dataclass


class PageHinkley:
    def __init__(self, delta: float, lambda_: float):
        self.delta = delta
        self.lambda_ = lambda_
        self.reset()

    def reset(self):
        self._n = 0
        self._mean = 0.0
        self._cum = 0.0
        self._min = 0.0

    def update(self, x: float) -> bool:
        self._n += 1
        self._mean += (x - self._mean) / self._n
        self._cum += x - self._mean - self.delta
        self._min = min(self._min, self._cum)
        return (self._cum - self._min) > self.lambda_


@dataclass
class Plan:
    update_student: bool = False
    adapt_teacher: bool = False
    new_task: bool = False
    inner_steps: int | None = None
    drift: bool = False
    drift_score: float = 0.0
    reason: str = ""
    # --- keputusan berbasis KONTEKS (v2.9) ---
    context: str = "nominal"       # label konteks persepsi saat ini
    context_changed: bool = False  # konteks baru saja berpindah
    restore: bool = False          # nyalakan restorasi di jalur teacher
    bn_adapt: bool = False         # jalankan adaptasi statistik BN sekali


class Cognition:
    """Kognisi SACPS.

    Dua jalur keputusan, sengaja dipisah:

      * TITIK-UBAH (Page-Hinkley atas skor komposit) -> "sesuatu berubah".
        Berguna bila aliran dimulai nominal lalu memburuk.
      * PENILAIAN KONTEKS (statistik fotometrik absolut) -> "sistem sedang
        berada di kondisi apa". Inilah yang bekerja ketika aliran sudah
        tergeser sejak frame pertama, di mana Page-Hinkley secara struktural
        buta: baseline EWMA terbentuk di atas frame gelap itu sendiri sehingga
        conf_drop, rate_change, dan skor komposit semuanya mendatar.

    Perbedaan inilah yang dimaksud "bukan sekadar aksi sebab-akibat": hitungan
    frame dan titik-ubah adalah sebab-akibat; penilaian konteks adalah aksi
    atas pengetahuan tentang keadaan lingkungan.
    """

    def __init__(self, cfg):
        self.cfg = cfg
        self._ph = PageHinkley(cfg.ph_delta, cfg.ph_lambda)
        self._frames_since_update = 0
        self._ctx = "nominal"
        self._ctx_cand = "nominal"
        self._ctx_streak = 0
        self._bn_done_for: set[str] = set()

    def _composite(self, s) -> float:
        return (self.cfg.w_disagreement * s.disagreement
                + self.cfg.w_conf_drop * s.conf_drop
                + self.cfg.w_rate_change * s.rate_change)

    # ------------------------------------------------------------------ #
    def _assess_context(self, s) -> str:
        c = self.cfg
        if not getattr(c, "context_enabled", True):
            return "nominal"
        tags: list[str] = []
        if s.luma_mean < c.ctx_luma_lo:
            tags.append("gelap")
        elif s.luma_mean > c.ctx_luma_hi:
            tags.append("silau")
        if s.rms_contrast < c.ctx_contrast_lo:
            tags.append("kontras-rendah")
        if s.noise_sigma > c.ctx_noise_hi:
            tags.append("berderau")
        return "+".join(tags) if tags else "nominal"

    def _update_context(self, s) -> tuple[str, bool]:
        """Histeresis: konteks baru harus bertahan N frame sebelum diakui.

        Tanpa ini satu frame terowongan atau satu frame menghadap matahari
        akan menyalakan-mematikan restorasi terus-menerus, dan jalur teacher
        menjadi tidak konsisten antar frame di dalam satu batch pelatihan.
        """
        cand = self._assess_context(s)
        if cand == self._ctx_cand:
            self._ctx_streak += 1
        else:
            self._ctx_cand, self._ctx_streak = cand, 1
        changed = False
        if (self._ctx_cand != self._ctx
                and self._ctx_streak >= max(1, self.cfg.ctx_hysteresis)):
            self._ctx = self._ctx_cand
            changed = True
        return self._ctx, changed

    def decide(self, signals, pending_labels: int, pending_frames: int) -> Plan:
        self._frames_since_update += 1
        g = self._composite(signals)

        in_warmup = signals.frame_id < self.cfg.warmup_frames
        drift = self._ph.update(g)
        if in_warmup:
            drift = False           # tetap perbarui statistik, jangan picu alarm

        plan = Plan(drift=drift, drift_score=round(g, 4))

        # --- penilaian konteks (jalan terus, tidak bergantung pada drift) ---
        ctx, ctx_changed = self._update_context(signals)
        plan.context = ctx
        plan.context_changed = ctx_changed
        plan.restore = (ctx != "nominal")
        if (ctx_changed and ctx != "nominal"
                and getattr(self.cfg, "bn_adapt_on_context", True)
                and ctx not in self._bn_done_for):
            plan.bn_adapt = True
            self._bn_done_for.add(ctx)

        # Syarat kecukupan lebih ketat dari v1: butuh cukup LABEL sekaligus
        # cukup FRAME. Update dari satu-dua frame menghasilkan batch mikro yang
        # merusak model lebih cepat daripada mengajarinya.
        enough = (pending_labels >= self.cfg.min_pseudo_labels
                  and pending_frames >= self.cfg.min_frames_in_batch)

        # MODE DEPLOYMENT: latih setiap N gambar berlabel-semu terkumpul.
        # Bila aktif, mode ini MENGGANTIKAN pemicu terjadwal dan pemicu drift.
        # Alasannya bukan selera: dengan ambang 100 gambar, membiarkan drift
        # ikut memicu berarti sebagian besar update berjalan atas 4-10 gambar
        # dan angka "dilatih tiap 100 gambar" di paper menjadi tidak benar.
        # Drift tetap DICATAT (`plan.drift`) sebagai sinyal Monitoring SACPS.
        n_trig = int(getattr(self.cfg, "update_on_pending_frames", 0) or 0)
        if n_trig > 0:
            frac = float(getattr(self.cfg, "drift_early_fraction", 0.0) or 0.0)
            early = (frac > 0.0 and drift
                     and pending_frames >= max(1, int(n_trig * frac)))
            if not in_warmup and (pending_frames >= n_trig or early):
                plan.update_student = True
                plan.inner_steps = None          # trainer memakai mini-epoch
                plan.reason = (f"drift-dini(g={g:.3f}, {pending_frames} gambar)"
                               if early and pending_frames < n_trig
                               else f"batch({pending_frames} gambar)")
                self._ph.reset()
            # Adaptasi teacher tetap aksi Configuration yang sah saat drift,
            # terlepas dari apa yang memicu pelatihan student.
            plan.adapt_teacher = bool(drift and self.cfg.adapt_teacher_on_drift)
            if plan.update_student:
                self._frames_since_update = 0
            return plan

        if drift and enough:
            plan.update_student = True
            plan.inner_steps = self.cfg.drift_inner_steps
            plan.adapt_teacher = self.cfg.adapt_teacher_on_drift
            # new_task_on_drift default False: task_id kini hanya berubah lewat
            # begin_task() dari protokol eksperimen, sehingga R_t AdaER
            # mengelompokkan task yang benar-benar semantik.
            plan.new_task = self.cfg.new_task_on_drift
            plan.reason = f"drift(g={g:.3f})"
            self._ph.reset()
        elif self._frames_since_update >= self.cfg.update_interval and enough:
            plan.update_student = True
            plan.reason = "scheduled"

        if plan.update_student:
            self._frames_since_update = 0
        return plan
