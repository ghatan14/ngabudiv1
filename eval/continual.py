from __future__ import annotations

import numpy as np


class ContinualMetrics:
    """Matriks hasil R[i, j] = skor pada task j setelah mempelajari task i.

    Tambahan v2: baris `baseline` (model beku sebelum adaptasi apa pun) dan
    metrik `gain_over_baseline`. Tanpa baseline, Average Accuracy tidak bisa
    dibedakan antara "belajar buruk" dan "sejak awal memang nol" -- ambiguitas
    yang membuat hasil v1 tidak dapat ditafsirkan.
    """

    def __init__(self, num_tasks: int):
        self.T = num_tasks
        self.R = np.full((num_tasks, num_tasks), np.nan, dtype=np.float64)
        self.baseline: np.ndarray | None = None

    def set_baseline(self, scores) -> None:
        self.baseline = np.asarray(scores, dtype=np.float64)

    def record(self, after_task: int, on_task: int, score: float) -> None:
        self.R[after_task, on_task] = score

    # ------------------------------------------------------------------ #
    def average_accuracy(self, upto: int | None = None) -> float:
        i = (self.T - 1) if upto is None else upto
        row = self.R[i, : i + 1]
        return float(np.nanmean(row)) if np.any(~np.isnan(row)) else 0.0

    def backward_transfer(self) -> float:
        if self.T < 2:
            return 0.0
        vals = [self.R[self.T - 1, j] - self.R[j, j] for j in range(self.T - 1)
                if not np.isnan(self.R[self.T - 1, j]) and not np.isnan(self.R[j, j])]
        return float(np.mean(vals)) if vals else 0.0

    def forgetting(self) -> float:
        if self.T < 2:
            return 0.0
        vals = []
        for j in range(self.T - 1):
            prior = self.R[: self.T - 1, j]
            prior = prior[~np.isnan(prior)]
            if len(prior) and not np.isnan(self.R[self.T - 1, j]):
                vals.append(float(np.max(prior) - self.R[self.T - 1, j]))
        return float(np.mean(vals)) if vals else 0.0

    def gain_over_baseline(self) -> float:
        """Selisih akurasi akhir terhadap model beku. Ini metrik yang paling
        jujur menjawab: apakah seluruh loop self-learning membantu sama sekali?"""
        if self.baseline is None:
            return 0.0
        final = self.R[self.T - 1, :]
        m = ~np.isnan(final)
        if not np.any(m):
            return 0.0
        return float(np.mean(final[m] - self.baseline[m]))

    def acquisition(self, skip_pretrained: bool = False) -> float:
        """Rata-rata skor pada task j segera setelah mempelajarinya, dikurangi
        baseline -- ukuran PEMEROLEHAN kelas baru (bukan sekadar retensi).

        `skip_pretrained=True` membuang task yang baseline-nya SUDAH > 0, yaitu
        task yang kelasnya sudah dikuasai model dasar. Tanpa itu, metrik ini
        tercemar: pada run class-incremental Anda, "Acquisition = -0.0241"
        seluruhnya berasal dari task 0 (0.6181 - 0.6905), yakni LUPA, bukan
        pemerolehan. Task 1 dan 2 -- satu-satunya yang benar-benar menguji
        pemerolehan -- menyumbang 0.0000 dan tenggelam dalam rata-rata.
        """
        if self.baseline is None:
            return 0.0
        vals = [self.R[j, j] - self.baseline[j] for j in range(self.T)
                if not np.isnan(self.R[j, j])
                and not (skip_pretrained and self.baseline[j] > 0.0)]
        return float(np.mean(vals)) if vals else 0.0

    def forgetting_vs_baseline(self) -> float:
        """Penurunan akhir terhadap MODEL BEKU pada task yang memang dikuasainya.

        `forgetting()` klasik mengukur turun dari puncak yang tercapai SELAMA
        adaptasi. Bila adaptasi memperburuk sejak update pertama, puncak itu
        sendiri sudah di bawah baseline dan angkanya jadi menyesatkan kecil --
        pada run Anda: 0.0340 dilaporkan, padahal Car/Van turun 0.1404 dari
        model beku.
        """
        if self.baseline is None:
            return 0.0
        vals = [self.baseline[j] - self.R[self.T - 1, j] for j in range(self.T)
                if self.baseline[j] > 0.0 and not np.isnan(self.R[self.T - 1, j])]
        return float(np.mean(vals)) if vals else 0.0

    def summary(self) -> dict:
        return {
            "average_accuracy": round(self.average_accuracy(), 4),
            "backward_transfer": round(self.backward_transfer(), 4),
            "forgetting": round(self.forgetting(), 4),
            "forgetting_vs_baseline": round(self.forgetting_vs_baseline(), 4),
            "gain_over_baseline": round(self.gain_over_baseline(), 4),
            "acquisition": round(self.acquisition(), 4),
            "acquisition_new_only": round(self.acquisition(skip_pretrained=True), 4),
            "R": np.round(self.R, 4).tolist(),
            "baseline": (np.round(self.baseline, 4).tolist()
                         if self.baseline is not None else None),
        }
