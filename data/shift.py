from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class PhotometricShift:
    gamma: float = 1.0        # >1 lebih gelap
    alpha: float = 1.0        # kontras (skala)
    beta: float = 0.0         # kecerahan (offset)
    noise_std: float = 0.0    # derau gaussian
    seed: int = 0

    def apply(self, img: np.ndarray) -> np.ndarray:
        x = img.astype(np.float32)
        if self.gamma != 1.0:
            x = 255.0 * np.power(np.clip(x / 255.0, 0, 1), self.gamma)
        if self.alpha != 1.0 or self.beta != 0.0:
            x = self.alpha * x + self.beta
        if self.noise_std > 0:
            rng = np.random.default_rng(self.seed)
            x = x + rng.normal(0, self.noise_std, x.shape)
        return np.clip(x, 0, 255).astype(np.uint8)

    @property
    def is_identity(self) -> bool:
        return (self.gamma == 1.0 and self.alpha == 1.0
                and self.beta == 0.0 and self.noise_std == 0.0)


def shift_for_task(task_idx: int, n_tasks: int, seed: int = 0) -> PhotometricShift:
    if n_tasks <= 1:
        return PhotometricShift(seed=seed)
    sev = task_idx / (n_tasks - 1)          # 0..1
    return PhotometricShift(
        gamma=1.0 + 1.6 * sev,              # 1.0 -> 2.6 (makin gelap)
        alpha=1.0 - 0.30 * sev,            # kontras turun
        beta=-35.0 * sev,                  # kecerahan turun
        noise_std=12.0 * sev,              # derau naik
        seed=seed + task_idx,
    )