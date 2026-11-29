| Method | Ref. | Updated | n | P | R | mAP50 | mAP50-95 | Δ mAP50 vs direct | Clean-source mAP50 (400) | grad. steps | adapt. time (s) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Direct test (no adaptation) | - | - | 1 | 0.7523 | 0.5553 | 0.5890 | 0.3946 | +0.0000 | 0.9272 | 0 | 0 |
| NGABUDI (ours) | - | backbone+neck | 3 | 0.7820 ± 0.0251 | 0.5902 ± 0.0072 | 0.6435 ± 0.0144 | 0.4035 ± 0.0094 | +0.0545 | 0.8596 ± 0.0202 | 859 | 864 |
| Direct test + restoration at inference (reference) | - | - | - | 0.7624 | 0.6134 | 0.6476 | 0.4440 | +0.0586 | - | 0 | - |

| Comparison | Δ mAP50 (NGABUDI − method) | 95% CI (Welch) | p (two-sided) | n_NGABUDI / n_method |
|---|---|---|---|---|
| NGABUDI vs Direct test (no adaptation) | +0.0545 | - | - | 3 / 1 |
