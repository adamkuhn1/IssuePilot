"""Temperature scaling (Guo et al., "On Calibration of Modern Neural Networks", ICML 2017).

Fine-tuned transformers are typically over-confident: a reported 0.95 is right less than
95% of the time. Temperature scaling divides logits by a single scalar T > 0 fitted to
minimise negative log-likelihood on held-out validation data. It never changes the argmax
(so accuracy and F1 are untouched) but makes confidences usable for abstention thresholds.

The *validation* split is used for fitting; the test splits are only used to measure ECE
after calibration. (Validation is also used for early stopping; with a few thousand
examples and a single parameter, the resulting optimism is small, but a separate
calibration split would be stricter.)
"""
from __future__ import annotations

import numpy as np
import torch

from .modeling import task_probs


def fit_temperature(logits: np.ndarray, y: np.ndarray, head_type: str = "multiclass",
                    max_iter: int = 200) -> float:
    if len(y) < 10:
        return 1.0
    lg = torch.as_tensor(logits, dtype=torch.float64)
    yt = torch.as_tensor(y, dtype=torch.long)
    log_t = torch.zeros(1, dtype=torch.float64, requires_grad=True)  # optimise log T so T stays positive
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=max_iter, line_search_fn="strong_wolfe")

    def nll():
        opt.zero_grad()
        p = task_probs(lg, head_type, temperature=torch.exp(log_t)).double()
        loss = -torch.log(p[torch.arange(len(yt)), yt].clamp_min(1e-12)).mean()
        loss.backward()
        return loss

    opt.step(nll)
    t = float(torch.exp(log_t).item())
    return float(np.clip(t, 0.05, 20.0))


def apply_temperature(logits: np.ndarray, temperature: float, head_type: str = "multiclass") -> np.ndarray:
    with torch.no_grad():
        return task_probs(torch.as_tensor(logits, dtype=torch.float32), head_type, temperature).numpy()
