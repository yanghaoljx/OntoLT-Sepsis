"""Robust scaling and measurement availability encoding."""

import numpy as np
import torch


def fit_scaler(x, train_indices):
    """Training-only robust scale with an IQR fallback for sparse/constant channels."""
    center, scale = [], []
    for j in range(x.shape[-1]):
        col = x[train_indices, :, j]
        values = col[np.isfinite(col)]
        if len(values):
            low, median, high = np.quantile(values, [0.25, 0.5, 0.75])
            iqr = high - low
            center.append(median)
            scale.append(
                iqr if iqr > 0 else max(float(values.std(dtype=np.float64)), 1e-6)
            )
        else:
            center.append(0.0)
            scale.append(1.0)
    return np.asarray(center, np.float32), np.asarray(scale, np.float32)


def encode(x, center, scale):
    seen = torch.isfinite(x)
    standardized = torch.where(seen, (x - center) / scale, 0.0).clamp(-8, 8)
    return torch.cat([standardized, seen.to(x.dtype)], dim=-1)
