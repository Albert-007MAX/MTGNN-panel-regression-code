"""Loss and regression-metric helpers."""

from __future__ import annotations

import numpy as np
import torch


def masked_mae(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    mask = torch.isfinite(target)
    if not torch.any(mask):
        raise ValueError("Target contains no finite values")
    return torch.abs(prediction[mask] - target[mask]).mean()


def regression_metrics(prediction: torch.Tensor, target: torch.Tensor) -> dict[str, float]:
    pred = prediction.detach().cpu().numpy().reshape(-1)
    true = target.detach().cpu().numpy().reshape(-1)
    valid = np.isfinite(pred) & np.isfinite(true)
    if not np.any(valid):
        raise ValueError("Prediction and target contain no jointly finite values")
    pred = pred[valid]
    true = true[valid]
    error = pred - true
    mae = float(np.mean(np.abs(error)))
    mse = float(np.mean(error**2))
    nonzero = np.abs(true) > np.finfo(np.float32).eps
    mape = float(np.mean(np.abs(error[nonzero] / true[nonzero])) * 100.0) if np.any(nonzero) else float("nan")
    total = float(np.sum((true - np.mean(true)) ** 2))
    r2 = float(1.0 - np.sum(error**2) / total) if total > 0 else float("nan")
    return {"MAE": mae, "MSE": mse, "RMSE": float(np.sqrt(mse)), "MAPE": mape, "R2": r2}
