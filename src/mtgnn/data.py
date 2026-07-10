"""Dataset loading utilities for prepared MTGNN panel arrays.

No empirical data are distributed with this repository. The loader expects
user-provided ``train.npz``, ``val.npz``, and ``test.npz`` files.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch


class ArrayDataLoader:
    """Lightweight NumPy batch loader that preserves chronological split order."""

    def __init__(self, x: np.ndarray, y: np.ndarray, batch_size: int) -> None:
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        self.x = x
        self.y = y
        self.batch_size = batch_size

    def get_iterator(self, shuffle: bool = False, rng: np.random.Generator | None = None):
        indices = np.arange(len(self.x))
        if shuffle:
            (rng or np.random.default_rng()).shuffle(indices)
        for start in range(0, len(indices), self.batch_size):
            batch_indices = indices[start : start + self.batch_size]
            yield self.x[batch_indices], self.y[batch_indices]


class TargetScaler:
    """Optional target inverse-transformer backed by a safe ``.npz`` file."""

    def __init__(self, mean: np.ndarray | float = 0.0, std: np.ndarray | float = 1.0) -> None:
        self.mean = np.asarray(mean, dtype=np.float32)
        self.std = np.asarray(std, dtype=np.float32)
        if np.any(self.std == 0):
            raise ValueError("Target scaler standard deviation cannot contain zero")

    def inverse_transform(self, values: torch.Tensor) -> torch.Tensor:
        mean = torch.as_tensor(self.mean, dtype=values.dtype, device=values.device)
        std = torch.as_tensor(self.std, dtype=values.dtype, device=values.device)
        return values * std + mean


def load_target_scaler(path: str | Path | None) -> TargetScaler:
    """Load ``y_mean`` and ``y_std`` from a user-supplied ``.npz`` file."""
    if path is None:
        return TargetScaler()
    scaler_path = Path(path)
    with np.load(scaler_path, allow_pickle=False) as payload:
        missing = {"y_mean", "y_std"}.difference(payload.files)
        if missing:
            raise ValueError(f"{scaler_path} is missing keys: {sorted(missing)}")
        return TargetScaler(payload["y_mean"], payload["y_std"])


def _normalise_target_shape(y: np.ndarray, split_name: str) -> np.ndarray:
    if y.ndim == 2:
        return y[:, None, :, None]
    if y.ndim == 4:
        return y
    raise ValueError(
        f"{split_name}.npz y must have shape [samples, nodes] or "
        f"[samples, output_steps, nodes, output_dim], got {y.shape}"
    )


def _load_split(data_dir: Path, split_name: str) -> tuple[np.ndarray, np.ndarray]:
    split_path = data_dir / f"{split_name}.npz"
    if not split_path.exists():
        raise FileNotFoundError(f"Missing required split file: {split_path}")
    with np.load(split_path, allow_pickle=False) as payload:
        missing = {"x", "y"}.difference(payload.files)
        if missing:
            raise ValueError(f"{split_path} is missing keys: {sorted(missing)}")
        x = np.asarray(payload["x"], dtype=np.float32)
        y = _normalise_target_shape(np.asarray(payload["y"], dtype=np.float32), split_name)
    if x.ndim != 4:
        raise ValueError(
            f"{split_name}.npz x must have shape "
            f"[samples, input_steps, nodes, input_features], got {x.shape}"
        )
    if len(x) != len(y) or x.shape[2] != y.shape[2]:
        raise ValueError(f"Incompatible x/y shapes in {split_path}: {x.shape} and {y.shape}")
    return x, y


def load_dataset(data_dir: str | Path, batch_size: int) -> dict[str, object]:
    """Load prepared chronological train/validation/test arrays."""
    data_path = Path(data_dir)
    data: dict[str, object] = {}
    reference_shape: tuple[int, int, int] | None = None
    for split_name in ("train", "val", "test"):
        x, y = _load_split(data_path, split_name)
        shape = (x.shape[1], x.shape[2], x.shape[3])
        if reference_shape is None:
            reference_shape = shape
        elif shape != reference_shape:
            raise ValueError(
                f"All splits must share [input_steps, nodes, features]; "
                f"expected {reference_shape}, got {shape} for {split_name}"
            )
        data[f"x_{split_name}"] = x
        data[f"y_{split_name}"] = y
        data[f"{split_name}_loader"] = ArrayDataLoader(x, y, batch_size)
    return data
