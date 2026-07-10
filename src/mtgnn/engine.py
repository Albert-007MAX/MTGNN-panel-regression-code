"""Training and evaluation routines for the public MTGNN release."""

from __future__ import annotations

from typing import Iterable

import numpy as np
import torch

from .data import TargetScaler
from .metrics import masked_mae, regression_metrics


class MTGNNTrainer:
    def __init__(
        self,
        model: torch.nn.Module,
        learning_rate: float,
        weight_decay: float,
        gradient_clip: float | None,
        device: torch.device,
    ) -> None:
        self.model = model.to(device)
        self.device = device
        self.gradient_clip = gradient_clip
        self.optimizer = torch.optim.Adam(
            self.model.parameters(), lr=learning_rate, weight_decay=weight_decay
        )

    def _to_model_layout(self, x: np.ndarray) -> torch.Tensor:
        # [batch, input_steps, nodes, features] -> [batch, features, nodes, input_steps]
        return torch.as_tensor(x, dtype=torch.float32, device=self.device).permute(0, 3, 2, 1)

    def _to_target_layout(self, y: np.ndarray) -> torch.Tensor:
        return torch.as_tensor(y, dtype=torch.float32, device=self.device)

    def train_batch(
        self,
        x: np.ndarray,
        y: np.ndarray,
        node_indices: torch.Tensor | None = None,
    ) -> float:
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        model_input = self._to_model_layout(x)
        target = self._to_target_layout(y)
        if node_indices is not None:
            model_input = model_input[:, :, node_indices, :]
            target = target[:, :, node_indices, :]
        prediction = self.model(model_input, idx=node_indices).transpose(1, 3)
        loss = masked_mae(prediction, target)
        loss.backward()
        if self.gradient_clip is not None:
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.gradient_clip)
        self.optimizer.step()
        return float(loss.detach().cpu())

    @torch.no_grad()
    def evaluate(
        self,
        batches: Iterable[tuple[np.ndarray, np.ndarray]],
        scaler: TargetScaler,
    ) -> dict[str, float]:
        self.model.eval()
        scaled_predictions: list[torch.Tensor] = []
        scaled_targets: list[torch.Tensor] = []
        losses: list[float] = []
        for x, y in batches:
            model_input = self._to_model_layout(x)
            target = self._to_target_layout(y)
            prediction = self.model(model_input).transpose(1, 3)
            losses.append(float(masked_mae(prediction, target).detach().cpu()))
            scaled_predictions.append(prediction.cpu())
            scaled_targets.append(target.cpu())
        prediction = torch.cat(scaled_predictions, dim=0)
        target = torch.cat(scaled_targets, dim=0)
        metrics = regression_metrics(scaler.inverse_transform(prediction), scaler.inverse_transform(target))
        metrics["scaled_MAE"] = float(np.mean(losses))
        return metrics
