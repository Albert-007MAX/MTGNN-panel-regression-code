"""Train the public MTGNN panel-regression implementation.

The script consumes prepared local arrays only. It does not contain any
study-specific paths, identifiers, coordinates, empirical data, checkpoints,
or published results.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch

from src.mtgnn.data import load_dataset, load_target_scaler
from src.mtgnn.engine import MTGNNTrainer
from src.mtgnn.model import MTGNN


DEFAULT_CONFIG: dict[str, dict[str, Any]] = {
    "model": {
        "gcn_true": True,
        "build_adaptive_adj": True,
        "gcn_depth": 2,
        "dropout": 0.3,
        "subgraph_size": 20,
        "node_dim": 40,
        "dilation_exponential": 1,
        "conv_channels": 32,
        "residual_channels": 32,
        "skip_channels": 64,
        "end_channels": 128,
        "layers": 3,
        "propalpha": 0.05,
        "tanhalpha": 3.0,
    },
    "training": {
        "batch_size": 4,
        "epochs": 100,
        "learning_rate": 0.001,
        "weight_decay": 0.0001,
        "gradient_clip": 5.0,
        "num_splits": 1,
        "seed": 101,
    },
}


def _deep_update(base: dict[str, Any], update: dict[str, Any]) -> dict[str, Any]:
    for key, value in update.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _deep_update(base[key], value)
        else:
            base[key] = value
    return base


def load_config(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as stream:
        loaded = json.load(stream)
    if not isinstance(loaded, dict):
        raise ValueError("Configuration must be a JSON object")
    return _deep_update(copy.deepcopy(DEFAULT_CONFIG), loaded)


def set_reproducible_seed(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
    except TypeError:
        torch.use_deterministic_algorithms(True)


def select_device(requested: str | None) -> torch.device:
    if requested is None:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        print("CUDA was requested but is unavailable; falling back to CPU.")
        return torch.device("cpu")
    return device


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train MTGNN on prepared panel arrays")
    parser.add_argument("--data-dir", required=True, help="Directory with train.npz, val.npz, and test.npz")
    parser.add_argument("--output-dir", required=True, help="Directory for local checkpoints and metrics")
    parser.add_argument(
        "--config",
        default=str(Path(__file__).resolve().parent / "configs" / "panel_example.json"),
        help="JSON model/training configuration",
    )
    parser.add_argument("--target-scaler", default=None, help="Optional .npz with y_mean and y_std")
    parser.add_argument("--adjacency", default=None, help="Optional square .npy adjacency when adaptive graph is disabled")
    parser.add_argument("--device", default=None, help="Torch device, e.g. cuda:0 or cpu")
    parser.add_argument("--epochs", type=int, default=None, help="Override configuration epochs")
    parser.add_argument("--batch-size", type=int, default=None, help="Override configuration batch size")
    parser.add_argument("--seed", type=int, default=None, help="Override configuration random seed")
    parser.add_argument("--num-splits", type=int, default=None, help="Override graph node-sampling splits")
    return parser.parse_args()


def build_predefined_adjacency(
    path: str | None, num_nodes: int, device: torch.device, required: bool
) -> torch.Tensor | None:
    if path is None:
        if required:
            raise ValueError("--adjacency is required when build_adaptive_adj is false")
        return None
    adjacency = np.asarray(np.load(path, allow_pickle=False), dtype=np.float32)
    if adjacency.shape != (num_nodes, num_nodes):
        raise ValueError(
            f"Adjacency must have shape {(num_nodes, num_nodes)}, got {adjacency.shape}"
        )
    return torch.as_tensor(adjacency, device=device)


def train_epoch(
    trainer: MTGNNTrainer,
    loader,
    num_nodes: int,
    num_splits: int,
    rng: np.random.Generator,
    sample_adaptive_graph: bool,
) -> float:
    losses: list[float] = []
    for x, y in loader.get_iterator(shuffle=True, rng=rng):
        permutation = (
            rng.permutation(num_nodes) if sample_adaptive_graph else np.arange(num_nodes)
        )
        for subset in np.array_split(permutation, num_splits):
            node_indices = torch.as_tensor(subset, dtype=torch.long, device=trainer.device)
            losses.append(trainer.train_batch(x, y, node_indices=node_indices))
    return float(np.mean(losses))


def main() -> None:
    args = parse_args()
    config = load_config(Path(args.config))
    training = config["training"]
    if args.epochs is not None:
        training["epochs"] = args.epochs
    if args.batch_size is not None:
        training["batch_size"] = args.batch_size
    if args.seed is not None:
        training["seed"] = args.seed
    if args.num_splits is not None:
        training["num_splits"] = args.num_splits

    set_reproducible_seed(int(training["seed"]))
    rng = np.random.default_rng(int(training["seed"]))
    device = select_device(args.device)
    data = load_dataset(args.data_dir, int(training["batch_size"]))
    x_train = data["x_train"]
    y_train = data["y_train"]
    assert isinstance(x_train, np.ndarray) and isinstance(y_train, np.ndarray)
    input_steps, num_nodes, input_dim = x_train.shape[1:]
    if y_train.shape[1] != 1 or y_train.shape[3] != 1:
        raise ValueError("This release supports single-step, single-target regression: y=[samples, 1, nodes, 1]")
    if not 1 <= int(training["num_splits"]) <= num_nodes:
        raise ValueError("num_splits must be between 1 and the number of nodes")

    model_config = config["model"]
    if int(model_config["subgraph_size"]) > num_nodes:
        raise ValueError("subgraph_size cannot exceed the number of nodes")
    predefined_adjacency = build_predefined_adjacency(
        args.adjacency,
        num_nodes,
        device,
        required=bool(model_config["gcn_true"]) and not bool(model_config["build_adaptive_adj"]),
    )
    model = MTGNN(
        gcn_true=bool(model_config["gcn_true"]),
        buildA_true=bool(model_config["build_adaptive_adj"]),
        gcn_depth=int(model_config["gcn_depth"]),
        num_nodes=num_nodes,
        device=device,
        predefined_A=predefined_adjacency,
        dropout=float(model_config["dropout"]),
        subgraph_size=int(model_config["subgraph_size"]),
        node_dim=int(model_config["node_dim"]),
        dilation_exponential=int(model_config["dilation_exponential"]),
        conv_channels=int(model_config["conv_channels"]),
        residual_channels=int(model_config["residual_channels"]),
        skip_channels=int(model_config["skip_channels"]),
        end_channels=int(model_config["end_channels"]),
        seq_length=input_steps,
        in_dim=input_dim,
        out_dim=1,
        layers=int(model_config["layers"]),
        propalpha=float(model_config["propalpha"]),
        tanhalpha=float(model_config["tanhalpha"]),
        layer_norm_affline=True,
    )
    trainer = MTGNNTrainer(
        model=model,
        learning_rate=float(training["learning_rate"]),
        weight_decay=float(training["weight_decay"]),
        gradient_clip=float(training["gradient_clip"]),
        device=device,
    )
    scaler_path = args.target_scaler or str(Path(args.data_dir) / "target_scaler.npz")
    scaler = load_target_scaler(scaler_path if Path(scaler_path).exists() else None)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    resolved_config = {
        "model": model_config,
        "training": training,
        "inferred_data_shape": {
            "input_steps": int(input_steps),
            "num_nodes": int(num_nodes),
            "input_features": int(input_dim),
        },
        "device": str(device),
    }
    (output_dir / "resolved_config.json").write_text(
        json.dumps(resolved_config, indent=2), encoding="utf-8"
    )
    print(f"Device: {device}")
    print(f"Input shape: [samples, {input_steps}, {num_nodes}, {input_dim}]")
    print(f"Model parameters: {sum(parameter.numel() for parameter in model.parameters()):,}")

    best_epoch = 0
    best_validation_mae = float("inf")
    checkpoint_path = output_dir / "best_model.pt"
    for epoch in range(1, int(training["epochs"]) + 1):
        train_loss = train_epoch(
            trainer,
            data["train_loader"],
            num_nodes,
            int(training["num_splits"]),
            rng,
            sample_adaptive_graph=bool(model_config["build_adaptive_adj"]),
        )
        validation = trainer.evaluate(data["val_loader"].get_iterator(), scaler)
        print(
            f"Epoch {epoch:03d} | train scaled MAE={train_loss:.6f} | "
            f"val MAE={validation['MAE']:.6f} | val RMSE={validation['RMSE']:.6f} | "
            f"val R2={validation['R2']:.6f}"
        )
        if validation["MAE"] < best_validation_mae:
            best_validation_mae = validation["MAE"]
            best_epoch = epoch
            torch.save(
                {"model_state_dict": model.state_dict(), "model_config": model_config},
                checkpoint_path,
            )

    try:
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    except TypeError:
        checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    validation = trainer.evaluate(data["val_loader"].get_iterator(), scaler)
    test = trainer.evaluate(data["test_loader"].get_iterator(), scaler)
    metrics = {"best_epoch": best_epoch, "validation": validation, "test": test}
    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"Best epoch: {best_epoch}")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
