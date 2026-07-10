"""Run the public training entry point with temporary synthetic arrays only."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np


ROOT = Path(__file__).resolve().parents[1]


def write_split(directory: Path, name: str, samples: int, rng: np.random.Generator) -> None:
    x = rng.normal(size=(samples, 3, 8, 3)).astype(np.float32)
    y = rng.normal(size=(samples, 1, 8, 1)).astype(np.float32)
    np.savez(directory / f"{name}.npz", x=x, y=y)


def main() -> None:
    rng = np.random.default_rng(101)
    config = {
        "model": {
            "subgraph_size": 4,
            "node_dim": 8,
            "conv_channels": 16,
            "residual_channels": 16,
            "skip_channels": 32,
            "end_channels": 32,
        },
        "training": {"batch_size": 2, "epochs": 1, "num_splits": 1, "seed": 101},
    }
    with tempfile.TemporaryDirectory(prefix="mtgnn_public_smoke_") as temporary_directory:
        temporary_directory = Path(temporary_directory)
        data_directory = temporary_directory / "data"
        output_directory = temporary_directory / "output"
        data_directory.mkdir()
        write_split(data_directory, "train", 6, rng)
        write_split(data_directory, "val", 4, rng)
        write_split(data_directory, "test", 4, rng)
        config_path = temporary_directory / "config.json"
        config_path.write_text(json.dumps(config), encoding="utf-8")
        subprocess.run(
            [
                sys.executable,
                str(ROOT / "train.py"),
                "--config",
                str(config_path),
                "--data-dir",
                str(data_directory),
                "--output-dir",
                str(output_directory),
                "--device",
                "cpu",
            ],
            check=True,
            cwd=ROOT,
        )
        for filename in ("best_model.pt", "metrics.json", "resolved_config.json"):
            if not (output_directory / filename).is_file():
                raise RuntimeError(f"Missing expected training output: {filename}")
    print("Training smoke test passed with temporary synthetic data.")


if __name__ == "__main__":
    main()
