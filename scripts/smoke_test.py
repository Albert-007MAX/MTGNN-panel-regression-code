"""Check that the public MTGNN architecture performs a finite forward pass."""

from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.mtgnn.model import MTGNN


def main() -> None:
    torch.manual_seed(101)
    model = MTGNN(
        gcn_true=True,
        buildA_true=True,
        gcn_depth=2,
        num_nodes=8,
        device=torch.device("cpu"),
        predefined_A=None,
        dropout=0.3,
        subgraph_size=4,
        node_dim=8,
        dilation_exponential=1,
        conv_channels=16,
        residual_channels=16,
        skip_channels=32,
        end_channels=32,
        seq_length=3,
        in_dim=3,
        out_dim=1,
        layers=3,
        propalpha=0.05,
        tanhalpha=3.0,
        layer_norm_affline=True,
    ).eval()
    x = torch.randn(2, 3, 8, 3)
    with torch.no_grad():
        output = model(x)
    expected_shape = (2, 1, 8, 1)
    if output.shape != expected_shape or not torch.isfinite(output).all():
        raise RuntimeError(f"Unexpected output: shape={tuple(output.shape)}")
    print(f"Architecture smoke test passed: output shape {expected_shape}")


if __name__ == "__main__":
    main()
