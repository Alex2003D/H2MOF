"""RetNetV2 architecture for voxel inputs."""

from __future__ import annotations

import torch
import torch.nn as nn


def _conv3d_block(
    in_channels: int,
    out_channels: int,
    kernel_size: int = 3,
    stride: int = 1,
    padding: int = 1,
    padding_mode: str = "circular",
) -> nn.Sequential:
    """Conv3d → BatchNorm3d → LeakyReLU."""
    return nn.Sequential(
        nn.Conv3d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            padding_mode=padding_mode,
            bias=False,
        ),
        nn.BatchNorm3d(num_features=out_channels),
        nn.LeakyReLU(inplace=True),
    )


class RetNetV2(nn.Module):
    """Compact 3D CNN for voxel inputs of shape ``(B, 1, G, G, G)``."""

    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            _conv3d_block(1, 16),
            _conv3d_block(16, 32, stride=2),
            _conv3d_block(32, 64),
            _conv3d_block(64, 64, stride=2),
            _conv3d_block(64, 64),
            _conv3d_block(64, 64, stride=2),
        )

        self.head = nn.Sequential(
            nn.AdaptiveAvgPool3d(1),
            nn.Flatten(1),
            nn.Dropout(0.15),
            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.LeakyReLU(inplace=True),
            nn.Linear(32, 1),
        )

        self.apply(_kaiming_init)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        return self.head(x)

    @torch.no_grad()
    def set_output_bias(self, target_mean: float) -> None:
        """Set the final-layer bias to the training-target mean."""
        self.head[-1].bias.fill_(float(target_mean))


@torch.no_grad()
def _kaiming_init(m: nn.Module) -> None:
    """Kaiming normal init for Conv3d/Linear layers (matched to LeakyReLU)."""
    if isinstance(m, (nn.Conv3d, nn.Linear)):
        nn.init.kaiming_normal_(m.weight, a=0.01, nonlinearity="leaky_relu")
        if m.bias is not None:
            nn.init.zeros_(m.bias)
    elif isinstance(m, (nn.BatchNorm1d, nn.BatchNorm3d)):
        nn.init.ones_(m.weight)
        nn.init.zeros_(m.bias)
