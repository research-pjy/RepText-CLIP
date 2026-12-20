"""Ultra-light structurally re-parameterizable OCR vision backbone."""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.blocks import RepStripConvBlock


class RepOCRBackbone(nn.Module):
    """RepStripConv backbone tailored for horizontal OCR strips (32x128).

    Default configuration (~5.4M deploy parameters):
      - stage_channels = (64, 128, 256, 384, 384)
      - stage_blocks   = (2, 3, 3, 2, 1)
      - stage_strides  = ((2, 2), (2, 2), (2, 1), (2, 1), (2, 1))

    Height progression: 32 -> 16 -> 8 -> 4 -> 2 -> 1
    Width progression:  128 -> 64 -> 32 -> 32 -> 32 -> 32  (T = 32)
    """

    def __init__(
        self,
        in_channels: int = 3,
        stage_channels: Sequence[int] = (64, 128, 256, 384, 384),
        stage_blocks: Sequence[int] = (2, 3, 3, 2, 1),
        stage_strides: Sequence[tuple[int, int] | int] = (
            (2, 2),
            (2, 2),
            (2, 1),
            (2, 1),
            (2, 1),
        ),
        deploy: bool = False,
    ) -> None:
        super().__init__()
        if not (len(stage_channels) == len(stage_blocks) == len(stage_strides)):
            raise ValueError(
                "stage_channels, stage_blocks, and stage_strides must have equal length."
            )

        self.in_channels = int(in_channels)
        self.stage_channels = tuple(int(c) for c in stage_channels)
        self.stage_blocks = tuple(int(b) for b in stage_blocks)
        self.stage_strides = tuple(
            (s, s) if isinstance(s, int) else (int(s[0]), int(s[1])) for s in stage_strides
        )
        self.out_channels = self.stage_channels[-1]
        self.deploy = bool(deploy)

        layers: list[nn.Module] = []
        cur_ch = self.in_channels
        for out_ch, num_blocks, stride in zip(
            self.stage_channels, self.stage_blocks, self.stage_strides
        ):
            for block_idx in range(num_blocks):
                block_stride = stride if block_idx == 0 else (1, 1)
                layers.append(
                    RepStripConvBlock(
                        in_channels=cur_ch,
                        out_channels=out_ch,
                        stride=block_stride,
                        deploy=self.deploy,
                        act=True,
                    )
                )
                cur_ch = out_ch

        self.stages = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return horizontal sequence features ``[B, T, C]`` and pooled feature ``[B, C]``."""
        feat = self.stages(x)
        if feat.shape[2] != 1:
            feat = F.adaptive_avg_pool2d(feat, (1, feat.shape[3]))
        seq_feat = feat.squeeze(2).transpose(1, 2).contiguous()  # [B, T, C]
        pooled_feat = seq_feat.mean(dim=1)  # [B, C]
        return seq_feat, pooled_feat

    def switch_to_deploy(self) -> None:
        """Recursively fuse all RepStripConvBlock submodules for deployment."""
        if self.deploy:
            return
        for module in self.modules():
            if isinstance(module, RepStripConvBlock):
                module.switch_to_deploy()
        self.deploy = True
