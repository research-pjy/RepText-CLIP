"""Structurally re-parameterizable convolutional blocks for RepText-CLIP."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def _to_2tuple(value: int | tuple[int, int]) -> tuple[int, int]:
    if isinstance(value, int):
        return (value, value)
    if len(value) == 2:
        return (int(value[0]), int(value[1]))
    raise ValueError(f"Expected int or 2-tuple, got {value!r}")


class RepStripConvBlock(nn.Module):
    """Multi-branch strip convolution block with exact algebraic fusion.

    During training (``deploy=False``), computes the sum of parallel branches:
      - 3x3 conv + BatchNorm
      - 1x1 conv + BatchNorm
      - 1x3 horizontal strip conv + BatchNorm
      - 3x1 vertical strip conv + BatchNorm
      - identity BatchNorm (only when ``in_channels == out_channels`` and ``stride == (1, 1)``)

    Calling :meth:`switch_to_deploy` algebraically fuses every branch into a
    single 3x3 ``nn.Conv2d`` with bias and deletes the training branches.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: int | tuple[int, int] = 1,
        groups: int = 1,
        deploy: bool = False,
        act: bool = True,
    ) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.stride = _to_2tuple(stride)
        self.groups = int(groups)
        self.deploy = bool(deploy)
        self.nonlinearity = nn.SiLU(inplace=True) if act else nn.Identity()

        if self.in_channels % self.groups != 0 or self.out_channels % self.groups != 0:
            raise ValueError(
                f"in_channels ({self.in_channels}) and out_channels ({self.out_channels}) "
                f"must be divisible by groups ({self.groups})."
            )

        if self.deploy:
            self.rbr_reparam = nn.Conv2d(
                self.in_channels,
                self.out_channels,
                kernel_size=3,
                stride=self.stride,
                padding=1,
                groups=self.groups,
                bias=True,
            )
        else:
            self.rbr_3x3 = nn.Sequential(
                nn.Conv2d(
                    self.in_channels,
                    self.out_channels,
                    kernel_size=(3, 3),
                    stride=self.stride,
                    padding=(1, 1),
                    groups=self.groups,
                    bias=False,
                ),
                nn.BatchNorm2d(self.out_channels),
            )
            self.rbr_1x1 = nn.Sequential(
                nn.Conv2d(
                    self.in_channels,
                    self.out_channels,
                    kernel_size=(1, 1),
                    stride=self.stride,
                    padding=(0, 0),
                    groups=self.groups,
                    bias=False,
                ),
                nn.BatchNorm2d(self.out_channels),
            )
            self.rbr_1x3 = nn.Sequential(
                nn.Conv2d(
                    self.in_channels,
                    self.out_channels,
                    kernel_size=(1, 3),
                    stride=self.stride,
                    padding=(0, 1),
                    groups=self.groups,
                    bias=False,
                ),
                nn.BatchNorm2d(self.out_channels),
            )
            self.rbr_3x1 = nn.Sequential(
                nn.Conv2d(
                    self.in_channels,
                    self.out_channels,
                    kernel_size=(3, 1),
                    stride=self.stride,
                    padding=(1, 0),
                    groups=self.groups,
                    bias=False,
                ),
                nn.BatchNorm2d(self.out_channels),
            )
            if self.out_channels == self.in_channels and self.stride == (1, 1):
                self.rbr_identity: nn.BatchNorm2d | None = nn.BatchNorm2d(self.in_channels)
            else:
                self.rbr_identity = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.deploy:
            return self.nonlinearity(self.rbr_reparam(x))

        out = (
            self.rbr_3x3(x)
            + self.rbr_1x1(x)
            + self.rbr_1x3(x)
            + self.rbr_3x1(x)
        )
        if self.rbr_identity is not None:
            out = out + self.rbr_identity(x)
        return self.nonlinearity(out)

    def _fuse_conv_bn(self, branch: nn.Sequential) -> tuple[torch.Tensor, torch.Tensor]:
        conv: nn.Conv2d = branch[0]
        bn: nn.BatchNorm2d = branch[1]
        kernel = conv.weight.double()
        running_mean = bn.running_mean.double()
        running_var = bn.running_var.double()
        gamma = bn.weight.double()
        beta = bn.bias.double()
        std = (running_var + bn.eps).sqrt()
        scale = (gamma / std).reshape(-1, 1, 1, 1)
        fused_k = kernel * scale
        fused_b = beta - running_mean * gamma / std
        return fused_k, fused_b

    def _fuse_identity_bn(self, bn: nn.BatchNorm2d) -> tuple[torch.Tensor, torch.Tensor]:
        input_dim = self.in_channels // self.groups
        kernel = torch.zeros(
            (self.in_channels, input_dim, 3, 3),
            dtype=torch.float64,
            device=bn.weight.device,
        )
        for i in range(self.in_channels):
            kernel[i, i % input_dim, 1, 1] = 1.0
        running_mean = bn.running_mean.double()
        running_var = bn.running_var.double()
        gamma = bn.weight.double()
        beta = bn.bias.double()
        std = (running_var + bn.eps).sqrt()
        scale = (gamma / std).reshape(-1, 1, 1, 1)
        fused_k = kernel * scale
        fused_b = beta - running_mean * gamma / std
        return fused_k, fused_b

    def get_equivalent_kernel_bias(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute fused 3x3 (kernel, bias) equivalent to all training branches."""
        if self.deploy:
            return self.rbr_reparam.weight.detach().clone(), self.rbr_reparam.bias.detach().clone()

        target_dtype = self.rbr_3x3[0].weight.dtype

        k3x3, b3x3 = self._fuse_conv_bn(self.rbr_3x3)
        k1x1, b1x1 = self._fuse_conv_bn(self.rbr_1x1)
        k1x3, b1x3 = self._fuse_conv_bn(self.rbr_1x3)
        k3x1, b3x1 = self._fuse_conv_bn(self.rbr_3x1)

        # Pad smaller kernels symmetrically into 3x3 support: (left, right, top, bottom)
        k1x1 = F.pad(k1x1, [1, 1, 1, 1])
        k1x3 = F.pad(k1x3, [0, 0, 1, 1])
        k3x1 = F.pad(k3x1, [1, 1, 0, 0])

        kernel = k3x3 + k1x1 + k1x3 + k3x1
        bias = b3x3 + b1x1 + b1x3 + b3x1

        if self.rbr_identity is not None:
            kid, bid = self._fuse_identity_bn(self.rbr_identity)
            kernel = kernel + kid
            bias = bias + bid

        return kernel.to(dtype=target_dtype), bias.to(dtype=target_dtype)

    def switch_to_deploy(self) -> None:
        """Fuse all branches into a single 3x3 Conv2d and remove training branches."""
        if self.deploy:
            return

        kernel, bias = self.get_equivalent_kernel_bias()
        ref_weight = self.rbr_3x3[0].weight
        self.rbr_reparam = nn.Conv2d(
            self.in_channels,
            self.out_channels,
            kernel_size=3,
            stride=self.stride,
            padding=1,
            groups=self.groups,
            bias=True,
        ).to(device=ref_weight.device, dtype=ref_weight.dtype)

        with torch.no_grad():
            self.rbr_reparam.weight.copy_(kernel)
            self.rbr_reparam.bias.copy_(bias)

        for attr in ("rbr_3x3", "rbr_1x1", "rbr_1x3", "rbr_3x1", "rbr_identity"):
            if hasattr(self, attr):
                delattr(self, attr)

        self.deploy = True
