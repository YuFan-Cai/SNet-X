"""SNet-X with differentiable Conv-X kernels and unchanged state_dict keys."""
from copy import deepcopy

import torch
import torch.nn as nn
import torch.nn.functional as F


class _ConvX(nn.Module):
    def __init__(self, in_channel, out_channel, kernel_size=3, dilation=1):
        super().__init__()
        if kernel_size < 1 or kernel_size % 2 == 0 or dilation < 1:
            raise ValueError("Conv-X requires a positive odd kernel and positive dilation")
        self.size = kernel_size
        self.dilation = dilation
        self.radius = kernel_size // 2 * dilation
        self.pad = nn.ReplicationPad2d(self.radius)
        self.kernel = kernel_size * kernel_size
        # Preserve the released checkpoint's (input, tap, output) layout.
        self.linear = nn.Linear(in_channel, out_channel, bias=False)
        self.weight = nn.Parameter(torch.empty(in_channel, self.kernel, out_channel))
        for param in (self.linear.weight, self.weight):
            nn.init.xavier_uniform_(param, gain=nn.init.calculate_gain("relu"))

    def forward(self, x):
        return F.conv2d(self.pad(x), self.effective_weight(), dilation=self.dilation)

    @torch.no_grad()
    def freeze_kernel(self):
        """Materialize a fixed kernel for inference only."""
        weight = self.effective_weight()
        layer = nn.Conv2d(weight.shape[1], weight.shape[0], self.size,
                          padding=self.radius, dilation=self.dilation,
                          padding_mode="replicate", bias=False,
                          device=weight.device, dtype=weight.dtype)
        layer.weight.copy_(weight)
        return layer.requires_grad_(False)


class CONV_A(_ConvX):
    """LMMSE-Conv: distribute the mean term equally over all taps."""

    def effective_weight(self):
        w = self.weight.permute(2, 0, 1)
        correction = (self.linear.weight - w.sum(-1)) / self.kernel
        return (w + correction.unsqueeze(-1)).unflatten(-1, (self.size, self.size)).contiguous()


class CONV_B(_ConvX):
    """Diffusion-Conv: only the center tap receives the correction."""

    def effective_weight(self):
        w = self.weight.permute(2, 0, 1)
        center = self.kernel // 2
        # The original center multiplies x_center - x_center and cancels.
        left, right = w[..., :center], w[..., center + 1:]
        middle = self.linear.weight - left.sum(-1) - right.sum(-1)
        return torch.cat((left, middle.unsqueeze(-1), right), -1).unflatten(
            -1, (self.size, self.size)).contiguous()


class _Block(nn.Module):
    """A Conv-X layer with an optional activation."""

    def __init__(self, in_channel, out_channel, kernel_size=3, dilation=1, act=True):
        super().__init__()
        self.kernel = self.kernel_type(in_channel, out_channel, kernel_size, dilation)
        self.act = nn.ReLU(inplace=True) if act else nn.Identity()

    def forward(self, x):
        return self.act(self.kernel(x))


class Block_A(_Block):
    kernel_type = CONV_A


class Block_B(_Block):
    kernel_type = CONV_B


class _Branch(nn.Module):
    """Shared 17-layer layout. Keep net.<index>.kernel for released weights."""

    def __init__(self, channels):
        super().__init__()
        block = self.block_type
        features = 64
        hidden_dilations = (1, 1, 1, 2, 2, 2, 3, 3, 3, 2, 2, 2, 1, 1, 1)

        layers = [block(channels, features)]
        for dilation in hidden_dilations:
            layers.append(block(features, features, dilation=dilation))
        layers.append(block(features, channels, act=False))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class SD_A(_Branch):
    block_type = Block_A


class SD_B(_Branch):
    block_type = Block_B


class Mixer(nn.Module):
    def __init__(self):
        super().__init__()
        self.model_A = SD_A(channels=1)
        self.model_B = SD_B(channels=1)

    def forward(self, x, key=False):
        """Set key=True during joint training to also return the auxiliary output."""
        x = x.unsqueeze(dim=1)
        main = self.model_A(x)[:, 0]
        if key:
            return main, self.model_B(x)[:, 0]
        return main


class Apply(nn.Module):
    def __init__(self):
        super().__init__()
        self.model_A = SD_A(channels=1)

    def forward(self, x):
        return self.model_A(x.unsqueeze(1))[:, 0]

    @torch.no_grad()
    def fused(self):
        """Return an independent eval-only copy, with no per-tile folding."""
        result = deepcopy(self).eval()
        for block in result.model_A.net:
            block.kernel = block.kernel.freeze_kernel()
        return result.requires_grad_(False)

    @property
    def halo(self):
        # Sum of all per-layer radii for this stride-1 network (29 pixels).
        return sum(layer.kernel.padding[0] if isinstance(layer.kernel, nn.Conv2d)
                   else layer.kernel.radius for layer in self.model_A.net)
