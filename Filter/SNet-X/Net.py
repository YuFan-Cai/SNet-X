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


class Block_A(nn.Module):
    def __init__(self, in_channel, out_channel, kernel_size=3, dilation=1, act=True):
        super(Block_A, self).__init__()
        self.kernel = CONV_A(in_channel, out_channel, kernel_size, dilation)

        self.key = act
        if act:
            self.act = nn.ReLU(True)

    def forward(self, x):
        out = self.kernel(x)

        if self.key:
            out = self.act(out)
        return out


class Block_B(nn.Module):
    def __init__(self, in_channel, out_channel, kernel_size=3, dilation=1, act=True):
        super(Block_B, self).__init__()
        self.kernel = CONV_B(in_channel, out_channel, kernel_size, dilation)

        self.key = act
        if act:
            self.act = nn.ReLU(True)

    def forward(self, x):
        out = self.kernel(x)

        if self.key:
            out = self.act(out)
        return out


class SD_A(nn.Module):
    def __init__(self, channels):
        super(SD_A, self).__init__()
        num_of_layers = 15
        Feature = 64
        D = [1, 1, 1, 2, 2, 2, 3, 3, 3, 2, 2, 2, 1, 1, 1]

        layers = [Block_A(in_channel=channels, out_channel=Feature)]
        for i in range(num_of_layers):
            layers.append(Block_A(in_channel=Feature, out_channel=Feature, dilation=D[i]))
        layers.append(Block_A(in_channel=Feature, out_channel=channels, act=False))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        x = self.net(x)
        return x


class SD_B(nn.Module):
    def __init__(self, channels):
        super(SD_B, self).__init__()
        num_of_layers = 15
        Feature = 64
        D = [1, 1, 1, 2, 2, 2, 3, 3, 3, 2, 2, 2, 1, 1, 1]

        layers = [Block_B(in_channel=channels, out_channel=Feature)]
        for i in range(num_of_layers):
            layers.append(Block_B(in_channel=Feature, out_channel=Feature, dilation=D[i]))
        layers.append(Block_B(in_channel=Feature, out_channel=channels, act=False))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        x = self.net(x)
        return x


class Mixer(nn.Module):
    def __init__(self):
        super(Mixer, self).__init__()
        self.model_A = SD_A(channels=1)
        self.model_B = SD_B(channels=1)

    def forward(self, x, key=False):
        x = x.unsqueeze(dim=1)
        clean_A = self.model_A(x)
        if key:
            clean_B = self.model_B(x)
            return clean_A[:, 0, :, :], clean_B[:, 0, :, :]
        else:
            return clean_A[:, 0, :, :]


class Apply(nn.Module):
    def __init__(self):
        super(Apply, self).__init__()
        self.model_A = SD_A(channels=1)

    def forward(self, x):
        x = x.unsqueeze(dim=1)
        clean = self.model_A(x)
        return clean[:, 0, :, :]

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
