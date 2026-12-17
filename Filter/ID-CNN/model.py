"""ID-CNN architecture shared by training and standalone inference."""
import torch
import torch.nn as nn


eps = 1e-7


class IDCNN(nn.Module):
    def __init__(self, channels=1, num_of_layers=6):
        super(IDCNN, self).__init__()
        kernel_size = 3
        padding = 1
        features = 64
        layers = [nn.Conv2d(in_channels=channels, out_channels=features, kernel_size=kernel_size, padding=padding, bias=False),
                  nn.ReLU(inplace=True)]
        for _ in range(num_of_layers):
            layers.append(nn.Conv2d(in_channels=features, out_channels=features, kernel_size=kernel_size, padding=padding, bias=False))
            layers.append(nn.BatchNorm2d(features))
            layers.append(nn.ReLU(inplace=True))
        layers.append(nn.Conv2d(in_channels=features, out_channels=channels, kernel_size=kernel_size, padding=padding, bias=False))
        layers.append(nn.ReLU(inplace=True))
        self.dncnn = nn.Sequential(*layers)

    def forward(self, x):
        x = x.unsqueeze(dim=1)
        out = self.dncnn(x) + eps
        out = torch.tanh(x / out)
        return out[:, 0, :, :]
