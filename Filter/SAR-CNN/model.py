"""SAR-CNN architecture shared by training and standalone inference."""
import torch.nn as nn


class DnCNN(nn.Module):
    def __init__(self, channels=1):
        super(DnCNN, self).__init__()
        features = 64
        num_of_layers = 17
        layers = [nn.Conv2d(channels, features, kernel_size=3, stride=1, padding=1, bias=False),
                  nn.ReLU(True)]
        for _ in range(num_of_layers - 2):
            layers.append(nn.Conv2d(features, features, kernel_size=3, padding=1, bias=False))
            layers.append(nn.BatchNorm2d(features))
            layers.append(nn.ReLU(True))
        layers.append(nn.Conv2d(features, channels, kernel_size=3, stride=1, padding=1, bias=False))
        self.dncnn = nn.Sequential(*layers)

    def forward(self, x):
        x = x.unsqueeze(dim=1)
        out = self.dncnn(x)
        return out[:, 0, :, :]
