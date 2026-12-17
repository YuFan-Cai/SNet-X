"""SAR-DRN architecture shared by training and standalone inference."""
import torch.nn as nn


class DRN(nn.Module):
    def __init__(self, channels=1):
        super(DRN, self).__init__()
        features = 64
        self.layer_1 = nn.Sequential(nn.Conv2d(channels, features, kernel_size=3, stride=1, padding=1, dilation=1),
                                     nn.ReLU(True))
        self.layer_2 = nn.Sequential(nn.Conv2d(features, features, kernel_size=3, stride=1, padding=2, dilation=2),
                                     nn.ReLU(True),
                                     nn.Conv2d(features, features, kernel_size=3, stride=1, padding=3, dilation=3),
                                     nn.ReLU(True))
        self.layer_3 = nn.Sequential(nn.Conv2d(features, features, kernel_size=3, stride=1, padding=4, dilation=4),
                                     nn.ReLU(True))
        self.layer_4 = nn.Sequential(nn.Conv2d(features, features, kernel_size=3, stride=1, padding=3, dilation=3),
                                     nn.ReLU(True),
                                     nn.Conv2d(features, features, kernel_size=3, stride=1, padding=2, dilation=2),
                                     nn.ReLU(True))
        self.layer_5 = nn.Conv2d(features, channels, kernel_size=3, stride=1, padding=1, dilation=1)

    def forward(self, x):
        x = x.unsqueeze(dim=1)
        out = self.layer_1(x)
        out = self.layer_2(out) + out
        out = self.layer_3(out)
        out = self.layer_4(out) + out
        out = self.layer_5(out)
        return out[:, 0, :, :]
