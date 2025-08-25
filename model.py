
import torch
import torch.nn as nn
import torch.nn.functional as F


class SaliencyNet(nn.Module):
    """
    Shallow + Deep CNN for Saliency Prediction
    Based on: Pan et al., CVPR 2016
    """

    def __init__(self):
        super(SaliencyNet, self).__init__()

        self.conv1 = nn.Conv2d(3, 48, kernel_size=7, stride=1, padding=3)
        self.norm1 = nn.LocalResponseNorm(5, alpha=0.0001, beta=0.75)
        self.pool1 = nn.MaxPool2d(kernel_size=3, stride=2)

        self.conv2 = nn.Conv2d(48, 128, kernel_size=5, stride=1, padding=2)
        self.pool2 = nn.MaxPool2d(kernel_size=3, stride=2)

        self.conv3 = nn.Conv2d(128, 256, kernel_size=3, stride=1, padding=1)
        self.conv4 = nn.Conv2d(256, 256, kernel_size=5, stride=1, padding=2)
        self.conv5 = nn.Conv2d(256, 256, kernel_size=5, stride=1, padding=2)
        self.conv6 = nn.Conv2d(256, 128, kernel_size=7, stride=1, padding=3)
        self.conv7 = nn.Conv2d(128, 64, kernel_size=11, stride=1, padding=5)
        self.conv8 = nn.Conv2d(64, 16, kernel_size=11, stride=1, padding=5)
        self.conv9 = nn.Conv2d(16, 1, kernel_size=13, stride=1, padding=6)

        # Upsampling to original image size
        self.deconv = nn.ConvTranspose2d(1, 1, kernel_size=8, stride=4, padding=2, bias=False)

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = self.norm1(x)
        x = self.pool1(x)

        x = F.relu(self.conv2(x))
        x = self.pool2(x)

        x = F.relu(self.conv3(x))
        x = F.relu(self.conv4(x))
        x = F.relu(self.conv5(x))
        x = F.relu(self.conv6(x))
        x = F.relu(self.conv7(x))
        x = F.relu(self.conv8(x))
        x = F.relu(self.conv9(x))

        x = self.deconv(x)
        return x


def init_weights(module, std=1e-5):
    """
    Initialize weights:
    - Conv2d layers: He initialization
    - ConvTranspose2d: Normal distribution
    """
    if isinstance(module, nn.Conv2d):
        nn.init.kaiming_normal_(module.weight, nonlinearity="relu")
        if module.bias is not None:
            nn.init.constant_(module.bias, 0)

    elif isinstance(module, nn.ConvTranspose2d):
        nn.init.normal_(module.weight, mean=0, std=std)
