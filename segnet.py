
import torch
import torch.nn as nn


class SegNet(nn.Module):

    def __init__(self, num_classes=11):
        super().__init__()

        # Encoder
        self.enc1 = self.conv_block(3, 32, 32)
        self.enc2 = self.conv_block(32, 64, 64)
        self.enc3 = self.conv_block(64, 128, 128)
        self.enc4 = self.conv_block(128, 256, 256)

        self.pool = nn.MaxPool2d(
            kernel_size=2,
            stride=2,
            return_indices=True
        )

        # Decoder
        self.unpool = nn.MaxUnpool2d(
            kernel_size=2,
            stride=2
        )

        self.dec4 = self.conv_block(256, 128, 128)
        self.dec3 = self.conv_block(128, 64, 64)
        self.dec2 = self.conv_block(64, 32, 32)

        self.dec1 = nn.Sequential(
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, num_classes, kernel_size=3, padding=1)
        )

    @staticmethod
    def conv_block(in_channels, mid_channels, out_channels):
        return nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, 3, padding=1),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),

            nn.Conv2d(mid_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):

        # Encoder
        x = self.enc1(x)
        size1 = x.size()
        x, idx1 = self.pool(x)

        x = self.enc2(x)
        size2 = x.size()
        x, idx2 = self.pool(x)

        x = self.enc3(x)
        size3 = x.size()
        x, idx3 = self.pool(x)

        x = self.enc4(x)
        size4 = x.size()
        x, idx4 = self.pool(x)

        # Decoder
        x = self.unpool(x, idx4, output_size=size4)
        x = self.dec4(x)

        x = self.unpool(x, idx3, output_size=size3)
        x = self.dec3(x)

        x = self.unpool(x, idx2, output_size=size2)
        x = self.dec2(x)

        x = self.unpool(x, idx1, output_size=size1)
        x = self.dec1(x)

        return x
