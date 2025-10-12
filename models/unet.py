# models/unet.py
import torch
import torch.nn as nn


def conv_block(in_ch, out_ch):
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, 3, padding=1),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_ch, out_ch, 3, padding=1),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
    )

class UNet(nn.Module):
    def __init__(self, in_channels=3, num_classes=2, base=32):
        super().__init__()
        self.down1 = conv_block(in_channels, base)
        self.pool1 = nn.MaxPool2d(2)
        self.down2 = conv_block(base, base*2)
        self.pool2 = nn.MaxPool2d(2)
        self.down3 = conv_block(base*2, base*4)
        self.pool3 = nn.MaxPool2d(2)
        self.down4 = conv_block(base*4, base*8)
        self.pool4 = nn.MaxPool2d(2)

        self.bottleneck = conv_block(base*8, base*16)

        self.up4 = nn.ConvTranspose2d(base*16, base*8, 2, stride=2)
        self.dec4 = conv_block(base*16, base*8)
        self.up3 = nn.ConvTranspose2d(base*8, base*4, 2, stride=2)
        self.dec3 = conv_block(base*8, base*4)
        self.up2 = nn.ConvTranspose2d(base*4, base*2, 2, stride=2)
        self.dec2 = conv_block(base*4, base*2)
        self.up1 = nn.ConvTranspose2d(base*2, base, 2, stride=2)
        self.dec1 = conv_block(base*2, base)

        self.head = nn.Conv2d(base, num_classes, 1)

    def forward(self, x):
        d1 = self.down1(x)
        d2 = self.down2(self.pool1(d1))
        d3 = self.down3(self.pool2(d2))
        d4 = self.down4(self.pool3(d3))
        bn = self.bottleneck(self.pool4(d4))
        u4 = self.up4(bn)
        c4 = torch.cat([u4, d4], dim=1)
        c4 = self.dec4(c4)
        u3 = self.up3(c4)
        c3 = torch.cat([u3, d3], dim=1)
        c3 = self.dec3(c3)
        u2 = self.up2(c3)
        c2 = torch.cat([u2, d2], dim=1)
        c2 = self.dec2(c2)
        u1 = self.up1(c2)
        c1 = torch.cat([u1, d1], dim=1)
        c1 = self.dec1(c1)
        return self.head(c1)
