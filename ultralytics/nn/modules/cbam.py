#!/usr/bin/env python3
"""
CBAM (Convolutional Block Attention Module) for YOLO
CBAM包含两个子模块：
1. Channel Attention Module (CAM) - 通道注意力
2. Spatial Attention Module (SAM) - 空间注意力
"""

import torch
import torch.nn as nn


class ChannelAttention(nn.Module):
    """通道注意力模块"""
    def __init__(self, channels, reduction=16):
        super(ChannelAttention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)

        self.fc = nn.Sequential(
            nn.Conv2d(channels, channels // reduction, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // reduction, channels, 1, bias=False)
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = self.fc(self.avg_pool(x))
        max_out = self.fc(self.max_pool(x))
        out = avg_out + max_out
        return self.sigmoid(out)


class SpatialAttention(nn.Module):
    """空间注意力模块"""
    def __init__(self, kernel_size=7):
        super(SpatialAttention, self).__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        x = torch.cat([avg_out, max_out], dim=1)
        x = self.conv(x)
        return self.sigmoid(x)


class CBAM(nn.Module):
    """CBAM模块 - 结合通道注意力和空间注意力"""
    def __init__(self, channels, reduction=16, kernel_size=7):
        super(CBAM, self).__init__()
        self.channel_attention = ChannelAttention(channels, reduction)
        self.spatial_attention = SpatialAttention(kernel_size)

    def forward(self, x):
        x = x * self.channel_attention(x)
        x = x * self.spatial_attention(x)
        return x


def add_cbam_to_ultralytics():
    """将CBAM注册到ultralytics模块"""
    import ultralytics.nn.modules as modules

    if not hasattr(modules, 'CBAM'):
        modules.CBAM = CBAM

    if 'CBAM' not in modules.__all__:
        modules.__all__ = tuple(list(modules.__all__) + ['CBAM'])

    print("✓ CBAM模块已成功注册到ultralytics")


if __name__ == '__main__':
    test_tensor = torch.randn(1, 512, 20, 20)
    cbam = CBAM(channels=512)
    output = cbam(test_tensor)
    print(f"输入形状: {test_tensor.shape}")
    print(f"输出形状: {output.shape}")
    print("CBAM模块测试通过！")

    add_cbam_to_ultralytics()
