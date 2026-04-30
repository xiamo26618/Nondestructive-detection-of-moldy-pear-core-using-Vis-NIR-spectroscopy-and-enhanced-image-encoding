import torch
from torch import nn
import torch.nn.functional as F
from torchsummary import summary


class HardSwish(nn.Module):
    """Hard Swish激活函数 (MobileNetV3专用)"""

    def forward(self, x):
        # 使用 F.relu6 替代 torch.relu6
        return x * F.relu6(x + 3) / 6


class HardSigmoid(nn.Module):
    """Hard Sigmoid激活函数"""

    def forward(self, x):
        return F.relu6(x + 3) / 6


class SEBlock(nn.Module):
    """Squeeze-and-Excitation模块"""

    def __init__(self, in_channels, reduction=4):
        super(SEBlock, self).__init__()
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, in_channels // reduction, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels // reduction, in_channels, 1),
            HardSigmoid()
        )

    def forward(self, x):
        return x * self.se(x)


class InvertedResidual(nn.Module):
    """倒残差块 (MobileNetV3的核心模块)"""

    def __init__(self, in_channels, exp_channels, out_channels, kernel_size,
                 stride, use_se, activation):
        super(InvertedResidual, self).__init__()
        self.use_residual = (stride == 1 and in_channels == out_channels)

        # 激活函数
        if activation == 'HS':
            act = HardSwish()
        else:
            act = nn.ReLU(inplace=True)

        layers = []

        # 1. Expansion (1x1卷积扩展通道)
        if exp_channels != in_channels:
            layers.append(nn.Conv2d(in_channels, exp_channels, 1, bias=False))
            layers.append(nn.BatchNorm2d(exp_channels))
            layers.append(act)

        # 2. Depthwise (深度卷积)
        layers.append(nn.Conv2d(exp_channels, exp_channels, kernel_size,
                                stride, kernel_size // 2, groups=exp_channels, bias=False))
        layers.append(nn.BatchNorm2d(exp_channels))
        layers.append(act)

        # 3. SE模块
        if use_se:
            layers.append(SEBlock(exp_channels))

        # 4. Projection (1x1卷积降维)
        layers.append(nn.Conv2d(exp_channels, out_channels, 1, bias=False))
        layers.append(nn.BatchNorm2d(out_channels))

        self.conv = nn.Sequential(*layers)

    def forward(self, x):
        if self.use_residual:
            return x + self.conv(x)
        else:
            return self.conv(x)


class MobileNetV3(nn.Module):
    """标准MobileNetV3-Small (三分类)"""

    def __init__(self, num_classes=3, width_mult=1.0):
        super(MobileNetV3, self).__init__()

        # 第一层卷积
        input_channel = self._make_divisible(16 * width_mult)
        self.conv1 = nn.Sequential(
            nn.Conv2d(3, input_channel, 3, 2, 1, bias=False),
            nn.BatchNorm2d(input_channel),
            HardSwish()
        )

        # MobileNetV3-Small配置
        # [in, exp, out, kernel, stride, SE, activation]
        self.config = [
            [16, 16, 16, 3, 2, True, 'RE'],  # 112x112 -> 56x56
            [16, 72, 24, 3, 2, False, 'RE'],  # 56x56 -> 28x28
            [24, 88, 24, 3, 1, False, 'RE'],  # 28x28 -> 28x28
            [24, 96, 40, 5, 2, True, 'HS'],  # 28x28 -> 14x14
            [40, 240, 40, 5, 1, True, 'HS'],  # 14x14 -> 14x14
            [40, 240, 40, 5, 1, True, 'HS'],  # 14x14 -> 14x14
            [40, 120, 48, 5, 1, True, 'HS'],  # 14x14 -> 14x14
            [48, 144, 48, 5, 1, True, 'HS'],  # 14x14 -> 14x14
            [48, 288, 96, 5, 2, True, 'HS'],  # 14x14 -> 7x7
            [96, 576, 96, 5, 1, True, 'HS'],  # 7x7 -> 7x7
            [96, 576, 96, 5, 1, True, 'HS'],  # 7x7 -> 7x7
        ]

        # 构建倒残差块
        layers = []
        for in_c, exp_c, out_c, k, s, se, act in self.config:
            in_c = self._make_divisible(in_c * width_mult)
            exp_c = self._make_divisible(exp_c * width_mult)
            out_c = self._make_divisible(out_c * width_mult)
            layers.append(InvertedResidual(in_c, exp_c, out_c, k, s, se, act))

        self.features = nn.Sequential(*layers)

        # 最后的卷积层
        last_channel = self._make_divisible(576 * width_mult)
        self.conv2 = nn.Sequential(
            nn.Conv2d(self._make_divisible(96 * width_mult), last_channel, 1, bias=False),
            nn.BatchNorm2d(last_channel),
            HardSwish()
        )

        # 分类头
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Linear(last_channel, 1024),
            HardSwish(),
            nn.Dropout(0.18),
            nn.Linear(1024, num_classes)
        )

        self._initialize_weights()

    def _make_divisible(self, v, divisor=8, min_value=None):
        """确保通道数可被divisor整除"""
        if min_value is None:
            min_value = divisor
        new_v = max(min_value, int(v + divisor / 2) // divisor * divisor)
        if new_v < 0.9 * v:
            new_v += divisor
        return new_v

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        x = self.conv1(x)
        x = self.features(x)
        x = self.conv2(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("=" * 70)
    print("MobileNetV3-Small (输入: 224x224, 三分类)")
    print("=" * 70)

    # 三分类模型
    model = MobileNetV3(num_classes=3, width_mult=1.0).to(device)

    try:
        summary(model, (3, 224, 224))
    except:
        print("torchsummary不可用，使用手动统计")

    # 测试
    x = torch.randn(2, 3, 224, 224).to(device)
    output = model(x)
    print(f"\n输入形状: {x.shape}")
    print(f"输出形状: {output.shape}")

    # 参数量
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\n总参数量: {total_params:,}")
    print(f"可训练参数: {trainable_params:,}")

    print("\n✅ MobileNetV3-Small 三分类模型测试成功！")
