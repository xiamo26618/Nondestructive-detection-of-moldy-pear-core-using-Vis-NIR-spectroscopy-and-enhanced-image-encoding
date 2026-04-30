import torch
import torch.utils.data as Data
from torchvision import transforms
from torchvision.datasets import ImageFolder
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt
import os

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False


# 🔥 复制训练代码中的模型定义（保持完全一致）
class HardSwish(nn.Module):
    """Hard Swish激活函数 (MobileNetV3专用)"""
    def forward(self, x):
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


class MobileNetV3Large(nn.Module):
    """标准MobileNetV3-Large (三分类)"""
    def __init__(self, num_classes=3, width_mult=1.0):
        super(MobileNetV3Large, self).__init__()

        # 第一层卷积
        input_channel = self._make_divisible(16 * width_mult)
        self.conv1 = nn.Sequential(
            nn.Conv2d(3, input_channel, 3, 2, 1, bias=False),
            nn.BatchNorm2d(input_channel),
            HardSwish()
        )

        # 标准MobileNetV3-Large配置
        # [input_channels, exp_channels, output_channels, kernel_size, stride, use_se, activation]
        self.config = [
            [16, 16, 16, 3, 1, False, 'RE'],    # bneck1
            [16, 64, 24, 3, 2, False, 'RE'],    # bneck2
            [24, 72, 24, 3, 1, False, 'RE'],    # bneck3
            [24, 72, 40, 5, 2, True, 'RE'],     # bneck4
            [40, 120, 40, 5, 1, True, 'RE'],    # bneck5
            [40, 120, 40, 5, 1, True, 'RE'],    # bneck6
            [40, 240, 80, 3, 2, False, 'HS'],   # bneck7
            [80, 200, 80, 3, 1, False, 'HS'],   # bneck8
            [80, 184, 80, 3, 1, False, 'HS'],   # bneck9
            [80, 184, 80, 3, 1, False, 'HS'],   # bneck10
            [80, 480, 112, 3, 1, True, 'HS'],   # bneck11
            [112, 672, 112, 3, 1, True, 'HS'],  # bneck12
            [112, 672, 160, 5, 2, True, 'HS'],  # bneck13
            [160, 960, 160, 5, 1, True, 'HS'],  # bneck14
            [160, 960, 160, 5, 1, True, 'HS'],  # bneck15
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
        last_channel = self._make_divisible(960 * width_mult)
        self.conv2 = nn.Sequential(
            nn.Conv2d(self._make_divisible(160 * width_mult), last_channel, 1, bias=False),
            nn.BatchNorm2d(last_channel),
            HardSwish()
        )

        # 分类头
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Linear(last_channel, 1280),
            HardSwish(),
            nn.Dropout(0.2),
            nn.Linear(1280, num_classes)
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


def test_data_process():
    """从文件夹结构加载测试数据集 - 🔥 与训练保持完全一致"""
    ROOT_TEST = 'lpmtf/test_data'  # 🔥 修改为您的测试数据路径

    # 🔥 使用与训练时完全相同的归一化参数
    normalize = transforms.Normalize(
        [0.08228887, 0.13444254 ,0.17146831], [0.11486281 ,0.18288776 ,0.20428654]
    )

    # 🔥 测试转换（与训练时的验证集转换完全一致）
    test_transform = transforms.Compose([
        transforms.Resize((209, 209)),  # 🔥 与训练时一致
        transforms.ToTensor(),
        normalize
    ])

    # 加载测试数据集
    test_data = ImageFolder(ROOT_TEST, transform=test_transform)
    test_dataloader = Data.DataLoader(
        dataset=test_data,
        batch_size=64,  # 🔥 与训练时一致
        shuffle=False,
        num_workers=4,
        pin_memory=True
    )

    print(f"测试集大小: {len(test_data)}")
    print(f"类别数量: {len(test_data.classes)}")
    print(f"类别名称: {test_data.classes}")
    print(f"Batch size: 64")
    print(f"归一化参数: {normalize.mean}, {normalize.std}")

    return test_dataloader, test_data.classes


def test_model_comprehensive(model, test_dataloader, class_names):
    """全面的模型测试与详细指标"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    model.eval()

    all_preds = []
    all_labels = []
    all_probs = []

    print(f"\n使用设备: {device}")
    print("=" * 70)

    with torch.no_grad():
        for batch_idx, (test_data_x, test_data_y) in enumerate(test_dataloader):
            test_data_x = test_data_x.to(device)
            test_data_y = test_data_y.to(device)

            output = model(test_data_x)
            probs = torch.softmax(output, dim=1)
            pre_lab = torch.argmax(output, dim=1)

            all_preds.extend(pre_lab.cpu().numpy())
            all_labels.extend(test_data_y.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())

            # 打印进度
            if (batch_idx + 1) % 5 == 0:
                print(f"  处理批次 [{batch_idx + 1}/{len(test_dataloader)}]")

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_probs = np.array(all_probs)

    # 计算总体准确率
    overall_acc = np.mean(all_preds == all_labels)

    # 计算每类指标
    print("\n📊 总体性能")
    print("=" * 70)
    print(f"总体准确率: {overall_acc:.4f} ({overall_acc * 100:.2f}%)")
    print(f"总样本数: {len(all_labels)}")
    print(f"正确预测数: {np.sum(all_preds == all_labels)}")
    print(f"错误预测数: {np.sum(all_preds != all_labels)}")

    # 每类准确率
    print("\n📈 每类准确率")
    print("=" * 70)
    for i, class_name in enumerate(class_names):
        class_mask = all_labels == i
        class_acc = np.mean(all_preds[class_mask] == all_labels[class_mask]) if np.sum(class_mask) > 0 else 0
        class_samples = np.sum(class_mask)
        class_correct = np.sum((all_preds == i) & (all_labels == i))

        print(f"类别 {class_name}:")
        print(f"  准确率: {class_acc:.4f} ({class_acc * 100:.2f}%)")
        print(f"  样本数: {class_samples}")
        print(f"  正确数: {class_correct}/{class_samples}")

    # 详细分类报告
    print("\n📋 详细分类报告")
    print("=" * 70)
    report = classification_report(all_labels, all_preds,
                                   target_names=class_names,
                                   digits=4)
    print(report)

    # 混淆矩阵
    print("\n🔢 混淆矩阵")
    print("=" * 70)
    cm = confusion_matrix(all_labels, all_preds)
    print("      ", end="")
    for name in class_names:
        print(f"预测_{name:>8}", end=" ")
    print("\n" + "-" * 70)

    for i, name in enumerate(class_names):
        print(f"真实_{name:>8}:", end=" ")
        for j in range(len(class_names)):
            print(f"{cm[i][j]:>9}", end=" ")
        print()

    # 计算额外指标
    print("\n📊 额外指标")
    print("=" * 70)

    # 每类精确率、召回率、F1分数
    for i, class_name in enumerate(class_names):
        tp = cm[i][i]
        fp = cm[:, i].sum() - tp
        fn = cm[i, :].sum() - tp
        tn = cm.sum() - tp - fp - fn

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0

        print(f"\n类别 {class_name}:")
        print(f"  精确率 (Precision): {precision:.4f}")
        print(f"  召回率 (Recall/Sensitivity): {recall:.4f}")
        print(f"  F1分数: {f1:.4f}")
        print(f"  特异度 (Specificity): {specificity:.4f}")

    # 平均置信度分数
    print("\n🎯 置信度分析")
    print("=" * 70)
    correct_mask = all_preds == all_labels

    if np.sum(correct_mask) > 0:
        correct_confidences = np.max(all_probs[correct_mask], axis=1)
        print(f"平均置信度 (正确预测): {np.mean(correct_confidences):.4f}")

    if np.sum(~correct_mask) > 0:
        incorrect_confidences = np.max(all_probs[~correct_mask], axis=1)
        print(f"平均置信度 (错误预测): {np.mean(incorrect_confidences):.4f}")

    print(f"总体平均置信度: {np.mean(np.max(all_probs, axis=1)):.4f}")

    return all_preds, all_labels, all_probs, cm


def plot_confusion_matrix(cm, class_names, save_dir='test_results'):
    """绘制并保存混淆矩阵热力图"""
    os.makedirs(save_dir, exist_ok=True)

    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names,
                yticklabels=class_names,
                cbar_kws={'label': '数量'},
                annot_kws={'size': 12})
    plt.title('MobileNetV3-Large - 混淆矩阵 (三分类)', fontsize=16, fontweight='bold', pad=20)
    plt.ylabel('真实标签', fontsize=13, fontweight='bold')
    plt.xlabel('预测标签', fontsize=13, fontweight='bold')
    plt.tight_layout()

    save_path = os.path.join(save_dir, 'mobilenetv3_large_confusion_matrix.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"\n✅ 混淆矩阵已保存至: {save_path}")
    plt.close()


def plot_class_accuracy(all_labels, all_preds, class_names, save_dir='test_results'):
    """绘制每类准确率柱状图"""
    os.makedirs(save_dir, exist_ok=True)

    accuracies = []
    for i in range(len(class_names)):
        class_mask = all_labels == i
        if np.sum(class_mask) > 0:
            acc = np.mean(all_preds[class_mask] == all_labels[class_mask])
        else:
            acc = 0
        accuracies.append(acc)

    plt.figure(figsize=(10, 6))
    colors = ['#FF6B6B', '#4ECDC4', '#45B7D1']
    bars = plt.bar(class_names, accuracies, color=colors[:len(class_names)])
    plt.xlabel('类别', fontsize=13, fontweight='bold')
    plt.ylabel('准确率', fontsize=13, fontweight='bold')
    plt.title('MobileNetV3-Large - 各类别准确率 (三分类)', fontsize=16, fontweight='bold', pad=20)
    plt.ylim([0, 1.0])

    # 在柱状图上添加数值
    for bar, acc in zip(bars, accuracies):
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width() / 2., height,
                 f'{acc:.2%}',
                 ha='center', va='bottom', fontsize=11, fontweight='bold')

    plt.grid(axis='y', alpha=0.3)
    plt.tight_layout()

    save_path = os.path.join(save_dir, 'mobilenetv3_large_class_accuracy.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✅ 类别准确率图已保存至: {save_path}")
    plt.close()


def plot_confidence_distribution(all_probs, all_preds, all_labels, class_names, save_dir='test_results'):
    """绘制置信度分布图"""
    os.makedirs(save_dir, exist_ok=True)

    correct_mask = all_preds == all_labels
    correct_confidences = np.max(all_probs[correct_mask], axis=1)
    incorrect_confidences = np.max(all_probs[~correct_mask], axis=1)

    plt.figure(figsize=(12, 5))

    # 子图1: 正确vs错误预测的置信度分布
    plt.subplot(1, 2, 1)
    plt.hist(correct_confidences, bins=30, alpha=0.7, label='正确预测', color='green', edgecolors='black')
    if len(incorrect_confidences) > 0:
        plt.hist(incorrect_confidences, bins=30, alpha=0.7, label='错误预测', color='red', edgecolors='black')
    plt.xlabel('置信度', fontsize=12, fontweight='bold')
    plt.ylabel('样本数', fontsize=12, fontweight='bold')
    plt.title('预测置信度分布', fontsize=14, fontweight='bold')
    plt.legend(fontsize=11)
    plt.grid(alpha=0.3)

    # 子图2: 每类平均置信度
    plt.subplot(1, 2, 2)
    class_confidences = []
    for i in range(len(class_names)):
        class_mask = all_labels == i
        if np.sum(class_mask) > 0:
            class_conf = np.mean(np.max(all_probs[class_mask], axis=1))
        else:
            class_conf = 0
        class_confidences.append(class_conf)

    colors = ['#FF6B6B', '#4ECDC4', '#45B7D1']
    bars = plt.bar(class_names, class_confidences, color=colors[:len(class_names)])
    plt.xlabel('类别', fontsize=12, fontweight='bold')
    plt.ylabel('平均置信度', fontsize=12, fontweight='bold')
    plt.title('各类别平均置信度', fontsize=14, fontweight='bold')
    plt.ylim([0, 1.0])

    for bar, conf in zip(bars, class_confidences):
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width() / 2., height,
                 f'{conf:.3f}',
                 ha='center', va='bottom', fontsize=10, fontweight='bold')

    plt.grid(axis='y', alpha=0.3)
    plt.tight_layout()

    save_path = os.path.join(save_dir, 'mobilenetv3_large_confidence_distribution.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✅ 置信度分布图已保存至: {save_path}")
    plt.close()


def show_misclassified_samples(model, test_dataloader, class_names, num_samples=10):
    """显示错误分类的样本"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    model.eval()

    print("\n❌ 错误分类样本 (前 {} 个样本)".format(num_samples))
    print("=" * 70)

    count = 0
    sample_idx = 0

    with torch.no_grad():
        for b_x, b_y in test_dataloader:
            b_x = b_x.to(device)
            b_y = b_y.to(device)

            output = model(b_x)
            probs = torch.softmax(output, dim=1)
            pre_lab = torch.argmax(output, dim=1)

            # 遍历batch中的每个样本
            for i in range(len(b_y)):
                if count >= num_samples:
                    return

                if pre_lab[i].item() != b_y[i].item():
                    count += 1
                    confidence = probs[i][pre_lab[i].item()].item()
                    true_confidence = probs[i][b_y[i].item()].item()

                    print(f"\n样本 #{count}:")
                    print(f"  真实标签: {class_names[b_y[i].item()]}")
                    print(f"  预测结果: {class_names[pre_lab[i].item()]} (置信度: {confidence:.4f})")
                    print(f"  真实类别置信度: {true_confidence:.4f}")
                    print(f"  置信度差异: {confidence - true_confidence:.4f}")

                sample_idx += 1


def save_test_report(all_labels, all_preds, all_probs, class_names, save_dir='test_results'):
    """保存测试报告到文件"""
    os.makedirs(save_dir, exist_ok=True)

    report_path = os.path.join(save_dir, 'mobilenetv3_large_test_report.txt')

    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("=" * 70 + "\n")
        f.write("MobileNetV3-Large 模型测试报告 (三分类)\n")
        f.write("=" * 70 + "\n\n")

        # 配置信息
        f.write("测试配置:\n")
        f.write("  模型: MobileNetV3-Large (width_mult=1.0)\n")
        f.write("  图像尺寸: 209x209\n")  # 🔥 修正尺寸
        f.write("  Batch size: 64\n")


        # 总体性能
        overall_acc = np.mean(all_preds == all_labels)
        f.write("总体性能:\n")
        f.write(f"  总体准确率: {overall_acc:.4f} ({overall_acc * 100:.2f}%)\n")
        f.write(f"  总样本数: {len(all_labels)}\n")
        f.write(f"  正确预测数: {np.sum(all_preds == all_labels)}\n")
        f.write(f"  错误预测数: {np.sum(all_preds != all_labels)}\n\n")

        # 每类性能
        f.write("各类别性能:\n")
        f.write("-" * 70 + "\n")
        for i, class_name in enumerate(class_names):
            class_mask = all_labels == i
            class_acc = np.mean(all_preds[class_mask] == all_labels[class_mask]) if np.sum(class_mask) > 0 else 0
            class_samples = np.sum(class_mask)

            f.write(f"\n类别: {class_name}\n")
            f.write(f"  准确率: {class_acc:.4f} ({class_acc * 100:.2f}%)\n")
            f.write(f"  样本数: {class_samples}\n")

        # 分类报告
        f.write("\n" + "=" * 70 + "\n")
        f.write("详细分类报告:\n")
        f.write("=" * 70 + "\n")
        report = classification_report(all_labels, all_preds,
                                       target_names=class_names,
                                       digits=4)
        f.write(report)

    print(f"✅ 测试报告已保存至: {report_path}")


if __name__ == "__main__":
    # 设置随机种子
    torch.manual_seed(42)
    np.random.seed(42)

    print("\n" + "🚀 " + "=" * 66 + " 🚀")
    print("  MobileNetV3-Large 模型全面评估 (三分类)")
    print("🚀 " + "=" * 66 + " 🚀")

    # 🔥 加载模型 - 使用训练代码中的模型定义
    print("\n正在加载模型...")
    model = MobileNetV3Large(num_classes=3, width_mult=1.0)

    # 🔥 修改为您的模型路径
    model_path = 'lpmtf/best_mobilenetv3_large_model.pth'  # 🔥 与训练代码保存的路径一致
    model.load_state_dict(torch.load(model_path, map_location='cpu'))
    print("✅ 模型加载成功!\n")

    # 加载测试数据
    print("正在加载测试数据...")
    test_dataloader, class_names = test_data_process()
    print(f"✅ 测试数据加载成功!")
    print(f"类别: {class_names}\n")

    # 全面测试
    all_preds, all_labels, all_probs, cm = test_model_comprehensive(
        model, test_dataloader, class_names
    )

    # 创建结果目录
    save_dir = 'test_results'
    os.makedirs(save_dir, exist_ok=True)

    # 绘制各种图表
    print("\n正在生成可视化图表...")
    try:
        plot_confusion_matrix(cm, class_names, save_dir)
        plot_class_accuracy(all_labels, all_preds, class_names, save_dir)
        plot_confidence_distribution(all_probs, all_preds, all_labels, class_names, save_dir)
    except Exception as e:
        print(f"\n⚠️  绘图时出现错误: {e}")

    # 保存测试报告
    try:
        save_test_report(all_labels, all_preds, all_probs, class_names, save_dir)
    except Exception as e:
        print(f"\n⚠️  保存报告时出现错误: {e}")

    # 显示错误分类样本
    print("\n正在分析错误分类样本...")
    show_misclassified_samples(model, test_dataloader, class_names, num_samples=10)

    print("\n" + "=" * 70)
    print("✅ 评估完成! 所有结果已保存至 test_results/ 目录")
    print("=" * 70)
