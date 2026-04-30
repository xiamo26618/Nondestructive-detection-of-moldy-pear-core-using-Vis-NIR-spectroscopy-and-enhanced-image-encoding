import torch
import torch.nn as nn
from torchvision import transforms
from torchvision.datasets import ImageFolder
import torch.utils.data as Data
import pandas as pd
from pathlib import Path
from typing import Optional
from tqdm import tqdm
import warnings
import numpy as np
from sklearn.metrics import precision_recall_fscore_support, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings('ignore')

# 设置matplotlib中文字体（可选）
plt.rcParams['font.sans-serif'] = ['Times New Roman']
plt.rcParams['axes.unicode_minus'] = False


# ====================== 配置类 ======================
class Config:
    """测试配置 - 🔥 必须与训练时完全一致"""
    # 🔥 模型参数 - 与训练代码保持一致
    IMG_SIZE = 209
    PATCH_SIZE = 16
    IN_CHANNELS = 3
    NUM_CLASSES = 3
    EMBED_DIM = 768  # 🔥 训练时使用768
    DEPTH = 12  # 🔥 训练时使用12层
    NUM_HEADS = 12  # 🔥 训练时使用12个头
    MLP_RATIO = 4.0
    DROPOUT = 0.1  # 🔥 训练时使用0.1

    BATCH_SIZE = 32
    NUM_WORKERS = 4

    # 🔥 测试集按类别分文件夹：test_images/0/, test_images/1/, test_images/2/
    TEST_DIR = 'lpmtf/test_data'
    MODEL_PATH = 'lpmtf/best_model (1).pth'
    OUTPUT_PATH = '11'

    # 🔥 归一化参数 - 与训练时一致
    MEAN = [0.08121293, 0.15142168, 0.16841485]
    STD = [0.11764595, 0.20565851, 0.20184761]

    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ====================== Vision Transformer 模型定义 ======================
# [保持原有的模型定义代码不变]
class PatchEmbedding(nn.Module):
    """图像分块嵌入层 - 🔥 与训练代码完全一致"""

    def __init__(self, img_size: int, patch_size: int, in_channels: int, embed_dim: int):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.n_patches = (img_size // patch_size) ** 2

        # 🔥 使用卷积进行patch embedding
        self.proj = nn.Conv2d(
            in_channels, embed_dim,
            kernel_size=patch_size,
            stride=patch_size
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        assert H == self.img_size and W == self.img_size, \
            f"输入图像尺寸 ({H}, {W}) 与期望尺寸 ({self.img_size}, {self.img_size}) 不匹配"

        x = self.proj(x)  # (B, embed_dim, H', W')
        x = x.flatten(2).transpose(1, 2)  # (B, n_patches, embed_dim)
        return x


class MultiHeadSelfAttention(nn.Module):
    """多头自注意力机制 - 🔥 标准实现，与训练代码一致"""

    def __init__(self, embed_dim: int, num_heads: int, dropout: float = 0.1):
        super().__init__()
        assert embed_dim % num_heads == 0, "embed_dim必须能被num_heads整除"

        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scale = self.head_dim ** -0.5

        # 🔥 标准ViT使用bias=True
        self.qkv = nn.Linear(embed_dim, embed_dim * 3, bias=True)
        self.proj = nn.Linear(embed_dim, embed_dim)
        self.attn_dropout = nn.Dropout(dropout)
        self.proj_dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, C = x.shape

        # 生成Q, K, V
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # (3, B, num_heads, N, head_dim)
        q, k, v = qkv.unbind(0)

        # 计算注意力分数
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_dropout(attn)

        # 应用注意力权重
        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_dropout(x)

        return x


class MLP(nn.Module):
    """前馈神经网络 - 🔥 与训练代码一致"""

    def __init__(self, in_features: int, hidden_features: Optional[int] = None,
                 out_features: Optional[int] = None, dropout: float = 0.1):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features

        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = nn.GELU()  # 🔥 标准ViT使用GELU
        self.dropout1 = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc1(x)
        x = self.act(x)
        x = self.dropout1(x)
        x = self.fc2(x)
        x = self.dropout2(x)
        return x


class TransformerBlock(nn.Module):
    """Transformer编码器块 - 🔥 标准实现，与训练代码一致"""

    def __init__(self, embed_dim: int, num_heads: int,
                 mlp_ratio: float = 4.0, dropout: float = 0.1):
        super().__init__()
        # 🔥 Pre-LayerNorm架构（标准ViT）
        self.norm1 = nn.LayerNorm(embed_dim, eps=1e-6)
        self.attn = MultiHeadSelfAttention(embed_dim, num_heads, dropout)
        self.norm2 = nn.LayerNorm(embed_dim, eps=1e-6)

        mlp_hidden_dim = int(embed_dim * mlp_ratio)
        self.mlp = MLP(embed_dim, mlp_hidden_dim, dropout=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 🔥 Pre-LayerNorm + 残差连接
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class VisionTransformer(nn.Module):
    """Vision Transformer - 🔥 标准实现，与训练代码完全一致"""

    def __init__(self, config: Config):
        super().__init__()
        self.config = config
        self.num_patches = (config.IMG_SIZE // config.PATCH_SIZE) ** 2

        # Patch Embedding
        self.patch_embed = PatchEmbedding(
            config.IMG_SIZE, config.PATCH_SIZE,
            config.IN_CHANNELS, config.EMBED_DIM
        )

        # CLS token和位置编码
        self.cls_token = nn.Parameter(torch.zeros(1, 1, config.EMBED_DIM))
        self.pos_embed = nn.Parameter(torch.zeros(1, self.num_patches + 1, config.EMBED_DIM))
        self.pos_dropout = nn.Dropout(config.DROPOUT)

        # Transformer编码器
        self.blocks = nn.ModuleList([
            TransformerBlock(
                config.EMBED_DIM, config.NUM_HEADS,
                config.MLP_RATIO, config.DROPOUT
            )
            for _ in range(config.DEPTH)
        ])

        # 分类头
        self.norm = nn.LayerNorm(config.EMBED_DIM, eps=1e-6)
        self.head = nn.Linear(config.EMBED_DIM, config.NUM_CLASSES)

        # 🔥 权重初始化
        self._init_weights()

    def _init_weights(self):
        """权重初始化 - 遵循标准ViT"""
        # 位置编码和CLS token
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.cls_token, std=0.02)

        # 其他层的初始化
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Conv2d):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        """特征提取"""
        B = x.shape[0]

        # Patch embedding
        x = self.patch_embed(x)  # (B, n_patches, embed_dim)

        # 添加CLS token
        cls_tokens = self.cls_token.expand(B, -1, -1)
        x = torch.cat([cls_tokens, x], dim=1)  # (B, n_patches + 1, embed_dim)

        # 添加位置编码
        x = x + self.pos_embed
        x = self.pos_dropout(x)

        # Transformer编码器
        for block in self.blocks:
            x = block(x)

        # 最终LayerNorm
        x = self.norm(x)
        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """前向传播"""
        x = self.forward_features(x)
        cls_output = x[:, 0]  # 取CLS token
        return self.head(cls_output)

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """提取CLS token特征"""
        x = self.forward_features(x)
        return x[:, 0]  # 返回CLS token


# ====================== 🔥 测试数据集类 ======================
class TestDataset(ImageFolder):
    """🔥 测试数据集 - 保留文件名和真实标签"""

    def __init__(self, root, transform=None):
        super().__init__(root, transform=transform)
        # 🔥 提取文件名（不含扩展名）和真实标签
        self.filenames = []
        self.true_labels = []

        for path, label in self.samples:
            filename = Path(path).stem
            self.filenames.append(filename)
            self.true_labels.append(label)

    def __getitem__(self, index):
        image, label = super().__getitem__(index)
        filename = self.filenames[index]
        # 🔥 返回：图像、文件名、真实标签
        return image, filename, label


# ====================== 🔥 新增：混淆矩阵可视化类 ======================
# ====================== 🔥 修改后的混淆矩阵可视化类 ======================
class ConfusionMatrixVisualizer:
    """混淆矩阵可视化器"""

    def __init__(self, class_names: list):
        self.class_names = class_names
        self.num_classes = len(class_names)

    def plot_confusion_matrix(self, y_true: np.ndarray, y_pred: np.ndarray,
                              save_path: str = None, show_plot: bool = True):
        """
        绘制融合的混淆矩阵（同时显示数量和百分比）
        """
        # 计算混淆矩阵
        cm = confusion_matrix(y_true, y_pred)

        # 计算百分比矩阵
        cm_percent = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis] * 100

        # 创建图形 - 🔥 调大图形尺寸
        plt.figure(figsize=(12, 10))

        # 创建注释文本（同时显示数量和百分比）
        annot_text = []
        for i in range(cm.shape[0]):
            row = []
            for j in range(cm.shape[1]):
                count = cm[i, j]
                percent = cm_percent[i, j]
                text = f"{count}\n({percent:.1f}%)"
                row.append(text)
            annot_text.append(row)

        # 绘制热力图 - 🔥 增大字体
        ax = sns.heatmap(cm, annot=annot_text, fmt='', cmap='Blues',
                         xticklabels=self.class_names, yticklabels=self.class_names,
                         cbar_kws={'shrink': 1}, square=True, linewidths=1.4,
                         annot_kws={'size': 28})  # 🔥 调大注释字体

        # 设置标题和标签 - 🔥 增大字体
        plt.title('Confusion Matrix', fontsize=22, fontweight='bold', pad=20)
        plt.xlabel('Predicted Label', fontsize=22)
        plt.ylabel('True Label', fontsize=22)

        # 🔥 调大刻度标签字体
        ax.tick_params(axis='both', which='major', labelsize=28)

        # 旋转标签以避免重叠
        plt.xticks(rotation=0, ha='center')
        plt.yticks(rotation=0)

        # 调整布局
        plt.tight_layout()

        # 保存图形
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✓ 混淆矩阵图已保存至: {save_path}")

        # 显示图形
        if show_plot:
            plt.show()
        else:
            plt.close()

        return cm, cm_percent

    def plot_detailed_confusion_matrix(self, y_true: np.ndarray, y_pred: np.ndarray,
                                       save_path: str = None, show_plot: bool = True):
        """
        绘制详细的混淆矩阵分析图（包含混淆矩阵和各种指标）
        """
        cm = confusion_matrix(y_true, y_pred)
        cm_percent = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis] * 100

        # 计算各种指标
        precision, recall, f1, support = precision_recall_fscore_support(
            y_true, y_pred, average=None, zero_division=0
        )

        # 创建更大的图形，使用2x2布局
        fig, axes = plt.subplots(2, 2, figsize=(24, 20))

        # 1. 融合的混淆矩阵（左上）
        ax1 = axes[0, 0]
        annot_text = []
        for i in range(cm.shape[0]):
            row = []
            for j in range(cm.shape[1]):
                count = cm[i, j]
                percent = cm_percent[i, j]
                text = f"{count}\n({percent:.1f}%)"
                row.append(text)
            annot_text.append(row)

        sns.heatmap(cm, annot=annot_text, fmt='', cmap='Blues', ax=ax1,
                    xticklabels=self.class_names, yticklabels=self.class_names,
                    cbar_kws={'shrink': 0.8}, square=True, linewidths=0.6,
                    annot_kws={'size': 28})  # 🔥 调大注释字体

        ax1.set_title('Confusion Matrix\n(Count and Percentage)', fontsize=22, fontweight='bold')
        ax1.set_xlabel('Predicted Label', fontsize=22)
        ax1.set_ylabel('True Label', fontsize=22)
        ax1.tick_params(axis='both', which='major', labelsize=22)  # 🔥 调大刻度字体
        ax1.set_xticklabels(ax1.get_xticklabels(), rotation=0, ha='center')
        ax1.set_yticklabels(ax1.get_yticklabels(), rotation=0)

        # 2. 归一化混淆矩阵（右上）
        ax2 = axes[0, 1]
        cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        sns.heatmap(cm_normalized, annot=True, fmt='.3f', cmap='Greens', ax=ax2,
                    xticklabels=self.class_names, yticklabels=self.class_names,
                    cbar_kws={'shrink': 0.8}, square=True, linewidths=0.5,
                    annot_kws={'size': 22})  # 🔥 调大注释字体

        ax2.set_title('Normalized Confusion Matrix', fontsize=22, fontweight='bold')
        ax2.set_xlabel('Predicted Label', fontsize=22)
        ax2.set_ylabel('True Label', fontsize=22)
        ax2.tick_params(axis='both', which='major', labelsize=22)  # 🔥 调大刻度字体
        ax2.set_xticklabels(ax2.get_xticklabels(), rotation=0, ha='center')
        ax2.set_yticklabels(ax2.get_yticklabels(), rotation=0)

        # 3. 各类别指标柱状图（左下）
        ax3 = axes[1, 0]
        x = np.arange(len(self.class_names))
        width = 0.25

        bars1 = ax3.bar(x - width, precision, width, label='Precision', alpha=0.8, color='skyblue')
        bars2 = ax3.bar(x, recall, width, label='Recall', alpha=0.8, color='lightcoral')
        bars3 = ax3.bar(x + width, f1, width, label='F1-Score', alpha=0.8, color='lightgreen')

        ax3.set_xlabel('Classes', fontsize=22)
        ax3.set_ylabel('Score', fontsize=22)
        ax3.set_title('Per-Class Metrics', fontsize=22, fontweight='bold')
        ax3.set_xticks(x)
        ax3.set_xticklabels(self.class_names, rotation=0, ha='center', fontsize=22)  # 🔥 调大字体
        ax3.tick_params(axis='y', labelsize=22)  # 🔥 调大y轴字体
        ax3.legend(fontsize=22)  # 🔥 调大图例字体
        ax3.grid(True, alpha=0.3)
        ax3.set_ylim(0, 1.1)

        # 在柱状图上添加数值标签 - 🔥 调大字体
        for bars in [bars1, bars2, bars3]:
            for bar in bars:
                height = bar.get_height()
                ax3.text(bar.get_x() + bar.get_width() / 2., height + 0.01,
                         f'{height:.3f}', ha='center', va='bottom', fontsize=22)

        # 4. 类别分布对比（右下）
        ax4 = axes[1, 1]
        true_counts = [np.sum(y_true == i) for i in range(self.num_classes)]
        pred_counts = [np.sum(y_pred == i) for i in range(self.num_classes)]

        x = np.arange(len(self.class_names))
        width = 0.35

        bars1 = ax4.bar(x - width / 2, true_counts, width, label='True Distribution',
                        alpha=0.8, color='orange')
        bars2 = ax4.bar(x + width / 2, pred_counts, width, label='Predicted Distribution',
                        alpha=0.8, color='purple')

        ax4.set_xlabel('Classes', fontsize=22)
        ax4.set_ylabel('Count', fontsize=22)
        ax4.set_title('Class Distribution Comparison', fontsize=22, fontweight='bold')  # 修正：原为fontsize=2
        ax4.set_xticks(x)
        ax4.set_xticklabels(self.class_names, rotation=0, ha='center', fontsize=22)  # 🔥 调大字体
        ax4.tick_params(axis='y', labelsize=22)  # 🔥 调大y轴字体
        ax4.legend(fontsize=22)  # 🔥 调大图例字体
        ax4.grid(True, alpha=0.3)

        # 在柱状图上添加数值标签 - 🔥 调大字体
        for bars in [bars1, bars2]:
            for bar in bars:
                height = bar.get_height()
                ax4.text(bar.get_x() + bar.get_width() / 2., height + 0.5,
                         f'{int(height)}', ha='center', va='bottom', fontsize=22)

        plt.tight_layout()

        # 保存图形
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✓ 详细混淆矩阵图已保存至: {save_path}")

        # 显示图形
        if show_plot:
            plt.show()
        else:
            plt.close()

        return cm, cm_percent, cm_normalized


# ====================== 🔥 新增：评估指标计算类 ======================
class MetricsCalculator:
    """评估指标计算器"""

    def __init__(self, num_classes: int, class_names: list):
        self.num_classes = num_classes
        self.class_names = class_names

    def calculate_metrics(self, y_true: np.ndarray, y_pred: np.ndarray):
        """计算所有评估指标"""
        # 计算混淆矩阵
        cm = confusion_matrix(y_true, y_pred)

        # 计算每个类别的精确率、召回率、F1分数
        precision, recall, f1, support = precision_recall_fscore_support(
            y_true, y_pred, average=None, zero_division=0
        )

        # 计算宏平均指标
        macro_precision = precision_recall_fscore_support(
            y_true, y_pred, average='macro', zero_division=0
        )[0]
        macro_recall = precision_recall_fscore_support(
            y_true, y_pred, average='macro', zero_division=0
        )[1]
        macro_f1 = precision_recall_fscore_support(
            y_true, y_pred, average='macro', zero_division=0
        )[2]

        # 计算微平均指标
        micro_precision = precision_recall_fscore_support(
            y_true, y_pred, average='micro', zero_division=0
        )[0]
        micro_recall = precision_recall_fscore_support(
            y_true, y_pred, average='micro', zero_division=0
        )[1]
        micro_f1 = precision_recall_fscore_support(
            y_true, y_pred, average='micro', zero_division=0
        )[2]

        # 计算加权平均指标
        weighted_precision = precision_recall_fscore_support(
            y_true, y_pred, average='weighted', zero_division=0
        )[0]
        weighted_recall = precision_recall_fscore_support(
            y_true, y_pred, average='weighted', zero_division=0
        )[1]
        weighted_f1 = precision_recall_fscore_support(
            y_true, y_pred, average='weighted', zero_division=0
        )[2]

        # 计算总体准确率
        accuracy = (y_true == y_pred).mean()

        return {
            'confusion_matrix': cm,
            'per_class': {
                'precision': precision,
                'recall': recall,
                'f1': f1,
                'support': support
            },
            'macro': {
                'precision': macro_precision,
                'recall': macro_recall,
                'f1': macro_f1
            },
            'micro': {
                'precision': micro_precision,
                'recall': micro_recall,
                'f1': micro_f1
            },
            'weighted': {
                'precision': weighted_precision,
                'recall': weighted_recall,
                'f1': weighted_f1
            },
            'accuracy': accuracy
        }

    def print_detailed_metrics(self, metrics: dict):
        """打印详细的评估指标"""
        print("\n" + "=" * 80)
        print("📊 详细评估指标报告")
        print("=" * 80)

        # 总体指标
        print(f"\n🎯 总体指标:")
        print(f"{'指标':<20} {'数值':<15}")
        print("-" * 35)
        print(f"{'Accuracy':<20} {metrics['accuracy']:.4f} ({metrics['accuracy'] * 100:.2f}%)")
        print(
            f"{'Macro Precision':<20} {metrics['macro']['precision']:.4f} ({metrics['macro']['precision'] * 100:.2f}%)")
        print(f"{'Macro Recall':<20} {metrics['macro']['recall']:.4f} ({metrics['macro']['recall'] * 100:.2f}%)")
        print(f"{'Macro F1':<20} {metrics['macro']['f1']:.4f} ({metrics['macro']['f1'] * 100:.2f}%)")
        print(
            f"{'Micro Precision':<20} {metrics['micro']['precision']:.4f} ({metrics['micro']['precision'] * 100:.2f}%)")
        print(f"{'Micro Recall':<20} {metrics['micro']['recall']:.4f} ({metrics['micro']['recall'] * 100:.2f}%)")
        print(f"{'Micro F1':<20} {metrics['micro']['f1']:.4f} ({metrics['micro']['f1'] * 100:.2f}%)")
        print(
            f"{'Weighted Precision':<20} {metrics['weighted']['precision']:.4f} ({metrics['weighted']['precision'] * 100:.2f}%)")
        print(
            f"{'Weighted Recall':<20} {metrics['weighted']['recall']:.4f} ({metrics['weighted']['recall'] * 100:.2f}%)")
        print(f"{'Weighted F1':<20} {metrics['weighted']['f1']:.4f} ({metrics['weighted']['f1'] * 100:.2f}%)")

        # 各类别详细指标
        print(f"\n📋 各类别详细指标:")
        print(f"{'类别':<15} {'精确率':<12} {'召回率':<12} {'F1分数':<12} {'支持数':<10}")
        print("-" * 65)

        per_class = metrics['per_class']
        for i in range(self.num_classes):
            class_name = self.class_names[i] if i < len(self.class_names) else f"Class_{i}"
            precision = per_class['precision'][i]
            recall = per_class['recall'][i]
            f1 = per_class['f1'][i]
            support = per_class['support'][i]

            print(f"{i} ({class_name}): {precision:.4f}      {recall:.4f}      {f1:.4f}      {support}")

        # 🔥 改进的混淆矩阵显示
        print(f"\n🔍 混淆矩阵:")
        cm = metrics['confusion_matrix']

        # 打印表头
        print(f"{'真实\\预测':<12}", end="")
        for i in range(self.num_classes):
            class_name = self.class_names[i] if i < len(self.class_names) else f"C{i}"
            print(f"{class_name:>10}", end="")
        print(f"{'总计':>10}")

        print("-" * (12 + 10 * (self.num_classes + 1)))

        # 打印每一行
        for i in range(self.num_classes):
            class_name = self.class_names[i] if i < len(self.class_names) else f"Class_{i}"
            print(f"{class_name:<12}", end="")
            row_sum = 0
            for j in range(self.num_classes):
                print(f"{cm[i, j]:>10}", end="")
                row_sum += cm[i, j]
            print(f"{row_sum:>10}")

        # 打印列总计
        print(f"{'总计':<12}", end="")
        total_sum = 0
        for j in range(self.num_classes):
            col_sum = cm[:, j].sum()
            print(f"{col_sum:>10}", end="")
            total_sum += col_sum
        print(f"{total_sum:>10}")

        print("=" * 80)


# ====================== 测试器 ======================
class Tester:
    """测试器类"""

    def __init__(self, model: nn.Module, config: Config):
        self.model = model.to(config.DEVICE)
        self.config = config
        self.device = config.DEVICE
        self.model.eval()

    def get_test_transforms(self) -> transforms.Compose:
        """测试时的数据预处理（不使用数据增强）"""
        return transforms.Compose([
            transforms.Resize((self.config.IMG_SIZE, self.config.IMG_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(self.config.MEAN, self.config.STD)
        ])

    def load_test_data(self):
        """🔥 加载测试数据 - 使用ImageFolder读取有标签的数据"""
        transform = self.get_test_transforms()

        dataset = TestDataset(
            self.config.TEST_DIR,
            transform=transform
        )

        dataloader = Data.DataLoader(
            dataset,
            batch_size=self.config.BATCH_SIZE,
            shuffle=False,  # 🔥 测试时不打乱
            num_workers=self.config.NUM_WORKERS,
            pin_memory=True
        )

        print(f"✓ 测试集大小: {len(dataset)}")
        print(f"✓ 类别数量: {len(dataset.classes)}")
        print(f"✓ 类别名称: {dataset.classes}")

        # 🔥 打印每个类别的样本数
        true_labels = np.array(dataset.true_labels)
        print(f"\n{'=' * 60}")
        print("📊 测试集类别分布:")
        print(f"{'=' * 60}")
        for i, class_name in enumerate(dataset.classes):
            count = (true_labels == i).sum()
            percentage = count / len(true_labels) * 100
            print(f"类别 {i} ({class_name}): {count} 样本 ({percentage:.2f}%)")
        print(f"{'=' * 60}\n")

        return dataloader, dataset.classes

    def predict(self, dataloader: Data.DataLoader):
        """🔥 执行预测 - 同时收集真实标签"""
        print("\n" + "=" * 60)
        print("🔥 开始预测")
        print("=" * 60)

        predictions = []
        true_labels = []
        filenames = []
        confidences = []  # 🔥 添加置信度

        with torch.no_grad():
            for images, batch_filenames, labels in tqdm(dataloader, desc='预测中'):
                images = images.to(self.device)

                # 前向传播
                outputs = self.model(images)
                probs = torch.softmax(outputs, dim=1)
                preds = outputs.argmax(dim=1)
                max_probs = probs.max(dim=1)[0]

                # 🔥 收集预测结果、真实标签、文件名和置信度
                predictions.extend(preds.cpu().numpy().tolist())
                true_labels.extend(labels.numpy().tolist())
                filenames.extend(batch_filenames)
                confidences.extend(max_probs.cpu().numpy().tolist())

        print(f"✓ 预测完成！共 {len(predictions)} 个样本")

        # 🔥 计算准确率
        predictions_np = np.array(predictions)
        true_labels_np = np.array(true_labels)
        accuracy = (predictions_np == true_labels_np).mean() * 100

        print(f"\n{'=' * 60}")
        print(f"🎯 测试集准确率: {accuracy:.2f}%")
        print(f"🎯 平均置信度: {np.mean(confidences):.4f}")
        print(f"{'=' * 60}")

        # 🔥 计算每个类别的准确率
        print(f"\n📊 各类别准确率:")
        print(f"{'=' * 60}")
        for i in range(self.config.NUM_CLASSES):
            mask = true_labels_np == i
            if mask.sum() > 0:
                class_acc = (predictions_np[mask] == true_labels_np[mask]).mean() * 100
                class_conf = np.mean(np.array(confidences)[mask])
                print(f"类别 {i}: {class_acc:.2f}% (置信度: {class_conf:.4f}, {mask.sum()} 样本)")
        print(f"{'=' * 60}")

        return filenames, predictions, true_labels, confidences

    def save_submission(self, filenames: list, predictions: list,
                        true_labels: list, confidences: list, class_names: list):
        """🔥 保存提交文件 - 包含真实标签、预测标签和置信度"""

        # ====================== 🔥 关键修改：标签名称映射 ======================
        # 将数字类别标签 0/1/2 映射为描述性标签 healthy/mild/significant
        label_mapping = {'0': 'healthy', '1': 'slightly', '2': 'severely',
                         0: 'healthy', 1: 'slightly', 2: 'severely'}
        display_names = [label_mapping.get(str(name), str(name)) for name in class_names]
        # ===================================================================

        # 创建DataFrame - 使用映射后的标签名称
        df = pd.DataFrame({
            'filename': filenames,
            'true_label': true_labels,
            'pred_label': predictions,
            'confidence': confidences,
            'true_class': [display_names[label] for label in true_labels],
            'pred_class': [display_names[pred] for pred in predictions],
            'correct': [t == p for t, p in zip(true_labels, predictions)]
        })

        # 按文件名排序
        df = df.sort_values('filename').reset_index(drop=True)

        # 保存CSV
        df.to_csv(self.config.OUTPUT_PATH, index=False)
        print(f"\n✓ 提交文件已保存至: {self.config.OUTPUT_PATH}")

        # 🔥 计算详细评估指标 - 使用映射后的标签名称
        metrics_calculator = MetricsCalculator(self.config.NUM_CLASSES, display_names)
        metrics = metrics_calculator.calculate_metrics(
            np.array(true_labels),
            np.array(predictions)
        )

        # 🔥 打印详细指标报告
        metrics_calculator.print_detailed_metrics(metrics)

        # 在 save_submission 方法中的混淆矩阵可视化部分
        # 🔥 新增：生成混淆矩阵可视化 - 使用映射后的标签名称
        print("\n" + "=" * 60)
        print("🎨 生成混淆矩阵可视化")
        print("=" * 60)

        visualizer = ConfusionMatrixVisualizer(display_names)  # 🔥 使用 display_names

        # 生成融合的混淆矩阵图（数量+百分比）
        cm_path = self.config.OUTPUT_PATH.replace('.csv', '_confusion_matrix.png')
        visualizer.plot_confusion_matrix(
            np.array(true_labels),
            np.array(predictions),
            save_path=cm_path,
            show_plot=True  # 设为False避免在服务器环境显示
        )

        # 生成详细分析图（可选，包含4个子图的综合分析）
        cm_detailed_path = self.config.OUTPUT_PATH.replace('.csv', '_detailed_analysis.png')
        visualizer.plot_detailed_confusion_matrix(
            np.array(true_labels),
            np.array(predictions),
            save_path=cm_detailed_path,
            show_plot=False  # 设为False避免在服务器环境显示
        )

        # 🔥 打印预测分布对比 - 使用映射后的标签名称
        print("\n" + "=" * 60)
        print("📊 预测结果分布 vs 真实分布:")
        print("=" * 60)
        print(f"{'类别':<15} {'真实数量':<12} {'预测数量':<12} {'准确率':<10} {'平均置信度':<12}")
        print("-" * 75)

        for i, class_name in enumerate(display_names):  # 🔥 使用 display_names
            true_count = (df['true_label'] == i).sum()
            pred_count = (df['pred_label'] == i).sum()

            # 计算该类别的准确率和平均置信度
            class_mask = df['true_label'] == i
            if class_mask.sum() > 0:
                class_acc = df[class_mask]['correct'].mean() * 100
                avg_conf = df[class_mask]['confidence'].mean()
            else:
                class_acc = 0.0
                avg_conf = 0.0

            print(f"{i} ({class_name}): {true_count:<10} {pred_count:<10} {class_acc:.2f}%{'':<5} {avg_conf:.4f}")

        print("=" * 75)

        # 🔥 显示错误预测的样本（按置信度排序）
        wrong_predictions = df[~df['correct']].sort_values('confidence', ascending=False)
        if len(wrong_predictions) > 0:
            print(f"\n❌ 错误预测样本 (共 {len(wrong_predictions)} 个，按置信度排序):")
            print(wrong_predictions[['filename', 'true_class', 'pred_class', 'confidence']].head(10).to_string(
                index=False))

            # 🔥 显示低置信度的错误预测
            low_conf_errors = wrong_predictions[wrong_predictions['confidence'] < 0.5]
            if len(low_conf_errors) > 0:
                print(f"\n⚠️  低置信度错误预测 (置信度 < 0.5, 共 {len(low_conf_errors)} 个):")
                print(low_conf_errors[['filename', 'true_class', 'pred_class', 'confidence']].head(5).to_string(
                    index=False))
        else:
            print("\n✅ 所有样本预测正确！")

        # 🔥 返回关键指标用于进一步分析
        return {
            'accuracy': metrics['accuracy'],
            'macro_precision': metrics['macro']['precision'],
            'macro_recall': metrics['macro']['recall'],
            'macro_f1': metrics['macro']['f1'],
            'micro_precision': metrics['micro']['precision'],
            'micro_recall': metrics['micro']['recall'],
            'micro_f1': metrics['micro']['f1'],
            'weighted_precision': metrics['weighted']['precision'],
            'weighted_recall': metrics['weighted']['recall'],
            'weighted_f1': metrics['weighted']['f1']
        }


# ====================== 主程序 ======================
def main():
    """主函数"""
    config = Config()

    print("=" * 60)
    print("🔥 Vision Transformer 测试系统 (标准ViT-Base)")
    print("=" * 60)
    print(f"设备: {config.DEVICE}")
    print(f"图像尺寸: {config.IMG_SIZE}x{config.IMG_SIZE}")
    print(f"Patch尺寸: {config.PATCH_SIZE}x{config.PATCH_SIZE}")
    print(f"嵌入维度: {config.EMBED_DIM}")
    print(f"层数: {config.DEPTH}")
    print(f"注意力头数: {config.NUM_HEADS}")
    print(f"模型路径: {config.MODEL_PATH}")
    print(f"测试集路径: {config.TEST_DIR}")

    # 创建模型
    model = VisionTransformer(config)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"\n✓ 模型参数量: {total_params:,}")

    # 加载训练好的权重
    print(f"\n加载模型权重...")
    try:
        checkpoint = torch.load(config.MODEL_PATH, map_location=config.DEVICE)

        if isinstance(checkpoint, dict):
            if 'model_state_dict' in checkpoint:
                model.load_state_dict(checkpoint['model_state_dict'])
            elif 'state_dict' in checkpoint:
                model.load_state_dict(checkpoint['state_dict'])
            else:
                model.load_state_dict(checkpoint)
        else:
            model.load_state_dict(checkpoint)

        print("✓ 模型加载成功！")

    except Exception as e:
        print(f"❌ 模型加载失败: {e}")
        import traceback
        traceback.print_exc()
        return

    # 创建测试器
    tester = Tester(model, config)

    # 加载测试数据
    test_loader, class_names = tester.load_test_data()

    # 执行预测
    filenames, predictions, true_labels, confidences = tester.predict(test_loader)

    # 保存结果并获取评估指标
    evaluation_metrics = tester.save_submission(filenames, predictions, true_labels, confidences, class_names)

    # 🔥 打印最终总结
    print("\n" + "=" * 80)
    print("🎯 最终评估结果总结")
    print("=" * 80)
    print(f"总体准确率:        {evaluation_metrics['accuracy']:.4f} ({evaluation_metrics['accuracy'] * 100:.2f}%)")
    print(
        f"Macro Precision:   {evaluation_metrics['macro_precision']:.4f} ({evaluation_metrics['macro_precision'] * 100:.2f}%)")
    print(
        f"Macro Recall:      {evaluation_metrics['macro_recall']:.4f} ({evaluation_metrics['macro_recall'] * 100:.2f}%)")
    print(f"Macro F1:          {evaluation_metrics['macro_f1']:.4f} ({evaluation_metrics['macro_f1'] * 100:.2f}%)")
    print(
        f"Micro Precision:   {evaluation_metrics['micro_precision']:.4f} ({evaluation_metrics['micro_precision'] * 100:.2f}%)")
    print(
        f"Micro Recall:      {evaluation_metrics['micro_recall']:.4f} ({evaluation_metrics['micro_recall'] * 100:.2f}%)")
    print(f"Micro F1:          {evaluation_metrics['micro_f1']:.4f} ({evaluation_metrics['micro_f1'] * 100:.2f}%)")
    print("=" * 80)

    print("\n✅ 测试完成！")
    print("📊 混淆矩阵图已生成并保存")


if __name__ == '__main__':
    main()