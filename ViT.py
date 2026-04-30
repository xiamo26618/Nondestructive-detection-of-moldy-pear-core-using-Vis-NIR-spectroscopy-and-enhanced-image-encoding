import time
import torch
import torch.nn as nn
import torch.utils.data as Data
from torch.cuda.amp import autocast, GradScaler
from torchvision.datasets import ImageFolder
from torchvision import transforms
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from pathlib import Path
from typing import Tuple, Optional
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
from sklearn.metrics import davies_bouldin_score, calinski_harabasz_score
from tqdm import tqdm
import warnings

warnings.filterwarnings('ignore')


# ====================== 配置类 ======================
class Config:
    """集中管理所有配置参数"""
    # 模型参数
    IMG_SIZE = 224
    PATCH_SIZE = 16
    IN_CHANNELS = 3
    NUM_CLASSES = 3
    EMBED_DIM = 512
    DEPTH = 8
    NUM_HEADS = 8
    MLP_RATIO = 4.0
    DROPOUT = 0.2
    HARD_CLASSES = [1,2]
    OVERSAMPLE_RATIO =1.2
    # 训练参数
    BATCH_SIZE = 32  # 64 → 32 (因为图像更大)
    NUM_EPOCHS = 500
    LEARNING_RATE = 0.001
    WEIGHT_DECAY = 0.02
    WARMUP_EPOCHS = 10
    PATIENCE = 40
    GRAD_CLIP = 1.0

    # 数据参数
    DATA_DIR = 'train_images'  # 改为多视图数据集
    NUM_WORKERS = 4

    # 归一化参数 (需要重新计算)
    MEAN = [0.07789279 ,0.08070873 ,0.12280048]
    STD = [0.03407845, 0.0347921 , 0.05851521]

    # t-SNE参数
    PCA_COMPONENTS = 50
    TSNE_PERPLEXITY = 30
    TSNE_LEARNING_RATE = 200
    TSNE_ITERATIONS = 1000

    # 保存路径
    SAVE_DIR = Path('results_448')
    MODEL_PATH = SAVE_DIR / 'best_vit_model.pth'
    TSNE_DIR = SAVE_DIR / 'tsne_results'
    TRAIN_DIR = SAVE_DIR / 'training_results'

    # 随机种子
    SEED = 42

    # 设备
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ====================== Vision Transformer 实现 ======================
class PatchEmbedding(nn.Module):
    """图像分块嵌入层 - 优化版"""

    def __init__(self, img_size: int, patch_size: int, in_channels: int, embed_dim: int):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.n_patches = (img_size // patch_size) ** 2

        self.proj = nn.Conv2d(in_channels, embed_dim,
                              kernel_size=patch_size, stride=patch_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.proj(x)  # (B, embed_dim, H', W')
        x = x.flatten(2).transpose(1, 2)  # (B, n_patches, embed_dim)
        return x


class MultiHeadAttention(nn.Module):
    """多头自注意力机制 - 优化版"""

    def __init__(self, embed_dim: int, num_heads: int, dropout: float = 0.2):
        super().__init__()
        assert embed_dim % num_heads == 0, "embed_dim必须能被num_heads整除"

        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.qkv = nn.Linear(embed_dim, embed_dim * 3, bias=False)
        self.proj = nn.Linear(embed_dim, embed_dim)
        self.attn_drop = nn.Dropout(dropout)
        self.proj_drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, C = x.shape

        # 生成Q, K, V并重塑
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)

        # 计算注意力
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        # 加权求和
        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)

        return x


class MLP(nn.Module):
    """前馈神经网络 - 优化版"""

    def __init__(self, in_features: int, hidden_features: Optional[int] = None,
                 out_features: Optional[int] = None, dropout: float = 0.2):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features

        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = nn.GELU()
        self.drop1 = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop2 = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop1(x)
        x = self.fc2(x)
        x = self.drop2(x)
        return x


class TransformerBlock(nn.Module):
    """Transformer编码器块 - 优化版"""

    def __init__(self, embed_dim: int, num_heads: int,
                 mlp_ratio: float = 4.0, dropout: float = 0.2):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim, eps=1e-6)
        self.attn = MultiHeadAttention(embed_dim, num_heads, dropout)
        self.norm2 = nn.LayerNorm(embed_dim, eps=1e-6)
        self.mlp = MLP(embed_dim, int(embed_dim * mlp_ratio), dropout=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class VisionTransformer(nn.Module):
    """Vision Transformer - 优化版"""

    def __init__(self, config: Config):
        super().__init__()
        self.config = config

        # 图像分块嵌入
        self.patch_embed = PatchEmbedding(
            config.IMG_SIZE, config.PATCH_SIZE,
            config.IN_CHANNELS, config.EMBED_DIM
        )
        num_patches = self.patch_embed.n_patches

        # CLS token和位置编码
        self.cls_token = nn.Parameter(torch.zeros(1, 1, config.EMBED_DIM))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, config.EMBED_DIM))
        self.pos_drop = nn.Dropout(config.DROPOUT)

        # Transformer编码器
        self.blocks = nn.ModuleList([
            TransformerBlock(config.EMBED_DIM, config.NUM_HEADS,
                             config.MLP_RATIO, config.DROPOUT)
            for _ in range(config.DEPTH)
        ])

        self.norm = nn.LayerNorm(config.EMBED_DIM, eps=1e-6)
        self.head = nn.Linear(config.EMBED_DIM, config.NUM_CLASSES)

        self._init_weights()

    def _init_weights(self):
        """权重初始化"""
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.cls_token, std=0.02)

        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B = x.shape[0]

        # 图像分块嵌入
        x = self.patch_embed(x)

        # 添加CLS token
        cls_tokens = self.cls_token.expand(B, -1, -1)
        x = torch.cat([cls_tokens, x], dim=1)

        # 添加位置编码
        x = x + self.pos_embed
        x = self.pos_drop(x)

        # Transformer编码器
        for block in self.blocks:
            x = block(x)

        x = self.norm(x)
        cls_output = x[:, 0]

        return self.head(cls_output)

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """提取特征向量"""
        B = x.shape[0]

        x = self.patch_embed(x)
        cls_tokens = self.cls_token.expand(B, -1, -1)
        x = torch.cat([cls_tokens, x], dim=1)
        x = x + self.pos_embed
        x = self.pos_drop(x)

        for block in self.blocks:
            x = block(x)

        x = self.norm(x)
        return x[:, 0]


# ====================== 自定义数据集 ======================
class EnhancedImageFolder(ImageFolder):
    """增强版ImageFolder - 支持类别特定的数据增强"""

    def __init__(self, root, transform=None, hard_transform=None, hard_classes=None):
        super().__init__(root, transform=transform)
        self.hard_transform = hard_transform
        self.hard_classes = hard_classes or []

    def __getitem__(self, index):
        path, target = self.samples[index]
        sample = self.loader(path)

        # 🔥 根据类别选择增强策略
        if target in self.hard_classes and self.hard_transform is not None:
            sample = self.hard_transform(sample)
        elif self.transform is not None:
            sample = self.transform(sample)

        return sample, target


# ====================== 数据处理 ======================
# ====================== 增强的数据处理 ======================
class DataProcessor:
    """数据处理类 - 🔥 减少增强强度"""

    def __init__(self, config: Config):
        self.config = config

    def get_standard_transforms(self) -> transforms.Compose:
        """🔥 标准增强 - 大幅减弱"""
        normalize = transforms.Normalize(self.config.MEAN, self.config.STD)

        return transforms.Compose([
            transforms.Resize((self.config.IMG_SIZE, self.config.IMG_SIZE)),
            # 🔥 只保留最基本的增强
            transforms.RandomHorizontalFlip(p=0.3),  # 0.5 → 0.3
            transforms.RandomRotation(5),  # 10 → 5
            transforms.ColorJitter(brightness=0.1, contrast=0.1),  # 0.2 → 0.1
            transforms.ToTensor(),
            normalize
        ])

    def get_hard_class_transforms(self) -> transforms.Compose:
        """🔥 难分类别增强 - 大幅减弱"""
        normalize = transforms.Normalize(self.config.MEAN, self.config.STD)

        return transforms.Compose([
            transforms.Resize((self.config.IMG_SIZE, self.config.IMG_SIZE)),
            # 🔥 减少增强种类和强度
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(10),  # 20 → 10
            transforms.ColorJitter(
                brightness=0.2,  # 0.4 → 0.2
                contrast=0.2,    # 0.4 → 0.2
                saturation=0.1,  # 0.3 → 0.1
                hue=0.05         # 0.1 → 0.05
            ),
            # 🔥 移除这些激进的增强
            # transforms.RandomAffine(...)  # 删除
            # transforms.RandomPerspective(...)  # 删除
            # transforms.GaussianBlur(...)  # 删除
            transforms.ToTensor(),
            # 🔥 降低随机擦除概率
            transforms.RandomErasing(p=0.1, scale=(0.02, 0.1)),  # 0.3 → 0.1
            normalize
        ])


    def load_data(self) -> Tuple[Data.DataLoader, list]:
        """🔥 加载数据并进行类别平衡"""
        from torch.utils.data import WeightedRandomSampler

        # 创建增强数据集
        dataset = EnhancedImageFolder(
            self.config.DATA_DIR,
            transform=self.get_standard_transforms(),
            hard_transform=self.get_hard_class_transforms(),
            hard_classes=self.config.HARD_CLASSES
        )

        # 计算类别分布
        targets = np.array(dataset.targets)
        class_counts = np.bincount(targets)

        print(f"\n{'=' * 60}")
        print("📊 原始类别分布:")
        print(f"{'=' * 60}")
        for i, count in enumerate(class_counts):
            marker = " 🔥" if i in self.config.HARD_CLASSES else ""
            print(f"类别 {i}: {count} 样本 ({count / len(targets) * 100:.2f}%){marker}")

        # 🔥 计算采样权重（对难分类别过采样）
        class_weights = np.ones(len(class_counts))
        for hard_class in self.config.HARD_CLASSES:
            class_weights[hard_class] = self.config.OVERSAMPLE_RATIO

        # 归一化权重
        class_weights = class_weights / class_weights.sum() * len(class_counts)
        sample_weights = class_weights[targets]

        print(f"\n{'=' * 60}")
        print("⚖️ 采样权重:")
        print(f"{'=' * 60}")
        for i, weight in enumerate(class_weights):
            marker = " 🔥" if i in self.config.HARD_CLASSES else ""
            print(f"类别 {i}: {weight:.4f}{marker}")
        print(f"{'=' * 60}\n")

        # 创建加权采样器
        sampler = WeightedRandomSampler(
            weights=sample_weights,
            num_samples=len(sample_weights),
            replacement=True
        )

        # 创建数据加载器
        dataloader = Data.DataLoader(
            dataset,
            batch_size=self.config.BATCH_SIZE,
            sampler=sampler,  # 🔥 使用加权采样
            num_workers=self.config.NUM_WORKERS,
            pin_memory=True,
            drop_last=True,
            persistent_workers=True if self.config.NUM_WORKERS > 0 else False
        )

        print(f"✓ 训练集大小: {len(dataset)}")
        print(f"✓ 类别数量: {len(dataset.classes)}")
        print(f"✓ 类别名称: {dataset.classes}")

        return dataloader, dataset.classes


# ====================== 训练器 ======================
class Trainer:
    """训练器类"""

    def __init__(self, model: nn.Module, config: Config):
        self.model = model.to(config.DEVICE)
        self.config = config
        self.device = config.DEVICE

        # 优化器和调度器
        self.optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=config.LEARNING_RATE,
            betas=(0.9, 0.999),
            weight_decay=config.WEIGHT_DECAY
        )

        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=config.NUM_EPOCHS,
            eta_min=1e-6
        )

        self.criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
        self.scaler = GradScaler()  # 混合精度训练

        # 训练状态
        self.best_loss = float('inf')
        self.best_epoch = 0
        self.patience_counter = 0
        self.history = {
            'epoch': [],
            'train_loss': [],
            'train_acc': [],
            'learning_rate': []
        }

    def _warmup_lr(self, epoch: int):
        """学习率预热"""
        if epoch < self.config.WARMUP_EPOCHS:
            warmup_lr_start = 1e-6
            lr = warmup_lr_start + (self.config.LEARNING_RATE - warmup_lr_start) * \
                 epoch / self.config.WARMUP_EPOCHS
            for param_group in self.optimizer.param_groups:
                param_group['lr'] = lr

    def train_epoch(self, dataloader: Data.DataLoader, epoch: int) -> Tuple[float, float]:
        """训练一个epoch"""
        self.model.train()
        total_loss = 0.0
        total_correct = 0
        total_samples = 0

        pbar = tqdm(dataloader, desc=f'Epoch {epoch + 1}/{self.config.NUM_EPOCHS}')

        for images, labels in pbar:
            images, labels = images.to(self.device), labels.to(self.device)

            # 混合精度训练
            with autocast():
                outputs = self.model(images)
                loss = self.criterion(outputs, labels)

            self.optimizer.zero_grad()
            self.scaler.scale(loss).backward()
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.GRAD_CLIP)
            self.scaler.step(self.optimizer)
            self.scaler.update()

            # 统计
            total_loss += loss.item() * images.size(0)
            preds = outputs.argmax(dim=1)
            total_correct += (preds == labels).sum().item()
            total_samples += images.size(0)

            # 更新进度条
            pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'acc': f'{(preds == labels).float().mean():.4f}'
            })

        avg_loss = total_loss / total_samples
        avg_acc = total_correct / total_samples

        return avg_loss, avg_acc

    def train(self, dataloader: Data.DataLoader):
        """完整训练流程"""
        print("\n" + "=" * 60)
        print("🔥 开始训练")
        print("=" * 60)

        start_time = time.time()

        for epoch in range(self.config.NUM_EPOCHS):
            # 学习率预热
            self._warmup_lr(epoch)

            # 训练一个epoch
            train_loss, train_acc = self.train_epoch(dataloader, epoch)

            # 记录历史
            current_lr = self.optimizer.param_groups[0]['lr']
            self.history['epoch'].append(epoch + 1)
            self.history['train_loss'].append(train_loss)
            self.history['train_acc'].append(train_acc)
            self.history['learning_rate'].append(current_lr)

            # 打印信息
            print(f"\nEpoch {epoch + 1} - Loss: {train_loss:.4f}, "
                  f"Acc: {train_acc:.4f}, LR: {current_lr:.6f}")

            # 保存最佳模型
            if train_loss < self.best_loss:
                self.best_loss = train_loss
                self.best_epoch = epoch + 1
                self.patience_counter = 0
                torch.save(self.model.state_dict(), self.config.MODEL_PATH)
                print(f"✓ 保存最佳模型 (Loss: {self.best_loss:.4f})")
            else:
                self.patience_counter += 1

            # 早停
            if self.patience_counter >= self.config.PATIENCE:
                print(f"\n早停触发！在epoch {epoch + 1}停止训练")
                break

            # 更新学习率
            if epoch >= self.config.WARMUP_EPOCHS:
                self.scheduler.step()

        total_time = time.time() - start_time
        print(f"\n✓ 训练完成！总用时: {total_time // 60:.0f}m {total_time % 60:.0f}s")
        print(f"✓ 最佳Loss: {self.best_loss:.4f} (Epoch {self.best_epoch})")

        return pd.DataFrame(self.history)


# ====================== 可视化和分析 ======================
class Visualizer:
    """可视化类"""

    def __init__(self, config: Config):
        self.config = config
        config.TRAIN_DIR.mkdir(parents=True, exist_ok=True)
        config.TSNE_DIR.mkdir(parents=True, exist_ok=True)

    def plot_training_curves(self, history: pd.DataFrame):
        """绘制训练曲线"""
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))

        # Loss曲线
        axes[0].plot(history['epoch'], history['train_loss'], 'ro-', linewidth=2, markersize=3)
        axes[0].set_xlabel('Epoch', fontweight='bold')
        axes[0].set_ylabel('Loss', fontweight='bold')
        axes[0].set_title('Training Loss', fontweight='bold')
        axes[0].grid(True, alpha=0.3)

        # Accuracy曲线
        axes[1].plot(history['epoch'], history['train_acc'], 'go-', linewidth=2, markersize=3)
        axes[1].set_xlabel('Epoch', fontweight='bold')
        axes[1].set_ylabel('Accuracy', fontweight='bold')
        axes[1].set_title('Training Accuracy', fontweight='bold')
        axes[1].grid(True, alpha=0.3)

        # Learning Rate曲线
        axes[2].plot(history['epoch'], history['learning_rate'], 'bs-', linewidth=2, markersize=3)
        axes[2].set_xlabel('Epoch', fontweight='bold')
        axes[2].set_ylabel('Learning Rate', fontweight='bold')
        axes[2].set_title('Learning Rate Schedule', fontweight='bold')
        axes[2].grid(True, alpha=0.3)

        plt.tight_layout()
        save_path = self.config.TRAIN_DIR / 'training_curves.png'
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ 训练曲线已保存至: {save_path}")
        plt.close()

    def plot_tsne(self, features_2d: np.ndarray, labels: np.ndarray,
                  class_names: list, db_index: float, ch_index: float):
        """绘制t-SNE可视化 - 优化颜色映射"""
        # 🎨 使用更加区分明显的颜色方案
        colors = [
            '#E74C3C',  # 鲜红色 (类别0)
            '#3498DB',  # 亮蓝色 (类别1)
            '#2ECC71',  # 翠绿色 (类别2)
        ]

        # 不同的标记形状
        markers = ['o', 's', '^']  # 圆形、方形、三角形

        plt.figure(figsize=(14, 12))

        for i, class_name in enumerate(class_names):
            mask = labels == i
            plt.scatter(
                features_2d[mask, 0],
                features_2d[mask, 1],
                c=colors[i],
                label=class_name,
                alpha=0.7,  # 增加透明度
                s=80,  # 增大点的大小
                marker=markers[i],  # 不同形状
                edgecolors='white',  # 白色边缘
                linewidth=1.5
            )

        plt.xlabel('t-SNE Dimension 1', fontsize=16, fontweight='bold')
        plt.ylabel('t-SNE Dimension 2', fontsize=16, fontweight='bold')
        plt.title(
            f't-SNE Visualization (448x448 Multi-View)\n'
            f'DB Index: {db_index:.4f} | CH Index: {ch_index:.4f}',
            fontsize=18, fontweight='bold', pad=20
        )
        plt.legend(fontsize=14, loc='best', framealpha=0.95,
                   edgecolor='black', fancybox=True, shadow=True)
        plt.grid(True, alpha=0.2, linestyle='--', linewidth=0.5)

        # 设置背景色
        ax = plt.gca()
        ax.set_facecolor('#F8F9FA')

        plt.tight_layout()

        save_path = self.config.TSNE_DIR / 'tsne_visualization.png'
        plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
        print(f"✓ t-SNE可视化已保存至: {save_path}")
        plt.close()


class FeatureAnalyzer:
    """特征分析类"""

    def __init__(self, model: nn.Module, config: Config):
        self.model = model
        self.config = config
        self.device = config.DEVICE

    def extract_features(self, dataloader: Data.DataLoader) -> Tuple[np.ndarray, np.ndarray]:
        """提取特征"""
        self.model.eval()
        features_list, labels_list = [], []

        print("\n提取特征中...")
        with torch.no_grad():
            for images, labels in tqdm(dataloader, desc='提取特征'):
                images = images.to(self.device)
                features = self.model.extract_features(images)
                features_list.append(features.cpu())
                labels_list.append(labels)

        features = torch.cat(features_list, dim=0).numpy()
        labels = torch.cat(labels_list, dim=0).numpy()

        print(f"✓ 特征提取完成！形状: {features.shape}")
        return features, labels

    def perform_tsne_analysis(self, dataloader: Data.DataLoader, class_names: list):
        """执行PCA+t-SNE分析"""
        print("\n" + "=" * 60)
        print("🔥 开始PCA+t-SNE降维分析")
        print("=" * 60)

        # 提取特征
        features, labels = self.extract_features(dataloader)

        # PCA降维
        print(f"\n执行PCA降维 ({features.shape[1]}维 → {self.config.PCA_COMPONENTS}维)...")
        pca = PCA(n_components=self.config.PCA_COMPONENTS, random_state=self.config.SEED)
        features_pca = pca.fit_transform(features)
        print(f"✓ PCA完成！保留方差: {pca.explained_variance_ratio_.sum():.4f}")

        # t-SNE降维
        print(f"\n执行t-SNE降维 ({self.config.PCA_COMPONENTS}维 → 2维)...")
        tsne = TSNE(
            n_components=2,
            perplexity=self.config.TSNE_PERPLEXITY,
            learning_rate=self.config.TSNE_LEARNING_RATE,
            n_iter=self.config.TSNE_ITERATIONS,
            random_state=self.config.SEED,
            verbose=1
        )
        features_2d = tsne.fit_transform(features_pca)
        print("✓ t-SNE完成！")

        # 计算聚类指标
        db_index = davies_bouldin_score(features_2d, labels)
        ch_index = calinski_harabasz_score(features_2d, labels)

        print(f"\n{'=' * 60}")
        print("聚类评估指标:")
        print(f"{'=' * 60}")
        print(f"Davies-Bouldin Index: {db_index:.4f} (越小越好)")
        print(f"Calinski-Harabasz Index: {ch_index:.4f} (越大越好)")
        print(f"{'=' * 60}")

        # 保存结果
        self._save_results(features_2d, labels, class_names, db_index, ch_index)

        return features_2d, labels, db_index, ch_index

    def _save_results(self, features_2d: np.ndarray, labels: np.ndarray,
                      class_names: list, db_index: float, ch_index: float):
        """保存分析结果"""
        # 保存CSV
        df = pd.DataFrame({
            'tsne_dim1': features_2d[:, 0],
            'tsne_dim2': features_2d[:, 1],
            'label': labels,
            'class_name': [class_names[label] for label in labels]
        })
        csv_path = self.config.TSNE_DIR / 'tsne_features.csv'
        df.to_csv(csv_path, index=False)
        print(f"✓ t-SNE数据已保存至: {csv_path}")

        # 保存指标
        metrics_path = self.config.TSNE_DIR / 'clustering_metrics.txt'
        with open(metrics_path, 'w', encoding='utf-8') as f:
            f.write("Vision Transformer (448x448) - 聚类分析结果\n")
            f.write("=" * 60 + "\n\n")
            f.write(f"图像尺寸: 448x448\n")
            f.write(f"Patch数量: {(448 // 16) ** 2}\n\n")
            f.write(f"Davies-Bouldin Index: {db_index:.6f}\n")
            f.write(f"Calinski-Harabasz Index: {ch_index:.6f}\n\n")
            f.write("每类样本数:\n")
            for i, name in enumerate(class_names):
                count = (labels == i).sum()
                f.write(f"{name}: {count}\n")
        print(f"✓ 聚类指标已保存至: {metrics_path}")


# ====================== 主程序 ======================
# ====================== 主程序 ======================
def set_seed(seed: int):
    """设置随机种子"""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def main():
    """主函数 - 增强版"""
    # 初始化配置
    config = Config()
    config.SAVE_DIR.mkdir(parents=True, exist_ok=True)
    set_seed(config.SEED)

    print("=" * 60)
    print("🔥 Vision Transformer 训练系统 (增强版)")
    print("=" * 60)
    print(f"设备: {config.DEVICE}")
    print(f"图像尺寸: {config.IMG_SIZE}x{config.IMG_SIZE}")
    print(f"Patch数量: {(config.IMG_SIZE // config.PATCH_SIZE) ** 2}")
    print(f"批次大小: {config.BATCH_SIZE}")
    print(f"训练轮数: {config.NUM_EPOCHS}")
    print(f"🔥 难分类别: {config.HARD_CLASSES}")
    print(f"🔥 过采样倍数: {config.OVERSAMPLE_RATIO}x")

    # 🔥 加载数据（带类别特定增强和过采样）
    data_processor = DataProcessor(config)
    train_loader, class_names = data_processor.load_data()

    # 创建模型
    model = VisionTransformer(config)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"\n✓ 模型参数量: {total_params:,}")

    # 训练
    trainer = Trainer(model, config)
    history = trainer.train(train_loader)

    # 保存训练历史
    history.to_csv(config.SAVE_DIR / 'training_history.csv', index=False)

    # 可视化
    visualizer = Visualizer(config)
    visualizer.plot_training_curves(history)

    # 加载最佳模型进行分析
    model.load_state_dict(torch.load(config.MODEL_PATH))

    # 特征分析
    analyzer = FeatureAnalyzer(model, config)
    features_2d, labels, db_index, ch_index = analyzer.perform_tsne_analysis(
        train_loader, class_names
    )

    # 绘制t-SNE
    visualizer.plot_tsne(features_2d, labels, class_names, db_index, ch_index)

    print("\n✅ 所有任务完成！")
    print(f"✓ 结果保存在: {config.SAVE_DIR}")
    print(f"\n🔥 增强策略总结:")
    print(f"  - 类别 {config.HARD_CLASSES} 使用强化数据增强")
    print(f"  - 过采样倍数: {config.OVERSAMPLE_RATIO}x")
    print(f"  - 增强方法: 旋转、平移、缩放、剪切、透视、颜色抖动、模糊、随机擦除")


if __name__ == '__main__':
    main()

