import torch
import torch.utils.data as Data
from torchvision import transforms
from torchvision.datasets import ImageFolder
import numpy as np
from sklearn.metrics import confusion_matrix, classification_report, precision_score, recall_score, f1_score
import torch.nn as nn
import pandas as pd
import os


# ====================== 🔥 与训练完全一致的RBM实现 ======================
class RBM(nn.Module):
    """与训练时完全一致的受限玻尔兹曼机"""

    def __init__(self, n_visible, n_hidden, learning_rate=0.01):
        super(RBM, self).__init__()
        self.n_visible = n_visible
        self.n_hidden = n_hidden
        self.learning_rate = learning_rate

        # 权重初始化 - 与训练时一致
        self.W = nn.Parameter(torch.randn(n_visible, n_hidden) * 0.01)
        self.v_bias = nn.Parameter(torch.zeros(n_visible))
        self.h_bias = nn.Parameter(torch.zeros(n_hidden))

    def sample_h(self, v):
        """从可见层采样隐藏层 P(h|v)"""
        activation = torch.matmul(v, self.W) + self.h_bias
        p_h_given_v = torch.sigmoid(activation)
        h_sample = torch.bernoulli(p_h_given_v)
        return p_h_given_v, h_sample

    def sample_v(self, h):
        """从隐藏层采样可见层 P(v|h)"""
        activation = torch.matmul(h, self.W.t()) + self.v_bias
        p_v_given_h = torch.sigmoid(activation)
        v_sample = torch.bernoulli(p_v_given_h)
        return p_v_given_h, v_sample

    def forward(self, v):
        """前向传播：返回隐藏层概率"""
        p_h, _ = self.sample_h(v)
        return p_h


# ====================== 🔥 与训练完全一致的DBN实现 ======================
class DBN(nn.Module):
    """与训练时完全一致的深度信念网络 - 三分类"""

    def __init__(self, layer_sizes, num_classes=3, pretrain_lr=0.01, pretrain_epochs=10):
        super(DBN, self).__init__()
        self.layer_sizes = layer_sizes
        self.num_classes = num_classes
        self.pretrain_lr = pretrain_lr
        self.pretrain_epochs = pretrain_epochs

        # 创建RBM层
        self.rbm_layers = nn.ModuleList()
        for i in range(len(layer_sizes) - 1):
            rbm = RBM(layer_sizes[i], layer_sizes[i + 1], learning_rate=pretrain_lr)
            self.rbm_layers.append(rbm)

        # 微调阶段的神经网络
        self.neural_network = nn.ModuleList()
        for i in range(len(layer_sizes) - 1):
            self.neural_network.append(nn.Linear(layer_sizes[i], layer_sizes[i + 1]))

        # 分类器
        self.classifier = nn.Linear(layer_sizes[-1], num_classes)

        # 激活函数和正则化
        self.activation = nn.Sigmoid()  # DBN使用sigmoid
        self.dropout = nn.Dropout(0.3)

        self.is_pretrained = False

    def forward(self, x):
        """前向传播 - 三分类"""
        x = x.view(x.size(0), -1)

        # 通过所有隐藏层
        for i, layer in enumerate(self.neural_network):
            x = layer(x)
            x = self.activation(x)

            # 在训练时使用dropout（除了最后一层）
            if self.training and i < len(self.neural_network) - 1:
                x = self.dropout(x)

        # 分类层 - 输出3个类别的logits
        x = self.classifier(x)
        return x

    def extract_features(self, x):
        """提取最后一层隐藏层特征"""
        x = x.view(x.size(0), -1)

        # 通过所有隐藏层
        for layer in self.neural_network:
            x = layer(x)
            x = self.activation(x)

        return x


def test_data_process():
    """加载测试数据集 - 与训练时完全一致的预处理"""
    ROOT_TEST = 'C:/Users/xiamo/PycharmProjects/USE/2D/DBN/igaf/test_images'

    # 使用与训练时完全相同的归一化参数
    test_transform = transforms.Compose([
        transforms.Resize((224, 224)),  # 与训练时一致的224x224
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.14046557, 0.153066, 0.15527488],
                             std=[0.28846534, 0.2960211, 0.29080589])  # 训练时的归一化参数
    ])

    test_data = ImageFolder(ROOT_TEST, transform=test_transform)
    test_dataloader = Data.DataLoader(
        dataset=test_data,
        batch_size=16,  # 与训练时验证集batch_size一致
        shuffle=False,
        num_workers=2,
        pin_memory=True
    )

    print(f"测试集大小: {len(test_data)}")
    print(f"类别数量: {len(test_data.classes)}")
    print(f"类别名称: {test_data.classes}")

    # 确认是三分类
    assert len(test_data.classes) == 3, f"期望3个类别，但发现{len(test_data.classes)}个类别"

    return test_dataloader, test_data.classes


def calculate_metrics_multiclass(y_true, y_pred, num_classes=3):
    """计算多分类指标"""
    cm = confusion_matrix(y_true, y_pred, labels=list(range(num_classes)))

    # 计算每个类别的指标
    per_class_acc = []
    per_class_precision = []
    per_class_recall = []
    per_class_f1 = []

    for i in range(num_classes):
        # 召回率（该类别的准确率）
        if cm[i].sum() > 0:
            recall = cm[i, i] / cm[i].sum()
        else:
            recall = 0.0
        per_class_recall.append(recall)
        per_class_acc.append(recall)

        # 精确率
        if cm[:, i].sum() > 0:
            precision = cm[i, i] / cm[:, i].sum()
        else:
            precision = 0.0
        per_class_precision.append(precision)

        # F1分数
        if precision + recall > 0:
            f1 = 2 * (precision * recall) / (precision + recall)
        else:
            f1 = 0.0
        per_class_f1.append(f1)

    # 整体准确率
    overall_acc = np.trace(cm) / cm.sum()

    # 平均准确率
    avg_acc = np.mean(per_class_acc)

    # 宏平均和加权平均
    macro_precision = precision_score(y_true, y_pred, average='macro', zero_division=0)
    macro_recall = recall_score(y_true, y_pred, average='macro', zero_division=0)
    macro_f1 = f1_score(y_true, y_pred, average='macro', zero_division=0)

    weighted_precision = precision_score(y_true, y_pred, average='weighted', zero_division=0)
    weighted_recall = recall_score(y_true, y_pred, average='weighted', zero_division=0)
    weighted_f1 = f1_score(y_true, y_pred, average='weighted', zero_division=0)

    return {
        'overall_acc': overall_acc,
        'avg_acc': avg_acc,
        'per_class_acc': per_class_acc,
        'per_class_precision': per_class_precision,
        'per_class_recall': per_class_recall,
        'per_class_f1': per_class_f1,
        'macro_precision': macro_precision,
        'macro_recall': macro_recall,
        'macro_f1': macro_f1,
        'weighted_precision': weighted_precision,
        'weighted_recall': weighted_recall,
        'weighted_f1': weighted_f1,
        'confusion_matrix': cm
    }


def test_model_process(model, test_dataloader, class_names, device, num_classes=3):
    """测试模型准确率 - 详细版本"""
    model = model.to(device)
    model.eval()

    criterion = nn.CrossEntropyLoss()

    all_preds = []
    all_labels = []
    total_loss = 0.0
    class_correct = [0] * num_classes
    class_total = [0] * num_classes

    print("\n" + "=" * 80)
    print("🔥 开始测试DBN三分类模型")
    print("=" * 80)

    with torch.no_grad():
        for batch_idx, (test_data_x, test_data_y) in enumerate(test_dataloader):
            test_data_x = test_data_x.to(device)
            test_data_y = test_data_y.to(device)

            output = model(test_data_x)
            loss = criterion(output, test_data_y)
            total_loss += loss.item()

            pre_lab = torch.argmax(output, dim=1)

            # 收集所有预测和标签
            all_preds.extend(pre_lab.cpu().numpy())
            all_labels.extend(test_data_y.cpu().numpy())

            # 统计各类别正确数
            for i in range(test_data_y.size(0)):
                label = test_data_y[i].item()
                class_total[label] += 1
                if pre_lab[i].item() == label:
                    class_correct[label] += 1

            if (batch_idx + 1) % 10 == 0:
                print(f"  处理批次 [{batch_idx + 1}/{len(test_dataloader)}]")

    # 计算详细指标
    metrics = calculate_metrics_multiclass(all_labels, all_preds, num_classes)
    avg_loss = total_loss / len(test_dataloader)

    print("\n" + "=" * 80)
    print("【DBN三分类测试结果】")
    print("=" * 80)
    print(f"样本总数: {len(all_labels)}")
    print(f"整体准确率 (Overall Accuracy): {metrics['overall_acc']:.4f}")
    print(f"平均类别准确率 (Average Accuracy): {metrics['avg_acc']:.4f}")
    print(f"平均损失: {avg_loss:.4f}")

    print(f"\n宏平均指标:")
    print(f"  精确率: {metrics['macro_precision']:.4f}")
    print(f"  召回率: {metrics['macro_recall']:.4f}")
    print(f"  F1分数: {metrics['macro_f1']:.4f}")

    print(f"\n加权平均指标:")
    print(f"  精确率: {metrics['weighted_precision']:.4f}")
    print(f"  召回率: {metrics['weighted_recall']:.4f}")
    print(f"  F1分数: {metrics['weighted_f1']:.4f}")

    print("\n各类别详细指标:")
    print("-" * 80)
    print(f"{'类别':<15} {'样本数':<10} {'准确率':<12} {'精确率':<12} {'召回率':<12} {'F1分数':<12}")
    print("-" * 80)
    for i in range(num_classes):
        class_name = class_names[i] if i < len(class_names) else f'Class_{i}'
        print(f"{class_name:<15} {class_total[i]:<10} {metrics['per_class_acc'][i]:<12.4f} "
              f"{metrics['per_class_precision'][i]:<12.4f} {metrics['per_class_recall'][i]:<12.4f} "
              f"{metrics['per_class_f1'][i]:<12.4f}")
    print("-" * 80)

    print("\n混淆矩阵:")
    print(metrics['confusion_matrix'])
    print("\n混淆矩阵说明：")
    print("行：真实标签，列：预测标签")

    print("\nScikit-learn分类报告:")
    target_names = [class_names[i] if i < len(class_names) else f'Class_{i}' for i in range(num_classes)]
    print(classification_report(all_labels, all_preds, target_names=target_names, digits=4))
    print("=" * 80)

    return metrics['overall_acc'], metrics['avg_acc'], metrics


def test_single_samples(model, test_dataloader, class_names, device, num_samples=30, num_classes=3):
    """逐个样本预测（三分类）"""
    model = model.to(device)
    model.eval()

    print(f"\n前 {num_samples} 个样本的逐个预测结果：")
    print("=" * 120)
    print(f"{'样本ID':<8} {'预测类别':<15} {'真实类别':<15} {'置信度分布':<60} {'结果':<8}")
    print("=" * 120)

    count = 0
    correct_count = 0

    with torch.no_grad():
        for batch_idx, (b_x, b_y) in enumerate(test_dataloader):
            b_x = b_x.to(device)
            b_y = b_y.to(device)

            output = model(b_x)
            probs = torch.softmax(output, dim=1)
            preds = torch.argmax(output, dim=1)

            for i in range(b_x.size(0)):
                if count >= num_samples:
                    print("=" * 120)
                    print(
                        f"前{num_samples}个样本准确率: {correct_count}/{num_samples} = {correct_count / num_samples:.4f}")
                    return

                pred_idx = preds[i].item()
                true_idx = b_y[i].item()

                pred_class = class_names[pred_idx] if pred_idx < len(class_names) else f'Class_{pred_idx}'
                true_class = class_names[true_idx] if true_idx < len(class_names) else f'Class_{true_idx}'

                # 获取所有类别的置信度
                conf_str = " ".join([f"C{j}:{probs[i][j].item():.3f}" for j in range(num_classes)])

                mark = "✓" if pred_idx == true_idx else "✗"
                if pred_idx == true_idx:
                    correct_count += 1

                print(f"{count + 1:<8} {pred_class:<15} {true_class:<15} {conf_str:<60} {mark:<8}")
                count += 1

    print("=" * 120)


def analyze_errors(model, test_dataloader, class_names, device, num_classes=3):
    """分析错误预测的样本"""
    model = model.to(device)
    model.eval()

    errors = []
    class_errors = {i: {j: 0 for j in range(num_classes)} for i in range(num_classes)}

    with torch.no_grad():
        sample_idx = 0
        for b_x, b_y in test_dataloader:
            b_x = b_x.to(device)
            b_y = b_y.to(device)

            output = model(b_x)
            probs = torch.softmax(output, dim=1)
            preds = torch.argmax(output, dim=1)

            for i in range(b_x.size(0)):
                pred = preds[i].item()
                true = b_y[i].item()

                if pred != true:
                    errors.append({
                        'sample_idx': sample_idx,
                        'true': true,
                        'pred': pred,
                        'true_class': class_names[true] if true < len(class_names) else f'Class_{true}',
                        'pred_class': class_names[pred] if pred < len(class_names) else f'Class_{pred}',
                        'confidence': probs[i][pred].item(),
                        'true_confidence': probs[i][true].item()
                    })
                    class_errors[true][pred] += 1

                sample_idx += 1

    if errors:
        print(f"\n错误预测分析（共{len(errors)}个错误）:")
        print("=" * 100)
        print(f"{'样本ID':<10} {'真实类别':<15} {'预测类别':<15} {'预测置信度':<15} {'真实类置信度':<15}")
        print("=" * 100)
        for err in errors[:20]:  # 只显示前20个
            print(f"{err['sample_idx']:<10} {err['true_class']:<15} {err['pred_class']:<15} "
                  f"{err['confidence']:<15.4f} {err['true_confidence']:<15.4f}")

        if len(errors) > 20:
            print(f"... 还有 {len(errors) - 20} 个错误样本")

        print("=" * 100)

        # 错误类型分析
        print("\n错误类型分析:")
        print("真实类别 -> 预测类别 (错误数量)")
        for true_class in range(num_classes):
            for pred_class in range(num_classes):
                if class_errors[true_class][pred_class] > 0:
                    true_name = class_names[true_class] if true_class < len(class_names) else f'Class_{true_class}'
                    pred_name = class_names[pred_class] if pred_class < len(class_names) else f'Class_{pred_class}'
                    print(f"{true_name} -> {pred_name}: {class_errors[true_class][pred_class]}")

    else:
        print("\n✓ 完美！没有错误预测！")


def save_test_results(metrics, class_names, save_path='test_results'):
    """保存测试结果"""
    os.makedirs(save_path, exist_ok=True)

    # 保存详细结果
    results_df = pd.DataFrame({
        'Metric': [
            'Overall Accuracy',
            'Average Class Accuracy',
            'Macro Precision',
            'Macro Recall',
            'Macro F1',
            'Weighted Precision',
            'Weighted Recall',
            'Weighted F1'
        ],
        'Value': [
            f"{metrics['overall_acc']:.4f}",
            f"{metrics['avg_acc']:.4f}",
            f"{metrics['macro_precision']:.4f}",
            f"{metrics['macro_recall']:.4f}",
            f"{metrics['macro_f1']:.4f}",
            f"{metrics['weighted_precision']:.4f}",
            f"{metrics['weighted_recall']:.4f}",
            f"{metrics['weighted_f1']:.4f}"
        ]
    })

    results_df.to_csv(os.path.join(save_path, 'dbn_test_results.csv'), index=False)

    # 保存每类别结果
    class_results_df = pd.DataFrame({
        'Class': class_names,
        'Accuracy': metrics['per_class_acc'],
        'Precision': metrics['per_class_precision'],
        'Recall': metrics['per_class_recall'],
        'F1_Score': metrics['per_class_f1']
    })

    class_results_df.to_csv(os.path.join(save_path, 'dbn_class_results.csv'), index=False)

    # 保存混淆矩阵
    cm_df = pd.DataFrame(metrics['confusion_matrix'],
                         index=[f'True_{name}' for name in class_names],
                         columns=[f'Pred_{name}' for name in class_names])
    cm_df.to_csv(os.path.join(save_path, 'dbn_confusion_matrix.csv'))

    print(f"\n✓ 测试结果已保存至: {save_path}/")


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else 'cpu'
    print(f"使用设备: {device}")

    # 🔥 创建与训练时完全相同的DBN模型
    layer_sizes = [224 * 224 * 3, 2048, 512, 128]  # 与训练时完全一致：150528 -> 2048 -> 512 -> 128
    num_classes = 3  # 三分类

    model = DBN(
        layer_sizes=layer_sizes,
        num_classes=num_classes,
        pretrain_lr=0.01,
        pretrain_epochs=8  # 与训练时一致
    )

    print(f"模型参数量: {sum(p.numel() for p in model.parameters()):,}")
    print(f"网络结构: {layer_sizes}")
    print(f"输出类别: {num_classes} (三分类)")

    # 加载训练好的模型权重
    model_path = 'C:/Users/xiamo/PycharmProjects/USE/2D/DBN/igaf/best_dbn_3class_model.pth'  # 修改为训练时保存的模型名
    try:
        model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
        print(f"✓ 成功加载模型权重: {model_path}")
    except FileNotFoundError:
        print(f"✗ 未找到 {model_path}，将使用随机初始化的模型（结果会很差）")
    except Exception as e:
        print(f"✗ 加载模型权重时发生错误: {e}")

    model = model.to(device)

    # 加载测试数据
    try:
        test_dataloader, class_names = test_data_process()
        print(f"✓ 测试数据加载成功，类别: {class_names}")
    except Exception as e:
        print(f"✗ 测试数据加载失败: {e}")
        exit(1)

    # 整体评估
    overall_acc, avg_acc, metrics = test_model_process(model, test_dataloader, class_names, device, num_classes=3)

    # 逐样本查看
    test_single_samples(model, test_dataloader, class_names, device, num_samples=30, num_classes=3)

    # 错误分析
    analyze_errors(model, test_dataloader, class_names, device, num_classes=3)

    # 保存结果
    save_test_results(metrics, class_names, save_path='dbn_test_results')

    print(f"\n✅ DBN三分类测试完成！")
    print(f"📊 最终结果: 整体准确率 {overall_acc:.4f}, 平均类别准确率 {avg_acc:.4f}")
    print(f"🎯 最佳验证准确率(训练时): 0.8381")
