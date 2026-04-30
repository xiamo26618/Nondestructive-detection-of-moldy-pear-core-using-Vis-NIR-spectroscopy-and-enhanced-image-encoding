import numpy as np
import pandas as pd
import cv2
import os
from sklearn.preprocessing import MinMaxScaler
import matplotlib.pyplot as plt
import warnings

warnings.filterwarnings('ignore')

# ==================== 配置参数 ====================
INPUT_FILE = "new_test.csv"  # 或 .xlsx
OUTPUT_DIR = "new_test——paa=10"
WINDOW_SIZE = 10  # PAA窗口大小
Q = 12  # 分位数数量
PYRAMID_LEVELS = 3  # 拉普拉斯金字塔层数
USE_GLOBAL_QUANTILES = True

# ==================== 🆕 全局统计变量 ====================
GLOBAL_BINS = None  # 全局分位数边界
GLOBAL_MIN = None  # 全局最小值
GLOBAL_MAX = None  # 全局最大值


# ==================== 核心函数 ====================

def compute_global_quantiles(all_signals, q=5):
    """
    🆕 计算所有信号的全局分位数

    参数:
        all_signals: 所有信号的数组
        q: 分位数数量

    返回:
        global_bins: 全局分位数边界
        global_min: 全局最小值
        global_max: 全局最大值
    """
    print("正在计算全局分位数...")

    # 收集所有信号值
    all_values = []
    for signal in all_signals:
        all_values.extend(signal.flatten())

    all_values = np.array(all_values)

    # 计算全局分位数
    quantiles = np.linspace(0, 1, q + 1)
    global_bins = np.quantile(all_values, quantiles)

    global_min = np.min(all_values)
    global_max = np.max(all_values)

    print(f"全局值范围: [{global_min:.4f}, {global_max:.4f}]")
    print(f"全局分位数边界: {global_bins}")

    return global_bins, global_min, global_max


def quantile_binning_global(signal, global_bins, q=5):
    """
    🆕 使用全局分位数进行离散化（替代原来的quantile_binning）

    参数:
        signal: 输入信号（未归一化）
        global_bins: 全局分位数边界
        q: 分位数数量

    返回:
        binned_signal: 离散化后的序列 (值为0到q-1)
    """
    if len(signal) == 0:
        return np.array([])

    # 处理重复值问题
    bins = np.unique(global_bins)
    if len(bins) <= 1:
        return np.zeros_like(signal, dtype=int)

    # 使用全局分位数进行分箱，确保结果在[0, q-1]范围内
    binned_signal = np.digitize(signal, bins[1:-1])
    binned_signal = np.clip(binned_signal, 0, q - 1)

    return binned_signal


def quantile_binning(signal, q=5):
    """
    🔄 修改：如果有全局分位数就使用全局的，否则使用局部的
    """
    global GLOBAL_BINS

    if GLOBAL_BINS is not None:
        return quantile_binning_global(signal, GLOBAL_BINS, q)
    else:
        # 原来的局部分位数方法（保留作为备用）
        if len(signal) == 0:
            return np.array([])

        quantiles = np.linspace(0, 1, q + 1)
        bins = np.quantile(signal, quantiles)

        bins = np.unique(bins)
        if len(bins) <= 1:
            return np.zeros_like(signal, dtype=int)

        binned_signal = np.digitize(signal, bins[1:-1])
        binned_signal = np.clip(binned_signal, 0, q - 1)

        return binned_signal


def build_markov_transition_matrix(binned_signal, q=5):
    """
    构建马尔可夫转移矩阵
    """
    W = np.zeros((q, q))

    if len(binned_signal) < 2:
        return np.ones((q, q)) / q

    for i in range(len(binned_signal) - 1):
        current_state = int(binned_signal[i])
        next_state = int(binned_signal[i + 1])

        if 0 <= current_state < q and 0 <= next_state < q:
            W[current_state, next_state] += 1

    row_sums = W.sum(axis=1, keepdims=True)
    zero_rows = (row_sums == 0).flatten()
    W[zero_rows, :] = 1.0 / q
    row_sums[zero_rows] = 1.0

    W = W / row_sums

    return W


def markov_transition_field(binned_signal, W):
    """
    从转移矩阵W生成马尔可夫转移场M
    """
    N = len(binned_signal)
    M = np.zeros((N, N))

    for i in range(N):
        for j in range(N):
            state_i = int(binned_signal[i])
            state_j = int(binned_signal[j])
            M[i, j] = W[state_i, state_j]

    return M


def build_laplacian_pyramid(image, levels=3):
    """
    构建拉普拉斯金字塔
    """
    if image.dtype != np.float32:
        image = image.astype(np.float32)

    image = np.clip(image, 0, 1)

    gaussian_pyramid = [image.copy()]
    current_image = image.copy()

    for i in range(levels):
        blurred = cv2.GaussianBlur(current_image, (5, 5), 0)
        current_image = cv2.pyrDown(blurred)
        gaussian_pyramid.append(current_image)

    laplacian_pyramid = []

    for i in range(levels):
        size = (gaussian_pyramid[i].shape[1], gaussian_pyramid[i].shape[0])
        expanded = cv2.pyrUp(gaussian_pyramid[i + 1], dstsize=size)
        laplacian = gaussian_pyramid[i] - expanded
        laplacian_pyramid.append(laplacian)

    laplacian_pyramid.append(gaussian_pyramid[-1])

    return laplacian_pyramid


def create_lpmtf_composite(lp_pyramid, method='weighted_sum'):
    """
    从拉普拉斯金字塔创建最终的LPMTF复合图像
    """
    if len(lp_pyramid) == 0:
        return np.zeros((64, 64))

    base_size = lp_pyramid[0].shape

    if method == 'weighted_sum':
        weights = [0.4, 0.3, 0.2, 0.1]
        composite = np.zeros(base_size, dtype=np.float64)

        for i, layer in enumerate(lp_pyramid):
            if layer.shape != base_size:
                layer_resized = cv2.resize(layer.astype(np.float64),
                                           (base_size[1], base_size[0]))
            else:
                layer_resized = layer.astype(np.float64)

            layer_min, layer_max = layer_resized.min(), layer_resized.max()
            if layer_max > layer_min:
                layer_norm = (layer_resized - layer_min) / (layer_max - layer_min)
            else:
                layer_norm = np.zeros_like(layer_resized)

            weight = weights[i] if i < len(weights) else 0.05
            composite += weight * layer_norm

        comp_min, comp_max = composite.min(), composite.max()
        if comp_max > comp_min:
            composite = (composite - comp_min) / (comp_max - comp_min)

        return composite

    elif method == 'concatenate':
        layers_resized = []
        target_size = (max(base_size[0] // 2, 32), max(base_size[1] // 2, 32))

        for i in range(min(4, len(lp_pyramid))):
            layer = lp_pyramid[i].astype(np.float64)

            layer_min, layer_max = layer.min(), layer.max()
            if layer_max > layer_min:
                layer_norm = (layer - layer_min) / (layer_max - layer_min)
            else:
                layer_norm = np.zeros_like(layer)

            layer_resized = cv2.resize(layer_norm, (target_size[1], target_size[0]))
            layers_resized.append(layer_resized)

        while len(layers_resized) < 4:
            layers_resized.append(np.zeros(target_size))

        top_row = np.hstack([layers_resized[0], layers_resized[1]])
        bottom_row = np.hstack([layers_resized[2], layers_resized[3]])
        composite = np.vstack([top_row, bottom_row])

        return composite

    elif method == 'multi_channel':
        composite = np.zeros((base_size[0], base_size[1], 3), dtype=np.float64)

        for i in range(min(3, len(lp_pyramid))):
            layer = lp_pyramid[i].astype(np.float64)

            if layer.shape != base_size:
                layer_resized = cv2.resize(layer, (base_size[1], base_size[0]))
            else:
                layer_resized = layer

            layer_min, layer_max = layer_resized.min(), layer_resized.max()
            if layer_max > layer_min:
                layer_norm = (layer_resized - layer_min) / (layer_max - layer_min)
            else:
                layer_norm = np.zeros_like(layer_resized)

            composite[:, :, i] = layer_norm

        return composite

    else:
        raise ValueError(f"Unknown fusion method: {method}")


def piecewise_aggregate_approximation(signal, window_size):
    """
    分段聚合近似(PAA)
    """
    if len(signal) == 0 or window_size <= 0:
        return signal

    n = len(signal)
    n_windows = n // window_size
    paa_signal = []

    for i in range(n_windows):
        start = i * window_size
        end = start + window_size
        paa_signal.append(np.mean(signal[start:end]))

    if n % window_size != 0:
        paa_signal.append(np.mean(signal[n_windows * window_size:]))

    return np.array(paa_signal)


def process_signal_to_lpmtf(signal, q=5, pyramid_levels=3, window_size=None, fusion_method='weighted_sum'):
    """
    🔄 修改：完整流程，使用全局分位数，避免过度归一化
    """
    try:
        if len(signal) == 0:
            raise ValueError("输入信号为空")

        # 1. 预处理: PAA (可选)
        processed_signal = signal.copy()
        if window_size is not None and window_size > 1:
            processed_signal = piecewise_aggregate_approximation(processed_signal, window_size)

        # 确保信号长度足够
        if len(processed_signal) < 4:
            from scipy import interpolate
            x_old = np.linspace(0, 1, len(processed_signal))
            x_new = np.linspace(0, 1, max(32, len(processed_signal) * 4))
            f = interpolate.interp1d(x_old, processed_signal, kind='linear')
            processed_signal = f(x_new)

        # 🆕 2. 修改：不进行归一化，直接使用原始信号值进行分位数离散化
        # 这样可以保留不同信号间的幅值差异
        if USE_GLOBAL_QUANTILES and GLOBAL_BINS is not None:
            # 使用全局分位数，保留幅值信息
            binned_signal = quantile_binning_global(processed_signal, GLOBAL_BINS, q)
        else:
            # 🔄 如果必须使用局部分位数，至少使用全局范围进行归一化
            global GLOBAL_MIN, GLOBAL_MAX
            if GLOBAL_MIN is not None and GLOBAL_MAX is not None:
                # 使用全局最小最大值进行归一化，保留相对幅值关系
                if GLOBAL_MAX > GLOBAL_MIN:
                    signal_normalized = (processed_signal - GLOBAL_MIN) / (GLOBAL_MAX - GLOBAL_MIN)
                else:
                    signal_normalized = processed_signal
            else:
                # 备用方案：局部归一化
                scaler = MinMaxScaler()
                signal_normalized = scaler.fit_transform(processed_signal.reshape(-1, 1)).flatten()

            binned_signal = quantile_binning(signal_normalized, q)

        # 4. 构建马尔可夫转移矩阵
        W = build_markov_transition_matrix(binned_signal, q)

        # 5. 生成马尔可夫转移场
        mtf = markov_transition_field(binned_signal, W)

        # 6. 归一化MTF到0-1范围
        mtf_min, mtf_max = mtf.min(), mtf.max()
        if mtf_max > mtf_min:
            mtf_normalized = (mtf - mtf_min) / (mtf_max - mtf_min)
        else:
            mtf_normalized = np.zeros_like(mtf)

        # 7. 构建拉普拉斯金字塔
        lp_pyramid = build_laplacian_pyramid(mtf_normalized, pyramid_levels)

        # 8. 创建最终的LPMTF复合图像
        lpmtf_final = create_lpmtf_composite(lp_pyramid, method=fusion_method)

        return lpmtf_final, mtf_normalized, lp_pyramid

    except Exception as e:
        print(f"处理信号时出错: {str(e)}")
        default_size = (64, 64)
        return (np.zeros(default_size),
                np.zeros(default_size),
                [np.zeros(default_size)])


# ==================== 主处理流程 ====================

def main():
    global GLOBAL_BINS, GLOBAL_MIN, GLOBAL_MAX  # 🆕 声明全局变量

    print("=" * 60)
    print("拉普拉斯金字塔马尔可夫转移场(LPMTF)处理")
    print("=" * 60)

    # 读取数据
    print("\n正在读取数据...")
    if not os.path.exists(INPUT_FILE):
        print(f"错误: 找不到文件 {INPUT_FILE}")
        return

    try:
        if INPUT_FILE.endswith(('.xlsx', '.xls')):
            df = pd.read_excel(INPUT_FILE, header=None)
        else:
            df = pd.read_csv(INPUT_FILE, header=None)
    except Exception as e:
        print(f"读取文件失败: {str(e)}")
        return

    # 解析数据结构
    try:
        sample_ids = df.iloc[0, 1:].values.astype(str)
        labels = df.iloc[1, 1:].values.astype(int)
        frequencies = df.iloc[2:, 0].values.astype(float)
        signals = df.iloc[2:, 1:].values.T

        n_samples = signals.shape[0]
        print(f"样本数量: {n_samples}")
        print(f"信号长度: {signals.shape[1]}")
        print(f"标签分布: {dict(zip(*np.unique(labels, return_counts=True)))}")

    except Exception as e:
        print(f"数据解析失败: {str(e)}")
        return

    # 🆕 计算全局分位数和统计信息
    if USE_GLOBAL_QUANTILES:
        GLOBAL_BINS, GLOBAL_MIN, GLOBAL_MAX = compute_global_quantiles(signals, Q)
        print(f"使用全局分位数: {USE_GLOBAL_QUANTILES}")
    else:
        print("使用局部分位数")

    # 创建输出目录
    try:
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        for label in np.unique(labels):
            label_dir = os.path.join(OUTPUT_DIR, f"label_{label}")
            os.makedirs(label_dir, exist_ok=True)
            for subdir in ["lpmtf", "lpmtf_weightedsum", "lpmtf_concat", "lpmtf_multichannel"]:
                os.makedirs(os.path.join(label_dir, subdir), exist_ok=True)
    except Exception as e:
        print(f"创建目录失败: {str(e)}")
        return

    # 处理每个样本
    print("\n开始处理样本...")
    success_count = 0

    for idx in range(n_samples):
        sample_id = sample_ids[idx]
        label = labels[idx]
        signal = signals[idx]

        print(
            f"处理样本 {idx + 1}/{n_samples}: ID={sample_id}, Label={label}, 信号范围=[{signal.min():.4f}, {signal.max():.4f}]")

        try:
            label_dir = os.path.join(OUTPUT_DIR, f"label_{label}")

            # 生成三种不同融合方法的LPMTF
            fusion_methods = ['weighted_sum', 'concatenate', 'multi_channel']
            lpmtf_results = {}

            for method in fusion_methods:
                lpmtf_final, mtf, lp_pyramid = process_signal_to_lpmtf(
                    signal,
                    q=Q,
                    pyramid_levels=PYRAMID_LEVELS,
                    window_size=WINDOW_SIZE,
                    fusion_method=method
                )
                lpmtf_results[method] = lpmtf_final

            # 保存最终的LPMTF图像
            lpmtf_path = os.path.join(label_dir, "lpmtf", f"{sample_id}_lpmtf.png")
            plt.imsave(lpmtf_path, lpmtf_results['weighted_sum'], cmap='viridis')

            for method, lpmtf_img in lpmtf_results.items():
                method_dir = f"lpmtf_{method.replace('_', '')}"
                method_path = os.path.join(label_dir, method_dir, f"{sample_id}_lpmtf_{method}.png")

                if method == 'multi_channel' and len(lpmtf_img.shape) == 3:
                    plt.imsave(method_path, lpmtf_img)
                else:
                    plt.imsave(method_path, lpmtf_img, cmap='viridis')

            # 可视化结果(每10个样本保存一次)
            if (idx + 1) % 10 == 0 or idx == 0:
                try:
                    fig, axes = plt.subplots(2, 3, figsize=(15, 10))

                    axes[0, 0].imshow(lpmtf_results['weighted_sum'], cmap='viridis')
                    axes[0, 0].set_title('LPMTF - Weighted Sum')
                    axes[0, 0].axis('off')

                    axes[0, 1].imshow(lpmtf_results['concatenate'], cmap='viridis')
                    axes[0, 1].set_title('LPMTF - Concatenate')
                    axes[0, 1].axis('off')

                    if len(lpmtf_results['multi_channel'].shape) == 3:
                        axes[0, 2].imshow(lpmtf_results['multi_channel'])
                    else:
                        axes[0, 2].imshow(lpmtf_results['multi_channel'], cmap='viridis')
                    axes[0, 2].set_title('LPMTF - Multi-channel')
                    axes[0, 2].axis('off')

                    axes[1, 0].imshow(mtf, cmap='viridis')
                    axes[1, 0].set_title('Original MTF')
                    axes[1, 0].axis('off')

                    for i in range(2):
                        if i < len(lp_pyramid):
                            layer = lp_pyramid[i]
                            axes[1, i + 1].imshow(layer, cmap='gray')
                            axes[1, i + 1].set_title(f'Pyramid L{i}')
                            axes[1, i + 1].axis('off')
                        else:
                            axes[1, i + 1].axis('off')

                    plt.suptitle(f'LPMTF Results - Sample {sample_id} (Label {label})')
                    plt.tight_layout()

                    viz_path = os.path.join(label_dir, f"{sample_id}_lpmtf_comparison.png")
                    plt.savefig(viz_path, dpi=150, bbox_inches='tight')
                    plt.close()

                except Exception as viz_error:
                    print(f"  可视化保存失败: {str(viz_error)}")
                    plt.close('all')

            success_count += 1

        except Exception as e:
            print(f"  错误: {str(e)}")
            continue

    print("\n" + "=" * 60)
    print("处理完成!")
    print(f"成功处理: {success_count}/{n_samples} 个样本")
    print(f"结果保存在: {OUTPUT_DIR}")
    print(f"使用全局分位数: {USE_GLOBAL_QUANTILES}")
    print("\n输出文件说明:")
    print("- lpmtf/: 主要的LPMTF图像（加权融合方法）")
    print("- lpmtf_weightedsum/: 加权融合方法")
    print("- lpmtf_concat/: 拼接融合方法")
    print("- lpmtf_multichannel/: 多通道融合方法")
    print("=" * 60)


if __name__ == "__main__":
    main()
