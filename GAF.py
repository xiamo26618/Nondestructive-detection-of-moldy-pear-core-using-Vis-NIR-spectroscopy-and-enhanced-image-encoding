import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from pyts.approximation import PiecewiseAggregateApproximation
from pyts.preprocessing import MinMaxScaler
import os

INPUT_FILE = "C:/Users/xiamo/PycharmProjects/USE/1-2/igaf/独立验证.xls"
OUTPUT_DIR = "独立验证"
WINDOW_SIZE = 10
SAVE_FORMAT = 'png'

# 目标分辨率
TARGET_SIZE = 224

print("正在读取数据...")
if INPUT_FILE.endswith(('.xlsx', '.xls')):
    df = pd.read_excel(INPUT_FILE, header=None)
else:
    df = pd.read_csv(INPUT_FILE, header=None)

sample_ids = df.iloc[0, 1:].values.astype(str)
labels = df.iloc[1, 1:].values.astype(int)
frequencies = df.iloc[2:, 0].values.astype(float)
signals = df.iloc[2:, 1:].values.T

n_samples = signals.shape[0]
print(f"样本数量: {n_samples}")

# 创建三个标签的输出目录
label_0_dir = os.path.join(OUTPUT_DIR, "label_0")
label_1_dir = os.path.join(OUTPUT_DIR, "label_1")
label_2_dir = os.path.join(OUTPUT_DIR, "label_2")
os.makedirs(label_0_dir, exist_ok=True)
os.makedirs(label_1_dir, exist_ok=True)
os.makedirs(label_2_dir, exist_ok=True)

paa = PiecewiseAggregateApproximation(window_size=WINDOW_SIZE)
scaler = MinMaxScaler()

# 统计每个标签的数量
label_counts = {0: 0, 1: 0, 2: 0}

for idx in range(n_samples):
    signal = signals[idx]
    true_label = labels[idx]
    sample_id = sample_ids[idx]

    print(f"处理样本 {idx + 1}/{n_samples}: {sample_id} (标签={true_label})")

    signal_paa = paa.fit_transform(signal.reshape(1, -1)).flatten()
    scaled = scaler.fit_transform(signal_paa.reshape(1, -1)).flatten()
    scaled = 2 * scaled - 1

    phi = np.arccos(np.clip(scaled, -1.0, 1.0))
    n = len(phi)

    phi_i, phi_j = np.meshgrid(phi, phi)
    GASF = np.cos(phi_i + phi_j)
    GADF = np.sin(phi_i - phi_j)

    improved_GAF = np.zeros_like(GASF)
    for i in range(n):
        for j in range(n):
            if i + j < n - 1:
                improved_GAF[i, j] = GADF[i, j]
            else:
                improved_GAF[i, j] = GASF[i, j]

    # 创建224x224的图像
    fig_size = TARGET_SIZE / 100  # 转换为英寸
    fig, ax = plt.subplots(figsize=(fig_size, fig_size), dpi=100)
    ax.imshow(improved_GAF, cmap='jet', vmin=-1, vmax=1, interpolation='bilinear')
    ax.axis('off')
    plt.subplots_adjust(left=0, right=1, top=1, bottom=0)

    # 根据标签选择输出目录
    if true_label == 0:
        output_dir = label_0_dir
    elif true_label == 1:
        output_dir = label_1_dir
    elif true_label == 2:
        output_dir = label_2_dir
    else:
        print(f"警告: 样本 {sample_id} 的标签 {true_label} 不在预期范围内，跳过")
        plt.close(fig)
        continue

    label_counts[true_label] += 1

    filename = f"{output_dir}/{idx:04d}_{sample_id}.{SAVE_FORMAT}"
    plt.savefig(filename, bbox_inches='tight', pad_inches=0, dpi=100)
    plt.close(fig)

print(f"\n完成！图像已保存至:")
print(f"  - {OUTPUT_DIR}/label_0 ({label_counts[0]} 张)")
print(f"  - {OUTPUT_DIR}/label_1 ({label_counts[1]} 张)")
print(f"  - {OUTPUT_DIR}/label_2 ({label_counts[2]} 张)")
print(f"总计: {sum(label_counts.values())} 张图像")
