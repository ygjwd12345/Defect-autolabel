#!/usr/bin/env python3
"""诊断热力图实际分数范围"""

import sys
import numpy as np
from pathlib import Path

# 添加项目路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from pcb_data.batch_loader import BatchLoader
from preprocess.preprocessor import ImagePreprocessor
from models.normal_model import NormalModel
import yaml
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import logging

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)

def diagnose_heatmap_scores(batch_id: str = "1"):
    """诊断热力图分数"""
    
    # 加载配置
    config_path = project_root / "configs" / "default_config.yaml"
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    
    # 加载数据
    print(f"📂 加载批次 {batch_id}...")
    data_root = config.get("data", {}).get("data_root", "data")
    output_root = config.get("data", {}).get("output_root", "outputs")
    
    loader = BatchLoader(data_root=data_root, output_root=output_root)
    batch = loader.get_batch(batch_id)
    
    # 直接加载图像（不使用 PCBDataset）
    images = []
    print(f"加载 {len(batch.image_paths)} 张图像...")
    for img_path in batch.image_paths:
        img = cv2.imread(str(img_path))
        if img is not None:
            images.append(img)
    print(f"✅ 加载了 {len(images)} 张图像")
    
    # 预处理
    print("\n🔧 预处理图像...")
    preprocessor = ImagePreprocessor(config)
    aligned_images, reference_image, preprocess_info = preprocessor.process(images)
    
    # 学习正常模式
    print("\n🧠 学习正常模式...")
    patchcore_config = config.get("normal_model", {}).get("patchcore", {})
    cache_dir = batch.output_dir / patchcore_config.get("cache_dir", "features_cache")
    patchcore_config["cache_dir"] = str(cache_dir)
    
    normal_model = NormalModel(config)
    normal_model.fit(aligned_images, image_paths=batch.image_paths)
    
    # 预测第一张图像的热力图
    print("\n🔍 预测热力图...")
    heatmap, pred_info = normal_model.predict(aligned_images[0])
    
    print("\n" + "=" * 60)
    print("📊 热力图分数统计")
    print("=" * 60)
    
    print(f"\n原始 PatchCore 输出:")
    print(f"  - 平均分数: {pred_info.get('mean_score', 'N/A')}")
    print(f"  - 最大分数: {pred_info.get('max_score', 'N/A')}")
    print(f"  - Patch 数量: {pred_info.get('num_patches', 'N/A')}")
    
    print(f"\n热力图数值范围:")
    print(f"  - 最小值: {heatmap.min():.8f}")
    print(f"  - 最大值: {heatmap.max():.8f}")
    print(f"  - 平均值: {heatmap.mean():.8f}")
    print(f"  - 中位数: {np.median(heatmap):.8f}")
    print(f"  - 标准差: {heatmap.std():.8f}")
    
    print(f"\n百分位数:")
    for p in [50, 90, 95, 99, 99.5, 99.9]:
        val = np.percentile(heatmap, p)
        print(f"  - 第 {p:5.1f}%: {val:.8f}")
    
    # 检查非零值
    non_zero = heatmap[heatmap > 0]
    if len(non_zero) > 0:
        print(f"\n非零值统计:")
        print(f"  - 数量: {len(non_zero)} / {heatmap.size} ({len(non_zero)/heatmap.size*100:.2f}%)")
        print(f"  - 最小值: {non_zero.min():.8f}")
        print(f"  - 最大值: {non_zero.max():.8f}")
        print(f"  - 平均值: {non_zero.mean():.8f}")
    
    # 测试不同阈值的效果
    print("\n" + "=" * 60)
    print("🎯 阈值测试")
    print("=" * 60)
    
    test_thresholds = [0.001, 0.005, 0.01, 0.05, 0.10, 0.15, 0.20]
    print(f"\n{'阈值':<10} {'检测像素数':<15} {'检测比例':<10}")
    print("-" * 40)
    
    for thresh in test_thresholds:
        detected = (heatmap > thresh).sum()
        ratio = detected / heatmap.size * 100
        print(f"{thresh:<10.3f} {detected:<15} {ratio:<10.2f}%")
    
    # 保存原始热力图数值
    output_dir = batch.output_dir / "debug"
    output_dir.mkdir(exist_ok=True)
    
    heatmap_file = output_dir / "heatmap_raw_values.npy"
    np.save(heatmap_file, heatmap)
    print(f"\n💾 原始热力图已保存: {heatmap_file}")
    
    # 可视化不同阈值的效果
    fig, axes = plt.subplots(2, 4, figsize=(20, 10))
    axes = axes.flatten()
    
    # 原始热力图
    im = axes[0].imshow(heatmap, cmap='jet')
    axes[0].set_title(f'原始热力图\nmin={heatmap.min():.4f}, max={heatmap.max():.4f}')
    axes[0].axis('off')
    plt.colorbar(im, ax=axes[0])
    
    # 不同阈值
    for i, thresh in enumerate(test_thresholds):
        binary = (heatmap > thresh).astype(np.uint8) * 255
        axes[i+1].imshow(binary, cmap='gray')
        detected_ratio = (heatmap > thresh).sum() / heatmap.size * 100
        axes[i+1].set_title(f'阈值={thresh:.3f}\n检测: {detected_ratio:.2f}%')
        axes[i+1].axis('off')
    
    plt.tight_layout()
    viz_file = output_dir / "threshold_test.png"
    plt.savefig(viz_file, dpi=150, bbox_inches='tight')
    print(f"📊 阈值对比图已保存: {viz_file}")
    
    # 推荐阈值
    print("\n" + "=" * 60)
    print("💡 推荐配置")
    print("=" * 60)
    
    # 基于99.5百分位
    p995 = np.percentile(heatmap, 99.5)
    print(f"\n方案 1: 使用百分位数（推荐）")
    print("```yaml")
    print("thresholding:")
    print("  method: \"percentile\"")
    print("  percentile: 99.5")
    print("```")
    
    print(f"\n方案 2: 使用固定阈值")
    print("```yaml")
    print("thresholding:")
    print("  method: \"fixed\"")
    if p995 > 0:
        print(f"  fixed_threshold: {p995:.6f}  # 基于 99.5 百分位")
    else:
        max_val = heatmap.max()
        recommended = max(max_val * 0.5, 0.001)
        print(f"  fixed_threshold: {recommended:.6f}  # 基于最大值的 50%")
    print("```")
    
    # 诊断结果
    print("\n" + "=" * 60)
    print("🔍 诊断结果")
    print("=" * 60)
    
    if heatmap.max() < 0.001:
        print("\n⚠️  问题：热力图分数极低（< 0.001）")
        print("可能原因：")
        print("  1. L2 归一化后特征过于相似")
        print("  2. 所有图像都是正常的（无异常）")
        print("  3. 特征提取有问题")
        print("\n建议：")
        print("  - 检查是否所有图像确实都是正常的")
        print("  - 尝试关闭 L2 归一化（use_tiling: false）")
    elif heatmap.max() < 0.01:
        print("\n⚠️  注意：热力图分数较低（< 0.01）")
        print("建议：")
        print("  - 使用百分位数方法（percentile: 99.5）")
        print(f"  - 或使用固定阈值: {heatmap.max() * 0.5:.6f}")
    elif heatmap.max() < 0.1:
        print("\n✅ 热力图分数正常（0.01-0.1 范围）")
        print("建议：")
        print("  - 使用百分位数方法（percentile: 99.5）")
        print(f"  - 或使用固定阈值: 0.05-{heatmap.max() * 0.7:.2f}")
    else:
        print("\n✅ 热力图分数较高（> 0.1）")
        print("建议：")
        print("  - 使用百分位数方法（percentile: 99.5）")
        print("  - 或使用固定阈值: 0.10-0.20")
    
    print("\n" + "=" * 60)

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="诊断热力图分数范围")
    parser.add_argument("--batch_id", type=str, default="1", help="批次 ID")
    
    args = parser.parse_args()
    
    diagnose_heatmap_scores(args.batch_id)

