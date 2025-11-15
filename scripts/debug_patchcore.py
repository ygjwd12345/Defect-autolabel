"""调试 PatchCore 离群点检测"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import yaml
import numpy as np
import cv2
from models import SpatialPatchCore
from pcb_data import BatchLoader
from pcb_data.dataset import PCBDataset
from preprocess import Preprocessor
import matplotlib.pyplot as plt
import argparse


def main():
    parser = argparse.ArgumentParser(description="调试 PatchCore 离群点检测")
    parser.add_argument("--batch_id", type=str, default="1", help="批次 ID")
    parser.add_argument("--image_index", type=int, default=6, help="要检查的图像索引")
    args = parser.parse_args()
    
    # 加载配置
    with open("configs/default_config.yaml", "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    
    # 加载数据
    print(f"加载批次 {args.batch_id}...")
    batch_loader = BatchLoader("data", "outputs")
    batch = batch_loader.get_batch(args.batch_id)
    
    if batch is None:
        print(f"找不到批次 {args.batch_id}")
        return
    
    # 加载图像
    dataset = PCBDataset(batch.image_paths, convert_to_gray=True)
    images = dataset.get_all_images()
    
    print(f"加载了 {len(images)} 张图像")
    
    # 预处理
    print("预处理图像...")
    preprocessor = Preprocessor(config)
    aligned_images = preprocessor.process(images)
    
    # 创建 PatchCore 模型
    print("初始化 PatchCore...")
    patchcore_config = config.get("normal_model", {}).get("patchcore", {})
    
    try:
        model = SpatialPatchCore(
            backbone=patchcore_config.get("backbone", "dino_vits16"),
            patch_size=patchcore_config.get("patch_size", 16),
            outlier_threshold=patchcore_config.get("outlier_threshold", 2.0),
            min_samples_for_detection=patchcore_config.get("min_samples", 5),
            use_gpu=False  # 使用 CPU 以便调试
        )
        print("✅ 使用 ViT PatchCore")
    except Exception as e:
        print(f"⚠️ 无法加载 ViT: {e}")
        from models.spatial_patchcore import SimplifiedSpatialPatchCore
        model = SimplifiedSpatialPatchCore(
            patch_size=patchcore_config.get("patch_size", 32),
            outlier_threshold=patchcore_config.get("outlier_threshold", 2.0),
            min_samples_for_detection=patchcore_config.get("min_samples", 5)
        )
        print("✅ 使用简化版 PatchCore")
    
    # 训练
    print("构建特征库...")
    model.fit(aligned_images)
    
    # 预测指定图像
    img_idx = args.image_index
    print(f"\n分析图像 #{img_idx}: {os.path.basename(batch.image_paths[img_idx])}")
    
    heatmap, info = model.predict(aligned_images[img_idx], image_index=img_idx)
    
    print("\n📊 检测结果:")
    print(f"  - Patch 数量: {info['num_patches']}")
    print(f"  - 平均异常分数: {info['mean_score']:.4f}")
    print(f"  - 最大异常分数: {info.get('max_score', 'N/A')}")
    print(f"  - 方法: {info['method']}")
    
    # 统计分析
    print(f"\n📈 热图统计:")
    print(f"  - 最小值: {heatmap.min():.4f}")
    print(f"  - 最大值: {heatmap.max():.4f}")
    print(f"  - 均值: {heatmap.mean():.4f}")
    print(f"  - 标准差: {heatmap.std():.4f}")
    print(f"  - 中位数: {np.median(heatmap):.4f}")
    
    # 阈值分析
    threshold = patchcore_config.get("outlier_threshold", 2.0)
    print(f"\n🎯 阈值分析（当前阈值 = {threshold}）:")
    
    # 归一化热图到 0-1
    heatmap_norm = (heatmap - heatmap.min()) / (heatmap.max() - heatmap.min() + 1e-8)
    
    for t in [0.1, 0.3, 0.5, 0.7, 0.9]:
        pixels_above = (heatmap_norm > t).sum()
        percentage = pixels_above / heatmap_norm.size * 100
        print(f"  - 阈值 {t:.1f}: {pixels_above} 像素 ({percentage:.2f}%) 被标记为异常")
    
    # 可视化
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    fig.suptitle(f"PatchCore 离群点检测分析 - 图像 #{img_idx}", fontsize=14, weight='bold')
    
    # 原始图像
    axes[0, 0].imshow(aligned_images[img_idx], cmap='gray')
    axes[0, 0].set_title("原始图像")
    axes[0, 0].axis('off')
    
    # 热图
    im1 = axes[0, 1].imshow(heatmap, cmap='jet')
    axes[0, 1].set_title(f"异常热图（原始）\nMax={heatmap.max():.4f}")
    axes[0, 1].axis('off')
    plt.colorbar(im1, ax=axes[0, 1])
    
    # 归一化热图
    im2 = axes[0, 2].imshow(heatmap_norm, cmap='jet')
    axes[0, 2].set_title("归一化热图 (0-1)")
    axes[0, 2].axis('off')
    plt.colorbar(im2, ax=axes[0, 2])
    
    # 热图叠加
    overlay = aligned_images[img_idx].copy()
    if len(overlay.shape) == 2:
        overlay = cv2.cvtColor((overlay * 255).astype(np.uint8), cv2.COLOR_GRAY2RGB)
    elif overlay.dtype != np.uint8:
        overlay = (overlay * 255).astype(np.uint8)
    
    heatmap_resized = cv2.resize(heatmap_norm, (overlay.shape[1], overlay.shape[0]))
    heatmap_colored = cv2.applyColorMap((heatmap_resized * 255).astype(np.uint8), cv2.COLORMAP_JET)
    overlay = cv2.addWeighted(overlay, 0.6, heatmap_colored, 0.4, 0)
    
    axes[1, 0].imshow(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB))
    axes[1, 0].set_title("热图叠加")
    axes[1, 0].axis('off')
    
    # 不同阈值的二值化
    for idx, t in enumerate([0.3, 0.5]):
        binary = (heatmap_norm > t).astype(np.uint8) * 255
        axes[1, idx+1].imshow(binary, cmap='gray')
        pixels = (binary > 0).sum()
        pct = pixels / binary.size * 100
        axes[1, idx+1].set_title(f"阈值={t:.1f}\n{pixels}px ({pct:.2f}%)")
        axes[1, idx+1].axis('off')
    
    plt.tight_layout()
    
    # 保存
    output_path = f"debug_patchcore_img{img_idx}.png"
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"\n✅ 可视化已保存到: {output_path}")
    
    # 显示热图直方图
    fig2, ax = plt.subplots(1, 1, figsize=(10, 6))
    ax.hist(heatmap_norm.flatten(), bins=50, color='blue', alpha=0.7, edgecolor='black')
    ax.axvline(0.5, color='red', linestyle='--', linewidth=2, label='阈值 0.5')
    ax.set_xlabel('归一化异常分数')
    ax.set_ylabel('像素数量')
    ax.set_title(f'异常分数分布 - 图像 #{img_idx}')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    hist_path = f"debug_patchcore_hist_img{img_idx}.png"
    plt.savefig(hist_path, dpi=150, bbox_inches='tight')
    print(f"✅ 直方图已保存到: {hist_path}")
    
    print("\n🔍 建议:")
    if heatmap.max() < 0.01:
        print("  ⚠️ 最大异常分数很低，可能的原因:")
        print("     1. 该图像与其他图像高度一致（没有独特缺陷）")
        print("     2. 阈值设置过高")
        print("     3. 所有图像都有相同的'缺陷'（因此被认为是正常特征）")
        print("\n  💡 尝试:")
        print("     - 降低 outlier_threshold 到 1.5 或 1.0")
        print("     - 减小 patch_size 到 8")
        print("     - 检查其他图像是否也有类似特征")
    else:
        print("  ✅ 检测到异常信号")
        if heatmap.max() < threshold:
            print(f"  ⚠️ 但最大分数 {heatmap.max():.4f} < 阈值 {threshold}")
            print(f"  💡 建议降低阈值到 {heatmap.max() * 0.7:.2f}")


if __name__ == "__main__":
    main()

