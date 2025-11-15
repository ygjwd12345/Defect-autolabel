"""可视化每个位置的特征方差/协方差 - 调试工具

目的：
1. 提取所有图像的 DINO 特征
2. 对每个位置，计算 13 个特征向量的方差/协方差
3. 可视化映射到参考图像上
4. 识别哪些位置在不同图像间差异大（可能有缺陷）
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import yaml
import numpy as np
import cv2
import matplotlib.pyplot as plt
from pathlib import Path
import argparse
from tqdm import tqdm

from models.spatial_patchcore_v2 import SpatialPatchCoreV2
from pcb_data import BatchLoader
from pcb_data.dataset import PCBDataset
from preprocess import Preprocessor


def compute_position_statistics(spatial_features):
    """计算每个位置的统计量
    
    Args:
        spatial_features: {(y, x): [feat_img0, ..., feat_img12]}
        
    Returns:
        position_variance: {(y, x): variance_score}
        position_std: {(y, x): std_score}
        position_covariance: {(y, x): covariance_trace}
    """
    position_variance = {}
    position_std = {}
    position_covariance = {}
    
    print("计算每个位置的统计量...")
    for pos, features in tqdm(spatial_features.items()):
        # features shape: (num_images, feature_dim)
        # 例如: (13, 384)
        
        # 1. 方差（每个维度的方差，然后取平均）
        variances_per_dim = np.var(features, axis=0)  # (feature_dim,)
        avg_variance = np.mean(variances_per_dim)
        position_variance[pos] = avg_variance
        
        # 2. 标准差（每个维度的标准差，然后取平均）
        std_per_dim = np.std(features, axis=0)  # (feature_dim,)
        avg_std = np.mean(std_per_dim)
        position_std[pos] = avg_std
        
        # 3. 协方差矩阵的迹（表示总体变异程度）
        # 协方差矩阵: (num_images, num_images)
        cov_matrix = np.cov(features)  # (13, 13)
        cov_trace = np.trace(cov_matrix)
        position_covariance[pos] = cov_trace
    
    return position_variance, position_std, position_covariance


def build_heatmap_from_positions(position_scores, positions, image_shape, patch_size=16):
    """从位置分数构建热图
    
    Args:
        position_scores: {(y, x): score}
        positions: 位置列表
        image_shape: (H, W)
        patch_size: patch 大小
        
    Returns:
        heatmap: (H, W) 热图
    """
    h, w = image_shape
    heatmap = np.zeros((h, w), dtype=np.float32)
    counts = np.zeros((h, w), dtype=np.float32)
    
    for pos in positions:
        if pos not in position_scores:
            continue
        
        score = position_scores[pos]
        y, x = pos
        
        y_end = min(y + patch_size, h)
        x_end = min(x + patch_size, w)
        
        heatmap[y:y_end, x:x_end] += score
        counts[y:y_end, x:x_end] += 1
    
    # 平均
    heatmap = heatmap / (counts + 1e-8)
    
    # 高斯平滑
    heatmap = cv2.GaussianBlur(heatmap, (15, 15), 3.0)
    
    return heatmap


def normalize_heatmap(heatmap):
    """归一化热图到 [0, 1]"""
    hmin = heatmap.min()
    hmax = heatmap.max()
    
    if hmax > hmin:
        return (heatmap - hmin) / (hmax - hmin)
    else:
        return np.zeros_like(heatmap)


def create_visualization(reference_image, heatmaps_dict, output_path):
    """创建可视化图表
    
    Args:
        reference_image: 参考图像
        heatmaps_dict: {"name": heatmap}
        output_path: 输出路径
    """
    num_maps = len(heatmaps_dict)
    fig, axes = plt.subplots(2, num_maps, figsize=(6*num_maps, 12))
    
    if num_maps == 1:
        axes = axes.reshape(2, 1)
    
    # 准备参考图像
    if reference_image.dtype != np.uint8:
        ref_vis = (reference_image * 255).astype(np.uint8)
    else:
        ref_vis = reference_image
    
    if len(ref_vis.shape) == 2:
        ref_vis = cv2.cvtColor(ref_vis, cv2.COLOR_GRAY2RGB)
    
    for idx, (name, heatmap) in enumerate(heatmaps_dict.items()):
        # 归一化
        heatmap_norm = normalize_heatmap(heatmap)
        
        # 第一行: 热图
        im = axes[0, idx].imshow(heatmap_norm, cmap='jet', vmin=0, vmax=1)
        axes[0, idx].set_title(f'{name}\n(归一化)', fontsize=12, fontweight='bold')
        axes[0, idx].axis('off')
        plt.colorbar(im, ax=axes[0, idx], fraction=0.046)
        
        # 第二行: 叠加到参考图像
        heatmap_colored = cv2.applyColorMap(
            (heatmap_norm * 255).astype(np.uint8), 
            cv2.COLORMAP_JET
        )
        overlay = cv2.addWeighted(ref_vis, 0.6, heatmap_colored, 0.4, 0)
        
        axes[1, idx].imshow(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB))
        axes[1, idx].set_title(f'{name}\n(叠加到参考图像)', fontsize=12, fontweight='bold')
        axes[1, idx].axis('off')
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"✅ 可视化已保存到: {output_path}")
    plt.close()


def create_histogram_analysis(position_variance, position_std, output_path):
    """创建直方图分析
    
    Args:
        position_variance: {(y, x): variance}
        position_std: {(y, x): std}
        output_path: 输出路径
    """
    variances = list(position_variance.values())
    stds = list(position_std.values())
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # 方差分布
    axes[0].hist(variances, bins=50, color='blue', alpha=0.7, edgecolor='black')
    axes[0].axvline(np.mean(variances), color='red', linestyle='--', 
                    linewidth=2, label=f'均值={np.mean(variances):.6f}')
    axes[0].axvline(np.median(variances), color='green', linestyle='--', 
                    linewidth=2, label=f'中位数={np.median(variances):.6f}')
    axes[0].set_xlabel('特征方差', fontsize=12)
    axes[0].set_ylabel('位置数量', fontsize=12)
    axes[0].set_title('位置特征方差分布', fontsize=14, fontweight='bold')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # 标准差分布
    axes[1].hist(stds, bins=50, color='green', alpha=0.7, edgecolor='black')
    axes[1].axvline(np.mean(stds), color='red', linestyle='--', 
                    linewidth=2, label=f'均值={np.mean(stds):.6f}')
    axes[1].axvline(np.median(stds), color='green', linestyle='--', 
                    linewidth=2, label=f'中位数={np.median(stds):.6f}')
    axes[1].set_xlabel('特征标准差', fontsize=12)
    axes[1].set_ylabel('位置数量', fontsize=12)
    axes[1].set_title('位置特征标准差分布', fontsize=14, fontweight='bold')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"✅ 直方图分析已保存到: {output_path}")
    plt.close()


def create_top_variance_positions_vis(reference_image, position_variance, positions, 
                                      top_k=20, output_path=None):
    """可视化方差最大的 top-k 位置
    
    Args:
        reference_image: 参考图像
        position_variance: {(y, x): variance}
        positions: 所有位置列表
        top_k: 显示前 k 个
        output_path: 输出路径
    """
    # 找到方差最大的位置
    sorted_positions = sorted(position_variance.items(), key=lambda x: x[1], reverse=True)
    top_positions = sorted_positions[:top_k]
    
    # 准备图像
    if reference_image.dtype != np.uint8:
        ref_vis = (reference_image * 255).astype(np.uint8)
    else:
        ref_vis = reference_image.copy()
    
    if len(ref_vis.shape) == 2:
        ref_vis = cv2.cvtColor(ref_vis, cv2.COLOR_GRAY2RGB)
    else:
        ref_vis = ref_vis.copy()
    
    # 标注 top-k 位置
    patch_size = 16
    for rank, (pos, variance) in enumerate(top_positions, 1):
        y, x = pos
        color = (255, 0, 0)  # 红色
        
        # 画矩形
        cv2.rectangle(ref_vis, (x, y), (x+patch_size, y+patch_size), color, 2)
        
        # 标注序号
        cv2.putText(ref_vis, f"{rank}", (x+2, y+12), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 0), 1)
    
    # 显示和保存
    fig, ax = plt.subplots(1, 1, figsize=(12, 10))
    ax.imshow(cv2.cvtColor(ref_vis, cv2.COLOR_BGR2RGB))
    ax.set_title(f'方差最大的 Top-{top_k} 位置\n(红色框标注)', 
                fontsize=14, fontweight='bold')
    ax.axis('off')
    
    # 添加图例
    legend_text = "Top-10 位置及其方差:\n"
    for rank, (pos, variance) in enumerate(top_positions[:10], 1):
        y, x = pos
        legend_text += f"{rank}. ({x}, {y}): {variance:.6f}\n"
    
    ax.text(0.02, 0.98, legend_text, transform=ax.transAxes,
           fontsize=9, verticalalignment='top',
           bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    
    plt.tight_layout()
    
    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"✅ Top-{top_k} 位置可视化已保存到: {output_path}")
    
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="可视化位置特征方差")
    parser.add_argument("--batch_id", type=str, default="1", help="批次 ID")
    parser.add_argument("--top_k", type=int, default=20, help="显示方差最大的前 k 个位置")
    args = parser.parse_args()
    
    print("=" * 70)
    print("位置特征方差可视化工具")
    print("=" * 70)
    
    # 1. 加载配置
    with open("configs/default_config.yaml", "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    
    # 2. 加载数据
    print(f"\n📁 加载批次 {args.batch_id}...")
    batch_loader = BatchLoader("data", "outputs")
    batch = batch_loader.get_batch(args.batch_id)
    
    if batch is None:
        print(f"❌ 找不到批次 {args.batch_id}")
        return
    
    dataset = PCBDataset(batch.image_paths, convert_to_gray=True)
    images = dataset.get_all_images()
    print(f"✅ 加载了 {len(images)} 张图像")
    
    # 3. 预处理和对齐
    print("\n🔧 预处理和对齐...")
    preprocessor = Preprocessor(config)
    aligned_images = preprocessor.process(images)
    print("✅ 预处理完成")
    
    # 4. 创建 PatchCore 模型并提取特征
    print("\n🔍 提取 DINO 特征...")
    patchcore_config = config.get("normal_model", {}).get("patchcore", {})
    
    # 设置缓存目录
    cache_dir = batch.output_dir / "features_cache"
    
    model = SpatialPatchCoreV2(
        backbone=patchcore_config.get("backbone", "dino_vits16"),
        patch_size=patchcore_config.get("patch_size", 16),
        n_neighbors=patchcore_config.get("n_neighbors", 3),
        min_samples=patchcore_config.get("min_samples", 5),
        use_gpu=config.get("system", {}).get("use_gpu", True),
        cache_dir=str(cache_dir),
        use_cache=True
    )
    
    # 构建 Memory Bank（会提取特征）
    print("构建 Memory Bank...")
    model.fit(aligned_images, image_paths=batch.image_paths)
    
    # 5. 计算位置统计量
    print("\n📊 计算位置统计量...")
    position_variance, position_std, position_covariance = compute_position_statistics(
        model.spatial_features
    )
    
    # 打印统计信息
    variances = list(position_variance.values())
    print(f"\n统计信息:")
    print(f"  • 位置数量: {len(variances)}")
    print(f"  • 方差范围: [{min(variances):.6f}, {max(variances):.6f}]")
    print(f"  • 方差均值: {np.mean(variances):.6f}")
    print(f"  • 方差中位数: {np.median(variances):.6f}")
    print(f"  • 方差标准差: {np.std(variances):.6f}")
    
    # 6. 构建热图
    print("\n🗺️ 构建热图...")
    reference_positions = list(model.spatial_features.keys())
    image_shape = aligned_images[0].shape[:2]
    
    variance_heatmap = build_heatmap_from_positions(
        position_variance, reference_positions, image_shape
    )
    
    std_heatmap = build_heatmap_from_positions(
        position_std, reference_positions, image_shape
    )
    
    covariance_heatmap = build_heatmap_from_positions(
        position_covariance, reference_positions, image_shape
    )
    
    # 7. 创建输出目录
    output_dir = batch.output_dir / "debug_position_variance"
    output_dir.mkdir(exist_ok=True)
    print(f"\n📁 输出目录: {output_dir}")
    
    # 8. 可视化
    print("\n🎨 生成可视化...")
    
    # 8.1 主可视化
    create_visualization(
        aligned_images[0],
        {
            "特征方差": variance_heatmap,
            "特征标准差": std_heatmap,
            "协方差矩阵迹": covariance_heatmap
        },
        output_dir / "position_variance_overview.png"
    )
    
    # 8.2 直方图分析
    create_histogram_analysis(
        position_variance, 
        position_std,
        output_dir / "variance_distribution.png"
    )
    
    # 8.3 Top-k 位置可视化
    create_top_variance_positions_vis(
        aligned_images[0],
        position_variance,
        reference_positions,
        top_k=args.top_k,
        output_path=output_dir / f"top_{args.top_k}_variance_positions.png"
    )
    
    # 9. 保存数据
    print("\n💾 保存数据...")
    np.savez_compressed(
        output_dir / "position_statistics.npz",
        position_variance=position_variance,
        position_std=position_std,
        position_covariance=position_covariance,
        variance_heatmap=variance_heatmap,
        std_heatmap=std_heatmap,
        covariance_heatmap=covariance_heatmap
    )
    print(f"✅ 统计数据已保存到: {output_dir / 'position_statistics.npz'}")
    
    # 10. 生成报告
    report_path = output_dir / "analysis_report.txt"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("=" * 70 + "\n")
        f.write("位置特征方差分析报告\n")
        f.write("=" * 70 + "\n\n")
        
        f.write(f"批次 ID: {args.batch_id}\n")
        f.write(f"图像数量: {len(images)}\n")
        f.write(f"位置数量: {len(variances)}\n\n")
        
        f.write("方差统计:\n")
        f.write(f"  • 最小值: {min(variances):.6f}\n")
        f.write(f"  • 最大值: {max(variances):.6f}\n")
        f.write(f"  • 均值: {np.mean(variances):.6f}\n")
        f.write(f"  • 中位数: {np.median(variances):.6f}\n")
        f.write(f"  • 标准差: {np.std(variances):.6f}\n")
        f.write(f"  • 25% 分位: {np.percentile(variances, 25):.6f}\n")
        f.write(f"  • 75% 分位: {np.percentile(variances, 75):.6f}\n")
        f.write(f"  • 95% 分位: {np.percentile(variances, 95):.6f}\n\n")
        
        f.write(f"方差最大的 Top-{min(50, len(variances))} 位置:\n")
        sorted_positions = sorted(position_variance.items(), key=lambda x: x[1], reverse=True)
        for rank, (pos, variance) in enumerate(sorted_positions[:50], 1):
            y, x = pos
            f.write(f"  {rank:2d}. 位置 ({x:3d}, {y:3d}): 方差={variance:.6f}\n")
    
    print(f"✅ 分析报告已保存到: {report_path}")
    
    print("\n" + "=" * 70)
    print("✅ 分析完成！")
    print("=" * 70)
    print(f"\n📂 所有输出文件:")
    print(f"  • 主可视化: {output_dir / 'position_variance_overview.png'}")
    print(f"  • 直方图: {output_dir / 'variance_distribution.png'}")
    print(f"  • Top-{args.top_k} 位置: {output_dir / f'top_{args.top_k}_variance_positions.png'}")
    print(f"  • 统计数据: {output_dir / 'position_statistics.npz'}")
    print(f"  • 分析报告: {report_path}")
    print(f"\n💡 建议:")
    print(f"  • 方差高的位置 → 13 张图像在该位置差异大 → 可能有缺陷")
    print(f"  • 方差低的位置 → 13 张图像在该位置一致 → 可能是正常结构")
    print(f"  • 查看 Top-{args.top_k} 位置，对比原始图像验证")


if __name__ == "__main__":
    main()

