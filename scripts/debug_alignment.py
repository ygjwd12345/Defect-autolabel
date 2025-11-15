"""图像对齐调试脚本 - 专门用于测试和可视化对齐效果"""

import sys
import yaml
import cv2
import numpy as np
import logging
from pathlib import Path

# 添加项目根目录到路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from pcb_data import BatchLoader
from pcb_data.dataset import PCBDataset
from preprocess import ImageAligner


def setup_logging():
    """配置日志"""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[logging.StreamHandler()]
    )


def create_comparison_image(img1, img2, title1="Before", title2="After"):
    """创建对比图像
    
    Args:
        img1: 第一张图像
        img2: 第二张图像
        title1: 第一张图像标题
        title2: 第二张图像标题
        
    Returns:
        对比图像
    """
    # 确保图像是 uint8
    if img1.dtype != np.uint8:
        img1 = (img1 * 255).astype(np.uint8)
    if img2.dtype != np.uint8:
        img2 = (img2 * 255).astype(np.uint8)
    
    # 确保是彩色图像
    if len(img1.shape) == 2:
        img1 = cv2.cvtColor(img1, cv2.COLOR_GRAY2BGR)
    if len(img2.shape) == 2:
        img2 = cv2.cvtColor(img2, cv2.COLOR_GRAY2BGR)
    
    # 添加标题
    h, w = img1.shape[:2]
    title_bar1 = np.ones((40, w, 3), dtype=np.uint8) * 255
    title_bar2 = np.ones((40, w, 3), dtype=np.uint8) * 255
    
    cv2.putText(title_bar1, title1, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)
    cv2.putText(title_bar2, title2, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)
    
    img1_with_title = np.vstack([title_bar1, img1])
    img2_with_title = np.vstack([title_bar2, img2])
    
    # 水平拼接
    comparison = np.hstack([img1_with_title, img2_with_title])
    
    return comparison


def create_difference_map(img1, img2):
    """创建差异图
    
    Args:
        img1: 第一张图像
        img2: 第二张图像
        
    Returns:
        差异图（热图形式）
    """
    # 转换为 float32
    if img1.dtype == np.uint8:
        img1 = img1.astype(np.float32) / 255.0
    if img2.dtype == np.uint8:
        img2 = img2.astype(np.float32) / 255.0
    
    # 如果是彩色图，转为灰度
    if len(img1.shape) == 3:
        img1 = cv2.cvtColor((img1 * 255).astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    if len(img2.shape) == 3:
        img2 = cv2.cvtColor((img2 * 255).astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    
    # 计算绝对差异
    diff = np.abs(img1 - img2)
    
    # 归一化到 [0, 255]
    diff_norm = (diff * 255).astype(np.uint8)
    
    # 应用色彩映射
    diff_colored = cv2.applyColorMap(diff_norm, cv2.COLORMAP_JET)
    
    return diff_colored


def create_overlay_image(img1, img2, alpha=0.5):
    """创建叠加图像（用于检查对齐）
    
    Args:
        img1: 第一张图像（红色通道）
        img2: 第二张图像（绿色通道）
        alpha: 混合系数
        
    Returns:
        叠加图像
    """
    # 确保图像是 uint8
    if img1.dtype != np.uint8:
        img1 = (img1 * 255).astype(np.uint8)
    if img2.dtype != np.uint8:
        img2 = (img2 * 255).astype(np.uint8)
    
    # 转为灰度
    if len(img1.shape) == 3:
        img1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
    if len(img2.shape) == 3:
        img2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)
    
    # 创建红绿叠加图
    overlay = np.zeros((*img1.shape, 3), dtype=np.uint8)
    overlay[:, :, 0] = img2  # 蓝色通道
    overlay[:, :, 1] = img1  # 绿色通道
    overlay[:, :, 2] = img2  # 红色通道
    
    return overlay


def test_alignment_method(
    images,
    image_names,
    method,
    output_dir,
    max_features=500,
    match_threshold=0.7
):
    """测试单个对齐方法
    
    Args:
        images: 图像列表
        image_names: 图像名称列表
        method: 对齐方法
        output_dir: 输出目录
        max_features: 最大特征点数
        match_threshold: 匹配阈值
        
    Returns:
        对齐后的图像列表
    """
    logger = logging.getLogger(__name__)
    logger.info(f"\n{'='*80}")
    logger.info(f"测试对齐方法: {method.upper()}")
    logger.info(f"{'='*80}")
    
    # 创建输出目录
    method_dir = output_dir / method
    method_dir.mkdir(parents=True, exist_ok=True)
    
    # 初始化对齐器
    aligner = ImageAligner(
        method=method,
        max_features=max_features,
        match_threshold=match_threshold,
        ransac_threshold=5.0,
        ecc_iterations=100,
        ecc_eps=1e-6,
        motion_type="euclidean"
    )
    
    # 使用第一张图像作为参考
    reference = images[0]
    logger.info(f"使用第 0 张图像作为参考: {image_names[0]}")
    
    # 保存参考图像
    ref_path = method_dir / "00_reference.png"
    ref_uint8 = (reference * 255).astype(np.uint8) if reference.dtype != np.uint8 else reference
    cv2.imwrite(str(ref_path), ref_uint8)
    logger.info(f"参考图像已保存: {ref_path}")
    
    # 对齐所有图像
    aligned_images = [reference]  # 参考图像不需要对齐
    
    for i in range(1, len(images)):
        logger.info(f"\n处理图像 {i}/{len(images)-1}: {image_names[i]}")
        
        try:
            # 对齐
            aligned = aligner._align_single_image(images[i], reference)
            aligned_images.append(aligned)
            
            # 保存对齐后的图像
            aligned_path = method_dir / f"{i:02d}_aligned_{Path(image_names[i]).stem}.png"
            aligned_uint8 = (aligned * 255).astype(np.uint8) if aligned.dtype != np.uint8 else aligned
            cv2.imwrite(str(aligned_path), aligned_uint8)
            
            # 创建对比图
            comparison = create_comparison_image(
                images[i], aligned,
                title1=f"Original {i}",
                title2=f"Aligned {i}"
            )
            comparison_path = method_dir / f"{i:02d}_comparison.png"
            cv2.imwrite(str(comparison_path), comparison)
            
            # 创建差异图（对齐前）
            diff_before = create_difference_map(reference, images[i])
            diff_before_path = method_dir / f"{i:02d}_diff_before.png"
            cv2.imwrite(str(diff_before_path), diff_before)
            
            # 创建差异图（对齐后）
            diff_after = create_difference_map(reference, aligned)
            diff_after_path = method_dir / f"{i:02d}_diff_after.png"
            cv2.imwrite(str(diff_after_path), diff_after)
            
            # 创建叠加图（红绿通道）
            overlay = create_overlay_image(reference, aligned)
            overlay_path = method_dir / f"{i:02d}_overlay.png"
            cv2.imwrite(str(overlay_path), overlay)
            
            # 计算对齐质量指标
            mse_before = np.mean((reference.astype(np.float32) - images[i].astype(np.float32))**2)
            mse_after = np.mean((reference.astype(np.float32) - aligned.astype(np.float32))**2)
            improvement = (mse_before - mse_after) / mse_before * 100
            
            logger.info(f"  MSE (对齐前): {mse_before:.2f}")
            logger.info(f"  MSE (对齐后): {mse_after:.2f}")
            logger.info(f"  改善程度: {improvement:.2f}%")
            
            if improvement > 0:
                logger.info(f"  ✅ 对齐成功，质量改善 {improvement:.2f}%")
            else:
                logger.warning(f"  ⚠️  对齐可能失败，质量下降 {-improvement:.2f}%")
        
        except Exception as e:
            logger.error(f"  ❌ 对齐失败: {e}")
            aligned_images.append(images[i])  # 使用原图
    
    logger.info(f"\n方法 '{method}' 测试完成")
    logger.info(f"结果保存在: {method_dir}")
    
    return aligned_images


def create_summary_report(output_dir, methods, images):
    """创建汇总报告
    
    Args:
        output_dir: 输出目录
        methods: 测试的方法列表
        images: 原始图像列表
    """
    logger = logging.getLogger(__name__)
    
    report_path = output_dir / "alignment_report.txt"
    
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("=" * 80 + "\n")
        f.write("图像对齐调试报告\n")
        f.write("=" * 80 + "\n\n")
        
        f.write(f"测试图像数量: {len(images)}\n")
        f.write(f"测试方法: {', '.join(methods)}\n\n")
        
        f.write("输出文件说明:\n")
        f.write("-" * 80 + "\n")
        f.write("- 00_reference.png        : 参考图像（第一张图像）\n")
        f.write("- XX_aligned_*.png        : 对齐后的图像\n")
        f.write("- XX_comparison.png       : 对齐前后对比\n")
        f.write("- XX_diff_before.png      : 对齐前的差异热图\n")
        f.write("- XX_diff_after.png       : 对齐后的差异热图\n")
        f.write("- XX_overlay.png          : 红绿叠加图（检查对齐精度）\n\n")
        
        f.write("如何判断对齐效果:\n")
        f.write("-" * 80 + "\n")
        f.write("1. 查看 comparison.png    : 对齐后图像应该与原图位置一致\n")
        f.write("2. 查看 diff_after.png    : 差异应该比 diff_before.png 更少（更蓝/绿）\n")
        f.write("3. 查看 overlay.png       : 如果对齐好，应该看到青色；如果有红色/绿色边缘，说明未对齐\n")
        f.write("4. 查看日志中的 MSE 值   : MSE (对齐后) 应该小于 MSE (对齐前)\n\n")
        
        f.write("下一步:\n")
        f.write("-" * 80 + "\n")
        f.write("1. 选择效果最好的对齐方法\n")
        f.write("2. 在 configs/default_config.yaml 中设置该方法\n")
        f.write("3. 继续调试下一个模块（正常模式估计）\n")
    
    logger.info(f"\n汇总报告已保存: {report_path}")


def main():
    """主函数"""
    import argparse
    
    parser = argparse.ArgumentParser(description="图像对齐调试工具")
    parser.add_argument(
        "--batch_id",
        type=str,
        required=True,
        help="要测试的批次ID"
    )
    parser.add_argument(
        "--methods",
        type=str,
        nargs='+',
        default=["orb", "sift", "ecc"],
        help="要测试的对齐方法（可以指定多个）"
    )
    parser.add_argument(
        "--data_root",
        type=str,
        default="data",
        help="数据根目录"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="debug_outputs/alignment",
        help="调试输出目录"
    )
    parser.add_argument(
        "--max_images",
        type=int,
        default=None,
        help="最多测试多少张图像（None=全部）"
    )
    
    args = parser.parse_args()
    
    # 配置日志
    setup_logging()
    logger = logging.getLogger(__name__)
    
    logger.info("=" * 80)
    logger.info("图像对齐调试工具")
    logger.info("=" * 80)
    
    # 加载数据
    logger.info(f"\n加载批次: {args.batch_id}")
    batch_loader = BatchLoader(
        data_root=args.data_root,
        output_root="outputs",
        image_extensions=[".png", ".jpg", ".jpeg"]
    )
    
    batch = batch_loader.get_batch(args.batch_id)
    if batch is None:
        logger.error(f"未找到批次: {args.batch_id}")
        logger.info(f"可用批次: {[b.batch_id for b in batch_loader.get_all_batches()]}")
        sys.exit(1)
    
    logger.info(f"找到批次，包含 {batch.num_images} 张图像")
    
    # 加载图像
    dataset = PCBDataset(
        image_paths=batch.image_paths,
        convert_to_gray=True,
        target_size=None
    )
    
    images = dataset.get_all_images()
    image_names = dataset.get_all_image_names()
    
    # 限制图像数量
    if args.max_images and args.max_images < len(images):
        logger.info(f"限制测试图像数量: {args.max_images}")
        images = images[:args.max_images]
        image_names = image_names[:args.max_images]
    
    logger.info(f"将测试 {len(images)} 张图像")
    
    # 创建输出目录
    output_dir = Path(args.output_dir) / args.batch_id
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 保存原始图像
    original_dir = output_dir / "original"
    original_dir.mkdir(exist_ok=True)
    for i, (img, name) in enumerate(zip(images, image_names)):
        img_path = original_dir / f"{i:02d}_{name}"
        img_uint8 = (img * 255).astype(np.uint8) if img.dtype != np.uint8 else img
        cv2.imwrite(str(img_path), img_uint8)
    logger.info(f"原始图像已保存到: {original_dir}")
    
    # 测试每种对齐方法
    for method in args.methods:
        try:
            aligned = test_alignment_method(
                images=images,
                image_names=image_names,
                method=method,
                output_dir=output_dir
            )
        except Exception as e:
            logger.error(f"测试方法 '{method}' 时出错: {e}", exc_info=True)
    
    # 创建汇总报告
    create_summary_report(output_dir, args.methods, images)
    
    logger.info("\n" + "=" * 80)
    logger.info("对齐调试完成！")
    logger.info(f"所有结果已保存到: {output_dir}")
    logger.info("=" * 80)
    logger.info("\n请检查以下内容:")
    logger.info("1. 查看各方法的 comparison 图，判断对齐效果")
    logger.info("2. 查看 overlay 图（红绿叠加），完美对齐应该是青色")
    logger.info("3. 查看 diff_after 图，对齐后差异应该减少")
    logger.info("4. 阅读 alignment_report.txt 了解详细说明")
    logger.info("\n下一步: 选择最佳方法，更新配置文件，然后运行:")
    logger.info("  python scripts/debug_template.py --batch_id 1")


if __name__ == "__main__":
    main()

