"""黄金模板调试脚本 - 测试正常模式估计"""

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
from preprocess import ImagePreprocessor
from models import GoldenTemplateModel


def setup_logging():
    """配置日志"""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[logging.StreamHandler()]
    )


def test_template_generation(
    images,
    image_names,
    aggregation_methods,
    output_dir
):
    """测试不同的模板生成方法
    
    Args:
        images: 图像列表
        image_names: 图像名称列表
        aggregation_methods: 聚合方法列表 ["mean", "median"]
        output_dir: 输出目录
    """
    logger = logging.getLogger(__name__)
    
    for method in aggregation_methods:
        logger.info(f"\n{'='*80}")
        logger.info(f"测试聚合方法: {method.upper()}")
        logger.info(f"{'='*80}")
        
        # 创建输出目录
        method_dir = output_dir / method
        method_dir.mkdir(parents=True, exist_ok=True)
        
        # 创建模型
        model = GoldenTemplateModel(
            aggregation=method,
            smooth_template=True,
            gaussian_kernel=5,
            gaussian_sigma=1.0
        )
        
        # 生成模板
        template = model.fit(images)
        
        # 保存模板
        template_path = method_dir / "golden_template.png"
        template_uint8 = (template * 255).astype(np.uint8) if template.dtype != np.uint8 else template
        cv2.imwrite(str(template_path), template_uint8)
        logger.info(f"黄金模板已保存: {template_path}")
        
        # 对每张图像计算差异
        diff_metrics = ["mse", "mae"]
        
        for metric in diff_metrics:
            logger.info(f"\n测试差异度量: {metric.upper()}")
            
            metric_dir = method_dir / metric
            metric_dir.mkdir(exist_ok=True)
            
            for i, (img, name) in enumerate(zip(images, image_names)):
                # 计算差异
                diff = model.compute_difference(img, metric=metric)
                
                # 归一化差异图
                diff_norm = (diff - diff.min()) / (diff.max() - diff.min() + 1e-8)
                diff_uint8 = (diff_norm * 255).astype(np.uint8)
                
                # 应用色彩映射
                diff_colored = cv2.applyColorMap(diff_uint8, cv2.COLORMAP_JET)
                
                # 保存差异图
                diff_path = metric_dir / f"{i:02d}_diff_{Path(name).stem}.png"
                cv2.imwrite(str(diff_path), diff_colored)
                
                # 创建对比图（原图 + 模板 + 差异）
                img_uint8 = (img * 255).astype(np.uint8) if img.dtype != np.uint8 else img
                if len(img_uint8.shape) == 2:
                    img_bgr = cv2.cvtColor(img_uint8, cv2.COLOR_GRAY2BGR)
                else:
                    img_bgr = img_uint8
                
                template_bgr = cv2.cvtColor(template_uint8, cv2.COLOR_GRAY2BGR) if len(template_uint8.shape) == 2 else template_uint8
                
                # 添加标题
                h, w = img_bgr.shape[:2]
                title1 = np.ones((30, w, 3), dtype=np.uint8) * 255
                title2 = np.ones((30, w, 3), dtype=np.uint8) * 255
                title3 = np.ones((30, w, 3), dtype=np.uint8) * 255
                
                cv2.putText(title1, f"Image {i}", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
                cv2.putText(title2, "Template", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
                cv2.putText(title3, f"Diff ({metric})", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
                
                img_with_title = np.vstack([title1, img_bgr])
                template_with_title = np.vstack([title2, template_bgr])
                diff_with_title = np.vstack([title3, diff_colored])
                
                comparison = np.hstack([img_with_title, template_with_title, diff_with_title])
                
                comparison_path = metric_dir / f"{i:02d}_comparison_{Path(name).stem}.png"
                cv2.imwrite(str(comparison_path), comparison)
                
                # 计算统计信息
                diff_mean = diff.mean()
                diff_std = diff.std()
                diff_max = diff.max()
                
                logger.info(f"  图像 {i} ({name}): mean={diff_mean:.4f}, std={diff_std:.4f}, max={diff_max:.4f}")


def create_template_report(output_dir, aggregation_methods, diff_metrics):
    """创建模板测试报告
    
    Args:
        output_dir: 输出目录
        aggregation_methods: 聚合方法列表
        diff_metrics: 差异度量方法列表
    """
    logger = logging.getLogger(__name__)
    
    report_path = output_dir / "template_report.txt"
    
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("=" * 80 + "\n")
        f.write("黄金模板调试报告\n")
        f.write("=" * 80 + "\n\n")
        
        f.write(f"测试的聚合方法: {', '.join(aggregation_methods)}\n")
        f.write(f"测试的差异度量: {', '.join(diff_metrics)}\n\n")
        
        f.write("输出文件说明:\n")
        f.write("-" * 80 + "\n")
        f.write("- golden_template.png     : 生成的黄金模板\n")
        f.write("- XX_diff_*.png          : 每张图像与模板的差异热图\n")
        f.write("- XX_comparison_*.png    : 三联图（原图 + 模板 + 差异）\n\n")
        
        f.write("如何判断模板质量:\n")
        f.write("-" * 80 + "\n")
        f.write("1. 查看 golden_template.png  : 模板应该清晰，无明显噪声\n")
        f.write("2. 查看差异图                : 正常区域应该是蓝色/绿色（低差异）\n")
        f.write("3. 检查日志中的统计值        : 正常图像的 mean/std 应该较低\n")
        f.write("4. 对比不同聚合方法          : median 通常比 mean 更鲁棒\n\n")
        
        f.write("如何选择最佳方法:\n")
        f.write("-" * 80 + "\n")
        f.write("1. 聚合方法: median 更抗干扰，mean 更平滑\n")
        f.write("2. 差异度量: mse 对大差异敏感，mae 更稳定\n")
        f.write("3. 如果缺陷明显: 选 mse + median\n")
        f.write("4. 如果缺陷细微: 选 mae + mean\n\n")
        
        f.write("下一步:\n")
        f.write("-" * 80 + "\n")
        f.write("1. 选择效果最好的聚合方法和差异度量\n")
        f.write("2. 在 configs/default_config.yaml 中设置\n")
        f.write("3. 继续调试下一个模块（缺陷检测）\n")
    
    logger.info(f"\n模板报告已保存: {report_path}")


def main():
    """主函数"""
    import argparse
    
    parser = argparse.ArgumentParser(description="黄金模板调试工具")
    parser.add_argument(
        "--batch_id",
        type=str,
        required=True,
        help="要测试的批次ID"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/default_config.yaml",
        help="配置文件路径"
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
        default="debug_outputs/template",
        help="调试输出目录"
    )
    
    args = parser.parse_args()
    
    # 配置日志
    setup_logging()
    logger = logging.getLogger(__name__)
    
    logger.info("=" * 80)
    logger.info("黄金模板调试工具")
    logger.info("=" * 80)
    
    # 加载配置
    with open(args.config, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    
    # 加载数据
    logger.info(f"\n加载批次: {args.batch_id}")
    batch_loader = BatchLoader(
        data_root=args.data_root,
        output_root="outputs"
    )
    
    batch = batch_loader.get_batch(args.batch_id)
    if batch is None:
        logger.error(f"未找到批次: {args.batch_id}")
        sys.exit(1)
    
    logger.info(f"找到批次，包含 {batch.num_images} 张图像")
    
    # 加载并预处理图像
    dataset = PCBDataset(
        image_paths=batch.image_paths,
        convert_to_gray=config.get("preprocessing", {}).get("convert_to_gray", True),
        target_size=None
    )
    
    images = dataset.get_all_images()
    image_names = dataset.get_all_image_names()
    
    # 预处理（包括对齐）
    logger.info("\n预处理图像（对齐）...")
    preprocessor = ImagePreprocessor(config)
    aligned_images, reference, _ = preprocessor.process(images)
    
    # 创建输出目录
    output_dir = Path(args.output_dir) / args.batch_id
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 保存参考图像
    if reference is not None:
        ref_path = output_dir / "reference.png"
        ref_uint8 = (reference * 255).astype(np.uint8) if reference.dtype != np.uint8 else reference
        cv2.imwrite(str(ref_path), ref_uint8)
        logger.info(f"参考图像已保存: {ref_path}")
    
    # 测试不同的聚合方法
    aggregation_methods = ["mean", "median"]
    diff_metrics = ["mse", "mae"]
    
    test_template_generation(
        images=aligned_images,
        image_names=image_names,
        aggregation_methods=aggregation_methods,
        output_dir=output_dir
    )
    
    # 创建报告
    create_template_report(output_dir, aggregation_methods, diff_metrics)
    
    logger.info("\n" + "=" * 80)
    logger.info("模板调试完成！")
    logger.info(f"所有结果已保存到: {output_dir}")
    logger.info("=" * 80)
    logger.info("\n请检查以下内容:")
    logger.info("1. 查看 golden_template.png，确保模板清晰")
    logger.info("2. 查看 comparison 图，观察差异分布")
    logger.info("3. 对比 mean 和 median 方法的效果")
    logger.info("4. 阅读 template_report.txt 了解详细说明")
    logger.info("\n下一步: 选择最佳方法，更新配置文件，然后运行:")
    logger.info("  python scripts/debug_detection.py --batch_id 1")


if __name__ == "__main__":
    main()

