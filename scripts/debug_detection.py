"""缺陷检测调试脚本 - 测试阈值和检测参数"""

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
from models import NormalModel
from mining import DefectDetector


def setup_logging():
    """配置日志"""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[logging.StreamHandler()]
    )


def test_threshold_methods(
    heatmap,
    threshold_methods,
    output_dir,
    image_name
):
    """测试不同的阈值方法
    
    Args:
        heatmap: 热图
        threshold_methods: 阈值方法配置列表
        output_dir: 输出目录
        image_name: 图像名称
    """
    logger = logging.getLogger(__name__)
    
    results = []
    
    for method_config in threshold_methods:
        method_name = method_config["name"]
        method_type = method_config["method"]
        
        logger.info(f"  测试阈值方法: {method_name}")
        
        # 应用阈值
        heatmap_norm = (heatmap - heatmap.min()) / (heatmap.max() - heatmap.min() + 1e-8)
        heatmap_uint8 = (heatmap_norm * 255).astype(np.uint8)
        
        if method_type == "otsu":
            _, binary = cv2.threshold(heatmap_uint8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        elif method_type == "percentile":
            percentile = method_config.get("percentile", 95)
            threshold = np.percentile(heatmap, percentile)
            binary = (heatmap > threshold).astype(np.uint8) * 255
        
        elif method_type == "fixed":
            threshold = method_config.get("threshold", 0.5)
            binary = (heatmap_norm > threshold).astype(np.uint8) * 255
        
        else:
            logger.warning(f"未知的阈值方法: {method_type}")
            continue
        
        # 保存二值图
        binary_path = output_dir / f"{method_name}_binary.png"
        cv2.imwrite(str(binary_path), binary)
        
        # 统计
        num_pixels = binary.size
        num_defect_pixels = np.sum(binary > 0)
        defect_ratio = num_defect_pixels / num_pixels * 100
        
        logger.info(f"    缺陷像素比例: {defect_ratio:.2f}%")
        
        results.append({
            "method": method_name,
            "binary": binary,
            "defect_ratio": defect_ratio
        })
    
    return results


def test_morphology_operations(
    binary,
    morph_configs,
    output_dir,
    prefix
):
    """测试不同的形态学操作
    
    Args:
        binary: 二值图
        morph_configs: 形态学配置列表
        output_dir: 输出目录
        prefix: 文件名前缀
    """
    logger = logging.getLogger(__name__)
    
    results = []
    
    for config in morph_configs:
        name = config["name"]
        logger.info(f"  测试形态学操作: {name}")
        
        processed = binary.copy()
        
        # 开运算
        if config.get("opening", 0) > 0:
            kernel = cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE, 
                (config["opening"], config["opening"])
            )
            processed = cv2.morphologyEx(processed, cv2.MORPH_OPEN, kernel)
        
        # 闭运算
        if config.get("closing", 0) > 0:
            kernel = cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE, 
                (config["closing"], config["closing"])
            )
            processed = cv2.morphologyEx(processed, cv2.MORPH_CLOSE, kernel)
        
        # 膨胀
        if config.get("dilation", 0) > 0:
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
            processed = cv2.dilate(processed, kernel, iterations=config["dilation"])
        
        # 保存
        morph_path = output_dir / f"{prefix}_{name}_morph.png"
        cv2.imwrite(str(morph_path), processed)
        
        # 统计
        num_defect_pixels = np.sum(processed > 0)
        defect_ratio = num_defect_pixels / processed.size * 100
        
        logger.info(f"    缺陷像素比例: {defect_ratio:.2f}%")
        
        results.append({
            "name": name,
            "processed": processed,
            "defect_ratio": defect_ratio
        })
    
    return results


def test_connected_components(
    binary,
    cc_configs,
    output_dir,
    prefix,
    original_image
):
    """测试连通域分析参数
    
    Args:
        binary: 二值图
        cc_configs: 连通域配置列表
        output_dir: 输出目录
        prefix: 文件名前缀
        original_image: 原始图像（用于绘制）
    """
    logger = logging.getLogger(__name__)
    
    results = []
    
    # 连通域分析
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(binary, connectivity=8)
    
    for config in cc_configs:
        name = config["name"]
        min_area = config.get("min_area", 50)
        max_area = config.get("max_area", 100000)
        
        logger.info(f"  测试连通域参数: {name} (min_area={min_area}, max_area={max_area})")
        
        # 过滤连通域
        valid_defects = []
        
        for i in range(1, num_labels):
            area = stats[i, cv2.CC_STAT_AREA]
            
            if min_area <= area <= max_area:
                x = stats[i, cv2.CC_STAT_LEFT]
                y = stats[i, cv2.CC_STAT_TOP]
                w = stats[i, cv2.CC_STAT_WIDTH]
                h = stats[i, cv2.CC_STAT_HEIGHT]
                
                valid_defects.append({
                    "bbox": [x, y, w, h],
                    "area": area
                })
        
        # 绘制结果
        img_vis = original_image.copy()
        if img_vis.dtype != np.uint8:
            img_vis = (img_vis * 255).astype(np.uint8)
        if len(img_vis.shape) == 2:
            img_vis = cv2.cvtColor(img_vis, cv2.COLOR_GRAY2BGR)
        
        for defect in valid_defects:
            x, y, w, h = defect["bbox"]
            cv2.rectangle(img_vis, (x, y), (x+w, y+h), (0, 0, 255), 2)
            cv2.putText(
                img_vis, 
                str(defect["area"]), 
                (x, y-5), 
                cv2.FONT_HERSHEY_SIMPLEX, 
                0.5, 
                (0, 255, 0), 
                1
            )
        
        # 保存
        vis_path = output_dir / f"{prefix}_{name}_detection.png"
        cv2.imwrite(str(vis_path), img_vis)
        
        logger.info(f"    检测到 {len(valid_defects)} 个缺陷")
        
        results.append({
            "name": name,
            "num_defects": len(valid_defects),
            "defects": valid_defects
        })
    
    return results


def create_detection_report(output_dir):
    """创建检测调试报告"""
    logger = logging.getLogger(__name__)
    
    report_path = output_dir / "detection_report.txt"
    
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("=" * 80 + "\n")
        f.write("缺陷检测调试报告\n")
        f.write("=" * 80 + "\n\n")
        
        f.write("输出文件说明:\n")
        f.write("-" * 80 + "\n")
        f.write("- *_heatmap.png          : 原始异常热图\n")
        f.write("- *_binary.png           : 不同阈值方法的二值化结果\n")
        f.write("- *_morph.png            : 形态学操作后的结果\n")
        f.write("- *_detection.png        : 最终检测结果（标注了bbox和面积）\n\n")
        
        f.write("参数调优指南:\n")
        f.write("-" * 80 + "\n")
        f.write("1. 阈值方法:\n")
        f.write("   - otsu: 自动阈值，适合双峰分布\n")
        f.write("   - percentile: 保留前N%异常，可控性强\n")
        f.write("   - fixed: 固定阈值，需要人工调整\n\n")
        
        f.write("2. 形态学操作:\n")
        f.write("   - opening: 去除小噪点，值越大去除越多\n")
        f.write("   - closing: 填充小孔洞，值越大填充越多\n")
        f.write("   - dilation: 扩展缺陷区域，迭代次数越多扩展越多\n\n")
        
        f.write("3. 连通域过滤:\n")
        f.write("   - min_area: 过滤太小的区域（可能是噪声）\n")
        f.write("   - max_area: 过滤太大的区域（可能是误检）\n\n")
        
        f.write("常见问题解决:\n")
        f.write("-" * 80 + "\n")
        f.write("Q: 检测到太多小噪点？\n")
        f.write("A: 增大 opening_kernel 或 min_area\n\n")
        
        f.write("Q: 缺陷被分割成多个小块？\n")
        f.write("A: 增大 closing_kernel 或 dilation_iterations\n\n")
        
        f.write("Q: 检测不到缺陷？\n")
        f.write("A: 降低阈值（percentile改为90-95）或减小 min_area\n\n")
        
        f.write("Q: 误检太多？\n")
        f.write("A: 提高阈值（percentile改为97-99）或增大 min_area\n\n")
        
        f.write("下一步:\n")
        f.write("-" * 80 + "\n")
        f.write("1. 根据检测结果选择最佳参数组合\n")
        f.write("2. 在 configs/default_config.yaml 中更新参数\n")
        f.write("3. 运行完整流程: python scripts/run_single.py --batch_id 1\n")
    
    logger.info(f"\n检测报告已保存: {report_path}")


def main():
    """主函数"""
    import argparse
    
    parser = argparse.ArgumentParser(description="缺陷检测调试工具")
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
        "--test_image_idx",
        type=int,
        default=0,
        help="用于测试的图像索引"
    )
    
    args = parser.parse_args()
    
    # 配置日志
    setup_logging()
    logger = logging.getLogger(__name__)
    
    logger.info("=" * 80)
    logger.info("缺陷检测调试工具")
    logger.info("=" * 80)
    
    # 加载配置
    with open(args.config, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    
    # 加载数据
    batch_loader = BatchLoader(data_root="data", output_root="outputs")
    batch = batch_loader.get_batch(args.batch_id)
    
    if batch is None:
        logger.error(f"未找到批次: {args.batch_id}")
        sys.exit(1)
    
    # 加载图像
    dataset = PCBDataset(batch.image_paths, convert_to_gray=True)
    images = dataset.get_all_images()
    image_names = dataset.get_all_image_names()
    
    # 预处理
    logger.info("\n预处理图像...")
    preprocessor = ImagePreprocessor(config)
    aligned_images, _, _ = preprocessor.process(images)
    
    # 训练正常模型
    logger.info("\n训练正常模型...")
    normal_model = NormalModel(config)
    normal_model.fit(aligned_images)
    
    # 选择测试图像
    test_idx = args.test_image_idx
    test_image = aligned_images[test_idx]
    test_name = Path(image_names[test_idx]).stem
    
    logger.info(f"\n使用测试图像: {test_name} (索引 {test_idx})")
    
    # 生成热图
    logger.info("\n生成异常热图...")
    heatmap, _ = normal_model.predict(test_image)
    
    # 创建输出目录
    output_dir = Path("debug_outputs/detection") / args.batch_id / test_name
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 保存原图和热图
    img_uint8 = (test_image * 255).astype(np.uint8) if test_image.dtype != np.uint8 else test_image
    cv2.imwrite(str(output_dir / "original.png"), img_uint8)
    
    heatmap_norm = (heatmap - heatmap.min()) / (heatmap.max() - heatmap.min() + 1e-8)
    heatmap_colored = cv2.applyColorMap((heatmap_norm * 255).astype(np.uint8), cv2.COLORMAP_JET)
    cv2.imwrite(str(output_dir / "heatmap.png"), heatmap_colored)
    
    # 1. 测试阈值方法
    logger.info("\n步骤 1: 测试不同的阈值方法")
    threshold_methods = [
        {"name": "otsu", "method": "otsu"},
        {"name": "p95", "method": "percentile", "percentile": 95},
        {"name": "p98", "method": "percentile", "percentile": 98},
        {"name": "fixed_0.3", "method": "fixed", "threshold": 0.3},
        {"name": "fixed_0.5", "method": "fixed", "threshold": 0.5},
    ]
    
    threshold_results = test_threshold_methods(
        heatmap, threshold_methods, output_dir, test_name
    )
    
    # 2. 对每个阈值结果测试形态学操作
    logger.info("\n步骤 2: 测试形态学操作")
    morph_configs = [
        {"name": "none", "opening": 0, "closing": 0, "dilation": 0},
        {"name": "light", "opening": 3, "closing": 5, "dilation": 1},
        {"name": "medium", "opening": 5, "closing": 7, "dilation": 2},
        {"name": "heavy", "opening": 7, "closing": 9, "dilation": 3},
    ]
    
    # 选择一个阈值结果进行测试（比如 p95）
    best_threshold_result = next(r for r in threshold_results if r["method"] == "p95")
    
    morph_results = test_morphology_operations(
        best_threshold_result["binary"],
        morph_configs,
        output_dir,
        "p95"
    )
    
    # 3. 对形态学结果测试连通域参数
    logger.info("\n步骤 3: 测试连通域参数")
    cc_configs = [
        {"name": "loose", "min_area": 20, "max_area": 100000},
        {"name": "normal", "min_area": 50, "max_area": 100000},
        {"name": "strict", "min_area": 100, "max_area": 50000},
    ]
    
    # 选择一个形态学结果进行测试（比如 medium）
    best_morph_result = next(r for r in morph_results if r["name"] == "medium")
    
    cc_results = test_connected_components(
        best_morph_result["processed"],
        cc_configs,
        output_dir,
        "p95_medium",
        test_image
    )
    
    # 创建报告
    create_detection_report(output_dir.parent.parent)
    
    logger.info("\n" + "=" * 80)
    logger.info("检测调试完成！")
    logger.info(f"所有结果已保存到: {output_dir}")
    logger.info("=" * 80)
    logger.info("\n请检查:")
    logger.info("1. 对比不同阈值方法的 binary 图")
    logger.info("2. 对比不同形态学操作的 morph 图")
    logger.info("3. 对比不同连通域参数的 detection 图")
    logger.info("4. 阅读 detection_report.txt 了解参数调优指南")
    logger.info("\n建议:")
    logger.info("- 如果缺陷太碎：增大 closing 和 dilation")
    logger.info("- 如果噪点太多：增大 opening 和 min_area")
    logger.info("- 如果检测不到：降低 percentile 或 min_area")


if __name__ == "__main__":
    main()

