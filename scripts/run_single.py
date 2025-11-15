"""单批次处理脚本 - 处理指定的单个批次目录"""

import sys
import yaml
import logging
from pathlib import Path
from typing import Dict

# 添加项目根目录到路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from pcb_data import BatchLoader
from pcb_data.dataset import PCBDataset
from preprocess import ImagePreprocessor
from models import NormalModel
from mining import DefectDetector, PseudoLabelGenerator
from viz import Visualizer


def setup_logging(log_level: str, log_file: str) -> None:
    """配置日志系统
    
    Args:
        log_level: 日志级别
        log_file: 日志文件路径
    """
    # 创建日志目录
    log_path = Path(log_file)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    
    # 配置日志格式
    logging.basicConfig(
        level=getattr(logging, log_level),
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file, encoding='utf-8'),
            logging.StreamHandler()
        ]
    )


def load_config(config_path: str) -> Dict:
    """加载配置文件
    
    Args:
        config_path: 配置文件路径
        
    Returns:
        配置字典
    """
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    return config


def main():
    """主函数"""
    # 解析命令行参数
    import argparse
    parser = argparse.ArgumentParser(description="PCB 缺陷自动标注 - 单批次处理")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/default_config.yaml",
        help="配置文件路径"
    )
    parser.add_argument(
        "--batch_id",
        type=str,
        required=True,
        help="要处理的批次ID（目录名）"
    )
    parser.add_argument(
        "--data_root",
        type=str,
        default=None,
        help="数据根目录（覆盖配置文件）"
    )
    parser.add_argument(
        "--output_root",
        type=str,
        default=None,
        help="输出根目录（覆盖配置文件）"
    )
    
    args = parser.parse_args()
    
    # 加载配置
    config_path = Path(args.config)
    if not config_path.exists():
        print(f"错误: 配置文件不存在: {config_path}")
        sys.exit(1)
    
    config = load_config(str(config_path))
    
    # 覆盖配置
    if args.data_root:
        config["data"]["root_dir"] = args.data_root
    if args.output_root:
        config["data"]["output_dir"] = args.output_root
    
    # 配置日志
    setup_logging(
        log_level=config.get("system", {}).get("log_level", "INFO"),
        log_file=config.get("system", {}).get("log_file", "outputs/defect_mining.log")
    )
    
    logger = logging.getLogger(__name__)
    logger.info("=" * 80)
    logger.info("PCB 缺陷自动标注系统 - 单批次处理模式")
    logger.info(f"目标批次: {args.batch_id}")
    logger.info("=" * 80)
    
    # 初始化批次加载器
    logger.info("初始化批次加载器...")
    batch_loader = BatchLoader(
        data_root=config["data"]["root_dir"],
        output_root=config["data"]["output_dir"],
        image_extensions=config["data"].get("image_extensions")
    )
    
    # 获取指定批次
    batch = batch_loader.get_batch(args.batch_id)
    if batch is None:
        logger.error(f"未找到批次: {args.batch_id}")
        logger.info(f"可用批次: {[b.batch_id for b in batch_loader.get_all_batches()]}")
        sys.exit(1)
    
    logger.info(f"找到批次: {batch.batch_id}")
    logger.info(f"输入目录: {batch.input_dir}")
    logger.info(f"输出目录: {batch.output_dir}")
    logger.info(f"图像数量: {batch.num_images}")
    
    # 1. 加载数据
    logger.info("步骤 1/6: 加载数据")
    dataset = PCBDataset(
        image_paths=batch.image_paths,
        convert_to_gray=config.get("preprocessing", {}).get("convert_to_gray", True),
        target_size=config.get("preprocessing", {}).get("target_size")
    )
    
    images = dataset.get_all_images()
    image_names = dataset.get_all_image_names()
    
    if len(images) == 0:
        logger.error("没有有效图像")
        sys.exit(1)
    
    # 2. 预处理和对齐
    logger.info("步骤 2/6: 预处理和对齐")
    preprocessor = ImagePreprocessor(config)
    aligned_images, reference, preprocess_info = preprocessor.process(images)
    
    # 保存参考图像
    if reference is not None:
        import cv2
        ref_path = batch.output_dir / "reference_template.png"
        ref_uint8 = (reference * 255).astype("uint8") if reference.dtype != "uint8" else reference
        cv2.imwrite(str(ref_path), ref_uint8)
        logger.info(f"参考图像已保存到: {ref_path}")
    
    # 3. 学习正常模式
    logger.info("步骤 3/6: 学习正常模式")
    
    # 设置特征缓存目录（批次特定）
    patchcore_config = config.get("normal_model", {}).get("patchcore", {})
    if patchcore_config.get("cache_dir"):
        cache_dir = batch.output_dir / patchcore_config["cache_dir"]
        patchcore_config["cache_dir"] = str(cache_dir)
        logger.info(f"特征缓存目录: {cache_dir}")
    
    normal_model = NormalModel(config)
    normal_model.fit(aligned_images, image_paths=batch.image_paths)
    
    # 保存黄金模板
    template = normal_model.get_template()
    if template is not None:
        import cv2
        template_path = batch.output_dir / "golden_template.png"
        template_uint8 = (template * 255).astype("uint8") if template.dtype != "uint8" else template
        cv2.imwrite(str(template_path), template_uint8)
        logger.info(f"黄金模板已保存到: {template_path}")
    
    # 4. 缺陷检测
    logger.info("步骤 4/6: 缺陷检测")
    detector = DefectDetector(config)
    
    heatmaps = []
    detection_results = []
    
    for i, img in enumerate(aligned_images):
        # 预测异常热图
        heatmap, pred_info = normal_model.predict(img)
        heatmaps.append(heatmap)
        
        # 检测缺陷区域
        defects, binary_mask = detector.detect(heatmap, img)
        detection_results.append((defects, binary_mask))
        
        if (i + 1) % 10 == 0:
            logger.info(f"已处理 {i+1}/{len(aligned_images)} 张图像")
    
    # 5. 生成伪标签
    logger.info("步骤 5/6: 生成伪标签")
    label_generator = PseudoLabelGenerator(config)
    stats = label_generator.generate(
        batch_id=batch.batch_id,
        image_names=image_names,
        detection_results=detection_results,
        heatmaps=heatmaps,
        output_dir=batch.output_dir
    )
    
    # 6. 可视化
    logger.info("步骤 6/6: 可视化")
    if config.get("visualization", {}).get("enabled", True):
        visualizer = Visualizer(config)
        viz_dir = batch.output_dir / "visualizations"
        viz_dir.mkdir(exist_ok=True)
        
        # 提取缺陷列表
        defects_list = [result[0] for result in detection_results]
        
        # 批量可视化
        visualizations = visualizer.visualize_batch(
            images=aligned_images,
            defects_list=defects_list,
            heatmaps=heatmaps,
            output_dir=viz_dir,
            image_names=image_names
        )
        
        # 保存对比网格图（所有图像）
        binary_masks = [result[1] for result in detection_results]
        
        visualizer.save_comparison_grids(
            images=aligned_images,
            heatmaps=heatmaps,
            visualizations=visualizations,
            binary_masks=binary_masks,
            output_dir=viz_dir,
            image_names=image_names
        )
    
    logger.info("=" * 80)
    logger.info("处理完成!")
    logger.info(f"批次ID: {batch.batch_id}")
    logger.info(f"处理图像数: {stats['num_images']}")
    logger.info(f"检测缺陷数: {stats['num_defects']}")
    logger.info(f"平均每张图像缺陷数: {stats['avg_defects_per_image']:.2f}")
    logger.info(f"输出目录: {batch.output_dir}")
    logger.info("=" * 80)


if __name__ == "__main__":
    main()

