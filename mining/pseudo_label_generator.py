"""伪标签生成器 - 将检测结果转换为标准格式的伪标签"""

import json
import cv2
import numpy as np
from pathlib import Path
from typing import List, Dict, Tuple
import logging

logger = logging.getLogger(__name__)


class PseudoLabelGenerator:
    """伪标签生成器
    
    负责:
    1. 组织检测结果
    2. 保存 mask 图像
    3. 生成伪标签 JSON 文件
    4. 支持多种输出格式（JSON, COCO, YOLO）
    """
    
    def __init__(self, config: Dict):
        """初始化伪标签生成器
        
        Args:
            config: 配置字典
        """
        self.config = config
        label_config = config.get("pseudo_labels", {})
        
        self.output_format = label_config.get("format", "json")
        self.save_masks = label_config.get("save_masks", True)
        self.save_heatmaps = label_config.get("save_heatmaps", True)
        self.mask_format = label_config.get("mask_format", "png")
    
    def generate(
        self,
        batch_id: str,
        image_names: List[str],
        detection_results: List[Tuple[List[Dict], np.ndarray]],
        heatmaps: List[np.ndarray],
        output_dir: Path
    ) -> Dict:
        """生成伪标签
        
        Args:
            batch_id: 批次ID
            image_names: 图像文件名列表
            detection_results: 检测结果列表 [(缺陷列表, 二值mask), ...]
            heatmaps: 热图列表
            output_dir: 输出目录
            
        Returns:
            生成统计信息
        """
        logger.info(f"开始为批次 '{batch_id}' 生成伪标签...")
        
        pseudo_labels = []
        total_defects = 0
        
        # 创建输出子目录
        masks_dir = output_dir / "masks"
        heatmaps_dir = output_dir / "heatmaps"
        masks_dir.mkdir(exist_ok=True)
        heatmaps_dir.mkdir(exist_ok=True)
        
        # 处理每张图像
        for i, (image_name, (defects, binary_mask), heatmap) in enumerate(
            zip(image_names, detection_results, heatmaps)
        ):
            # 保存热图
            if self.save_heatmaps:
                heatmap_path = heatmaps_dir / f"{Path(image_name).stem}_heatmap.{self.mask_format}"
                self._save_heatmap(heatmap, heatmap_path)
            
            # 处理每个缺陷
            for j, defect in enumerate(defects):
                # 保存 mask
                if self.save_masks:
                    mask_filename = f"{Path(image_name).stem}_{j:02d}.{self.mask_format}"
                    mask_path = masks_dir / mask_filename
                    cv2.imwrite(str(mask_path), defect["mask"])
                    mask_rel_path = f"masks/{mask_filename}"
                else:
                    mask_rel_path = None
                
                # 创建伪标签条目
                label_entry = {
                    "image_id": image_name,
                    "defect_id": j,
                    "bbox": defect["bbox"],
                    "mask": mask_rel_path,
                    "score": float(defect["score"]),
                    "area": int(defect["area"]),
                    "centroid": defect["centroid"]
                }
                
                pseudo_labels.append(label_entry)
                total_defects += 1
        
        # 保存伪标签文件
        if self.output_format in ["json", "all"]:
            self._save_json_format(pseudo_labels, output_dir, batch_id)
        
        if self.output_format in ["coco", "all"]:
            self._save_coco_format(pseudo_labels, output_dir, batch_id, image_names)
        
        if self.output_format in ["yolo", "all"]:
            self._save_yolo_format(pseudo_labels, output_dir, batch_id, image_names)
        
        # 统计信息
        stats = {
            "batch_id": batch_id,
            "num_images": len(image_names),
            "num_defects": total_defects,
            "avg_defects_per_image": total_defects / len(image_names) if image_names else 0
        }
        
        logger.info(f"伪标签生成完成: {total_defects} 个缺陷 / {len(image_names)} 张图像")
        
        return stats
    
    def _save_heatmap(self, heatmap: np.ndarray, save_path: Path) -> None:
        """保存热图（应用色彩映射）
        
        Args:
            heatmap: 热图数组
            save_path: 保存路径
        """
        # 归一化到 [0, 255]
        if heatmap.max() > heatmap.min():
            heatmap_norm = (heatmap - heatmap.min()) / (heatmap.max() - heatmap.min())
        else:
            heatmap_norm = np.zeros_like(heatmap)
        
        heatmap_uint8 = (heatmap_norm * 255).astype(np.uint8)
        
        # 应用色彩映射
        colormap_name = self.config.get("visualization", {}).get("colormap", "jet")
        colormap = getattr(cv2, f"COLORMAP_{colormap_name.upper()}", cv2.COLORMAP_JET)
        heatmap_colored = cv2.applyColorMap(heatmap_uint8, colormap)
        
        cv2.imwrite(str(save_path), heatmap_colored)
    
    def _save_json_format(
        self,
        pseudo_labels: List[Dict],
        output_dir: Path,
        batch_id: str
    ) -> None:
        """保存为 JSON 格式
        
        Args:
            pseudo_labels: 伪标签列表
            output_dir: 输出目录
            batch_id: 批次ID
        """
        output_file = output_dir / "pseudo_labels.json"
        
        data = {
            "batch_id": batch_id,
            "num_images": len(set(label["image_id"] for label in pseudo_labels)),
            "num_defects": len(pseudo_labels),
            "labels": pseudo_labels
        }
        
        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        
        logger.info(f"JSON 格式伪标签已保存到: {output_file}")
    
    def _save_coco_format(
        self,
        pseudo_labels: List[Dict],
        output_dir: Path,
        batch_id: str,
        image_names: List[str]
    ) -> None:
        """保存为 COCO 格式
        
        Args:
            pseudo_labels: 伪标签列表
            output_dir: 输出目录
            batch_id: 批次ID
            image_names: 图像文件名列表
        """
        output_file = output_dir / "pseudo_labels_coco.json"
        
        # 构建 COCO 格式
        coco_data = {
            "info": {
                "description": f"PCB Defect Pseudo Labels - Batch {batch_id}",
                "version": "1.0",
                "year": 2024
            },
            "licenses": [],
            "images": [],
            "annotations": [],
            "categories": [
                {"id": 1, "name": "defect", "supercategory": "defect"}
            ]
        }
        
        # 添加图像信息
        image_id_map = {}
        for img_id, img_name in enumerate(image_names):
            image_id_map[img_name] = img_id
            coco_data["images"].append({
                "id": img_id,
                "file_name": img_name,
                "width": 0,  # 需要从实际图像读取
                "height": 0
            })
        
        # 添加标注信息
        for ann_id, label in enumerate(pseudo_labels):
            x, y, w, h = label["bbox"]
            coco_data["annotations"].append({
                "id": ann_id,
                "image_id": image_id_map[label["image_id"]],
                "category_id": 1,
                "bbox": [x, y, w, h],
                "area": label["area"],
                "score": label["score"],
                "iscrowd": 0
            })
        
        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(coco_data, f, indent=2)
        
        logger.info(f"COCO 格式伪标签已保存到: {output_file}")
    
    def _save_yolo_format(
        self,
        pseudo_labels: List[Dict],
        output_dir: Path,
        batch_id: str,
        image_names: List[str]
    ) -> None:
        """保存为 YOLO 格式
        
        Args:
            pseudo_labels: 伪标签列表
            output_dir: 输出目录
            batch_id: 批次ID
            image_names: 图像文件名列表
        """
        labels_dir = output_dir / "yolo_labels"
        labels_dir.mkdir(exist_ok=True)
        
        # 按图像分组
        labels_by_image = {}
        for label in pseudo_labels:
            img_name = label["image_id"]
            if img_name not in labels_by_image:
                labels_by_image[img_name] = []
            labels_by_image[img_name].append(label)
        
        # 为每张图像创建标签文件
        for img_name, labels in labels_by_image.items():
            label_file = labels_dir / f"{Path(img_name).stem}.txt"
            
            with open(label_file, "w") as f:
                for label in labels:
                    x, y, w, h = label["bbox"]
                    # YOLO 格式: <class_id> <x_center> <y_center> <width> <height> (归一化)
                    # 注意: 这里需要图像尺寸来归一化，暂时使用原始坐标
                    class_id = 0  # defect
                    x_center = x + w / 2
                    y_center = y + h / 2
                    f.write(f"{class_id} {x_center} {y_center} {w} {h}\n")
        
        logger.info(f"YOLO 格式伪标签已保存到: {labels_dir}")
    
    def save_summary(
        self,
        all_stats: List[Dict],
        output_dir: Path
    ) -> None:
        """保存所有批次的汇总统计
        
        Args:
            all_stats: 所有批次的统计信息列表
            output_dir: 输出目录
        """
        summary_file = output_dir / "summary.json"
        
        total_images = sum(stat["num_images"] for stat in all_stats)
        total_defects = sum(stat["num_defects"] for stat in all_stats)
        
        summary = {
            "total_batches": len(all_stats),
            "total_images": total_images,
            "total_defects": total_defects,
            "avg_defects_per_image": total_defects / total_images if total_images > 0 else 0,
            "batch_stats": all_stats
        }
        
        with open(summary_file, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
        
        logger.info(f"汇总统计已保存到: {summary_file}")

