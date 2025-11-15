"""可视化工具 - 绘制检测结果"""

import cv2
import numpy as np
from pathlib import Path
from typing import List, Dict, Optional, Tuple
import logging

logger = logging.getLogger(__name__)


class Visualizer:
    """可视化工具 - 在图像上绘制检测结果
    
    功能:
    1. 绘制边界框
    2. 叠加热图
    3. 显示置信度
    4. 保存可视化结果
    """
    
    def __init__(self, config: Dict):
        """初始化可视化器
        
        Args:
            config: 配置字典
        """
        self.config = config
        viz_config = config.get("visualization", {})
        
        self.enabled = viz_config.get("enabled", True)
        self.draw_bbox = viz_config.get("draw_bbox", True)
        self.bbox_color = tuple(viz_config.get("bbox_color", [0, 0, 255]))
        self.bbox_thickness = viz_config.get("bbox_thickness", 2)
        self.show_confidence = viz_config.get("show_confidence", True)
        self.overlay_heatmap = viz_config.get("overlay_heatmap", True)
        self.heatmap_alpha = viz_config.get("heatmap_alpha", 0.5)
        self.colormap_name = viz_config.get("colormap", "jet")
        
        # 获取 OpenCV colormap
        self.colormap = getattr(
            cv2, 
            f"COLORMAP_{self.colormap_name.upper()}", 
            cv2.COLORMAP_JET
        )
    
    def visualize(
        self,
        image: np.ndarray,
        defects: List[Dict],
        heatmap: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """可视化检测结果
        
        Args:
            image: 原始图像
            defects: 缺陷列表
            heatmap: 热图（可选）
            
        Returns:
            可视化结果图像
        """
        if not self.enabled:
            return image
        
        # 确保图像是 uint8 类型
        if image.dtype != np.uint8:
            vis_image = (image * 255).astype(np.uint8)
        else:
            vis_image = image.copy()
        
        # 转换为彩色图像（如果是灰度图）
        if len(vis_image.shape) == 2:
            vis_image = cv2.cvtColor(vis_image, cv2.COLOR_GRAY2BGR)
        
        # 1. 叠加热图
        if self.overlay_heatmap and heatmap is not None:
            vis_image = self._overlay_heatmap(vis_image, heatmap)
        
        # 2. 绘制边界框
        if self.draw_bbox:
            vis_image = self._draw_bboxes(vis_image, defects)
        
        return vis_image
    
    def _overlay_heatmap(
        self,
        image: np.ndarray,
        heatmap: np.ndarray
    ) -> np.ndarray:
        """在图像上叠加热图
        
        Args:
            image: 原始图像 (BGR)
            heatmap: 热图
            
        Returns:
            叠加后的图像
        """
        # 归一化热图
        if heatmap.max() > heatmap.min():
            heatmap_norm = (heatmap - heatmap.min()) / (heatmap.max() - heatmap.min())
        else:
            heatmap_norm = np.zeros_like(heatmap)
        
        # 转换到 uint8
        heatmap_uint8 = (heatmap_norm * 255).astype(np.uint8)
        
        # 应用色彩映射
        heatmap_colored = cv2.applyColorMap(heatmap_uint8, self.colormap)
        
        # 调整热图大小以匹配图像
        if heatmap_colored.shape[:2] != image.shape[:2]:
            heatmap_colored = cv2.resize(
                heatmap_colored, 
                (image.shape[1], image.shape[0])
            )
        
        # 叠加
        overlaid = cv2.addWeighted(
            image, 1 - self.heatmap_alpha,
            heatmap_colored, self.heatmap_alpha,
            0
        )
        
        return overlaid
    
    def _draw_bboxes(
        self,
        image: np.ndarray,
        defects: List[Dict]
    ) -> np.ndarray:
        """在图像上绘制边界框
        
        Args:
            image: 图像
            defects: 缺陷列表
            
        Returns:
            绘制后的图像
        """
        for defect in defects:
            x, y, w, h = defect["bbox"]
            score = defect["score"]
            
            # 绘制矩形
            cv2.rectangle(
                image,
                (x, y),
                (x + w, y + h),
                self.bbox_color,
                self.bbox_thickness
            )
            
            # 显示置信度
            if self.show_confidence:
                label = f"{score:.2f}"
                
                # 计算文本大小
                font = cv2.FONT_HERSHEY_SIMPLEX
                font_scale = 0.5
                font_thickness = 1
                (text_w, text_h), baseline = cv2.getTextSize(
                    label, font, font_scale, font_thickness
                )
                
                # 绘制文本背景
                cv2.rectangle(
                    image,
                    (x, y - text_h - baseline - 5),
                    (x + text_w, y),
                    self.bbox_color,
                    -1
                )
                
                # 绘制文本
                cv2.putText(
                    image,
                    label,
                    (x, y - baseline - 2),
                    font,
                    font_scale,
                    (255, 255, 255),
                    font_thickness
                )
        
        return image
    
    def visualize_batch(
        self,
        images: List[np.ndarray],
        defects_list: List[List[Dict]],
        heatmaps: Optional[List[np.ndarray]] = None,
        output_dir: Optional[Path] = None,
        image_names: Optional[List[str]] = None
    ) -> List[np.ndarray]:
        """批量可视化
        
        Args:
            images: 图像列表
            defects_list: 缺陷列表的列表
            heatmaps: 热图列表（可选）
            output_dir: 输出目录（可选）
            image_names: 图像文件名列表（可选）
            
        Returns:
            可视化结果列表
        """
        visualizations = []
        
        for i, (image, defects) in enumerate(zip(images, defects_list)):
            heatmap = heatmaps[i] if heatmaps else None
            vis = self.visualize(image, defects, heatmap)
            visualizations.append(vis)
            
            # 保存可视化结果
            if output_dir:
                if image_names and i < len(image_names):
                    filename = f"{Path(image_names[i]).stem}_viz.png"
                else:
                    filename = f"viz_{i:04d}.png"
                
                save_path = output_dir / filename
                cv2.imwrite(str(save_path), vis)
            
            if (i + 1) % 10 == 0:
                logger.info(f"已可视化 {i+1}/{len(images)} 张图像")
        
        return visualizations
    
    def create_comparison_grid(
        self,
        original: np.ndarray,
        heatmap: np.ndarray,
        visualization: np.ndarray,
        binary_mask: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """创建对比网格图（原图、热图、可视化结果、二值mask）
        
        Args:
            original: 原始图像
            heatmap: 热图
            visualization: 可视化结果
            binary_mask: 二值mask（可选）
            
        Returns:
            网格图像
        """
        # 确保所有图像是彩色的
        images = []
        
        # 原图
        img = original.copy()
        if img.dtype != np.uint8:
            img = (img * 255).astype(np.uint8)
        if len(img.shape) == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        images.append(img)
        
        # 热图
        heatmap_norm = (heatmap - heatmap.min()) / (heatmap.max() - heatmap.min() + 1e-8)
        heatmap_uint8 = (heatmap_norm * 255).astype(np.uint8)
        heatmap_colored = cv2.applyColorMap(heatmap_uint8, self.colormap)
        images.append(heatmap_colored)
        
        # 可视化结果
        images.append(visualization)
        
        # 二值mask
        if binary_mask is not None:
            if len(binary_mask.shape) == 2:
                mask_colored = cv2.cvtColor(binary_mask, cv2.COLOR_GRAY2BGR)
            else:
                mask_colored = binary_mask
            images.append(mask_colored)
        
        # 调整所有图像到相同尺寸
        target_h, target_w = images[0].shape[:2]
        resized_images = []
        for img in images:
            if img.shape[:2] != (target_h, target_w):
                img = cv2.resize(img, (target_w, target_h))
            resized_images.append(img)
        
        # 添加标题
        titles = ["Original", "Heatmap", "Detection", "Binary Mask"][:len(resized_images)]
        labeled_images = []
        for img, title in zip(resized_images, titles):
            # 添加白色条作为标题栏
            title_bar = np.ones((30, target_w, 3), dtype=np.uint8) * 255
            cv2.putText(
                title_bar, title, (10, 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2
            )
            labeled = np.vstack([title_bar, img])
            labeled_images.append(labeled)
        
        # 创建网格
        if len(labeled_images) <= 2:
            grid = np.hstack(labeled_images)
        else:
            # 2x2 网格
            row1 = np.hstack(labeled_images[:2])
            if len(labeled_images) == 3:
                # 填充空白
                blank = np.ones_like(labeled_images[0]) * 255
                row2 = np.hstack([labeled_images[2], blank])
            else:
                row2 = np.hstack(labeled_images[2:4])
            grid = np.vstack([row1, row2])
        
        return grid
    
    def save_comparison_grids(
        self,
        images: List[np.ndarray],
        heatmaps: List[np.ndarray],
        visualizations: List[np.ndarray],
        binary_masks: List[np.ndarray],
        output_dir: Path,
        image_names: Optional[List[str]] = None
    ) -> None:
        """批量保存对比网格图
        
        Args:
            images: 原始图像列表
            heatmaps: 热图列表
            visualizations: 可视化结果列表
            binary_masks: 二值mask列表
            output_dir: 输出目录
            image_names: 图像文件名列表（可选）
        """
        output_dir.mkdir(exist_ok=True)
        
        for i, (img, hm, vis, mask) in enumerate(
            zip(images, heatmaps, visualizations, binary_masks)
        ):
            grid = self.create_comparison_grid(img, hm, vis, mask)
            
            if image_names and i < len(image_names):
                filename = f"{Path(image_names[i]).stem}_grid.png"
            else:
                filename = f"grid_{i:04d}.png"
            
            save_path = output_dir / filename
            cv2.imwrite(str(save_path), grid)
        
        logger.info(f"已保存 {len(images)} 个对比网格图到 {output_dir}")

