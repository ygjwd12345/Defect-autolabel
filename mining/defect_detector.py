"""缺陷检测器 - 从热图中检测和定位缺陷"""

import cv2
import numpy as np
from typing import List, Tuple, Dict, Optional
import logging

logger = logging.getLogger(__name__)


class DefectDetector:
    """缺陷检测器 - 从异常热图中检测缺陷区域
    
    处理流程:
    1. 热图平滑
    2. 阈值化
    3. 形态学操作
    4. 连通域分析
    5. 提取缺陷区域（bbox + mask）
    """
    
    def __init__(self, config: Dict):
        """初始化缺陷检测器
        
        Args:
            config: 配置字典
        """
        self.config = config
        mining_config = config.get("defect_mining", {})
        
        # 热图处理参数
        heatmap_config = mining_config.get("heatmap", {})
        self.gaussian_kernel = heatmap_config.get("gaussian_kernel", 15)
        self.gaussian_sigma = heatmap_config.get("gaussian_sigma", 3.0)
        self.normalize_heatmap = heatmap_config.get("normalize", True)
        
        # 阈值化参数
        threshold_config = mining_config.get("thresholding", {})
        self.threshold_method = threshold_config.get("method", "otsu")
        self.fixed_threshold = threshold_config.get("fixed_threshold", 0.5)
        self.percentile = threshold_config.get("percentile", 95)
        
        # 形态学参数
        morph_config = mining_config.get("morphology", {})
        self.apply_morphology = morph_config.get("apply", True)
        self.opening_kernel = morph_config.get("opening_kernel", 3)
        self.closing_kernel = morph_config.get("closing_kernel", 5)
        self.dilation_iterations = morph_config.get("dilation_iterations", 1)
        
        # 连通域参数
        cc_config = mining_config.get("connected_components", {})
        self.min_area = cc_config.get("min_area", 50)
        self.max_area = cc_config.get("max_area", 100000)
        self.min_confidence = cc_config.get("min_confidence", 0.3)
    
    def detect(
        self,
        heatmap: np.ndarray,
        image: Optional[np.ndarray] = None
    ) -> Tuple[List[Dict], np.ndarray]:
        """从热图中检测缺陷
        
        Args:
            heatmap: 异常热图
            image: 原始图像（可选，用于计算置信度）
            
        Returns:
            (缺陷列表, 二值mask)
            缺陷字典包含: bbox [x, y, w, h], mask, score, area
        """
        # 1. 平滑热图
        heatmap_smooth = self._smooth_heatmap(heatmap)
        
        # 2. 归一化
        if self.normalize_heatmap:
            heatmap_smooth = self._normalize_heatmap(heatmap_smooth)
        
        # 3. 阈值化
        binary_mask = self._threshold_heatmap(heatmap_smooth)
        
        # 4. 形态学操作
        if self.apply_morphology:
            binary_mask = self._apply_morphological_operations(binary_mask)
        
        # 5. 连通域分析
        defects = self._extract_defects(binary_mask, heatmap_smooth)
        
        logger.info(f"检测到 {len(defects)} 个缺陷区域")
        
        return defects, binary_mask
    
    def _smooth_heatmap(self, heatmap: np.ndarray) -> np.ndarray:
        """平滑热图
        
        Args:
            heatmap: 输入热图
            
        Returns:
            平滑后的热图
        """
        # 确保核大小是奇数
        kernel_size = self.gaussian_kernel
        if kernel_size % 2 == 0:
            kernel_size += 1
        
        smoothed = cv2.GaussianBlur(
            heatmap.astype(np.float32),
            (kernel_size, kernel_size),
            self.gaussian_sigma
        )
        
        return smoothed
    
    def _normalize_heatmap(self, heatmap: np.ndarray) -> np.ndarray:
        """归一化热图到 [0, 1]
        
        Args:
            heatmap: 输入热图
            
        Returns:
            归一化后的热图
        """
        hmin = heatmap.min()
        hmax = heatmap.max()
        
        if hmax > hmin:
            normalized = (heatmap - hmin) / (hmax - hmin)
        else:
            normalized = np.zeros_like(heatmap)
        
        return normalized
    
    def _threshold_heatmap(self, heatmap: np.ndarray) -> np.ndarray:
        """阈值化热图
        
        Args:
            heatmap: 输入热图
            
        Returns:
            二值mask
        """
        # 转换到 uint8
        if heatmap.dtype != np.uint8:
            heatmap_uint8 = (heatmap * 255).astype(np.uint8)
        else:
            heatmap_uint8 = heatmap
        
        if self.threshold_method == "otsu":
            # Otsu 自动阈值
            _, binary = cv2.threshold(
                heatmap_uint8, 0, 255, 
                cv2.THRESH_BINARY + cv2.THRESH_OTSU
            )
        
        elif self.threshold_method == "adaptive":
            # 自适应阈值
            binary = cv2.adaptiveThreshold(
                heatmap_uint8, 255,
                cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                cv2.THRESH_BINARY,
                11, 2
            )
        
        elif self.threshold_method == "percentile":
            # 百分位数阈值
            threshold = np.percentile(heatmap, self.percentile)
            binary = (heatmap > threshold).astype(np.uint8) * 255
        
        elif self.threshold_method == "fixed":
            # 固定阈值
            if heatmap.max() <= 1.0:
                threshold = self.fixed_threshold
            else:
                threshold = self.fixed_threshold * 255
            binary = (heatmap > threshold).astype(np.uint8) * 255
        
        else:
            raise ValueError(f"不支持的阈值方法: {self.threshold_method}")
        
        return binary
    
    def _apply_morphological_operations(self, binary: np.ndarray) -> np.ndarray:
        """应用形态学操作
        
        Args:
            binary: 二值图像
            
        Returns:
            处理后的二值图像
        """
        # 开运算（去除小噪点）
        if self.opening_kernel > 0:
            kernel_open = cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE, 
                (self.opening_kernel, self.opening_kernel)
            )
            binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel_open)
        
        # 闭运算（填充小孔洞）
        if self.closing_kernel > 0:
            kernel_close = cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE, 
                (self.closing_kernel, self.closing_kernel)
            )
            binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel_close)
        
        # 膨胀（扩展缺陷区域）
        if self.dilation_iterations > 0:
            kernel_dilate = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
            binary = cv2.dilate(binary, kernel_dilate, iterations=self.dilation_iterations)
        
        return binary
    
    def _extract_defects(
        self,
        binary: np.ndarray,
        heatmap: np.ndarray
    ) -> List[Dict]:
        """从二值mask中提取缺陷区域
        
        Args:
            binary: 二值mask
            heatmap: 原始热图（用于计算置信度）
            
        Returns:
            缺陷列表
        """
        # 连通域分析
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
            binary, connectivity=8
        )
        
        defects = []
        
        # 遍历每个连通域（跳过背景 label 0）
        for i in range(1, num_labels):
            # 获取区域信息
            x = stats[i, cv2.CC_STAT_LEFT]
            y = stats[i, cv2.CC_STAT_TOP]
            w = stats[i, cv2.CC_STAT_WIDTH]
            h = stats[i, cv2.CC_STAT_HEIGHT]
            area = stats[i, cv2.CC_STAT_AREA]
            
            # 过滤面积
            if area < self.min_area or area > self.max_area:
                continue
            
            # 提取该区域的 mask
            mask = (labels == i).astype(np.uint8) * 255
            
            # 计算置信度（该区域热图的平均值）
            region_heatmap = heatmap[labels == i]
            confidence = float(np.mean(region_heatmap))
            
            # 过滤置信度
            if confidence < self.min_confidence:
                continue
            
            # 创建缺陷字典
            defect = {
                "bbox": [int(x), int(y), int(w), int(h)],
                "mask": mask,
                "score": confidence,
                "area": int(area),
                "centroid": [float(centroids[i][0]), float(centroids[i][1])]
            }
            
            defects.append(defect)
        
        return defects
    
    def detect_batch(
        self,
        heatmaps: List[np.ndarray],
        images: Optional[List[np.ndarray]] = None
    ) -> List[Tuple[List[Dict], np.ndarray]]:
        """批量检测
        
        Args:
            heatmaps: 热图列表
            images: 原始图像列表（可选）
            
        Returns:
            检测结果列表 [(缺陷列表, 二值mask), ...]
        """
        results = []
        
        for i, heatmap in enumerate(heatmaps):
            img = images[i] if images else None
            defects, mask = self.detect(heatmap, img)
            results.append((defects, mask))
            
            if (i + 1) % 10 == 0:
                logger.info(f"已处理 {i+1}/{len(heatmaps)} 张热图")
        
        return results

