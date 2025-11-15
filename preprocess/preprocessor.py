"""图像预处理器 - 整合预处理和对齐流程"""

import cv2
import numpy as np
from typing import List, Tuple, Optional, Dict
import logging
from .aligner import ImageAligner

logger = logging.getLogger(__name__)


class ImagePreprocessor:
    """图像预处理器 - 整合完整的预处理流程
    
    处理流程:
    1. 基本归一化
    2. CLAHE 增强（可选）
    3. 图像对齐
    """
    
    def __init__(self, config: Dict):
        """初始化预处理器
        
        Args:
            config: 配置字典，包含预处理和对齐参数
        """
        self.config = config
        
        # 预处理参数
        self.target_size = config.get("preprocessing", {}).get("target_size")
        self.convert_to_gray = config.get("preprocessing", {}).get("convert_to_gray", True)
        self.normalization = config.get("preprocessing", {}).get("normalization", "minmax")
        self.apply_clahe = config.get("preprocessing", {}).get("apply_clahe", True)
        self.clahe_clip_limit = config.get("preprocessing", {}).get("clahe_clip_limit", 2.0)
        self.clahe_tile_size = config.get("preprocessing", {}).get("clahe_tile_size", 8)
        
        # 对齐参数
        alignment_config = config.get("alignment", {})
        self.alignment_method = alignment_config.get("method", "orb")
        
        # 初始化对齐器
        if self.alignment_method != "none":
            feature_config = alignment_config.get("feature_detector", {})
            ecc_config = alignment_config.get("ecc", {})
            
            self.aligner = ImageAligner(
                method=self.alignment_method,
                max_features=feature_config.get("max_features", 500),
                match_threshold=feature_config.get("match_threshold", 0.7),
                ransac_threshold=feature_config.get("ransac_threshold", 5.0),
                ecc_iterations=ecc_config.get("iterations", 100),
                ecc_eps=ecc_config.get("eps", 1e-6),
                motion_type=ecc_config.get("motion_type", "euclidean")
            )
        else:
            self.aligner = None
        
        self.use_first_as_reference = alignment_config.get("use_first_as_reference", True)
    
    def process(
        self,
        images: List[np.ndarray]
    ) -> Tuple[List[np.ndarray], np.ndarray, Dict]:
        """执行完整的预处理流程
        
        Args:
            images: 输入图像列表
            
        Returns:
            (预处理后的图像列表, 参考图像, 处理信息字典)
        """
        if not images:
            return [], None, {}
        
        logger.info(f"开始预处理 {len(images)} 张图像...")
        
        # 1. 基本归一化
        logger.info("步骤 1/3: 图像归一化")
        normalized = self._normalize_images(images)
        
        # 2. CLAHE 增强（可选）
        if self.apply_clahe:
            logger.info("步骤 2/3: CLAHE 增强")
            normalized = self._apply_clahe_enhancement(normalized)
        else:
            logger.info("步骤 2/3: 跳过 CLAHE 增强")
        
        # 3. 图像对齐
        logger.info("步骤 3/3: 图像对齐")
        if self.aligner:
            reference_idx = 0 if self.use_first_as_reference else None
            aligned, reference = self.aligner.align_images(normalized, reference_idx)
        else:
            aligned = normalized
            reference = normalized[0] if normalized else None
            logger.info("跳过图像对齐")
        
        # 收集处理信息
        info = {
            "num_images": len(aligned),
            "normalization_method": self.normalization,
            "clahe_applied": self.apply_clahe,
            "alignment_method": self.alignment_method,
            "image_shape": aligned[0].shape if aligned else None
        }
        
        logger.info("预处理完成")
        return aligned, reference, info
    
    def _normalize_images(self, images: List[np.ndarray]) -> List[np.ndarray]:
        """归一化图像列表
        
        Args:
            images: 输入图像列表
            
        Returns:
            归一化后的图像列表
        """
        normalized = []
        
        for img in images:
            # 确保图像是浮点类型
            if img.dtype == np.uint8:
                img = img.astype(np.float32)
            
            if self.normalization == "minmax":
                # Min-Max 归一化到 [0, 1]
                img_min = img.min()
                img_max = img.max()
                if img_max > img_min:
                    img_norm = (img - img_min) / (img_max - img_min)
                else:
                    img_norm = np.zeros_like(img)
            
            elif self.normalization == "zscore":
                # Z-score 标准化
                img_mean = img.mean()
                img_std = img.std()
                if img_std > 0:
                    img_norm = (img - img_mean) / img_std
                else:
                    img_norm = img - img_mean
            
            else:
                raise ValueError(f"不支持的归一化方法: {self.normalization}")
            
            normalized.append(img_norm)
        
        return normalized
    
    def _apply_clahe_enhancement(
        self,
        images: List[np.ndarray]
    ) -> List[np.ndarray]:
        """应用 CLAHE 增强
        
        Args:
            images: 输入图像列表
            
        Returns:
            增强后的图像列表
        """
        # 创建 CLAHE 对象
        clahe = cv2.createCLAHE(
            clipLimit=self.clahe_clip_limit,
            tileGridSize=(self.clahe_tile_size, self.clahe_tile_size)
        )
        
        enhanced = []
        for img in images:
            # 转换到 uint8
            if img.dtype != np.uint8:
                img_uint8 = (img * 255).astype(np.uint8)
            else:
                img_uint8 = img
            
            # 应用 CLAHE
            if len(img_uint8.shape) == 2:
                # 灰度图
                img_enhanced = clahe.apply(img_uint8)
            else:
                # 彩色图，转换到 LAB 空间处理 L 通道
                lab = cv2.cvtColor(img_uint8, cv2.COLOR_BGR2LAB)
                lab[:, :, 0] = clahe.apply(lab[:, :, 0])
                img_enhanced = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
            
            # 转换回浮点类型并归一化
            img_enhanced = img_enhanced.astype(np.float32) / 255.0
            enhanced.append(img_enhanced)
        
        return enhanced

