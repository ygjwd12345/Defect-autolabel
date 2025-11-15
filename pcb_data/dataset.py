"""PCB 数据集类 - 单个批次的图像数据管理"""

import cv2
import numpy as np
from pathlib import Path
from typing import List, Tuple, Optional, Dict
import logging

logger = logging.getLogger(__name__)


class PCBDataset:
    """PCB 数据集类 - 管理单个批次的图像数据
    
    负责：
    1. 加载图像数据
    2. 基本预处理（归一化、灰度转换等）
    3. 提供统一的数据访问接口
    """
    
    def __init__(
        self,
        image_paths: List[Path],
        convert_to_gray: bool = True,
        target_size: Optional[Tuple[int, int]] = None
    ):
        """初始化数据集
        
        Args:
            image_paths: 图像路径列表
            convert_to_gray: 是否转换为灰度图
            target_size: 目标图像尺寸 (height, width)，None 表示保持原尺寸
        """
        self.image_paths = image_paths
        self.convert_to_gray = convert_to_gray
        self.target_size = target_size
        
        self.images: List[np.ndarray] = []
        self.image_names: List[str] = []
        self.original_shapes: List[Tuple[int, int]] = []
        
        self._load_images()
    
    def _load_images(self) -> None:
        """加载所有图像到内存"""
        logger.info(f"开始加载 {len(self.image_paths)} 张图像...")
        
        for img_path in self.image_paths:
            try:
                # 读取图像
                if self.convert_to_gray:
                    img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
                else:
                    img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
                
                if img is None:
                    logger.warning(f"无法读取图像: {img_path}")
                    continue
                
                # 保存原始尺寸
                self.original_shapes.append(img.shape[:2])
                
                # 调整尺寸
                if self.target_size is not None:
                    img = cv2.resize(img, (self.target_size[1], self.target_size[0]))
                
                self.images.append(img)
                self.image_names.append(img_path.name)
                
            except Exception as e:
                logger.error(f"加载图像 {img_path} 时出错: {e}")
        
        logger.info(f"成功加载 {len(self.images)} 张图像")
    
    def get_image(self, index: int) -> np.ndarray:
        """获取指定索引的图像
        
        Args:
            index: 图像索引
            
        Returns:
            图像数组
        """
        return self.images[index]
    
    def get_all_images(self) -> List[np.ndarray]:
        """获取所有图像
        
        Returns:
            图像列表
        """
        return self.images
    
    def get_image_name(self, index: int) -> str:
        """获取指定索引的图像文件名
        
        Args:
            index: 图像索引
            
        Returns:
            图像文件名
        """
        return self.image_names[index]
    
    def get_all_image_names(self) -> List[str]:
        """获取所有图像文件名
        
        Returns:
            文件名列表
        """
        return self.image_names
    
    def normalize_images(
        self, 
        method: str = "minmax"
    ) -> List[np.ndarray]:
        """归一化所有图像
        
        Args:
            method: 归一化方法，"minmax" 或 "zscore"
            
        Returns:
            归一化后的图像列表
        """
        normalized = []
        
        for img in self.images:
            if method == "minmax":
                # Min-Max 归一化到 [0, 1]
                img_norm = (img - img.min()) / (img.max() - img.min() + 1e-8)
            elif method == "zscore":
                # Z-score 标准化
                img_norm = (img - img.mean()) / (img.std() + 1e-8)
            else:
                raise ValueError(f"不支持的归一化方法: {method}")
            
            normalized.append(img_norm)
        
        return normalized
    
    def apply_clahe(
        self, 
        clip_limit: float = 2.0, 
        tile_size: int = 8
    ) -> List[np.ndarray]:
        """对所有图像应用 CLAHE（对比度受限的自适应直方图均衡化）
        
        Args:
            clip_limit: 对比度限制阈值
            tile_size: 网格大小
            
        Returns:
            增强后的图像列表
        """
        clahe = cv2.createCLAHE(
            clipLimit=clip_limit, 
            tileGridSize=(tile_size, tile_size)
        )
        
        enhanced = []
        for img in self.images:
            if img.dtype != np.uint8:
                # 转换到 uint8
                img_uint8 = (img * 255).astype(np.uint8)
            else:
                img_uint8 = img
            
            if len(img_uint8.shape) == 2:
                # 灰度图
                img_enhanced = clahe.apply(img_uint8)
            else:
                # 彩色图，转换到 LAB 空间处理 L 通道
                lab = cv2.cvtColor(img_uint8, cv2.COLOR_BGR2LAB)
                lab[:, :, 0] = clahe.apply(lab[:, :, 0])
                img_enhanced = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
            
            enhanced.append(img_enhanced)
        
        return enhanced
    
    def get_statistics(self) -> Dict:
        """获取数据集统计信息
        
        Returns:
            包含统计信息的字典
        """
        if not self.images:
            return {}
        
        shapes = [img.shape for img in self.images]
        
        return {
            "num_images": len(self.images),
            "image_shapes": shapes,
            "is_grayscale": len(self.images[0].shape) == 2,
            "dtype": str(self.images[0].dtype)
        }
    
    def __len__(self) -> int:
        """返回数据集大小"""
        return len(self.images)
    
    def __getitem__(self, index: int) -> Tuple[np.ndarray, str]:
        """通过索引访问数据
        
        Args:
            index: 索引
            
        Returns:
            (图像, 文件名) 元组
        """
        return self.images[index], self.image_names[index]

