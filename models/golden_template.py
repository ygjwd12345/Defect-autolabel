"""Golden Template 模型 - 基于模板匹配的正常模式估计"""

import cv2
import numpy as np
from typing import List, Optional, Tuple
import logging

logger = logging.getLogger(__name__)


class GoldenTemplateModel:
    """Golden Template 模型
    
    通过计算正常图像的均值或中值来构建"黄金模板"，
    然后计算每张图像与模板的差异来检测异常。
    
    优点：
    - 简单直观
    - 计算效率高
    - 对PCB等高度一致的场景效果好
    """
    
    def __init__(
        self,
        aggregation: str = "median",
        smooth_template: bool = True,
        gaussian_kernel: int = 5,
        gaussian_sigma: float = 1.0
    ):
        """初始化 Golden Template 模型
        
        Args:
            aggregation: 聚合方法，"mean" 或 "median"
            smooth_template: 是否对模板进行平滑
            gaussian_kernel: 高斯核大小（奇数）
            gaussian_sigma: 高斯核标准差
        """
        self.aggregation = aggregation
        self.smooth_template = smooth_template
        self.gaussian_kernel = gaussian_kernel
        self.gaussian_sigma = gaussian_sigma
        
        self.template: Optional[np.ndarray] = None
    
    def fit(self, images: List[np.ndarray]) -> np.ndarray:
        """从正常图像集构建黄金模板
        
        Args:
            images: 正常图像列表（已对齐）
            
        Returns:
            黄金模板
        """
        if not images:
            raise ValueError("图像列表为空")
        
        logger.info(f"使用 {len(images)} 张图像构建黄金模板（聚合方法: {self.aggregation}）")
        
        # 将图像堆叠成 3D 数组
        stack = np.stack(images, axis=0)
        
        # 聚合
        if self.aggregation == "mean":
            self.template = np.mean(stack, axis=0)
        elif self.aggregation == "median":
            self.template = np.median(stack, axis=0)
        else:
            raise ValueError(f"不支持的聚合方法: {self.aggregation}")
        
        # 确保模板类型与输入一致
        self.template = self.template.astype(images[0].dtype)
        
        # 平滑模板（减少噪声影响）
        if self.smooth_template:
            self.template = cv2.GaussianBlur(
                self.template,
                (self.gaussian_kernel, self.gaussian_kernel),
                self.gaussian_sigma
            )
        
        logger.info(f"黄金模板构建完成，形状: {self.template.shape}")
        return self.template
    
    def compute_difference(
        self,
        image: np.ndarray,
        metric: str = "mse"
    ) -> np.ndarray:
        """计算图像与模板的差异图
        
        Args:
            image: 输入图像
            metric: 差异度量方法 ("mse", "mae", "ssim")
            
        Returns:
            差异图（热图）
        """
        if self.template is None:
            raise ValueError("模板未初始化，请先调用 fit() 方法")
        
        if metric == "mse":
            # 均方误差
            diff = np.square(image - self.template)
        
        elif metric == "mae":
            # 平均绝对误差
            diff = np.abs(image - self.template)
        
        elif metric == "ssim":
            # 结构相似性（转换为差异）
            from skimage.metrics import structural_similarity as ssim
            
            # 确保图像是 float32 类型
            img_float = image.astype(np.float32)
            template_float = self.template.astype(np.float32)
            
            # 计算局部 SSIM
            ssim_map = ssim(
                template_float, 
                img_float, 
                full=True,
                data_range=img_float.max() - img_float.min()
            )[1]
            
            # 转换为差异（1 - SSIM）
            diff = 1.0 - ssim_map
        
        else:
            raise ValueError(f"不支持的差异度量方法: {metric}")
        
        return diff
    
    def compute_difference_batch(
        self,
        images: List[np.ndarray],
        metric: str = "mse"
    ) -> List[np.ndarray]:
        """批量计算图像与模板的差异图
        
        Args:
            images: 图像列表
            metric: 差异度量方法
            
        Returns:
            差异图列表
        """
        return [self.compute_difference(img, metric) for img in images]
    
    def get_template(self) -> Optional[np.ndarray]:
        """获取黄金模板
        
        Returns:
            黄金模板，如果未初始化则返回 None
        """
        return self.template
    
    def save_template(self, path: str) -> None:
        """保存模板到文件
        
        Args:
            path: 保存路径
        """
        if self.template is None:
            raise ValueError("模板未初始化")
        
        # 转换到 uint8 保存
        if self.template.dtype != np.uint8:
            template_uint8 = (self.template * 255).astype(np.uint8)
        else:
            template_uint8 = self.template
        
        cv2.imwrite(path, template_uint8)
        logger.info(f"模板已保存到: {path}")
    
    def load_template(self, path: str) -> None:
        """从文件加载模板
        
        Args:
            path: 模板文件路径
        """
        self.template = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if self.template is None:
            raise ValueError(f"无法加载模板: {path}")
        
        # 归一化到 [0, 1]
        self.template = self.template.astype(np.float32) / 255.0
        logger.info(f"模板已从 {path} 加载")

