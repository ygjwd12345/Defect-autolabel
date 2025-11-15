"""改进的图像对齐模块 - 解决"向谁对齐"的问题"""

import cv2
import numpy as np
from typing import List, Tuple, Optional
import logging

logger = logging.getLogger(__name__)


class ImprovedImageAligner:
    """改进的图像对齐器 - 自动选择最佳参考图像
    
    改进点：
    1. 不再固定使用第一张图像作为参考
    2. 支持自动选择最"中心"的图像
    3. 支持两阶段对齐（粗对齐 + 精对齐）
    """
    
    def __init__(
        self,
        method: str = "orb",
        reference_selection: str = "median",  # 新增：参考图像选择策略
        two_stage_alignment: bool = True,      # 新增：是否使用两阶段对齐
        **kwargs
    ):
        """初始化改进的对齐器
        
        Args:
            method: 对齐方法
            reference_selection: 参考图像选择策略
                - "first": 使用第一张图像（原方案）
                - "median": 使用中值图像（推荐）
                - "best": 自动选择最佳图像
                - "manual": 手动指定索引
            two_stage_alignment: 是否使用两阶段对齐
            **kwargs: 其他对齐参数
        """
        self.method = method.lower()
        self.reference_selection = reference_selection
        self.two_stage_alignment = two_stage_alignment
        
        # 初始化特征检测器
        if self.method == "orb":
            self.detector = cv2.ORB_create(nfeatures=kwargs.get('max_features', 500))
        elif self.method == "sift":
            self.detector = cv2.SIFT_create(nfeatures=kwargs.get('max_features', 500))
    
    def align_images(
        self,
        images: List[np.ndarray],
        manual_reference_index: Optional[int] = None
    ) -> Tuple[List[np.ndarray], np.ndarray, dict]:
        """对齐图像列表（改进版）
        
        Args:
            images: 输入图像列表
            manual_reference_index: 手动指定的参考图像索引（仅当 reference_selection="manual"）
            
        Returns:
            (对齐后的图像列表, 参考图像, 对齐信息)
        """
        if not images or len(images) < 2:
            logger.warning("图像数量不足，跳过对齐")
            return images, images[0] if images else None, {}
        
        logger.info(f"开始改进的对齐流程（策略: {self.reference_selection}）")
        
        # 步骤 1: 选择参考图像
        reference, reference_index = self._select_reference(
            images, manual_reference_index
        )
        
        logger.info(f"选择的参考图像索引: {reference_index}")
        
        # 步骤 2: 对齐所有图像
        if self.two_stage_alignment and self.reference_selection == "median":
            # 两阶段对齐：粗对齐 → 中值图像 → 精对齐
            aligned_images = self._two_stage_alignment(images, reference_index)
        else:
            # 单阶段对齐：直接对齐到参考图像
            aligned_images = self._single_stage_alignment(images, reference, reference_index)
        
        # 步骤 3: 评估对齐质量
        quality_metrics = self._evaluate_alignment_quality(aligned_images)
        
        alignment_info = {
            "reference_selection": self.reference_selection,
            "reference_index": reference_index,
            "two_stage": self.two_stage_alignment,
            "quality_metrics": quality_metrics
        }
        
        logger.info(f"对齐完成，平均质量: {quality_metrics.get('avg_quality', 0):.4f}")
        
        return aligned_images, reference, alignment_info
    
    def _select_reference(
        self,
        images: List[np.ndarray],
        manual_index: Optional[int] = None
    ) -> Tuple[np.ndarray, int]:
        """选择参考图像
        
        Args:
            images: 图像列表
            manual_index: 手动指定的索引
            
        Returns:
            (参考图像, 索引)
        """
        if self.reference_selection == "first":
            # 方案 1: 使用第一张图像（原方案）
            logger.info("策略: 使用第一张图像作为参考")
            return images[0], 0
        
        elif self.reference_selection == "manual" and manual_index is not None:
            # 方案 2: 手动指定
            logger.info(f"策略: 使用手动指定的图像 {manual_index}")
            return images[manual_index], manual_index
        
        elif self.reference_selection == "median":
            # 方案 3: 使用中值图像（推荐）
            logger.info("策略: 计算中值图像作为参考")
            median_image = self._compute_median_image(images)
            return median_image, -1  # -1 表示是计算出来的
        
        elif self.reference_selection == "best":
            # 方案 4: 自动选择最佳图像
            logger.info("策略: 自动选择最中心的图像")
            best_index = self._find_best_reference(images)
            return images[best_index], best_index
        
        else:
            # 默认使用第一张
            logger.warning(f"未知策略 {self.reference_selection}，使用第一张图像")
            return images[0], 0
    
    def _find_best_reference(self, images: List[np.ndarray]) -> int:
        """自动找到最佳的参考图像
        
        策略：选择与其他所有图像总差异最小的图像（最"中心"的图像）
        
        Args:
            images: 图像列表
            
        Returns:
            最佳参考图像的索引
        """
        n = len(images)
        total_distances = np.zeros(n)
        
        # 计算每张图像与其他所有图像的总差异
        for i in range(n):
            for j in range(n):
                if i != j:
                    # 计算图像差异（简单的 MSE）
                    diff = np.mean((images[i].astype(np.float32) - images[j].astype(np.float32))**2)
                    total_distances[i] += diff
        
        # 选择总差异最小的图像
        best_index = int(np.argmin(total_distances))
        
        logger.info(f"自动选择第 {best_index} 张图像作为参考（总差异最小）")
        return best_index
    
    def _compute_median_image(self, images: List[np.ndarray]) -> np.ndarray:
        """计算中值图像
        
        Args:
            images: 图像列表
            
        Returns:
            中值图像
        """
        stack = np.stack(images, axis=0)
        median_img = np.median(stack, axis=0).astype(images[0].dtype)
        return median_img
    
    def _two_stage_alignment(
        self,
        images: List[np.ndarray],
        reference_index: int
    ) -> List[np.ndarray]:
        """两阶段对齐
        
        阶段 1: 粗对齐 - 所有图像对齐到第一张（快速）
        阶段 2: 精对齐 - 计算中值图像，所有图像对齐到中值图像
        
        Args:
            images: 图像列表
            reference_index: 初始参考索引
            
        Returns:
            对齐后的图像列表
        """
        logger.info("阶段 1/2: 粗对齐到第一张图像...")
        
        # 阶段 1: 粗对齐
        first_reference = images[0]
        coarse_aligned = []
        
        for i, img in enumerate(images):
            if i == 0:
                coarse_aligned.append(img)
            else:
                try:
                    aligned = self._align_single_image(img, first_reference)
                    coarse_aligned.append(aligned)
                except Exception as e:
                    logger.warning(f"粗对齐第 {i} 张图像失败: {e}")
                    coarse_aligned.append(img)
        
        # 计算中值图像
        logger.info("阶段 1.5/2: 计算中值图像...")
        median_reference = self._compute_median_image(coarse_aligned)
        
        # 阶段 2: 精对齐到中值图像
        logger.info("阶段 2/2: 精对齐到中值图像...")
        fine_aligned = []
        
        for i, img in enumerate(coarse_aligned):
            try:
                aligned = self._align_single_image(img, median_reference)
                fine_aligned.append(aligned)
            except Exception as e:
                logger.warning(f"精对齐第 {i} 张图像失败: {e}")
                fine_aligned.append(img)
        
        return fine_aligned
    
    def _single_stage_alignment(
        self,
        images: List[np.ndarray],
        reference: np.ndarray,
        reference_index: int
    ) -> List[np.ndarray]:
        """单阶段对齐
        
        Args:
            images: 图像列表
            reference: 参考图像
            reference_index: 参考图像索引
            
        Returns:
            对齐后的图像列表
        """
        aligned_images = []
        
        for i, img in enumerate(images):
            if i == reference_index and reference_index >= 0:
                # 参考图像本身不需要对齐
                aligned_images.append(img)
            else:
                try:
                    aligned = self._align_single_image(img, reference)
                    aligned_images.append(aligned)
                except Exception as e:
                    logger.warning(f"对齐第 {i} 张图像失败: {e}")
                    aligned_images.append(img)
        
        return aligned_images
    
    def _align_single_image(
        self,
        image: np.ndarray,
        reference: np.ndarray
    ) -> np.ndarray:
        """对齐单张图像（与原版相同，这里简化）
        
        Args:
            image: 待对齐图像
            reference: 参考图像
            
        Returns:
            对齐后的图像
        """
        # 这里使用简化版本，实际应该调用完整的对齐算法
        # 具体实现参考原 aligner.py 的 _align_single_image 方法
        
        if self.method in ["orb", "sift"]:
            return self._align_with_features(image, reference)
        elif self.method == "ecc":
            return self._align_with_ecc(image, reference)
        else:
            return image
    
    def _align_with_features(self, image: np.ndarray, reference: np.ndarray) -> np.ndarray:
        """特征点对齐（简化版，实际使用原代码）"""
        # 实际实现请参考 preprocess/aligner.py 的 _align_with_features
        return image
    
    def _align_with_ecc(self, image: np.ndarray, reference: np.ndarray) -> np.ndarray:
        """ECC 对齐（简化版，实际使用原代码）"""
        # 实际实现请参考 preprocess/aligner.py 的 _align_with_ecc
        return image
    
    def _evaluate_alignment_quality(
        self,
        aligned_images: List[np.ndarray]
    ) -> dict:
        """评估对齐质量
        
        Args:
            aligned_images: 对齐后的图像列表
            
        Returns:
            质量指标字典
        """
        if len(aligned_images) < 2:
            return {}
        
        # 计算图像间的平均差异
        total_diff = 0
        count = 0
        
        for i in range(len(aligned_images)):
            for j in range(i + 1, len(aligned_images)):
                diff = np.mean((aligned_images[i].astype(np.float32) - 
                               aligned_images[j].astype(np.float32))**2)
                total_diff += diff
                count += 1
        
        avg_diff = total_diff / count if count > 0 else 0
        
        return {
            "avg_quality": 1.0 / (1.0 + avg_diff),  # 转换为 0-1 的质量分数
            "avg_mse": avg_diff,
            "num_images": len(aligned_images)
        }

