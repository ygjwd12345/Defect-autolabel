"""图像对齐模块 - 支持多种对齐算法"""

import cv2
import numpy as np
from typing import List, Tuple, Optional
import logging

logger = logging.getLogger(__name__)


class ImageAligner:
    """图像对齐器 - 将批次内的所有图像对齐到参考图像
    
    支持的对齐方法:
    - ORB: 基于 ORB 特征点匹配
    - SIFT: 基于 SIFT 特征点匹配
    - ECC: 增强相关系数最大化
    - Template: 模板匹配
    """
    
    def __init__(
        self,
        method: str = "orb",
        max_features: int = 500,
        match_threshold: float = 0.7,
        ransac_threshold: float = 5.0,
        ecc_iterations: int = 100,
        ecc_eps: float = 1e-6,
        motion_type: str = "euclidean"
    ):
        """初始化对齐器
        
        Args:
            method: 对齐方法 ("orb", "sift", "ecc", "template", "none")
            max_features: 特征点最大数量
            match_threshold: 特征匹配阈值
            ransac_threshold: RANSAC 阈值
            ecc_iterations: ECC 最大迭代次数
            ecc_eps: ECC 收敛阈值
            motion_type: 运动模型 ("euclidean", "affine", "homography")
        """
        self.method = method.lower()
        self.max_features = max_features
        self.match_threshold = match_threshold
        self.ransac_threshold = ransac_threshold
        self.ecc_iterations = ecc_iterations
        self.ecc_eps = ecc_eps
        self.motion_type = motion_type
        
        # 初始化特征检测器
        if self.method == "orb":
            self.detector = cv2.ORB_create(nfeatures=max_features)
        elif self.method == "sift":
            self.detector = cv2.SIFT_create(nfeatures=max_features)
    
    def align_images(
        self,
        images: List[np.ndarray],
        reference_index: Optional[int] = 0
    ) -> Tuple[List[np.ndarray], np.ndarray]:
        """对齐图像列表到参考图像
        
        Args:
            images: 输入图像列表
            reference_index: 参考图像索引，None 表示使用中值图像
            
        Returns:
            (对齐后的图像列表, 参考图像)
        """
        if self.method == "none":
            logger.info("跳过图像对齐")
            return images, images[0] if images else None
        
        if not images:
            return [], None
        
        # 确定参考图像
        if reference_index is None:
            reference = self._compute_median_image(images)
            logger.info("使用中值图像作为参考")
        else:
            reference = images[reference_index]
            logger.info(f"使用第 {reference_index} 张图像作为参考")
        
        # 对齐所有图像
        aligned_images = []
        for i, img in enumerate(images):
            if i == reference_index and reference_index is not None:
                # 参考图像不需要对齐
                aligned_images.append(img)
            else:
                try:
                    aligned = self._align_single_image(img, reference)
                    aligned_images.append(aligned)
                except Exception as e:
                    logger.warning(f"对齐第 {i} 张图像失败: {e}，使用原图")
                    aligned_images.append(img)
        
        logger.info(f"完成 {len(aligned_images)} 张图像的对齐")
        return aligned_images, reference
    
    def _align_single_image(
        self,
        image: np.ndarray,
        reference: np.ndarray
    ) -> np.ndarray:
        """对齐单张图像到参考图像
        
        Args:
            image: 待对齐的图像
            reference: 参考图像
            
        Returns:
            对齐后的图像
        """
        if self.method in ["orb", "sift"]:
            return self._align_with_features(image, reference)
        elif self.method == "ecc":
            return self._align_with_ecc(image, reference)
        elif self.method == "template":
            return self._align_with_template(image, reference)
        else:
            raise ValueError(f"不支持的对齐方法: {self.method}")
    
    def _align_with_features(
        self,
        image: np.ndarray,
        reference: np.ndarray
    ) -> np.ndarray:
        """使用特征点匹配对齐图像
        
        Args:
            image: 待对齐的图像
            reference: 参考图像
            
        Returns:
            对齐后的图像
        """
        # 确保图像是 uint8 类型（SIFT/ORB 要求）
        if reference.dtype != np.uint8:
            ref_uint8 = (reference * 255).astype(np.uint8) if reference.max() <= 1.0 else reference.astype(np.uint8)
        else:
            ref_uint8 = reference
        
        if image.dtype != np.uint8:
            img_uint8 = (image * 255).astype(np.uint8) if image.max() <= 1.0 else image.astype(np.uint8)
        else:
            img_uint8 = image
        
        # 检测特征点和描述符
        kp1, des1 = self.detector.detectAndCompute(ref_uint8, None)
        kp2, des2 = self.detector.detectAndCompute(img_uint8, None)
        
        if des1 is None or des2 is None or len(kp1) < 4 or len(kp2) < 4:
            logger.warning("特征点不足，无法对齐")
            return image
        
        # 特征匹配
        if self.method == "orb":
            matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
        else:  # SIFT
            matcher = cv2.BFMatcher(cv2.NORM_L2, crossCheck=False)
        
        matches = matcher.knnMatch(des1, des2, k=2)
        
        # Lowe's ratio test
        good_matches = []
        for match_pair in matches:
            if len(match_pair) == 2:
                m, n = match_pair
                if m.distance < self.match_threshold * n.distance:
                    good_matches.append(m)
        
        if len(good_matches) < 4:
            logger.warning(f"有效匹配点不足 ({len(good_matches)} < 4)，无法对齐")
            return image
        
        # 提取匹配点坐标
        src_pts = np.float32([kp1[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
        dst_pts = np.float32([kp2[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)
        
        # 计算变换矩阵
        if self.motion_type == "homography":
            M, mask = cv2.findHomography(dst_pts, src_pts, cv2.RANSAC, self.ransac_threshold)
        else:  # euclidean 或 affine
            M, mask = cv2.estimateAffinePartial2D(
                dst_pts, src_pts, 
                method=cv2.RANSAC, 
                ransacReprojThreshold=self.ransac_threshold
            )
        
        if M is None:
            logger.warning("无法计算变换矩阵")
            return image
        
        # 应用变换（使用原始图像，而非 uint8 版本）
        h, w = reference.shape[:2]
        if self.motion_type == "homography":
            aligned = cv2.warpPerspective(image, M, (w, h))
        else:
            aligned = cv2.warpAffine(image, M, (w, h))
        
        return aligned
    
    def _align_with_ecc(
        self,
        image: np.ndarray,
        reference: np.ndarray
    ) -> np.ndarray:
        """使用 ECC 算法对齐图像
        
        Args:
            image: 待对齐的图像
            reference: 参考图像
            
        Returns:
            对齐后的图像
        """
        # 确保图像是灰度图
        if len(reference.shape) == 3:
            ref_gray = cv2.cvtColor(reference, cv2.COLOR_BGR2GRAY)
        else:
            ref_gray = reference.copy()
        
        if len(image.shape) == 3:
            img_gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            img_gray = image.copy()
        
        # 确保类型为 float32，并且值在正确范围
        if ref_gray.dtype != np.float32:
            ref_gray = ref_gray.astype(np.float32)
            if ref_gray.max() <= 1.0:
                ref_gray = ref_gray * 255.0
        
        if img_gray.dtype != np.float32:
            img_gray = img_gray.astype(np.float32)
            if img_gray.max() <= 1.0:
                img_gray = img_gray * 255.0
        
        # 初始化变换矩阵
        if self.motion_type == "euclidean":
            warp_mode = cv2.MOTION_EUCLIDEAN
            warp_matrix = np.eye(2, 3, dtype=np.float32)
        elif self.motion_type == "affine":
            warp_mode = cv2.MOTION_AFFINE
            warp_matrix = np.eye(2, 3, dtype=np.float32)
        else:  # homography
            warp_mode = cv2.MOTION_HOMOGRAPHY
            warp_matrix = np.eye(3, 3, dtype=np.float32)
        
        # 定义终止准则
        criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 
                   self.ecc_iterations, self.ecc_eps)
        
        try:
            # 运行 ECC 算法
            _, warp_matrix = cv2.findTransformECC(
                ref_gray, img_gray, warp_matrix, warp_mode, criteria
            )
            
            # 应用变换
            h, w = reference.shape[:2]
            if warp_mode == cv2.MOTION_HOMOGRAPHY:
                aligned = cv2.warpPerspective(image, warp_matrix, (w, h))
            else:
                aligned = cv2.warpAffine(image, warp_matrix, (w, h))
            
            return aligned
        
        except Exception as e:
            logger.warning(f"ECC 对齐失败: {e}")
            return image
    
    def _align_with_template(
        self,
        image: np.ndarray,
        reference: np.ndarray
    ) -> np.ndarray:
        """使用模板匹配对齐图像（简单的平移对齐）
        
        Args:
            image: 待对齐的图像
            reference: 参考图像
            
        Returns:
            对齐后的图像
        """
        # 确保图像是灰度图
        if len(reference.shape) == 3:
            ref_gray = cv2.cvtColor(reference, cv2.COLOR_BGR2GRAY)
        else:
            ref_gray = reference
        
        if len(image.shape) == 3:
            img_gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            img_gray = image
        
        # 模板匹配
        result = cv2.matchTemplate(img_gray, ref_gray, cv2.TM_CCOEFF_NORMED)
        _, _, _, max_loc = cv2.minMaxLoc(result)
        
        # 计算偏移量
        dx = max_loc[0]
        dy = max_loc[1]
        
        # 创建平移矩阵
        M = np.float32([[1, 0, -dx], [0, 1, -dy]])
        
        # 应用变换
        h, w = reference.shape[:2]
        aligned = cv2.warpAffine(image, M, (w, h))
        
        return aligned
    
    def _compute_median_image(self, images: List[np.ndarray]) -> np.ndarray:
        """计算中值图像
        
        Args:
            images: 图像列表
            
        Returns:
            中值图像
        """
        if not images:
            raise ValueError("图像列表为空")
        
        # 将图像堆叠成 3D 数组
        stack = np.stack(images, axis=0)
        
        # 计算中值
        median_img = np.median(stack, axis=0).astype(images[0].dtype)
        
        return median_img

