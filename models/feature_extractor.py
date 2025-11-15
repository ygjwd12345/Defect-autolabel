"""特征提取器 - 基于深度学习的特征提取"""

import cv2
import numpy as np
from typing import List, Tuple, Optional
import logging

logger = logging.getLogger(__name__)


class FeatureExtractor:
    """特征提取器 - 使用预训练CNN提取图像特征
    
    支持的骨干网络:
    - ResNet50
    - EfficientNet
    - ViT (未来扩展)
    """
    
    def __init__(
        self,
        backbone: str = "resnet50",
        pretrained: bool = True,
        patch_size: int = 64,
        patch_stride: int = 32,
        feature_dim: int = 2048
    ):
        """初始化特征提取器
        
        Args:
            backbone: 骨干网络名称
            pretrained: 是否使用预训练权重
            patch_size: Patch 大小
            patch_stride: Patch 步长
            feature_dim: 特征维度
        """
        self.backbone = backbone.lower()
        self.pretrained = pretrained
        self.patch_size = patch_size
        self.patch_stride = patch_stride
        self.feature_dim = feature_dim
        
        self.model = None
        self._initialize_model()
    
    def _initialize_model(self) -> None:
        """初始化特征提取模型"""
        try:
            if self.backbone == "resnet50":
                self._init_resnet50()
            elif self.backbone == "efficientnet":
                self._init_efficientnet()
            else:
                logger.warning(f"不支持的骨干网络: {self.backbone}，将使用简单的特征提取")
                self.model = None
        except Exception as e:
            logger.warning(f"无法加载预训练模型: {e}，将使用传统特征提取")
            self.model = None
    
    def _init_resnet50(self) -> None:
        """初始化 ResNet50 模型"""
        try:
            import torch
            import torchvision.models as models
            
            # 加载预训练的 ResNet50
            resnet = models.resnet50(pretrained=self.pretrained)
            
            # 移除最后的全连接层，只保留特征提取部分
            self.model = torch.nn.Sequential(*list(resnet.children())[:-1])
            self.model.eval()
            
            logger.info("ResNet50 特征提取器初始化成功")
        except ImportError:
            logger.warning("PyTorch 未安装，无法使用 ResNet50")
            self.model = None
    
    def _init_efficientnet(self) -> None:
        """初始化 EfficientNet 模型"""
        try:
            import torch
            import torchvision.models as models
            
            # 加载预训练的 EfficientNet
            efficientnet = models.efficientnet_b0(pretrained=self.pretrained)
            
            # 移除分类头
            self.model = torch.nn.Sequential(*list(efficientnet.children())[:-1])
            self.model.eval()
            
            logger.info("EfficientNet 特征提取器初始化成功")
        except (ImportError, AttributeError):
            logger.warning("无法加载 EfficientNet")
            self.model = None
    
    def extract_patch_features(
        self,
        image: np.ndarray
    ) -> Tuple[np.ndarray, List[Tuple[int, int]]]:
        """从图像中提取 patch 特征
        
        Args:
            image: 输入图像
            
        Returns:
            (特征矩阵 [N, D], patch位置列表 [(y, x), ...])
        """
        if self.model is not None:
            return self._extract_with_cnn(image)
        else:
            return self._extract_with_traditional(image)
    
    def _extract_with_cnn(
        self,
        image: np.ndarray
    ) -> Tuple[np.ndarray, List[Tuple[int, int]]]:
        """使用 CNN 提取特征"""
        try:
            import torch
            
            h, w = image.shape[:2]
            features = []
            positions = []
            
            # 滑动窗口提取 patch
            for y in range(0, h - self.patch_size + 1, self.patch_stride):
                for x in range(0, w - self.patch_size + 1, self.patch_stride):
                    # 提取 patch
                    patch = image[y:y+self.patch_size, x:x+self.patch_size]
                    
                    # 预处理
                    if len(patch.shape) == 2:
                        # 灰度图转RGB
                        patch = cv2.cvtColor(patch, cv2.COLOR_GRAY2RGB)
                    
                    # 调整大小到 224x224（ImageNet 标准）
                    patch_resized = cv2.resize(patch, (224, 224))
                    
                    # 转换为张量并归一化
                    patch_tensor = torch.from_numpy(patch_resized).permute(2, 0, 1).float()
                    patch_tensor = patch_tensor.unsqueeze(0)  # 添加 batch 维度
                    
                    # ImageNet 归一化
                    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
                    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
                    patch_tensor = (patch_tensor / 255.0 - mean) / std
                    
                    # 提取特征
                    with torch.no_grad():
                        feat = self.model(patch_tensor)
                        feat = feat.squeeze().numpy()
                    
                    features.append(feat)
                    positions.append((y, x))
            
            features = np.array(features)
            return features, positions
        
        except Exception as e:
            logger.warning(f"CNN 特征提取失败: {e}，使用传统方法")
            return self._extract_with_traditional(image)
    
    def _extract_with_traditional(
        self,
        image: np.ndarray
    ) -> Tuple[np.ndarray, List[Tuple[int, int]]]:
        """使用传统方法提取特征（HOG + 统计特征）"""
        h, w = image.shape[:2]
        features = []
        positions = []
        
        # 确保图像是灰度图
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
        
        # 确保是 uint8 类型
        if gray.dtype != np.uint8:
            gray = (gray * 255).astype(np.uint8)
        
        # 滑动窗口提取特征
        for y in range(0, h - self.patch_size + 1, self.patch_stride):
            for x in range(0, w - self.patch_size + 1, self.patch_stride):
                patch = gray[y:y+self.patch_size, x:x+self.patch_size]
                
                # 提取多种特征
                feat = self._extract_patch_traditional_features(patch)
                
                features.append(feat)
                positions.append((y, x))
        
        features = np.array(features)
        logger.info(f"提取了 {len(features)} 个 patch 的传统特征，特征维度: {features.shape[1]}")
        
        return features, positions
    
    def _extract_patch_traditional_features(self, patch: np.ndarray) -> np.ndarray:
        """从单个 patch 提取传统特征
        
        Args:
            patch: 图像 patch
            
        Returns:
            特征向量
        """
        features = []
        
        # 1. 统计特征
        features.extend([
            patch.mean(),
            patch.std(),
            np.median(patch),
            np.percentile(patch, 25),
            np.percentile(patch, 75),
        ])
        
        # 2. 边缘特征
        sobelx = cv2.Sobel(patch, cv2.CV_64F, 1, 0, ksize=3)
        sobely = cv2.Sobel(patch, cv2.CV_64F, 0, 1, ksize=3)
        gradient_mag = np.sqrt(sobelx**2 + sobely**2)
        
        features.extend([
            gradient_mag.mean(),
            gradient_mag.std(),
        ])
        
        # 3. 纹理特征（简化的局部二值模式）
        lbp_hist = self._compute_simple_lbp(patch)
        features.extend(lbp_hist)
        
        return np.array(features, dtype=np.float32)
    
    def _compute_simple_lbp(self, patch: np.ndarray, n_bins: int = 16) -> List[float]:
        """计算简化的局部二值模式直方图
        
        Args:
            patch: 图像 patch
            n_bins: 直方图箱数
            
        Returns:
            LBP 直方图
        """
        # 简化的 8 邻域 LBP
        h, w = patch.shape
        lbp = np.zeros((h-2, w-2), dtype=np.uint8)
        
        for i in range(1, h-1):
            for j in range(1, w-1):
                center = patch[i, j]
                code = 0
                
                # 8 个邻域
                neighbors = [
                    patch[i-1, j-1], patch[i-1, j], patch[i-1, j+1],
                    patch[i, j+1], patch[i+1, j+1], patch[i+1, j],
                    patch[i+1, j-1], patch[i, j-1]
                ]
                
                for k, neighbor in enumerate(neighbors):
                    if neighbor >= center:
                        code |= (1 << k)
                
                lbp[i-1, j-1] = code
        
        # 计算直方图
        hist, _ = np.histogram(lbp, bins=n_bins, range=(0, 256))
        hist = hist.astype(np.float32)
        
        # 归一化
        hist = hist / (hist.sum() + 1e-8)
        
        return hist.tolist()
    
    def extract_image_features(self, image: np.ndarray) -> np.ndarray:
        """提取整张图像的全局特征
        
        Args:
            image: 输入图像
            
        Returns:
            特征向量
        """
        # 调整到固定大小
        resized = cv2.resize(image, (224, 224))
        
        if self.model is not None:
            return self._extract_global_with_cnn(resized)
        else:
            return self._extract_patch_traditional_features(resized)
    
    def _extract_global_with_cnn(self, image: np.ndarray) -> np.ndarray:
        """使用 CNN 提取全局特征"""
        try:
            import torch
            
            if len(image.shape) == 2:
                image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
            
            # 转换为张量
            tensor = torch.from_numpy(image).permute(2, 0, 1).float()
            tensor = tensor.unsqueeze(0)
            
            # ImageNet 归一化
            mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
            std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
            tensor = (tensor / 255.0 - mean) / std
            
            # 提取特征
            with torch.no_grad():
                feat = self.model(tensor)
                feat = feat.squeeze().numpy()
            
            return feat
        
        except Exception as e:
            logger.warning(f"CNN 全局特征提取失败: {e}")
            return self._extract_patch_traditional_features(image)

