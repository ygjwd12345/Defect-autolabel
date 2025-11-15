"""基于空间位置的 PatchCore - 修复训练集缺陷检测问题"""

import cv2
import numpy as np
from typing import List, Tuple, Optional, Dict
import logging
from scipy.spatial.distance import cdist

logger = logging.getLogger(__name__)


class SpatialPatchCore:
    """空间对齐的 PatchCore 异常检测
    
    核心改进：
    1. 对齐所有图像的 patch 到相同的空间位置
    2. 对每个位置，检测该位置上的离群 patch
    3. 可以检测训练集中的缺陷
    
    原理：
    - 假设：同一位置的正常 patch 特征应该聚类在一起
    - 异常：如果某张图像在某位置是离群点 → 缺陷
    """
    
    def __init__(
        self,
        backbone: str = "dino_vits16",
        patch_size: int = 16,
        outlier_threshold: float = 2.0,
        min_samples_for_detection: int = 5,
        use_gpu: bool = True
    ):
        """初始化空间 PatchCore
        
        Args:
            backbone: ViT 模型
            patch_size: Patch 大小
            outlier_threshold: 离群点阈值（标准差倍数）
            min_samples_for_detection: 最少需要多少张图像才能做离群检测
            use_gpu: 是否使用 GPU
        """
        self.backbone = backbone
        self.patch_size = patch_size
        self.outlier_threshold = outlier_threshold
        self.min_samples_for_detection = min_samples_for_detection
        self.use_gpu = use_gpu
        
        self.model = None
        self.feature_dim = None
        self.spatial_features = None  # {(y, x): [feat_img0, feat_img1, ...]}
        
        self._initialize_model()
    
    def _initialize_model(self):
        """初始化 ViT 模型"""
        try:
            import torch
            import torchvision.transforms as transforms
            
            self.device = torch.device("cuda" if torch.cuda.is_available() and self.use_gpu else "cpu")
            logger.info(f"使用设备: {self.device}")
            
            # 加载 DINO ViT
            if self.backbone == "dino_vits16":
                self.model = torch.hub.load('facebookresearch/dino:main', 'dino_vits16', pretrained=True)
                self.feature_dim = 384
            elif self.backbone == "dino_vits8":
                self.model = torch.hub.load('facebookresearch/dino:main', 'dino_vits8', pretrained=True)
                self.feature_dim = 384
            elif self.backbone == "dino_vitb16":
                self.model = torch.hub.load('facebookresearch/dino:main', 'dino_vitb16', pretrained=True)
                self.feature_dim = 768
            else:
                raise ValueError(f"不支持的模型: {self.backbone}")
            
            self.model = self.model.to(self.device)
            self.model.eval()
            
            # 图像预处理
            self.transform = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                                   std=[0.229, 0.224, 0.225])
            ])
            
            logger.info(f"✅ ViT 模型加载成功: {self.backbone}")
            
        except ImportError as e:
            logger.error(f"❌ 无法加载 ViT: {e}")
            logger.info("将使用简化版特征提取")
            self.model = None
    
    def extract_features(self, image: np.ndarray) -> Tuple[np.ndarray, List[Tuple[int, int]]]:
        """提取图像的 patch 级特征
        
        Args:
            image: 输入图像
            
        Returns:
            (特征矩阵 [N, D], patch 位置列表)
        """
        if self.model is not None:
            return self._extract_with_vit(image)
        else:
            return self._extract_with_traditional(image)
    
    def _extract_with_vit(self, image: np.ndarray) -> Tuple[np.ndarray, List[Tuple[int, int]]]:
        """使用 ViT 提取特征"""
        import torch
        
        # 预处理
        if len(image.shape) == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        
        if image.dtype != np.uint8:
            image = (image * 255).astype(np.uint8)
        
        # 调整到 224 的倍数
        h, w = image.shape[:2]
        new_h = ((h - 1) // 224 + 1) * 224
        new_w = ((w - 1) // 224 + 1) * 224
        image_resized = cv2.resize(image, (new_w, new_h))
        
        # 转换为 tensor
        img_tensor = self.transform(image_resized).unsqueeze(0).to(self.device)
        
        # 提取特征 - 使用正确的 DINO API
        with torch.no_grad():
            # DINO 的 get_intermediate_layers 返回指定层的输出
            # n=1 表示获取最后 1 层
            output = self.model.get_intermediate_layers(img_tensor, n=1)
            # output 是一个列表，包含一个元素
            features = output[0]  # (batch_size, num_tokens, embed_dim)
            # 去除 CLS token (第一个 token)
            features = features[:, 1:, :]
        
        features = features.cpu().numpy().squeeze()  # (num_patches, embed_dim)
        
        # DINO ViT-S/16 的 patch 数量: (H/16) * (W/16)
        # 计算 patch 位置（基于原始图像尺寸）
        n_patches_h = new_h // self.patch_size
        n_patches_w = new_w // self.patch_size
        positions = []
        
        for i in range(n_patches_h):
            for j in range(n_patches_w):
                # 映射回原始图像坐标
                y = int(i * self.patch_size * h / new_h)
                x = int(j * self.patch_size * w / new_w)
                positions.append((y, x))
        
        return features, positions
    
    def _extract_with_traditional(self, image: np.ndarray) -> Tuple[np.ndarray, List[Tuple[int, int]]]:
        """使用传统特征（备选）"""
        h, w = image.shape[:2]
        features = []
        positions = []
        
        if image.dtype != np.uint8:
            image = (image * 255).astype(np.uint8)
        
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
        
        for y in range(0, h - self.patch_size + 1, self.patch_size):
            for x in range(0, w - self.patch_size + 1, self.patch_size):
                patch = gray[y:y+self.patch_size, x:x+self.patch_size]
                feat = self._extract_patch_features(patch)
                features.append(feat)
                positions.append((y, x))
        
        return np.array(features), positions
    
    def _extract_patch_features(self, patch: np.ndarray) -> np.ndarray:
        """提取单个 patch 的特征"""
        features = []
        
        # 统计特征
        features.extend([
            patch.mean(),
            patch.std(),
            np.median(patch),
        ])
        
        # 梯度特征
        sobelx = cv2.Sobel(patch, cv2.CV_64F, 1, 0, ksize=3)
        sobely = cv2.Sobel(patch, cv2.CV_64F, 0, 1, ksize=3)
        gradient_mag = np.sqrt(sobelx**2 + sobely**2)
        
        features.extend([
            gradient_mag.mean(),
            gradient_mag.std(),
        ])
        
        return np.array(features, dtype=np.float32)
    
    def fit(self, images: List[np.ndarray]) -> None:
        """构建空间对齐的特征库
        
        Args:
            images: 正常图像列表（已对齐）
        """
        logger.info(f"开始构建空间对齐特征库（{len(images)} 张图像）...")
        
        # 为每张图像提取特征
        all_features = []
        all_positions = []
        
        for i, img in enumerate(images):
            features, positions = self.extract_features(img)
            all_features.append(features)
            all_positions.append(positions)
            
            if (i + 1) % 5 == 0:
                logger.info(f"已提取 {i+1}/{len(images)} 张图像的特征")
        
        # 对齐到空间位置
        # spatial_features[position] = [feat_from_img0, feat_from_img1, ...]
        self.spatial_features = {}
        
        # 使用第一张图像的位置作为参考
        reference_positions = all_positions[0]
        
        for pos_idx, pos in enumerate(reference_positions):
            # 收集所有图像在该位置的特征
            features_at_pos = []
            
            for img_idx in range(len(images)):
                if pos_idx < len(all_features[img_idx]):
                    features_at_pos.append(all_features[img_idx][pos_idx])
            
            if len(features_at_pos) > 0:
                self.spatial_features[pos] = np.array(features_at_pos)
        
        logger.info(f"✅ 空间特征库构建完成: {len(self.spatial_features)} 个位置")
        logger.info(f"每个位置有 {len(images)} 个特征样本")
    
    def predict(self, image: np.ndarray, image_index: int = 0) -> Tuple[np.ndarray, Dict]:
        """预测图像的异常热图（基于空间离群点检测）
        
        Args:
            image: 输入图像
            image_index: 图像在训练集中的索引（用于排除自身）
            
        Returns:
            (异常热图, 信息字典)
        """
        if self.spatial_features is None:
            raise ValueError("请先调用 fit() 构建特征库")
        
        # 提取特征
        features, positions = self.extract_features(image)
        
        # 计算每个位置的异常分数
        anomaly_scores = []
        
        for pos_idx, pos in enumerate(positions):
            if pos not in self.spatial_features:
                # 该位置没有参考特征，使用默认分数
                anomaly_scores.append(0.0)
                continue
            
            # 获取该位置的所有参考特征
            ref_features = self.spatial_features[pos]
            
            if len(ref_features) < self.min_samples_for_detection:
                anomaly_scores.append(0.0)
                continue
            
            # 当前 patch 的特征
            current_feat = features[pos_idx]
            
            # 计算到所有参考特征的距离
            distances = np.linalg.norm(ref_features - current_feat, axis=1)
            
            # 排除自己（如果是训练集图像）
            if 0 <= image_index < len(distances):
                distances = np.delete(distances, image_index)
            
            if len(distances) == 0:
                anomaly_scores.append(0.0)
                continue
            
            # 离群点检测：使用 z-score
            mean_dist = np.mean(distances)
            std_dist = np.std(distances)
            
            if std_dist > 1e-8:
                # 使用最近邻的平均距离
                k = min(3, len(distances))
                nearest_k = np.partition(distances, k)[:k]
                avg_nearest = np.mean(nearest_k)
                
                # 计算 z-score
                z_score = (avg_nearest - mean_dist) / std_dist
                
                # 转换为异常分数（正值表示异常）
                anomaly_score = max(0, z_score)
            else:
                # 标准差太小，所有样本都很相似
                anomaly_score = 0.0
            
            anomaly_scores.append(anomaly_score)
        
        anomaly_scores = np.array(anomaly_scores)
        
        # 构建热图
        h, w = image.shape[:2]
        heatmap = self._build_heatmap(anomaly_scores, positions, (h, w))
        
        info = {
            "num_patches": len(features),
            "mean_score": float(np.mean(anomaly_scores)),
            "max_score": float(np.max(anomaly_scores)),
            "method": "Spatial-PatchCore"
        }
        
        return heatmap, info
    
    def predict_batch(
        self,
        images: List[np.ndarray]
    ) -> List[Tuple[np.ndarray, Dict]]:
        """批量预测（每张图像使用对应的索引）
        
        Args:
            images: 图像列表（与训练时相同的列表）
            
        Returns:
            [(热图, 信息), ...]
        """
        results = []
        
        for i, img in enumerate(images):
            heatmap, info = self.predict(img, image_index=i)
            results.append((heatmap, info))
            
            if (i + 1) % 10 == 0:
                logger.info(f"已预测 {i+1}/{len(images)} 张图像")
        
        return results
    
    def _build_heatmap(
        self,
        scores: np.ndarray,
        positions: List[Tuple[int, int]],
        target_shape: Tuple[int, int]
    ) -> np.ndarray:
        """从 patch 分数构建热图"""
        h, w = target_shape
        heatmap = np.zeros((h, w), dtype=np.float32)
        counts = np.zeros((h, w), dtype=np.float32)
        
        for score, (y, x) in zip(scores, positions):
            y_end = min(y + self.patch_size, h)
            x_end = min(x + self.patch_size, w)
            
            heatmap[y:y_end, x:x_end] += score
            counts[y:y_end, x:x_end] += 1
        
        heatmap = heatmap / (counts + 1e-8)
        
        # 高斯平滑
        heatmap = cv2.GaussianBlur(heatmap, (15, 15), 3.0)
        
        return heatmap


class SimplifiedSpatialPatchCore:
    """简化版空间 PatchCore（不依赖 ViT）"""
    
    def __init__(
        self,
        patch_size: int = 32,
        outlier_threshold: float = 2.0,
        min_samples_for_detection: int = 5
    ):
        """初始化简化版"""
        self.patch_size = patch_size
        self.outlier_threshold = outlier_threshold
        self.min_samples_for_detection = min_samples_for_detection
        
        self.spatial_features = None
        
        logger.info("使用简化版空间 PatchCore（传统特征）")
    
    def _extract_patch_features(self, patch: np.ndarray) -> np.ndarray:
        """提取 patch 特征"""
        if patch.dtype != np.uint8:
            patch = (patch * 255).astype(np.uint8)
        
        if len(patch.shape) == 3:
            gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
        else:
            gray = patch
        
        features = []
        
        # 统计特征
        features.extend([
            gray.mean(),
            gray.std(),
            np.median(gray),
            np.percentile(gray, 25),
            np.percentile(gray, 75),
        ])
        
        # 梯度特征
        sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        gradient_mag = np.sqrt(sobelx**2 + sobely**2)
        
        features.extend([
            gradient_mag.mean(),
            gradient_mag.std(),
        ])
        
        return np.array(features, dtype=np.float32)
    
    def extract_features(self, image: np.ndarray) -> Tuple[np.ndarray, List[Tuple[int, int]]]:
        """提取图像特征"""
        h, w = image.shape[:2]
        features = []
        positions = []
        
        for y in range(0, h - self.patch_size + 1, self.patch_size):
            for x in range(0, w - self.patch_size + 1, self.patch_size):
                patch = image[y:y+self.patch_size, x:x+self.patch_size]
                feat = self._extract_patch_features(patch)
                features.append(feat)
                positions.append((y, x))
        
        return np.array(features), positions
    
    def fit(self, images: List[np.ndarray]) -> None:
        """构建空间特征库"""
        logger.info(f"构建空间特征库（简化版）...")
        
        all_features = []
        all_positions = []
        
        for i, img in enumerate(images):
            features, positions = self.extract_features(img)
            all_features.append(features)
            all_positions.append(positions)
            
            if (i + 1) % 5 == 0:
                logger.info(f"已提取 {i+1}/{len(images)} 张图像")
        
        # 空间对齐
        self.spatial_features = {}
        reference_positions = all_positions[0]
        
        for pos_idx, pos in enumerate(reference_positions):
            features_at_pos = []
            for img_idx in range(len(images)):
                if pos_idx < len(all_features[img_idx]):
                    features_at_pos.append(all_features[img_idx][pos_idx])
            
            if len(features_at_pos) > 0:
                self.spatial_features[pos] = np.array(features_at_pos)
        
        logger.info(f"✅ 特征库构建完成: {len(self.spatial_features)} 个位置")
    
    def predict(self, image: np.ndarray, image_index: int = 0) -> Tuple[np.ndarray, Dict]:
        """预测异常"""
        features, positions = self.extract_features(image)
        anomaly_scores = []
        
        for pos_idx, pos in enumerate(positions):
            if pos not in self.spatial_features:
                anomaly_scores.append(0.0)
                continue
            
            ref_features = self.spatial_features[pos]
            
            if len(ref_features) < self.min_samples_for_detection:
                anomaly_scores.append(0.0)
                continue
            
            current_feat = features[pos_idx]
            distances = np.linalg.norm(ref_features - current_feat, axis=1)
            
            if 0 <= image_index < len(distances):
                distances = np.delete(distances, image_index)
            
            if len(distances) == 0:
                anomaly_scores.append(0.0)
                continue
            
            mean_dist = np.mean(distances)
            std_dist = np.std(distances)
            
            if std_dist > 1e-8:
                k = min(3, len(distances))
                nearest_k = np.partition(distances, k)[:k]
                avg_nearest = np.mean(nearest_k)
                z_score = (avg_nearest - mean_dist) / std_dist
                anomaly_score = max(0, z_score)
            else:
                anomaly_score = 0.0
            
            anomaly_scores.append(anomaly_score)
        
        anomaly_scores = np.array(anomaly_scores)
        
        # 构建热图
        h, w = image.shape[:2]
        heatmap = np.zeros((h, w), dtype=np.float32)
        counts = np.zeros((h, w), dtype=np.float32)
        
        for score, (y, x) in zip(anomaly_scores, positions):
            y_end = min(y + self.patch_size, h)
            x_end = min(x + self.patch_size, w)
            heatmap[y:y_end, x:x_end] += score
            counts[y:y_end, x:x_end] += 1
        
        heatmap = heatmap / (counts + 1e-8)
        heatmap = cv2.GaussianBlur(heatmap, (15, 15), 3.0)
        
        info = {
            "num_patches": len(features),
            "mean_score": float(np.mean(anomaly_scores)),
            "method": "Simplified-Spatial-PatchCore"
        }
        
        return heatmap, info
    
    def predict_batch(self, images: List[np.ndarray]) -> List[Tuple[np.ndarray, Dict]]:
        """批量预测"""
        return [self.predict(img, i) for i, img in enumerate(images)]

