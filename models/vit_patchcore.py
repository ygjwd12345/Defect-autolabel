"""基于 ViT 的 PatchCore 异常检测模型"""

import cv2
import numpy as np
from typing import List, Tuple, Optional, Dict
import logging
from sklearn.neighbors import NearestNeighbors
from sklearn.random_projection import SparseRandomProjection

logger = logging.getLogger(__name__)


class ViTPatchCore:
    """基于 ViT 的 PatchCore 异常检测
    
    方法：
    1. 使用预训练 ViT 提取 patch 级特征
    2. 构建正常特征的记忆库
    3. 对测试图像，计算每个 patch 到记忆库的最近邻距离
    4. 生成异常热图
    """
    
    def __init__(
        self,
        backbone: str = "vit_small",
        patch_size: int = 16,
        stride: int = 8,
        feature_layers: List[int] = [8, 9, 10, 11],
        n_neighbors: int = 9,
        subsampling_ratio: float = 0.1,
        use_gpu: bool = True
    ):
        """初始化 ViT PatchCore
        
        Args:
            backbone: ViT 模型 ("vit_small", "vit_base", "dino_vits16")
            patch_size: ViT patch 大小
            stride: 特征提取步长
            feature_layers: 使用哪几层的特征
            n_neighbors: KNN 的 k 值
            subsampling_ratio: 特征库子采样比例
            use_gpu: 是否使用 GPU
        """
        self.backbone = backbone
        self.patch_size = patch_size
        self.stride = stride
        self.feature_layers = feature_layers
        self.n_neighbors = n_neighbors
        self.subsampling_ratio = subsampling_ratio
        self.use_gpu = use_gpu
        
        self.model = None
        self.memory_bank = None
        self.knn = None
        self.feature_dim = None
        
        self._initialize_model()
    
    def _initialize_model(self):
        """初始化 ViT 模型"""
        try:
            import torch
            import torchvision.transforms as transforms
            
            self.device = torch.device("cuda" if torch.cuda.is_available() and self.use_gpu else "cpu")
            logger.info(f"使用设备: {self.device}")
            
            # 尝试加载 DINO ViT（效果最好）
            if self.backbone.startswith("dino"):
                self._load_dino_model()
            else:
                self._load_timm_model()
            
            # 定义图像预处理
            self.transform = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                                   std=[0.229, 0.224, 0.225])
            ])
            
            logger.info(f"✅ ViT 模型加载成功: {self.backbone}")
            
        except ImportError as e:
            logger.error(f"❌ 无法加载 ViT 模型: {e}")
            logger.error("请安装: pip install torch torchvision timm")
            raise
    
    def _load_dino_model(self):
        """加载 DINO ViT 模型（推荐）"""
        import torch
        
        logger.info("加载 DINO ViT 模型...")
        
        # 从 torch hub 加载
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
            raise ValueError(f"不支持的 DINO 模型: {self.backbone}")
        
        self.model = self.model.to(self.device)
        self.model.eval()
    
    def _load_timm_model(self):
        """加载 timm ViT 模型（备选）"""
        import torch
        import timm
        
        logger.info("加载 timm ViT 模型...")
        
        if self.backbone == "vit_small":
            model_name = "vit_small_patch16_224"
            self.feature_dim = 384
        elif self.backbone == "vit_base":
            model_name = "vit_base_patch16_224"
            self.feature_dim = 768
        else:
            raise ValueError(f"不支持的 ViT 模型: {self.backbone}")
        
        self.model = timm.create_model(model_name, pretrained=True, num_classes=0)
        self.model = self.model.to(self.device)
        self.model.eval()
    
    def extract_features(self, image: np.ndarray) -> Tuple[np.ndarray, List[Tuple[int, int]]]:
        """提取图像的 patch 级特征
        
        Args:
            image: 输入图像 (H, W) 或 (H, W, 3)
            
        Returns:
            (特征矩阵 [N, D], patch 位置列表)
        """
        import torch
        
        # 预处理图像
        if len(image.shape) == 2:
            # 灰度图转 RGB
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        elif image.shape[2] == 1:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        
        # 确保是 uint8
        if image.dtype != np.uint8:
            image = (image * 255).astype(np.uint8)
        
        # 调整大小到 224 的倍数
        h, w = image.shape[:2]
        new_h = ((h - 1) // 224 + 1) * 224
        new_w = ((w - 1) // 224 + 1) * 224
        image_resized = cv2.resize(image, (new_w, new_h))
        
        # 转换为 tensor
        img_tensor = self.transform(image_resized).unsqueeze(0).to(self.device)
        
        # 提取特征
        with torch.no_grad():
            if hasattr(self.model, 'get_intermediate_layers'):
                # DINO 模型
                features = self.model.get_intermediate_layers(img_tensor, n=self.feature_layers)
                # 合并多层特征
                features = torch.cat([f[:, 1:, :] for f in features], dim=-1)  # 跳过 CLS token
            else:
                # timm 模型
                features = self.model.forward_features(img_tensor)
                if len(features.shape) == 3:
                    features = features[:, 1:, :]  # 跳过 CLS token
        
        # 转换为 numpy
        features = features.cpu().numpy().squeeze()
        
        # 计算 patch 位置
        n_patches_h = new_h // self.patch_size
        n_patches_w = new_w // self.patch_size
        positions = []
        
        for i in range(n_patches_h):
            for j in range(n_patches_w):
                y = int(i * self.patch_size * h / new_h)
                x = int(j * self.patch_size * w / new_w)
                positions.append((y, x))
        
        logger.debug(f"提取特征: {features.shape}, 位置: {len(positions)}")
        
        return features, positions
    
    def fit(self, images: List[np.ndarray]) -> None:
        """构建正常特征记忆库
        
        Args:
            images: 正常图像列表
        """
        logger.info(f"开始构建特征记忆库（{len(images)} 张图像）...")
        
        # 提取所有图像的特征
        all_features = []
        
        for i, img in enumerate(images):
            features, _ = self.extract_features(img)
            all_features.append(features)
            
            if (i + 1) % 5 == 0:
                logger.info(f"已提取 {i+1}/{len(images)} 张图像的特征")
        
        # 合并所有特征
        all_features = np.vstack(all_features)
        logger.info(f"总特征数: {len(all_features)}, 维度: {all_features.shape[1]}")
        
        # 子采样（减少内存消耗和计算量）
        n_samples = int(len(all_features) * self.subsampling_ratio)
        if n_samples < len(all_features):
            logger.info(f"子采样特征: {len(all_features)} → {n_samples}")
            indices = np.random.choice(len(all_features), n_samples, replace=False)
            all_features = all_features[indices]
        
        # 存储到记忆库
        self.memory_bank = all_features
        
        # 构建 KNN 索引
        logger.info(f"构建 KNN 索引 (k={self.n_neighbors})...")
        self.knn = NearestNeighbors(
            n_neighbors=self.n_neighbors,
            algorithm='auto',
            metric='euclidean'
        )
        self.knn.fit(self.memory_bank)
        
        logger.info(f"✅ 特征记忆库构建完成: {self.memory_bank.shape}")
    
    def predict(self, image: np.ndarray) -> Tuple[np.ndarray, Dict]:
        """预测图像的异常热图
        
        Args:
            image: 输入图像
            
        Returns:
            (异常热图, 信息字典)
        """
        if self.memory_bank is None or self.knn is None:
            raise ValueError("请先调用 fit() 构建特征记忆库")
        
        # 提取特征
        features, positions = self.extract_features(image)
        
        # 计算到记忆库的最近邻距离
        distances, _ = self.knn.kneighbors(features)
        
        # 异常分数 = 平均最近邻距离
        anomaly_scores = np.mean(distances, axis=1)
        
        # 构建热图
        h, w = image.shape[:2]
        heatmap = self._build_heatmap(anomaly_scores, positions, (h, w))
        
        info = {
            "num_patches": len(features),
            "mean_score": float(np.mean(anomaly_scores)),
            "max_score": float(np.max(anomaly_scores)),
            "method": "ViT-PatchCore"
        }
        
        return heatmap, info
    
    def _build_heatmap(
        self,
        scores: np.ndarray,
        positions: List[Tuple[int, int]],
        target_shape: Tuple[int, int]
    ) -> np.ndarray:
        """从 patch 分数构建热图
        
        Args:
            scores: 每个 patch 的异常分数
            positions: patch 位置
            target_shape: 目标图像尺寸
            
        Returns:
            异常热图
        """
        h, w = target_shape
        heatmap = np.zeros((h, w), dtype=np.float32)
        counts = np.zeros((h, w), dtype=np.float32)
        
        # 将每个 patch 的分数映射到热图
        for score, (y, x) in zip(scores, positions):
            # 计算 patch 覆盖的区域
            y_end = min(y + self.patch_size, h)
            x_end = min(x + self.patch_size, w)
            
            heatmap[y:y_end, x:x_end] += score
            counts[y:y_end, x:x_end] += 1
        
        # 平均
        heatmap = heatmap / (counts + 1e-8)
        
        # 高斯平滑
        heatmap = cv2.GaussianBlur(heatmap, (15, 15), 3.0)
        
        return heatmap
    
    def predict_batch(
        self,
        images: List[np.ndarray]
    ) -> List[Tuple[np.ndarray, Dict]]:
        """批量预测
        
        Args:
            images: 图像列表
            
        Returns:
            [(热图, 信息), ...]
        """
        results = []
        
        for i, img in enumerate(images):
            heatmap, info = self.predict(img)
            results.append((heatmap, info))
            
            if (i + 1) % 10 == 0:
                logger.info(f"已预测 {i+1}/{len(images)} 张图像")
        
        return results


class SimplifiedViTPatchCore:
    """简化版 ViT PatchCore（不依赖 ViT，使用传统特征）
    
    如果无法安装 PyTorch，使用这个备选方案
    """
    
    def __init__(
        self,
        patch_size: int = 32,
        stride: int = 16,
        n_neighbors: int = 9,
        subsampling_ratio: float = 0.1
    ):
        """初始化简化版"""
        self.patch_size = patch_size
        self.stride = stride
        self.n_neighbors = n_neighbors
        self.subsampling_ratio = subsampling_ratio
        
        self.memory_bank = None
        self.knn = None
        
        logger.info("使用简化版 PatchCore（传统特征）")
    
    def _extract_patch_features(self, patch: np.ndarray) -> np.ndarray:
        """提取单个 patch 的传统特征
        
        Args:
            patch: 图像 patch
            
        Returns:
            特征向量
        """
        features = []
        
        # 确保是 uint8
        if patch.dtype != np.uint8:
            patch = (patch * 255).astype(np.uint8)
        
        # 转为灰度
        if len(patch.shape) == 3:
            gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
        else:
            gray = patch
        
        # 1. 统计特征
        features.extend([
            gray.mean(),
            gray.std(),
            np.median(gray),
            np.percentile(gray, 25),
            np.percentile(gray, 75),
        ])
        
        # 2. 梯度特征
        sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        gradient_mag = np.sqrt(sobelx**2 + sobely**2)
        
        features.extend([
            gradient_mag.mean(),
            gradient_mag.std(),
            gradient_mag.max(),
        ])
        
        # 3. HOG 特征（简化版）
        hog_features = self._compute_simple_hog(gray)
        features.extend(hog_features)
        
        return np.array(features, dtype=np.float32)
    
    def _compute_simple_hog(self, gray: np.ndarray, n_bins: int = 9) -> List[float]:
        """计算简化的 HOG 特征"""
        # 计算梯度
        gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        
        # 梯度幅值和方向
        magnitude = np.sqrt(gx**2 + gy**2)
        orientation = np.arctan2(gy, gx) * (180 / np.pi) % 180
        
        # 方向直方图
        hist, _ = np.histogram(orientation, bins=n_bins, range=(0, 180), weights=magnitude)
        hist = hist / (hist.sum() + 1e-8)
        
        return hist.tolist()
    
    def extract_features(self, image: np.ndarray) -> Tuple[np.ndarray, List[Tuple[int, int]]]:
        """提取图像特征"""
        h, w = image.shape[:2]
        features = []
        positions = []
        
        for y in range(0, h - self.patch_size + 1, self.stride):
            for x in range(0, w - self.patch_size + 1, self.stride):
                patch = image[y:y+self.patch_size, x:x+self.patch_size]
                feat = self._extract_patch_features(patch)
                
                features.append(feat)
                positions.append((y, x))
        
        return np.array(features), positions
    
    def fit(self, images: List[np.ndarray]) -> None:
        """构建特征记忆库"""
        logger.info(f"构建特征记忆库（简化版）...")
        
        all_features = []
        for i, img in enumerate(images):
            features, _ = self.extract_features(img)
            all_features.append(features)
            
            if (i + 1) % 5 == 0:
                logger.info(f"已提取 {i+1}/{len(images)} 张图像")
        
        all_features = np.vstack(all_features)
        logger.info(f"总特征数: {len(all_features)}")
        
        # 子采样
        n_samples = int(len(all_features) * self.subsampling_ratio)
        if n_samples < len(all_features):
            indices = np.random.choice(len(all_features), n_samples, replace=False)
            all_features = all_features[indices]
        
        self.memory_bank = all_features
        
        # KNN
        self.knn = NearestNeighbors(n_neighbors=self.n_neighbors, algorithm='auto')
        self.knn.fit(self.memory_bank)
        
        logger.info(f"✅ 记忆库构建完成: {self.memory_bank.shape}")
    
    def predict(self, image: np.ndarray) -> Tuple[np.ndarray, Dict]:
        """预测异常热图"""
        features, positions = self.extract_features(image)
        
        distances, _ = self.knn.kneighbors(features)
        anomaly_scores = np.mean(distances, axis=1)
        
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
            "method": "Simplified-PatchCore"
        }
        
        return heatmap, info
    
    def predict_batch(self, images: List[np.ndarray]) -> List[Tuple[np.ndarray, Dict]]:
        """批量预测"""
        return [self.predict(img) for img in images]

