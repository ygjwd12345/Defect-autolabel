"""改进版空间 PatchCore - 位置对齐的 Memory Bank + PatchCore 检测

核心思想（来自用户洞察）：
1. Position 层面的异常检测本质是分布差异，与具体特征无关
2. 为每个位置单独构建 Memory Bank（排除待检测图像）
3. 使用标准 PatchCore 逻辑检测每个位置的异常

优势：
- 逻辑简单直接
- 充分利用 PatchCore 的成熟方法
- 自然避免"找到自己"的问题
"""

import cv2
import numpy as np
from typing import List, Tuple, Optional, Dict
import logging
from scipy.spatial.distance import cdist

logger = logging.getLogger(__name__)


class SpatialPatchCoreV2:
    """位置对齐的 PatchCore（基于用户洞察的简化版）
    
    核心思想：
    1. 为每个空间位置单独维护 Memory Bank
    2. 检测某张图像时，使用其他图像在对应位置的特征作为参考
    3. 使用标准 PatchCore 的 KNN 距离作为异常分数
    
    优势：
    - 逻辑简单直接（纯 PatchCore）
    - 自然避免"找到自己"（待检测图像不在 Memory Bank 中）
    - 每个位置有 N-1 个正常样本
    """
    
    def __init__(
        self,
        backbone: str = "dino_vits16",
        patch_size: int = 16,
        n_neighbors: int = 3,           # KNN 的 k 值
        min_samples: int = 5,           # 最少样本数
        use_gpu: bool = True,
        # 特征缓存
        cache_dir: Optional[str] = None,  # 特征缓存目录
        use_cache: bool = True,           # 是否使用缓存
        # 内存优化
        max_image_size: int = 448,      # 最大图像尺寸（避免 OOM）
        # 保留这些参数是为了兼容配置文件
        position_variance_threshold: float = 0.1,
        image_outlier_threshold: float = 2.0
    ):
        """初始化
        
        Args:
            backbone: ViT 模型
            patch_size: Patch 大小
            n_neighbors: KNN 的 k 值（通常 3-9）
            min_samples: 最少样本数
            use_gpu: 是否使用 GPU
            cache_dir: 特征缓存目录（None 则不缓存）
            use_cache: 是否使用缓存
            max_image_size: 最大图像尺寸（避免 GPU OOM）
        """
        self.backbone = backbone
        self.patch_size = patch_size
        self.n_neighbors = n_neighbors
        self.min_samples = min_samples
        self.use_gpu = use_gpu
        self.cache_dir = cache_dir
        self.use_cache = use_cache
        self.max_image_size = max_image_size
        
        self.model = None
        self.feature_dim = None
        self.spatial_features = None  # {(y, x): [feat_img0, feat_img1, ...]}
        
        # 创建缓存目录
        if self.cache_dir and self.use_cache:
            import os
            os.makedirs(self.cache_dir, exist_ok=True)
            logger.info(f"特征缓存目录: {self.cache_dir}")
        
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
        """提取图像的 patch 级特征"""
        if self.model is not None:
            return self._extract_with_vit(image)
        else:
            return self._extract_with_traditional(image)
    
    def _extract_with_vit(self, image: np.ndarray) -> Tuple[np.ndarray, List[Tuple[int, int]]]:
        """使用 ViT 提取特征"""
        import torch
        
        if len(image.shape) == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        
        if image.dtype != np.uint8:
            image = (image * 255).astype(np.uint8)
        
        # === 关键修复：限制最大尺寸，避免 OOM ===
        orig_h, orig_w = image.shape[:2]  # 保存原始尺寸
        h, w = orig_h, orig_w
        
        # 如果图像太大，先缩小
        if max(h, w) > self.max_image_size:
            scale = self.max_image_size / max(h, w)
            new_h = int(h * scale)
            new_w = int(w * scale)
            image = cv2.resize(image, (new_w, new_h))
            h, w = new_h, new_w
            logger.info(f"图像过大，缩小到 {w}×{h} 以节省内存")
        
        # 调整到 patch_size 的倍数
        new_h = ((h - 1) // self.patch_size + 1) * self.patch_size
        new_w = ((w - 1) // self.patch_size + 1) * self.patch_size
        
        if new_h != h or new_w != w:
            image_resized = cv2.resize(image, (new_w, new_h))
        else:
            image_resized = image
        
        img_tensor = self.transform(image_resized).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            # 清理缓存
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            
            output = self.model.get_intermediate_layers(img_tensor, n=1)
            features = output[0][:, 1:, :]
            
            # 清理缓存
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        
        features = features.cpu().numpy().squeeze()
        
        n_patches_h = new_h // self.patch_size
        n_patches_w = new_w // self.patch_size
        positions = []
        
        # 计算位置时映射回原始图像坐标
        for i in range(n_patches_h):
            for j in range(n_patches_w):
                # 映射到原始图像坐标系
                y = int(i * self.patch_size * orig_h / new_h)
                x = int(j * self.patch_size * orig_w / new_w)
                positions.append((y, x))
        
        return features, positions
    
    def _extract_with_traditional(self, image: np.ndarray) -> Tuple[np.ndarray, List[Tuple[int, int]]]:
        """使用传统特征"""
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
        features.extend([patch.mean(), patch.std(), np.median(patch)])
        
        sobelx = cv2.Sobel(patch, cv2.CV_64F, 1, 0, ksize=3)
        sobely = cv2.Sobel(patch, cv2.CV_64F, 0, 1, ksize=3)
        gradient_mag = np.sqrt(sobelx**2 + sobely**2)
        
        features.extend([gradient_mag.mean(), gradient_mag.std()])
        
        return np.array(features, dtype=np.float32)
    
    def _get_feature_cache_path(self, image_index: int) -> str:
        """获取特征缓存文件路径"""
        import os
        return os.path.join(self.cache_dir, f"features_img{image_index:03d}.npz")
    
    def _load_cached_features(self, image_index: int) -> Optional[Tuple[np.ndarray, List[Tuple[int, int]]]]:
        """从缓存加载特征
        
        Args:
            image_index: 图像索引
            
        Returns:
            (features, positions) 如果缓存存在，否则 None
        """
        if not self.cache_dir or not self.use_cache:
            return None
        
        cache_path = self._get_feature_cache_path(image_index)
        
        try:
            import os
            if os.path.exists(cache_path):
                data = np.load(cache_path, allow_pickle=True)
                features = data['features']
                # 确保 positions 是 tuple 的 list（字典 key 必须可哈希）
                positions_raw = data['positions'].tolist()
                positions = [tuple(pos) if isinstance(pos, list) else pos for pos in positions_raw]
                return features, positions
        except Exception as e:
            logger.warning(f"加载缓存失败 {cache_path}: {e}")
        
        return None
    
    def _save_features_to_cache(self, image_index: int, features: np.ndarray, positions: List[Tuple[int, int]]) -> None:
        """保存特征到缓存
        
        Args:
            image_index: 图像索引
            features: 特征数组
            positions: 位置列表
        """
        if not self.cache_dir or not self.use_cache:
            return
        
        try:
            cache_path = self._get_feature_cache_path(image_index)
            np.savez_compressed(
                cache_path,
                features=features,
                positions=np.array(positions, dtype=object)
            )
        except Exception as e:
            logger.warning(f"保存缓存失败 {cache_path}: {e}")
    
    def fit(self, images: List[np.ndarray], image_paths: Optional[List[str]] = None) -> None:
        """构建位置对齐的 Memory Bank（支持特征缓存）
        
        Args:
            images: 正常图像列表（已对齐）
            image_paths: 图像路径列表（用于缓存命名）
        """
        logger.info(f"🔍 构建位置对齐的 Memory Bank（{len(images)} 张图像）...")
        
        if self.cache_dir and self.use_cache:
            logger.info(f"💾 特征缓存已启用，缓存目录: {self.cache_dir}")
        
        # 为每张图像提取特征（优先从缓存加载）
        all_features = []
        all_positions = []
        cached_count = 0
        extracted_count = 0
        
        for i, img in enumerate(images):
            # 尝试从缓存加载
            cached_result = self._load_cached_features(i)
            
            if cached_result is not None:
                features, positions = cached_result
                all_features.append(features)
                all_positions.append(positions)
                cached_count += 1
                
                if (i + 1) % 5 == 0:
                    logger.info(f"进度 {i+1}/{len(images)} (从缓存加载: {cached_count}, 新提取: {extracted_count})")
            else:
                # 缓存不存在，提取特征
                features, positions = self.extract_features(img)
                all_features.append(features)
                all_positions.append(positions)
                extracted_count += 1
                
                # 保存到缓存
                self._save_features_to_cache(i, features, positions)
                
                if (i + 1) % 5 == 0:
                    logger.info(f"进度 {i+1}/{len(images)} (从缓存加载: {cached_count}, 新提取: {extracted_count})")
        
        logger.info(f"✅ 特征提取完成: 从缓存加载 {cached_count} 张，新提取 {extracted_count} 张")
        
        # 空间对齐：为每个位置收集所有图像的特征
        logger.info("📍 构建空间对齐的 Memory Bank...")
        self.spatial_features = {}
        reference_positions = all_positions[0]
        
        for pos_idx, pos in enumerate(reference_positions):
            features_at_pos = []
            for img_idx in range(len(images)):
                if pos_idx < len(all_features[img_idx]):
                    features_at_pos.append(all_features[img_idx][pos_idx])
            
            if len(features_at_pos) > 0:
                self.spatial_features[pos] = np.array(features_at_pos)
        
        logger.info(f"✅ Memory Bank 构建完成: {len(self.spatial_features)} 个位置")
        logger.info(f"   每个位置有 {len(images)} 个特征样本")
        logger.info(f"   检测时将使用其中 {len(images)-1} 个作为参考（排除待检测图像）")
    
    def predict(self, image: np.ndarray, image_index: int = 0) -> Tuple[np.ndarray, Dict]:
        """使用位置对齐的 PatchCore 检测异常
        
        核心逻辑（基于用户洞察）：
        1. 提取待检测图像的特征
        2. 对每个位置，使用其他图像在该位置的特征作为 Memory Bank
        3. 计算到最近邻的距离作为异常分数
        
        Args:
            image: 输入图像
            image_index: 图像在训练集中的索引（用于排除自己）
            
        Returns:
            (异常热图, 信息字典)
        """
        if self.spatial_features is None:
            raise ValueError("请先调用 fit() 构建 Memory Bank")
        
        # 提取特征
        features, positions = self.extract_features(image)
        
        # PatchCore 检测
        anomaly_scores = []
        
        for pos_idx, pos in enumerate(positions):
            if pos not in self.spatial_features:
                anomaly_scores.append(0.0)
                continue
            
            # 获取该位置的 Memory Bank（所有其他图像的特征）
            reference_features = self.spatial_features[pos]  # (N, feature_dim)
            
            if len(reference_features) < self.min_samples:
                anomaly_scores.append(0.0)
                continue
            
            # 当前图像在该位置的特征
            query_feat = features[pos_idx]  # (feature_dim,)
            
            # 排除自己（如果是训练集图像）
            if 0 <= image_index < len(reference_features):
                # 创建 Memory Bank（不包含待检测图像）
                mask = np.ones(len(reference_features), dtype=bool)
                mask[image_index] = False
                reference_features = reference_features[mask]
            
            if len(reference_features) == 0:
                anomaly_scores.append(0.0)
                continue
            
            # === 标准 PatchCore 逻辑 ===
            # 计算到所有参考特征的距离
            distances = np.linalg.norm(reference_features - query_feat, axis=1)
            
            # 取最近的 k 个邻居的平均距离作为异常分数
            k = min(self.n_neighbors, len(distances))
            nearest_k_distances = np.partition(distances, k-1)[:k]
            anomaly_score = np.mean(nearest_k_distances)
            
            anomaly_scores.append(anomaly_score)
        
        anomaly_scores = np.array(anomaly_scores)
        
        # 构建热图
        h, w = image.shape[:2]
        heatmap = self._build_heatmap(anomaly_scores, positions, (h, w))
        
        info = {
            "num_patches": len(features),
            "mean_score": float(np.mean(anomaly_scores)),
            "max_score": float(np.max(anomaly_scores)),
            "method": "Spatial-PatchCore-V2 (位置对齐)",
            "n_neighbors": self.n_neighbors
        }
        
        return heatmap, info
    
    def predict_batch(self, images: List[np.ndarray]) -> List[Tuple[np.ndarray, Dict]]:
        """批量预测（每张图像排除自己后检测）"""
        results = []
        
        logger.info("📊 使用位置对齐 PatchCore 检测异常...")
        
        for i, img in enumerate(images):
            heatmap, info = self.predict(img, image_index=i)
            results.append((heatmap, info))
            
            if (i + 1) % 5 == 0:
                logger.info(f"已预测 {i+1}/{len(images)} 张图像 "
                          f"(均值={info['mean_score']:.4f}, 最大={info['max_score']:.4f})")
        
        return results
    
    def _build_heatmap(
        self,
        scores: np.ndarray,
        positions: List[Tuple[int, int]],
        target_shape: Tuple[int, int]
    ) -> np.ndarray:
        """从 patch 分数构建热图（支持稀疏点插值）"""
        from scipy.interpolate import griddata
        
        h, w = target_shape
        
        if len(scores) == 0:
            return np.zeros((h, w), dtype=np.float32)
        
        # 估计 patch 间距（自适应）
        if len(positions) > 1:
            y_coords = [p[0] for p in positions]
            x_coords = [p[1] for p in positions]
            y_dists = np.diff(sorted(set(y_coords)))
            x_dists = np.diff(sorted(set(x_coords)))
            patch_h = int(np.median(y_dists)) if len(y_dists) > 0 else self.patch_size
            patch_w = int(np.median(x_dists)) if len(x_dists) > 0 else self.patch_size
        else:
            patch_h = patch_w = self.patch_size
        
        # 方法 1：如果 patch 密集，使用直接填充
        expected_patches = (h // patch_h + 1) * (w // patch_w + 1)
        if len(positions) > expected_patches * 0.5:  # 密集采样
            heatmap = np.zeros((h, w), dtype=np.float32)
            counts = np.zeros((h, w), dtype=np.float32)
            
            for score, (y, x) in zip(scores, positions):
                y_end = min(y + patch_h, h)
                x_end = min(x + patch_w, w)
                
                heatmap[y:y_end, x:x_end] += score
                counts[y:y_end, x:x_end] += 1
            
            heatmap = heatmap / (counts + 1e-8)
        else:
            # 方法 2：稀疏采样，使用插值
            logger.info(f"检测到稀疏热力图（{len(positions)} 个点），使用插值...")
            
            # 准备插值数据
            points = np.array([(p[1], p[0]) for p in positions])  # (x, y)
            values = scores
            
            # 创建目标网格
            grid_y, grid_x = np.mgrid[0:h:1, 0:w:1]
            
            # 使用 griddata 进行插值
            heatmap = griddata(
                points, values, (grid_x, grid_y),
                method='cubic',  # 三次插值，更平滑
                fill_value=0.0
            )
            
            # 确保非负
            heatmap = np.maximum(heatmap, 0)
        
        # 高斯模糊平滑
        kernel_size = max(15, int(patch_h * 0.5) | 1)  # 确保奇数
        heatmap = cv2.GaussianBlur(heatmap, (kernel_size, kernel_size), kernel_size / 5.0)
        
        return heatmap
    


class SimplifiedSpatialPatchCoreV2:
    """简化版位置对齐 PatchCore（不依赖 ViT）"""
    
    def __init__(
        self,
        patch_size: int = 32,
        n_neighbors: int = 3,
        min_samples: int = 5,
        # 保留这些参数是为了兼容配置文件
        position_variance_threshold: float = 0.1,
        image_outlier_threshold: float = 2.0
    ):
        """初始化简化版"""
        self.patch_size = patch_size
        self.n_neighbors = n_neighbors
        self.min_samples = min_samples
        
        self.spatial_features = None
        
        logger.info("使用简化版位置对齐 PatchCore（传统特征 + KNN）")
    
    def _extract_patch_features(self, patch: np.ndarray) -> np.ndarray:
        """提取 patch 特征"""
        if patch.dtype != np.uint8:
            patch = (patch * 255).astype(np.uint8)
        
        if len(patch.shape) == 3:
            gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
        else:
            gray = patch
        
        features = []
        features.extend([
            gray.mean(), gray.std(), np.median(gray),
            np.percentile(gray, 25), np.percentile(gray, 75)
        ])
        
        sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        gradient_mag = np.sqrt(sobelx**2 + sobely**2)
        
        features.extend([gradient_mag.mean(), gradient_mag.std()])
        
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
        """构建位置对齐的 Memory Bank"""
        logger.info(f"构建位置对齐的 Memory Bank（简化版）...")
        
        all_features = []
        all_positions = []
        
        for i, img in enumerate(images):
            features, positions = self.extract_features(img)
            all_features.append(features)
            all_positions.append(positions)
            
            if (i + 1) % 5 == 0:
                logger.info(f"已提取 {i+1}/{len(images)} 张图像")
        
        self.spatial_features = {}
        reference_positions = all_positions[0]
        
        for pos_idx, pos in enumerate(reference_positions):
            features_at_pos = []
            for img_idx in range(len(images)):
                if pos_idx < len(all_features[img_idx]):
                    features_at_pos.append(all_features[img_idx][pos_idx])
            
            if len(features_at_pos) > 0:
                self.spatial_features[pos] = np.array(features_at_pos)
        
        logger.info(f"✅ Memory Bank 构建完成: {len(self.spatial_features)} 个位置")
    
    def predict(self, image: np.ndarray, image_index: int = 0) -> Tuple[np.ndarray, Dict]:
        """使用位置对齐的 PatchCore 检测异常（简化版）"""
        features, positions = self.extract_features(image)
        anomaly_scores = []
        
        for pos_idx, pos in enumerate(positions):
            if pos not in self.spatial_features:
                anomaly_scores.append(0.0)
                continue
            
            reference_features = self.spatial_features[pos]
            
            if len(reference_features) < self.min_samples:
                anomaly_scores.append(0.0)
                continue
            
            query_feat = features[pos_idx]
            
            # 排除自己
            if 0 <= image_index < len(reference_features):
                mask = np.ones(len(reference_features), dtype=bool)
                mask[image_index] = False
                reference_features = reference_features[mask]
            
            if len(reference_features) == 0:
                anomaly_scores.append(0.0)
                continue
            
            # PatchCore KNN 检测
            distances = np.linalg.norm(reference_features - query_feat, axis=1)
            k = min(self.n_neighbors, len(distances))
            nearest_k_distances = np.partition(distances, k-1)[:k]
            anomaly_score = np.mean(nearest_k_distances)
            
            anomaly_scores.append(anomaly_score)
        
        anomaly_scores = np.array(anomaly_scores)
        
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
            "method": "Simplified-Spatial-PatchCore-V2"
        }
        
        return heatmap, info
    
    def predict_batch(self, images: List[np.ndarray]) -> List[Tuple[np.ndarray, Dict]]:
        """批量预测"""
        return [self.predict(img, i) for i, img in enumerate(images)]

