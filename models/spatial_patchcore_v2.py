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
        # 分块处理（保持高分辨率）
        use_tiling: bool = False,       # 是否使用分块处理
        tile_size: int = 448,            # 块大小
        tile_overlap: int = 64,          # 块重叠大小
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
            max_image_size: 最大图像尺寸（仅在不使用分块时生效）
            use_tiling: 是否使用分块处理（保持高分辨率）
            tile_size: 块大小
            tile_overlap: 块重叠大小
        """
        self.backbone = backbone
        self.patch_size = patch_size
        self.n_neighbors = n_neighbors
        self.min_samples = min_samples
        self.use_gpu = use_gpu
        self.cache_dir = cache_dir
        self.use_cache = use_cache
        self.max_image_size = max_image_size
        self.use_tiling = use_tiling
        self.tile_size = tile_size
        self.tile_overlap = tile_overlap
        
        self.model = None
        self.feature_dim = None
        self.spatial_features = None  # {(y, x): [feat_img0, feat_img1, ...]}
        
        # 创建缓存目录
        if self.cache_dir and self.use_cache:
            import os
            os.makedirs(self.cache_dir, exist_ok=True)
            logger.info(f"特征缓存目录: {self.cache_dir}")
        
        if self.use_tiling:
            logger.info(f"✅ 启用分块处理: tile_size={tile_size}, overlap={tile_overlap}")
        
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
            if self.use_tiling:
                return self._extract_with_vit_tiled(image)
            else:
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
        
        # ✅ L2 归一化特征（保持尺度一致）
        features = self._normalize_features(features)
        
        return features, positions
    
    def _extract_with_vit_tiled(self, image: np.ndarray) -> Tuple[np.ndarray, List[Tuple[int, int]]]:
        """使用分块策略提取 ViT 特征（保持高分辨率，避免 GPU OOM）"""
        import torch
        
        orig_h, orig_w = image.shape[:2]
        
        # 预处理图像
        if len(image.shape) == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        
        if image.dtype != np.uint8:
            image = (image * 255).astype(np.uint8)
        
        # 计算分块参数
        tile_size = self.tile_size
        overlap = self.tile_overlap
        stride = tile_size - overlap
        
        # 计算需要多少块
        n_tiles_h = (orig_h + stride - 1) // stride
        n_tiles_w = (orig_w + stride - 1) // stride
        
        logger.info(f"🔲 分块处理 {orig_h}×{orig_w} 图像: {n_tiles_h}×{n_tiles_w} = {n_tiles_h*n_tiles_w} 个块")
        
        # 存储所有 patch 的特征和位置（用于重叠区域平均）
        feature_map = {}  # {(y, x): [feat1, feat2, ...]}
        
        # 逐块处理
        tile_count = 0
        for i in range(n_tiles_h):
            for j in range(n_tiles_w):
                tile_count += 1
                
                # 计算块的坐标
                y_start = i * stride
                y_end = min(y_start + tile_size, orig_h)
                x_start = j * stride
                x_end = min(x_start + tile_size, orig_w)
                
                # 提取块
                tile = image[y_start:y_end, x_start:x_end]
                
                # 如果块不够大（边界块），填充到 tile_size
                tile_h, tile_w = tile.shape[:2]
                if tile_h < tile_size or tile_w < tile_size:
                    tile_padded = np.zeros((tile_size, tile_size, 3), dtype=tile.dtype)
                    tile_padded[:tile_h, :tile_w] = tile
                    tile = tile_padded
                
                # 调整到 patch_size 的倍数
                h_padded = ((tile_size - 1) // self.patch_size + 1) * self.patch_size
                w_padded = ((tile_size - 1) // self.patch_size + 1) * self.patch_size
                
                if h_padded != tile_size or w_padded != tile_size:
                    tile_resized = cv2.resize(tile, (w_padded, h_padded))
                else:
                    tile_resized = tile
                
                # 提取特征
                img_tensor = self.transform(tile_resized).unsqueeze(0).to(self.device)
                
                with torch.no_grad():
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    
                    output = self.model.get_intermediate_layers(img_tensor, n=1)
                    tile_features = output[0][:, 1:, :]
                    
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                
                tile_features = tile_features.cpu().numpy().squeeze()
                
                # 计算 patch 位置（在块内）
                n_patches_h = h_padded // self.patch_size
                n_patches_w = w_padded // self.patch_size
                
                # 将特征映射回原始图像坐标
                patch_idx = 0
                for pi in range(n_patches_h):
                    for pj in range(n_patches_w):
                        # 块内坐标
                        tile_y = pi * self.patch_size
                        tile_x = pj * self.patch_size
                        
                        # 映射到原始图像坐标
                        global_y = y_start + int(tile_y * (y_end - y_start) / h_padded)
                        global_x = x_start + int(tile_x * (x_end - x_start) / w_padded)
                        
                        # 确保在图像范围内
                        if global_y < orig_h and global_x < orig_w:
                            pos = (global_y, global_x)
                            
                            if pos not in feature_map:
                                feature_map[pos] = []
                            
                            if patch_idx < len(tile_features):
                                feature_map[pos].append(tile_features[patch_idx])
                        
                        patch_idx += 1
                
                if tile_count % 5 == 0 or tile_count == n_tiles_h * n_tiles_w:
                    logger.info(f"  已处理 {tile_count}/{n_tiles_h*n_tiles_w} 个块")
        
        # 合并重叠区域（取平均）
        logger.info(f"🔗 合并特征（{len(feature_map)} 个位置）...")
        
        final_features = []
        final_positions = []
        
        for pos in sorted(feature_map.keys()):
            feats = feature_map[pos]
            if len(feats) > 0:
                # 重叠区域取平均
                avg_feat = np.mean(feats, axis=0)
                final_features.append(avg_feat)
                final_positions.append(pos)
        
        logger.info(f"✅ 分块特征提取完成: {len(final_features)} 个 patch")
        
        final_features = np.array(final_features)
        
        # ✅ L2 归一化特征（保持尺度一致）
        final_features = self._normalize_features(final_features)
        
        return final_features, final_positions
    
    def _normalize_features(self, features: np.ndarray) -> np.ndarray:
        """L2 归一化特征向量（保持尺度一致）
        
        Args:
            features: (N, D) 特征数组
            
        Returns:
            归一化后的特征 (N, D)，每个向量的 L2 norm = 1
        """
        # 计算每个特征向量的 L2 norm
        norms = np.linalg.norm(features, axis=1, keepdims=True)
        
        # 避免除零
        norms = np.maximum(norms, 1e-8)
        
        # 归一化
        normalized_features = features / norms
        
        return normalized_features
    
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
    
    def predict_two_stage(
        self, 
        image: np.ndarray, 
        image_index: int = 0,
        coarse_threshold: float = 0.3,
        dilation_kernel: int = 50
    ) -> Tuple[np.ndarray, Dict]:
        """两阶段检测：低分辨率初筛 + 高分辨率精检
        
        策略：
        1. 第一阶段：使用下采样快速定位可疑区域（粗筛）
        2. 第二阶段：在可疑区域内进行分块精细检测（精检）
        3. 过滤：只保留在初筛区域内的异常
        
        Args:
            image: 输入图像
            image_index: 图像在训练集中的索引
            coarse_threshold: 第一阶段的异常阈值（推荐 0.3）
            dilation_kernel: 膨胀核大小（扩大可疑区域，避免漏检）
            
        Returns:
            (过滤后的异常热图, 信息字典)
        """
        if self.spatial_features is None:
            raise ValueError("请先调用 fit() 构建 Memory Bank")
        
        logger.info("🔍 两阶段检测开始...")
        
        # === 第一阶段：低分辨率初筛 ===
        logger.info("  📉 第一阶段：低分辨率初筛（快速定位可疑区域）...")
        
        # 获取原始图像尺寸
        h_orig, w_orig = image.shape[:2]
        
        # 临时关闭分块，使用下采样
        original_use_tiling = self.use_tiling
        self.use_tiling = False
        
        try:
            # 快速检测（注意：这里生成的热图是下采样尺寸的）
            coarse_heatmap_small, coarse_info = self.predict(image, image_index)
            
            logger.info(f"    初筛异常分数: 均值={coarse_info['mean_score']:.4f}, "
                       f"最大={coarse_info['max_score']:.4f}")
            
            # ✅ 关键修复：先 resize 热图到原始尺寸，再进行阈值化
            # 使用三次插值 + 高斯平滑生成平滑的原始尺寸热图
            coarse_heatmap = cv2.resize(
                coarse_heatmap_small,
                (w_orig, h_orig),
                interpolation=cv2.INTER_CUBIC
            )
            
            # 额外的高斯平滑
            kernel_size = max(31, int(min(h_orig, w_orig) * 0.02) | 1)
            coarse_heatmap = cv2.GaussianBlur(
                coarse_heatmap,
                (kernel_size, kernel_size),
                kernel_size / 4.0
            )
            
            # 在原始尺寸上进行阈值化
            coarse_binary = (coarse_heatmap > coarse_threshold).astype(np.uint8) * 255
            
            # 膨胀：扩大可疑区域，避免漏检
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilation_kernel, dilation_kernel))
            coarse_mask = cv2.dilate(coarse_binary, kernel, iterations=1)
            
            suspicious_pixels = np.sum(coarse_mask > 0)
            total_pixels = coarse_mask.size
            suspicious_ratio = suspicious_pixels / total_pixels * 100
            
            logger.info(f"    ✅ 可疑区域占比: {suspicious_ratio:.2f}% "
                       f"({suspicious_pixels}/{total_pixels} 像素)")
            
        finally:
            # 恢复分块设置
            self.use_tiling = original_use_tiling
        
        # 如果没有可疑区域，直接返回空热图
        if suspicious_pixels == 0:
            logger.info("  ✅ 第一阶段未发现可疑区域，跳过第二阶段")
            return np.zeros_like(coarse_heatmap), {
                **coarse_info,
                "stage": "coarse_only",
                "filtered_pixels": 0
            }
        
        # === 第二阶段：高分辨率精检 ===
        logger.info("  📈 第二阶段：高分辨率精检（精细检测可疑区域）...")
        
        # 确保分块已启用
        if not self.use_tiling:
            logger.warning("    ⚠️ 分块未启用，第二阶段将使用下采样")
        
        # 高分辨率检测
        fine_heatmap, fine_info = self.predict(image, image_index)
        
        logger.info(f"    精检异常分数: 均值={fine_info['mean_score']:.4f}, "
                   f"最大={fine_info['max_score']:.4f}")
        
        # === 第三阶段：过滤（只保留初筛区域内的异常）===
        logger.info("  🎯 第三阶段：过滤（保留初筛区域内的异常）...")
        
        # ✅ 粗筛热图和 mask 已经是原始尺寸，无需 resize
        # 应用 mask：只保留可疑区域内的异常
        filtered_heatmap = fine_heatmap.copy()
        filtered_heatmap[coarse_mask == 0] = 0
        
        # 统计过滤效果
        filtered_pixels = np.sum(filtered_heatmap > 0)
        original_pixels = np.sum(fine_heatmap > 0)
        reduction_ratio = (1 - filtered_pixels / max(original_pixels, 1)) * 100
        
        logger.info(f"    ✅ 过滤完成: 保留 {filtered_pixels}/{original_pixels} 个异常像素 "
                   f"(减少 {reduction_ratio:.1f}%)")
        
        # 构建返回信息
        info = {
            "num_patches": fine_info["num_patches"],
            "mean_score": float(np.mean(fine_heatmap[filtered_heatmap > 0])) if filtered_pixels > 0 else 0.0,
            "max_score": float(np.max(filtered_heatmap)),
            "method": "Two-Stage (Coarse + Fine)",
            "n_neighbors": self.n_neighbors,
            "stage": "two_stage",
            # 第一阶段信息
            "coarse_mean": coarse_info["mean_score"],
            "coarse_max": coarse_info["max_score"],
            "suspicious_ratio": suspicious_ratio,
            # 第二阶段信息
            "fine_mean": fine_info["mean_score"],
            "fine_max": fine_info["max_score"],
            # 过滤信息
            "filtered_pixels": int(filtered_pixels),
            "original_pixels": int(original_pixels),
            "reduction_ratio": reduction_ratio,
            # 中间结果（用于可视化，原始尺寸）
            "coarse_heatmap": coarse_heatmap,  # ✅ 已经是原始尺寸
            "coarse_mask": coarse_mask,        # ✅ 已经是原始尺寸
            "fine_heatmap": fine_heatmap       # ✅ 原始尺寸
        }
        
        logger.info("✅ 两阶段检测完成")
        
        return filtered_heatmap, info
    
    def predict_batch(self, images: List[np.ndarray], use_two_stage: bool = False) -> List[Tuple[np.ndarray, Dict]]:
        """批量预测（每张图像排除自己后检测）
        
        Args:
            images: 图像列表
            use_two_stage: 是否使用两阶段检测
        """
        results = []
        
        method_name = "两阶段检测" if use_two_stage else "位置对齐 PatchCore"
        logger.info(f"📊 使用 {method_name} 检测异常...")
        
        for i, img in enumerate(images):
            if use_two_stage:
                heatmap, info = self.predict_two_stage(img, image_index=i)
            else:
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

