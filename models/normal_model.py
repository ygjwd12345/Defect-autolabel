"""正常模式模型 - 整合多种正常模式估计方法"""

import numpy as np
from typing import List, Dict, Optional, Tuple
import logging
from .golden_template import GoldenTemplateModel
from .feature_extractor import FeatureExtractor
from .vit_patchcore import ViTPatchCore, SimplifiedViTPatchCore
from .spatial_patchcore import SpatialPatchCore, SimplifiedSpatialPatchCore
from .spatial_patchcore_v2 import SpatialPatchCoreV2, SimplifiedSpatialPatchCoreV2
from sklearn.neighbors import NearestNeighbors

logger = logging.getLogger(__name__)


class NormalModel:
    """正常模式模型 - 综合多种方法的正常模式估计
    
    支持四种模式:
    1. Golden Template: 基于模板匹配
    2. Feature-based: 基于传统特征空间的异常检测
    3. ViT-PatchCore: 基于 ViT 的 PatchCore 方法（推荐）
    4. Simplified-PatchCore: 简化版 PatchCore（不需要深度学习）
    """
    
    def __init__(self, config: Dict):
        """初始化正常模式模型
        
        Args:
            config: 配置字典
        """
        self.config = config
        normal_config = config.get("normal_model", {})
        
        self.method = normal_config.get("method", "vit_patchcore")  # 默认使用 ViT PatchCore
        
        # 两阶段检测参数
        patchcore_config = normal_config.get("patchcore", {})
        self.use_two_stage = patchcore_config.get("use_two_stage", False)
        self.coarse_threshold = patchcore_config.get("coarse_threshold", 0.3)
        self.dilation_kernel = patchcore_config.get("dilation_kernel", 50)
        
        # 初始化空间 PatchCore V2 模型（双层检测 - 最优推荐）
        if self.method in ["spatial_patchcore_v2", "spatial_patchcore", "patchcore"]:
            patchcore_config = normal_config.get("patchcore", {})
            try:
                self.patchcore = SpatialPatchCoreV2(
                    backbone=patchcore_config.get("backbone", "dino_vits16"),
                    patch_size=patchcore_config.get("patch_size", 16),
                    n_neighbors=patchcore_config.get("n_neighbors", 3),
                    min_samples=patchcore_config.get("min_samples", 5),
                    use_gpu=self.config.get("system", {}).get("use_gpu", True),
                    # 特征缓存
                    cache_dir=patchcore_config.get("cache_dir", None),
                    use_cache=patchcore_config.get("use_cache", True),
                    # 内存优化
                    max_image_size=patchcore_config.get("max_image_size", 448),
                    # 分块处理（保持高分辨率）
                    use_tiling=patchcore_config.get("use_tiling", False),
                    tile_size=patchcore_config.get("tile_size", 448),
                    tile_overlap=patchcore_config.get("tile_overlap", 64),
                    # 兼容旧配置
                    position_variance_threshold=patchcore_config.get("position_variance_threshold", 0.1),
                    image_outlier_threshold=patchcore_config.get("image_outlier_threshold", 2.0)
                )
                logger.info("✅ 使用位置对齐 PatchCore（Memory Bank + KNN 检测）")
            except Exception as e:
                logger.warning(f"⚠️ 无法加载 ViT 模型: {e}")
                logger.warning("使用简化版双层 PatchCore")
                self.patchcore = SimplifiedSpatialPatchCoreV2(
                    patch_size=patchcore_config.get("patch_size", 32),
                    n_neighbors=patchcore_config.get("n_neighbors", 3),
                    min_samples=patchcore_config.get("min_samples", 5),
                    # 兼容旧配置
                    position_variance_threshold=patchcore_config.get("position_variance_threshold", 0.1),
                    image_outlier_threshold=patchcore_config.get("image_outlier_threshold", 2.0)
                )
        # 兼容旧配置：vit_patchcore
        elif self.method == "vit_patchcore":
            logger.warning("⚠️ 'vit_patchcore' 方法无法检测训练集缺陷")
            logger.warning("建议使用 'spatial_patchcore' 方法")
            patchcore_config = normal_config.get("patchcore", {})
            try:
                self.patchcore = ViTPatchCore(
                    backbone=patchcore_config.get("backbone", "dino_vits16"),
                    patch_size=patchcore_config.get("patch_size", 16),
                    stride=patchcore_config.get("stride", 8),
                    n_neighbors=patchcore_config.get("n_neighbors", 9),
                    subsampling_ratio=patchcore_config.get("subsampling_ratio", 0.1),
                    use_gpu=self.config.get("system", {}).get("use_gpu", True)
                )
                logger.info("使用传统 ViT PatchCore 方法")
            except Exception as e:
                logger.warning(f"无法加载 ViT: {e}")
                self.patchcore = SimplifiedViTPatchCore(
                    patch_size=patchcore_config.get("patch_size", 32),
                    stride=patchcore_config.get("stride", 16),
                    n_neighbors=patchcore_config.get("n_neighbors", 9),
                    subsampling_ratio=patchcore_config.get("subsampling_ratio", 0.1)
                )
        else:
            self.patchcore = None
        
        # 初始化 Golden Template 模型
        if self.method in ["golden_template", "both"]:
            gt_config = normal_config.get("golden_template", {})
            self.golden_template = GoldenTemplateModel(
                aggregation=gt_config.get("aggregation", "median"),
                smooth_template=gt_config.get("smooth_template", True),
                gaussian_kernel=gt_config.get("gaussian_kernel", 5),
                gaussian_sigma=gt_config.get("gaussian_sigma", 1.0)
            )
        else:
            self.golden_template = None
        
        # 初始化基于特征的模型
        if self.method in ["feature_based", "both"]:
            feat_config = normal_config.get("feature_based", {})
            self.feature_extractor = FeatureExtractor(
                backbone=feat_config.get("backbone", "resnet50"),
                pretrained=feat_config.get("pretrained", True),
                patch_size=feat_config.get("patch_size", 64),
                patch_stride=feat_config.get("patch_stride", 32),
                feature_dim=feat_config.get("feature_dim", 2048)
            )
            self.normal_ratio = feat_config.get("normal_ratio", 0.9)
            self.normal_features = None
            self.knn = None
        else:
            self.feature_extractor = None
    
    def fit(self, images: List[np.ndarray], image_paths: Optional[List[str]] = None) -> None:
        """从正常图像集学习正常模式

        Args:
            images: 正常图像列表（已对齐和预处理）
            image_paths: 图像路径列表（用于缓存）
        """
        if not images:
            raise ValueError("图像列表为空")

        logger.info(f"使用 {len(images)} 张图像学习正常模式（方法: {self.method}）")

        # 训练 ViT PatchCore
        if self.patchcore is not None:
            logger.info("训练 ViT PatchCore 模型...")
            # 如果 patchcore 支持 image_paths 参数，传递它
            if hasattr(self.patchcore, 'fit') and 'image_paths' in self.patchcore.fit.__code__.co_varnames:
                self.patchcore.fit(images, image_paths=image_paths)
            else:
                self.patchcore.fit(images)
        
        # 训练 Golden Template
        if self.golden_template is not None:
            logger.info("训练 Golden Template 模型...")
            self.golden_template.fit(images)
        
        # 训练基于特征的模型
        if self.feature_extractor is not None:
            logger.info("训练基于特征的模型...")
            self._fit_feature_based(images)
        
        logger.info("正常模式学习完成")
    
    def _fit_feature_based(self, images: List[np.ndarray]) -> None:
        """训练基于特征的模型
        
        Args:
            images: 正常图像列表
        """
        # 提取所有图像的特征
        all_features = []
        
        for i, img in enumerate(images):
            features, positions = self.feature_extractor.extract_patch_features(img)
            all_features.append(features)
            
            if (i + 1) % 10 == 0:
                logger.info(f"已提取 {i+1}/{len(images)} 张图像的特征")
        
        # 合并所有特征
        all_features = np.vstack(all_features)
        logger.info(f"总共提取了 {len(all_features)} 个 patch 特征")
        
        # 选择最"正常"的特征（根据密度）
        # 使用 k 近邻密度估计
        n_neighbors = min(5, len(all_features) - 1)
        knn_temp = NearestNeighbors(n_neighbors=n_neighbors, algorithm='auto')
        knn_temp.fit(all_features)
        
        distances, _ = knn_temp.kneighbors(all_features)
        densities = -np.mean(distances, axis=1)  # 距离越小，密度越大
        
        # 选择密度最高的部分作为正常特征
        n_normal = int(len(all_features) * self.normal_ratio)
        normal_indices = np.argsort(densities)[-n_normal:]
        self.normal_features = all_features[normal_indices]
        
        # 构建 KNN 模型用于异常检测
        self.knn = NearestNeighbors(n_neighbors=1, algorithm='auto')
        self.knn.fit(self.normal_features)
        
        logger.info(f"选择了 {len(self.normal_features)} 个正常特征构建参考库")
    
    def predict(
        self,
        image: np.ndarray,
        return_heatmap: bool = True,
        image_index: int = 0
    ) -> Tuple[np.ndarray, Dict]:
        """预测图像的异常热图
        
        Args:
            image: 输入图像
            return_heatmap: 是否返回热图
            image_index: 图像索引（用于排除自己）
            
        Returns:
            (异常热图, 附加信息字典)
        """
        heatmaps = []
        info = {}
        
        # ViT PatchCore 方法（优先使用）
        if self.patchcore is not None:
            # 判断是否使用两阶段检测
            if self.use_two_stage and hasattr(self.patchcore, 'predict_two_stage'):
                pc_heatmap, pc_info = self.patchcore.predict_two_stage(
                    image, 
                    image_index=image_index,
                    coarse_threshold=self.coarse_threshold,
                    dilation_kernel=self.dilation_kernel
                )
                info["detection_mode"] = "two_stage"
            else:
                pc_heatmap, pc_info = self.patchcore.predict(image, image_index=image_index)
                info["detection_mode"] = "single_stage"
            
            heatmaps.append(pc_heatmap)
            info["patchcore_used"] = True
            info["patchcore_info"] = pc_info
        
        # Golden Template 方法
        if self.golden_template is not None:
            diff_metric = self.config.get("defect_mining", {}).get("difference_metric", "mse")
            gt_heatmap = self.golden_template.compute_difference(image, metric=diff_metric)
            heatmaps.append(gt_heatmap)
            info["golden_template_used"] = True
        
        # 基于特征的方法
        if self.feature_extractor is not None and self.knn is not None:
            feat_heatmap = self._predict_feature_based(image)
            heatmaps.append(feat_heatmap)
            info["feature_based_used"] = True
        
        # 合并热图
        if len(heatmaps) == 0:
            raise ValueError("没有可用的预测方法")
        elif len(heatmaps) == 1:
            final_heatmap = heatmaps[0]
        else:
            # 归一化后平均
            normalized_heatmaps = []
            for hm in heatmaps:
                hm_norm = (hm - hm.min()) / (hm.max() - hm.min() + 1e-8)
                normalized_heatmaps.append(hm_norm)
            final_heatmap = np.mean(normalized_heatmaps, axis=0)
        
        info["heatmap_shape"] = final_heatmap.shape
        
        return final_heatmap, info
    
    def _predict_feature_based(self, image: np.ndarray) -> np.ndarray:
        """使用基于特征的方法预测异常
        
        Args:
            image: 输入图像
            
        Returns:
            异常热图
        """
        # 提取特征
        features, positions = self.feature_extractor.extract_patch_features(image)
        
        # 计算到正常特征库的距离
        distances, _ = self.knn.kneighbors(features)
        anomaly_scores = distances.flatten()
        
        # 将分数映射回图像空间
        h, w = image.shape[:2]
        heatmap = np.zeros((h, w), dtype=np.float32)
        counts = np.zeros((h, w), dtype=np.float32)
        
        patch_size = self.feature_extractor.patch_size
        
        for (y, x), score in zip(positions, anomaly_scores):
            heatmap[y:y+patch_size, x:x+patch_size] += score
            counts[y:y+patch_size, x:x+patch_size] += 1
        
        # 平均
        heatmap = heatmap / (counts + 1e-8)
        
        return heatmap
    
    def predict_batch(
        self,
        images: List[np.ndarray]
    ) -> List[Tuple[np.ndarray, Dict]]:
        """批量预测
        
        Args:
            images: 图像列表
            
        Returns:
            预测结果列表 [(热图, 信息), ...]
        """
        # 如果使用空间 PatchCore，需要传递图像索引
        if self.patchcore is not None and hasattr(self.patchcore, 'spatial_features'):
            # 空间 PatchCore 可以批量预测训练集
            # 检查是否支持两阶段检测
            if self.use_two_stage and hasattr(self.patchcore, 'predict_two_stage'):
                logger.info("✅ 使用两阶段检测模式（低分辨率初筛 + 高分辨率精检）")
                results = []
                for i, img in enumerate(images):
                    heatmap, info = self.patchcore.predict_two_stage(
                        img, 
                        image_index=i,
                        coarse_threshold=self.coarse_threshold,
                        dilation_kernel=self.dilation_kernel
                    )
                    results.append((heatmap, info))
                return results
            else:
                return self.patchcore.predict_batch(images, use_two_stage=False)
        else:
            # 其他方法逐个预测
            results = []
            for i, img in enumerate(images):
                heatmap, info = self.predict(img, image_index=i)
                results.append((heatmap, info))
                
                if (i + 1) % 10 == 0:
                    logger.info(f"已预测 {i+1}/{len(images)} 张图像")
            
            return results
    
    def get_template(self) -> Optional[np.ndarray]:
        """获取黄金模板（如果存在）
        
        Returns:
            黄金模板或 None
        """
        if self.golden_template is not None:
            return self.golden_template.get_template()
        return None

