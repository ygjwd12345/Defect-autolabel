"""批次数据加载器 - 遍历和管理多个 PCB 批次目录"""

import os
from pathlib import Path
from typing import List, Dict, Optional, Iterator
from dataclasses import dataclass
import logging

logger = logging.getLogger(__name__)


@dataclass
class PCBBatch:
    """PCB 批次数据结构
    
    Attributes:
        batch_id: 批次标识符（目录名）
        input_dir: 输入图像目录路径
        output_dir: 输出结果目录路径
        image_paths: 该批次所有图像的路径列表
        num_images: 图像数量
    """
    batch_id: str
    input_dir: Path
    output_dir: Path
    image_paths: List[Path]
    
    @property
    def num_images(self) -> int:
        """返回批次中的图像数量"""
        return len(self.image_paths)
    
    def __repr__(self) -> str:
        return f"PCBBatch(id={self.batch_id}, images={self.num_images})"


class BatchLoader:
    """批次加载器 - 自动遍历和管理多个 PCB 批次
    
    负责：
    1. 扫描数据根目录下的所有批次子目录
    2. 为每个批次创建对应的输出目录
    3. 收集每个批次的图像文件
    4. 提供批次迭代器
    """
    
    def __init__(
        self, 
        data_root: str,
        output_root: str,
        image_extensions: Optional[List[str]] = None
    ):
        """初始化批次加载器
        
        Args:
            data_root: 数据根目录路径（包含多个批次子目录）
            output_root: 输出根目录路径
            image_extensions: 支持的图像文件扩展名列表
        """
        self.data_root = Path(data_root)
        self.output_root = Path(output_root)
        
        if image_extensions is None:
            image_extensions = [".png", ".jpg", ".jpeg", ".bmp"]
        self.image_extensions = [ext.lower() for ext in image_extensions]
        
        # 验证数据根目录
        if not self.data_root.exists():
            raise ValueError(f"数据根目录不存在: {self.data_root}")
        
        # 创建输出根目录
        self.output_root.mkdir(parents=True, exist_ok=True)
        
        # 扫描所有批次
        self.batches = self._scan_batches()
        logger.info(f"发现 {len(self.batches)} 个批次目录")
    
    def _scan_batches(self) -> List[PCBBatch]:
        """扫描数据根目录下的所有批次子目录
        
        Returns:
            批次列表
        """
        batches = []
        
        # 遍历数据根目录下的所有子目录
        for item in sorted(self.data_root.iterdir()):
            if not item.is_dir():
                continue
            
            # 跳过隐藏目录
            if item.name.startswith('.'):
                continue
            
            batch_id = item.name
            input_dir = item
            output_dir = self.output_root / batch_id
            
            # 收集该批次的所有图像文件
            image_paths = self._collect_images(input_dir)
            
            if len(image_paths) == 0:
                logger.warning(f"批次 '{batch_id}' 中未发现任何图像文件，跳过")
                continue
            
            # 创建输出目录结构
            self._create_output_structure(output_dir)
            
            batch = PCBBatch(
                batch_id=batch_id,
                input_dir=input_dir,
                output_dir=output_dir,
                image_paths=image_paths
            )
            batches.append(batch)
            
            logger.info(f"加载批次 '{batch_id}': {len(image_paths)} 张图像")
        
        return batches
    
    def _collect_images(self, directory: Path) -> List[Path]:
        """收集目录中的所有图像文件
        
        Args:
            directory: 目标目录
            
        Returns:
            图像路径列表（已排序）
        """
        image_paths = []
        
        for file_path in directory.iterdir():
            if file_path.is_file() and file_path.suffix.lower() in self.image_extensions:
                image_paths.append(file_path)
        
        return sorted(image_paths)
    
    def _create_output_structure(self, output_dir: Path) -> None:
        """创建批次输出目录结构
        
        Args:
            output_dir: 批次输出目录
        """
        # 创建子目录
        (output_dir / "heatmaps").mkdir(parents=True, exist_ok=True)
        (output_dir / "masks").mkdir(parents=True, exist_ok=True)
        (output_dir / "visualizations").mkdir(parents=True, exist_ok=True)
    
    def get_batch(self, batch_id: str) -> Optional[PCBBatch]:
        """根据批次 ID 获取批次对象
        
        Args:
            batch_id: 批次标识符
            
        Returns:
            批次对象，如果不存在则返回 None
        """
        for batch in self.batches:
            if batch.batch_id == batch_id:
                return batch
        return None
    
    def get_all_batches(self) -> List[PCBBatch]:
        """获取所有批次
        
        Returns:
            所有批次的列表
        """
        return self.batches
    
    def __iter__(self) -> Iterator[PCBBatch]:
        """迭代所有批次"""
        return iter(self.batches)
    
    def __len__(self) -> int:
        """返回批次总数"""
        return len(self.batches)
    
    def __getitem__(self, index: int) -> PCBBatch:
        """通过索引访问批次"""
        return self.batches[index]
    
    def get_summary(self) -> Dict[str, int]:
        """获取所有批次的统计摘要
        
        Returns:
            包含批次数量和总图像数量的字典
        """
        total_images = sum(batch.num_images for batch in self.batches)
        return {
            "num_batches": len(self.batches),
            "total_images": total_images,
            "avg_images_per_batch": total_images // len(self.batches) if self.batches else 0
        }

