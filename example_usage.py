"""快速使用示例"""

import sys
from pathlib import Path

# 添加项目根目录到路径
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

def example_batch_processing():
    """批量处理示例"""
    print("=" * 80)
    print("示例 1: 批量处理所有批次")
    print("=" * 80)
    
    print("\n运行命令:")
    print("python scripts/run_batch.py --config configs/default_config.yaml")
    
    print("\n这将:")
    print("1. 自动扫描 data/ 下的所有子目录")
    print("2. 为每个批次独立处理")
    print("3. 生成伪标签和可视化结果到 outputs/")


def example_single_processing():
    """单批次处理示例"""
    print("\n" + "=" * 80)
    print("示例 2: 处理单个批次")
    print("=" * 80)
    
    print("\n运行命令:")
    print("python scripts/run_single.py --config configs/default_config.yaml --batch_id 1")
    
    print("\n这将:")
    print("1. 只处理 data/1/ 目录")
    print("2. 生成结果到 outputs/1/")


def example_custom_config():
    """自定义配置示例"""
    print("\n" + "=" * 80)
    print("示例 3: 使用自定义配置")
    print("=" * 80)
    
    print("\n步骤 1: 复制默认配置")
    print("cp configs/default_config.yaml configs/my_config.yaml")
    
    print("\n步骤 2: 编辑 my_config.yaml，例如:")
    print("""
# 修改对齐方法
alignment:
  method: "sift"  # 从 orb 改为 sift

# 修改阈值方法
defect_mining:
  thresholding:
    method: "percentile"
    percentile: 98  # 只保留前 2% 的异常区域
""")
    
    print("\n步骤 3: 运行")
    print("python scripts/run_batch.py --config configs/my_config.yaml")


def example_programmatic():
    """编程式使用示例"""
    print("\n" + "=" * 80)
    print("示例 4: 在 Python 代码中直接使用")
    print("=" * 80)
    
    code = """
import yaml
from pcb_data import BatchLoader
from preprocess import ImagePreprocessor
from models import NormalModel
from mining import DefectDetector

# 加载配置
with open('configs/default_config.yaml') as f:
    config = yaml.safe_load(f)

# 初始化组件
batch_loader = BatchLoader('data', 'outputs')
preprocessor = ImagePreprocessor(config)
normal_model = NormalModel(config)
detector = DefectDetector(config)

# 获取第一个批次
batch = batch_loader[0]

# 加载图像
from pcb_data.dataset import PCBDataset
dataset = PCBDataset(batch.image_paths)
images = dataset.get_all_images()

# 预处理
aligned_images, reference, _ = preprocessor.process(images)

# 学习正常模式
normal_model.fit(aligned_images)

# 检测缺陷
for img in aligned_images:
    heatmap, _ = normal_model.predict(img)
    defects, mask = detector.detect(heatmap)
    print(f"检测到 {len(defects)} 个缺陷")
"""
    
    print("\n" + code)


def main():
    """主函数"""
    print("\n")
    print("*" * 80)
    print("PCB 缺陷自动标注系统 - 使用示例")
    print("*" * 80)
    
    example_batch_processing()
    example_single_processing()
    example_custom_config()
    example_programmatic()
    
    print("\n" + "=" * 80)
    print("更多信息请参考 README.md")
    print("=" * 80)
    print("\n")


if __name__ == "__main__":
    main()

