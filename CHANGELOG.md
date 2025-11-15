# 更新日志

## [1.0.0] - 2024-11-14

### 新增功能
- ✅ 完整的无监督缺陷挖掘系统
- ✅ 支持多批次独立处理
- ✅ 多种图像对齐方法（ORB、SIFT、ECC、模板匹配）
- ✅ Golden Template 正常模式估计
- ✅ 基于特征的正常模式估计（支持预训练模型）
- ✅ 自动缺陷检测和定位
- ✅ 伪标签生成（JSON、COCO、YOLO 格式）
- ✅ 完整的可视化功能
- ✅ 批量处理和单批次处理脚本
- ✅ 详细的配置系统
- ✅ 完善的日志记录

### 模块说明

#### pcb_data/
- `batch_loader.py`: 批次加载和管理
- `dataset.py`: 图像数据集类

#### preprocess/
- `aligner.py`: 图像对齐（支持多种算法）
- `preprocessor.py`: 预处理流程整合

#### models/
- `golden_template.py`: 黄金模板模型
- `feature_extractor.py`: 特征提取器
- `normal_model.py`: 正常模式估计模型

#### mining/
- `defect_detector.py`: 缺陷检测器
- `pseudo_label_generator.py`: 伪标签生成器

#### viz/
- `visualizer.py`: 可视化工具

#### scripts/
- `run_batch.py`: 批量处理脚本
- `run_single.py`: 单批次处理脚本

### 配置文件
- `configs/default_config.yaml`: 完整的默认配置

### 文档
- `README.md`: 详细使用文档
- `example_usage.py`: 使用示例
- `requirements.txt`: 依赖包列表

