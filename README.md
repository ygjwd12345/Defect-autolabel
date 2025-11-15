# PCB 缺陷自动标注系统

一个完整的**无监督缺陷挖掘 + 自动伪标签生成**系统，用于处理多个 PCB 批次目录。

## 📋 项目特点

- ✅ **批次独立处理**：每个批次目录独立建模，互不干扰
- ✅ **无需标注数据**：完全无监督，自动挖掘缺陷
- ✅ **多种对齐方法**：支持 ORB、SIFT、ECC、模板匹配
- ✅ **灵活的正常模式估计**：Golden Template + 特征空间方法
- ✅ **完整的伪标签输出**：JSON、COCO、YOLO 格式
- ✅ **可视化结果**：自动生成热图、检测结果、对比网格图
- ✅ **高度可配置**：所有参数通过 YAML 配置文件管理

## 🏗️ 项目结构

```
Defect-autolabel/
├── configs/                    # 配置文件目录
│   └── default_config.yaml    # 默认配置
├── pcb_data/                   # 数据加载模块
│   ├── __init__.py
│   ├── batch_loader.py        # 批次加载器
│   └── dataset.py             # 数据集类
├── preprocess/                 # 预处理模块
│   ├── __init__.py
│   ├── aligner.py             # 图像对齐
│   └── preprocessor.py        # 预处理器
├── models/                     # 正常模式估计模块
│   ├── __init__.py
│   ├── golden_template.py     # 黄金模板模型
│   ├── feature_extractor.py   # 特征提取器
│   └── normal_model.py        # 正常模式模型
├── mining/                     # 缺陷挖掘模块
│   ├── __init__.py
│   ├── defect_detector.py     # 缺陷检测器
│   └── pseudo_label_generator.py  # 伪标签生成器
├── viz/                        # 可视化模块
│   ├── __init__.py
│   └── visualizer.py          # 可视化工具
├── scripts/                    # 运行脚本
│   ├── run_batch.py           # 批量处理脚本
│   └── run_single.py          # 单批次处理脚本
├── data/                       # 数据目录（用户提供）
│   ├── 1/                     # 批次 1
│   ├── 2/                     # 批次 2
│   └── ...
├── outputs/                    # 输出目录（自动生成）
│   ├── 1/                     # 批次 1 的结果
│   ├── 2/                     # 批次 2 的结果
│   └── summary.json           # 汇总统计
├── requirements.txt            # 依赖包列表
└── README.md                   # 本文件
```

## 📦 安装

### 1. 克隆或下载项目

```bash
cd /Users/yangguanglei/Desktop/project/Defect-autolabel
```

### 2. 安装依赖

```bash
pip install -r requirements.txt
```

### 3. （可选）安装深度学习依赖

如果需要使用预训练模型进行特征提取，请安装 PyTorch：

```bash
pip install torch torchvision
```

## 🚀 快速开始

### 准备数据

将您的 PCB 图像按批次组织到 `data/` 目录下：

```
data/
├── 1/          # 第一批 PCB（同型号）
│   ├── img1.png
│   ├── img2.png
│   └── ...
├── 2/          # 第二批 PCB（同型号）
│   ├── img1.png
│   └── ...
└── 3/
    └── ...
```

### 运行批量处理

处理 `data/` 下的所有批次：

```bash
python scripts/run_batch.py --config configs/default_config.yaml
```

### 运行单批次处理

只处理特定批次（例如批次 `1`）：

```bash
python scripts/run_single.py --config configs/default_config.yaml --batch_id 1
```

### 自定义数据路径

```bash
python scripts/run_batch.py \
    --config configs/default_config.yaml \
    --data_root /path/to/your/data \
    --output_root /path/to/output
```

## 📊 输出结果

每个批次处理完成后，会在 `outputs/<batch_id>/` 下生成以下内容：

```
outputs/1/
├── heatmaps/                    # 异常热图
│   ├── img1_heatmap.png
│   └── ...
├── masks/                       # 缺陷 mask
│   ├── img1_00.png             # img1 的第 0 个缺陷
│   ├── img1_01.png             # img1 的第 1 个缺陷
│   └── ...
├── visualizations/              # 可视化结果
│   ├── img1_viz.png            # 检测结果可视化
│   ├── img1_grid.png           # 对比网格图
│   └── ...
├── yolo_labels/                 # YOLO 格式标签（如果启用）
│   ├── img1.txt
│   └── ...
├── pseudo_labels.json           # 伪标签（JSON 格式）
├── pseudo_labels_coco.json      # 伪标签（COCO 格式）
├── reference_template.png       # 对齐参考图像
└── golden_template.png          # 黄金模板
```

### 伪标签格式示例

**pseudo_labels.json**:

```json
{
  "batch_id": "1",
  "num_images": 13,
  "num_defects": 25,
  "labels": [
    {
      "image_id": "img1.png",
      "defect_id": 0,
      "bbox": [120, 80, 45, 30],
      "mask": "masks/img1_00.png",
      "score": 0.92,
      "area": 1350,
      "centroid": [142.5, 95.0]
    },
    ...
  ]
}
```

## ⚙️ 配置说明

### 主要配置项

编辑 `configs/default_config.yaml` 来调整参数：

#### 1. 数据路径
```yaml
data:
  root_dir: "data"           # 输入数据根目录
  output_dir: "outputs"      # 输出结果根目录
```

#### 2. 图像对齐方法
```yaml
alignment:
  method: "orb"              # 对齐方法: orb, sift, ecc, template, none
```

#### 3. 正常模式估计
```yaml
normal_model:
  method: "golden_template"  # golden_template, feature_based, both
  golden_template:
    aggregation: "median"    # mean 或 median
```

#### 4. 缺陷检测阈值
```yaml
defect_mining:
  thresholding:
    method: "otsu"           # otsu, adaptive, percentile, fixed
  connected_components:
    min_area: 50             # 最小缺陷面积（像素）
    min_confidence: 0.3      # 最小置信度
```

## 🔬 算法原理

### 处理流程

```
输入图像 
    ↓
1. 预处理（归一化、CLAHE）
    ↓
2. 图像对齐（ORB/SIFT/ECC）
    ↓
3. 正常模式估计
   ├─ Golden Template: 计算中值/均值图像
   └─ Feature-based: 构建正常特征库
    ↓
4. 异常检测
   ├─ 计算差异热图
   └─ 或计算特征距离
    ↓
5. 缺陷定位
   ├─ 阈值化
   ├─ 形态学操作
   └─ 连通域分析
    ↓
6. 伪标签生成
   └─ 输出 bbox、mask、置信度
```

### Golden Template 方法

1. **原理**：假设大多数图像是正常的，通过聚合（中值/均值）构建"黄金模板"
2. **优点**：简单高效，适合高度一致的 PCB
3. **差异度量**：MSE、MAE、SSIM

### Feature-based 方法

1. **原理**：使用预训练 CNN 提取特征，构建正常特征库
2. **异常检测**：计算测试特征到正常特征的最近邻距离
3. **优点**：更鲁棒，适合复杂场景

## 📈 性能优化建议

### 1. 图像对齐

- 如果 PCB 已精确对齐，设置 `alignment.method: "none"` 跳过对齐
- 对于轻微偏移，使用 `orb` 或 `ecc`
- 对于严重偏移或旋转，使用 `sift`

### 2. 特征提取

- 默认使用传统特征（HOG + 统计特征），速度快
- 如需更高精度，安装 PyTorch 并设置 `normal_model.method: "both"`

### 3. 批次大小

- 建议每个批次包含 20-100 张图像
- 图像过少可能导致模板不稳定
- 图像过多会增加处理时间

## 🛠️ 扩展开发

### 添加新的对齐方法

在 `preprocess/aligner.py` 中添加新方法：

```python
def _align_with_custom(self, image, reference):
    # 实现自定义对齐算法
    ...
    return aligned_image
```

### 添加新的特征提取器

在 `models/feature_extractor.py` 中添加：

```python
def _init_custom_model(self):
    # 加载自定义模型
    self.model = ...
```

### 自定义差异度量

在 `models/golden_template.py` 中扩展 `compute_difference` 方法。

## 🐛 常见问题

### Q1: 提示找不到模块？
**A**: 确保在项目根目录运行脚本，或检查 Python 路径。

### Q2: 对齐失败？
**A**: 
- 尝试其他对齐方法（ORB → SIFT → ECC）
- 检查图像是否有足够的特征点
- 考虑手动预对齐图像

### Q3: 检测到太多误报？
**A**: 
- 提高 `min_confidence` 阈值
- 增大 `min_area` 过滤小区域
- 调整 `thresholding.method` 或 `percentile`

### Q4: 检测不到缺陷？
**A**: 
- 降低 `min_confidence` 阈值
- 尝试 `thresholding.method: "percentile"` 并调整 `percentile`
- 检查图像对齐是否正确

## 📝 日志

所有运行日志保存在 `outputs/defect_mining.log`，可通过配置文件修改：

```yaml
system:
  log_level: "INFO"           # DEBUG, INFO, WARNING, ERROR
  log_file: "outputs/defect_mining.log"
```

## 📄 许可证

本项目仅供学习和研究使用。

## 👥 贡献

欢迎提交 Issue 和 Pull Request！

## 📧 联系方式

如有问题，请通过 GitHub Issues 联系。

---

**祝您使用愉快！** 🎉

