# 快速启动指南

## 🚀 5 分钟上手

### 步骤 1: 安装依赖

```bash
cd /Users/yangguanglei/Desktop/project/Defect-autolabel
pip install -r requirements.txt
```

### 步骤 2: 查看数据结构

您的数据已经准备好了：

```
data/
├── 1/    # 13 张 PCB 图像
└── 2/    # 8 张 PCB 图像
```

### 步骤 3: 运行批量处理

处理所有批次（1 和 2）：

```bash
python scripts/run_batch.py
```

这将自动：
- ✅ 对齐每个批次内的图像
- ✅ 学习正常模式
- ✅ 检测缺陷
- ✅ 生成伪标签
- ✅ 创建可视化结果

### 步骤 4: 查看结果

处理完成后，检查输出目录：

```bash
ls -R outputs/
```

您会看到：

```
outputs/
├── 1/
│   ├── heatmaps/              # 异常热图
│   ├── masks/                 # 缺陷 mask
│   ├── visualizations/        # 可视化结果
│   ├── pseudo_labels.json     # 伪标签
│   ├── golden_template.png    # 黄金模板
│   └── reference_template.png # 参考图像
├── 2/
│   └── ... (同上)
├── summary.json               # 所有批次的汇总
└── defect_mining.log         # 详细日志
```

### 步骤 5: 查看伪标签

```bash
cat outputs/1/pseudo_labels.json
```

您会看到类似这样的结构：

```json
{
  "batch_id": "1",
  "num_images": 13,
  "num_defects": 25,
  "labels": [
    {
      "image_id": "Pic_20250928172134703.png",
      "defect_id": 0,
      "bbox": [120, 80, 45, 30],
      "mask": "masks/Pic_20250928172134703_00.png",
      "score": 0.92,
      "area": 1350
    },
    ...
  ]
}
```

## 🎯 只处理单个批次

如果只想处理批次 1：

```bash
python scripts/run_single.py --batch_id 1
```

## ⚙️ 调整参数

如果检测结果不理想，可以调整配置：

### 1. 修改对齐方法

编辑 `configs/default_config.yaml`:

```yaml
alignment:
  method: "sift"  # 改为 sift 或 ecc
```

### 2. 调整阈值

```yaml
defect_mining:
  thresholding:
    method: "percentile"  # 改为百分位数
    percentile: 95        # 只保留前 5% 的异常区域
  
  connected_components:
    min_area: 100         # 增大最小缺陷面积
    min_confidence: 0.5   # 提高最小置信度
```

### 3. 重新运行

```bash
python scripts/run_batch.py
```

## 📊 理解输出

### 可视化文件

- **`*_viz.png`**: 在原图上绘制检测框和置信度
- **`*_heatmap.png`**: 彩色异常热图
- **`*_grid.png`**: 对比网格（原图 + 热图 + 检测 + mask）

### Mask 文件

- 每个检测到的缺陷都有独立的 mask 图像
- 命名格式: `{image_name}_{defect_id}.png`
- 白色区域 (255) = 缺陷，黑色区域 (0) = 正常

### 伪标签格式

#### JSON 格式 (`pseudo_labels.json`)
- 最通用的格式
- 包含完整信息（bbox、mask路径、置信度、面积等）

#### COCO 格式 (`pseudo_labels_coco.json`)
- 兼容 COCO 数据集格式
- 可直接用于训练目标检测模型

#### YOLO 格式 (`yolo_labels/*.txt`)
- 兼容 YOLO 格式
- 每张图像一个 txt 文件

## 🔧 常见调整

### 检测到太多误报？

```yaml
# 方法 1: 提高置信度阈值
connected_components:
  min_confidence: 0.6  # 从 0.3 提高到 0.6

# 方法 2: 增大最小面积
connected_components:
  min_area: 200  # 从 50 提高到 200

# 方法 3: 使用更严格的阈值
thresholding:
  method: "percentile"
  percentile: 98  # 只保留前 2%
```

### 检测不到缺陷？

```yaml
# 方法 1: 降低置信度阈值
connected_components:
  min_confidence: 0.2  # 从 0.3 降低到 0.2

# 方法 2: 减小最小面积
connected_components:
  min_area: 20  # 从 50 降低到 20

# 方法 3: 使用更宽松的阈值
thresholding:
  method: "percentile"
  percentile: 90  # 保留前 10%
```

### 图像对齐失败？

```yaml
# 方法 1: 尝试不同的对齐算法
alignment:
  method: "ecc"  # 试试 ecc 或 sift

# 方法 2: 跳过对齐（如果图像已经对齐）
alignment:
  method: "none"
```

## 📝 查看日志

详细的运行日志保存在：

```bash
tail -f outputs/defect_mining.log
```

## 💡 下一步

1. **查看可视化结果**：打开 `outputs/*/visualizations/` 中的图像
2. **分析伪标签**：检查 `pseudo_labels.json` 的质量
3. **调整参数**：根据结果优化配置文件
4. **训练模型**：使用生成的伪标签训练监督模型

## 🆘 需要帮助？

- 查看完整文档：`README.md`
- 查看示例代码：`example_usage.py`
- 查看更新日志：`CHANGELOG.md`

---

**祝您使用愉快！** 🎉

