# 逐步调试指南

本指南将帮助您逐步调试系统的每个模块，确保每一步都正常工作。

---

## 🎯 调试流程总览

```
步骤 1: 图像对齐调试
    ↓
步骤 2: 黄金模板调试  
    ↓
步骤 3: 缺陷检测调试
    ↓
步骤 4: 完整流程测试
```

---

## 📍 步骤 1: 图像对齐调试

### 目标
确保批次内的所有图像都正确对齐到参考图像。

### 运行命令

```bash
python scripts/debug_alignment.py --batch_id 1
```

### 可选参数

```bash
# 只测试特定的对齐方法
python scripts/debug_alignment.py --batch_id 1 --methods orb sift

# 只测试前 5 张图像（加快速度）
python scripts/debug_alignment.py --batch_id 1 --max_images 5

# 指定输出目录
python scripts/debug_alignment.py --batch_id 1 --output_dir my_debug
```

### 输出文件

```
debug_outputs/alignment/1/
├── original/               # 原始图像
├── orb/                   # ORB 方法结果
│   ├── 00_reference.png
│   ├── 01_aligned_*.png       # 对齐后的图像
│   ├── 01_comparison.png      # 对齐前后对比
│   ├── 01_diff_before.png     # 对齐前差异
│   ├── 01_diff_after.png      # 对齐后差异
│   └── 01_overlay.png         # 红绿叠加图
├── sift/                  # SIFT 方法结果
├── ecc/                   # ECC 方法结果
└── alignment_report.txt   # 汇总报告
```

### 如何判断对齐是否成功？

#### ✅ 良好的对齐

1. **Comparison 图**: 对齐后的图像与原图位置一致
2. **Overlay 图**: 大部分区域显示为**青色**（红色+绿色），表示完美叠加
3. **Diff After 图**: 差异热图主要是**蓝色/绿色**（低差异）
4. **日志中的 MSE**: `MSE (对齐后)` < `MSE (对齐前)`，且改善程度 > 50%

#### ❌ 对齐失败

1. **Overlay 图**: 有明显的**红色或绿色边缘**
2. **Diff After 图**: 仍然有大量**黄色/红色区域**（高差异）
3. **日志显示**: 改善程度 < 0%（质量下降）

### 选择最佳方法

- **ORB**: 快速，适合轻微偏移（推荐首选）
- **SIFT**: 精度高，适合复杂变换（特征点多）
- **ECC**: 适合亮度变化大的情况
- **None**: 如果图像已经完美对齐，跳过对齐

### 更新配置

在 `configs/default_config.yaml` 中设置：

```yaml
alignment:
  method: "orb"  # 改为效果最好的方法
```

---

## 📍 步骤 2: 黄金模板调试

### 目标
验证黄金模板的质量，选择最佳的聚合方法和差异度量。

### 运行命令

```bash
python scripts/debug_template.py --batch_id 1
```

### 输出文件

```
debug_outputs/template/1/
├── reference.png          # 对齐参考图像
├── mean/                  # Mean 聚合方法
│   ├── golden_template.png
│   ├── mse/              # MSE 差异度量
│   │   ├── 00_diff_*.png
│   │   └── 00_comparison_*.png
│   └── mae/              # MAE 差异度量
├── median/                # Median 聚合方法
│   └── ...
└── template_report.txt    # 汇总报告
```

### 如何判断模板质量？

#### ✅ 良好的模板

1. **Golden Template 图**: 清晰锐利，无明显噪声或模糊
2. **Comparison 图**: 
   - 原图与模板非常相似
   - 差异图中，正常区域是**蓝色/绿色**
   - 差异图中，缺陷区域是**黄色/红色**
3. **日志统计**: 正常图像的 `mean` 和 `std` 较低（< 0.1）

#### ❌ 模板质量差

1. **Golden Template 图**: 模糊不清，有大量噪声
2. **Comparison 图**: 差异图到处都是高差异（红色）
3. **日志统计**: 所有图像的差异都很大

### 选择最佳组合

| 场景 | 推荐聚合方法 | 推荐差异度量 |
|------|------------|------------|
| 缺陷明显、噪声少 | **Median** | **MSE** |
| 缺陷细微、噪声多 | **Mean** | **MAE** |
| 有少量异常图像 | **Median** | **MSE** |
| 所有图像都正常 | **Mean** | **MSE** |

### 更新配置

在 `configs/default_config.yaml` 中设置：

```yaml
normal_model:
  method: "golden_template"
  golden_template:
    aggregation: "median"  # 或 "mean"

defect_mining:
  difference_metric: "mse"  # 或 "mae"
```

---

## 📍 步骤 3: 缺陷检测调试

### 目标
调整阈值、形态学操作和连通域参数，达到最佳检测效果。

### 运行命令

```bash
python scripts/debug_detection.py --batch_id 1
```

### 可选参数

```bash
# 测试特定图像
python scripts/debug_detection.py --batch_id 1 --test_image_idx 5
```

### 输出文件

```
debug_outputs/detection/1/<image_name>/
├── original.png                # 原始图像
├── heatmap.png                 # 异常热图
├── otsu_binary.png            # 不同阈值方法
├── p95_binary.png
├── p98_binary.png
├── fixed_0.3_binary.png
├── p95_none_morph.png         # 不同形态学操作
├── p95_light_morph.png
├── p95_medium_morph.png
├── p95_heavy_morph.png
├── p95_medium_loose_detection.png    # 不同连通域参数
├── p95_medium_normal_detection.png
└── p95_medium_strict_detection.png
```

### 参数调优策略

#### 问题 1: 检测到太多小噪点 🔴

**解决方案:**
```yaml
defect_mining:
  morphology:
    opening_kernel: 5      # 增大（从3增到5或7）
  connected_components:
    min_area: 100          # 增大（从50增到100）
```

#### 问题 2: 缺陷被分割成多个小块 🟡

**解决方案:**
```yaml
defect_mining:
  morphology:
    closing_kernel: 7      # 增大（从5增到7或9）
    dilation_iterations: 2 # 增大（从1增到2或3）
```

#### 问题 3: 检测不到缺陷 🔵

**解决方案:**
```yaml
defect_mining:
  thresholding:
    method: "percentile"
    percentile: 90         # 降低（从95降到90）
  connected_components:
    min_area: 20           # 减小（从50减到20）
```

#### 问题 4: 误检太多（正常区域被标记为缺陷）🟢

**解决方案:**
```yaml
defect_mining:
  thresholding:
    method: "percentile"
    percentile: 98         # 提高（从95提高到98）
  connected_components:
    min_area: 100          # 增大
    min_confidence: 0.5    # 提高（从0.3提高到0.5）
```

### 推荐配置组合

#### 保守策略（少误报，可能漏检）
```yaml
thresholding:
  method: "percentile"
  percentile: 98
morphology:
  opening_kernel: 5
  closing_kernel: 7
  dilation_iterations: 1
connected_components:
  min_area: 100
  min_confidence: 0.5
```

#### 激进策略（少漏检，可能误报）
```yaml
thresholding:
  method: "percentile"
  percentile: 90
morphology:
  opening_kernel: 3
  closing_kernel: 5
  dilation_iterations: 2
connected_components:
  min_area: 30
  min_confidence: 0.2
```

#### 平衡策略（推荐）
```yaml
thresholding:
  method: "percentile"
  percentile: 95
morphology:
  opening_kernel: 3
  closing_kernel: 5
  dilation_iterations: 1
connected_components:
  min_area: 50
  min_confidence: 0.3
```

---

## 📍 步骤 4: 完整流程测试

### 确认所有参数

在 `configs/default_config.yaml` 中检查：

```yaml
# 1. 对齐方法（从步骤1确定）
alignment:
  method: "orb"  # 您选择的方法

# 2. 正常模式（从步骤2确定）
normal_model:
  golden_template:
    aggregation: "median"

defect_mining:
  difference_metric: "mse"
  
  # 3. 检测参数（从步骤3确定）
  thresholding:
    method: "percentile"
    percentile: 95
  
  morphology:
    opening_kernel: 3
    closing_kernel: 5
    dilation_iterations: 1
  
  connected_components:
    min_area: 50
    min_confidence: 0.3
```

### 运行完整流程

```bash
# 单批次测试
python scripts/run_single.py --batch_id 1

# 所有批次
python scripts/run_batch.py
```

### 检查结果

```bash
# 查看伪标签
cat outputs/1/pseudo_labels.json

# 查看可视化结果
open outputs/1/visualizations/

# 查看日志
tail -f outputs/defect_mining.log
```

---

## 🔄 迭代优化流程

```
1. 运行完整流程
    ↓
2. 检查可视化结果
    ↓
3. 发现问题？
    ├─ 对齐问题 → 回到步骤1
    ├─ 模板问题 → 回到步骤2
    └─ 检测问题 → 回到步骤3
    ↓
4. 调整配置
    ↓
5. 重新运行
```

---

## 💡 调试技巧

### 1. 从小批次开始
- 先用 5-10 张图像测试
- 确认效果后再处理全部

### 2. 一次只改一个参数
- 方便定位问题
- 了解每个参数的影响

### 3. 保存多个配置文件
```bash
cp configs/default_config.yaml configs/config_v1.yaml
# 修改参数
cp configs/default_config.yaml configs/config_v2.yaml
# 对比效果
```

### 4. 使用日志
```bash
# 实时查看日志
tail -f outputs/defect_mining.log

# 搜索错误
grep "ERROR" outputs/defect_mining.log

# 搜索警告
grep "WARNING" outputs/defect_mining.log
```

### 5. 对比不同批次
- 不同批次可能需要不同参数
- 可以为每个批次创建独立配置

---

## 📊 效果评估标准

### 对齐效果
- ✅ 优秀: MSE 改善 > 70%
- ✅ 良好: MSE 改善 50-70%
- ⚠️  一般: MSE 改善 20-50%
- ❌ 失败: MSE 改善 < 20%

### 模板质量
- ✅ 优秀: 正常图像差异 < 0.05
- ✅ 良好: 正常图像差异 0.05-0.10
- ⚠️  一般: 正常图像差异 0.10-0.20
- ❌ 失败: 正常图像差异 > 0.20

### 检测效果
- ✅ 优秀: 准确率 > 90%
- ✅ 良好: 准确率 80-90%
- ⚠️  一般: 准确率 60-80%
- ❌ 失败: 准确率 < 60%

---

## 🆘 常见问题

### Q: 调试脚本报错？
**A**: 确保已安装所有依赖：
```bash
pip install -r requirements.txt
```

### Q: 输出目录在哪里？
**A**: 默认在 `debug_outputs/` 目录下，可以通过参数修改。

### Q: 如何快速测试？
**A**: 使用 `--max_images 5` 只测试前5张图像。

### Q: 参数太多，不知道从哪里开始？
**A**: 使用默认配置先跑一遍，然后根据结果针对性调整。

---

**祝调试顺利！** 🎉

