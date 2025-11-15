# 快速调试指南

## 🎯 一键启动调试

使用交互式调试脚本：

```bash
./debug_start.sh 1
```

然后根据菜单选择要调试的步骤。

---

## 📋 调试步骤速查

### 步骤 1: 图像对齐调试 ⏱️ 约 2-5 分钟

```bash
python scripts/debug_alignment.py --batch_id 1
```

**检查点:**
- ✅ 查看 `overlay.png` 是否为青色
- ✅ 查看 `diff_after.png` 差异是否减少
- ✅ 日志中 MSE 改善程度 > 50%

**如果对齐失败:**
```bash
# 尝试其他方法
python scripts/debug_alignment.py --batch_id 1 --methods sift ecc
```

**配置更新:**
```yaml
# configs/default_config.yaml
alignment:
  method: "orb"  # 改为效果最好的方法
```

---

### 步骤 2: 黄金模板调试 ⏱️ 约 3-8 分钟

```bash
python scripts/debug_template.py --batch_id 1
```

**检查点:**
- ✅ `golden_template.png` 清晰无噪声
- ✅ 差异图中正常区域为蓝色/绿色
- ✅ 缺陷区域为黄色/红色

**配置更新:**
```yaml
# configs/default_config.yaml
normal_model:
  golden_template:
    aggregation: "median"  # 或 "mean"

defect_mining:
  difference_metric: "mse"  # 或 "mae"
```

---

### 步骤 3: 缺陷检测调试 ⏱️ 约 2-5 分钟

```bash
python scripts/debug_detection.py --batch_id 1
```

**常见问题快速解决:**

#### 😫 问题: 太多小噪点
```yaml
morphology:
  opening_kernel: 5    # ↑ 增大
connected_components:
  min_area: 100        # ↑ 增大
```

#### 😫 问题: 缺陷被分割
```yaml
morphology:
  closing_kernel: 7    # ↑ 增大
  dilation_iterations: 2  # ↑ 增大
```

#### 😫 问题: 检测不到缺陷
```yaml
thresholding:
  percentile: 90       # ↓ 降低
connected_components:
  min_area: 20         # ↓ 减小
```

#### 😫 问题: 误检太多
```yaml
thresholding:
  percentile: 98       # ↑ 提高
connected_components:
  min_confidence: 0.5  # ↑ 提高
```

---

### 步骤 4: 完整流程测试 ⏱️ 约 5-15 分钟

```bash
python scripts/run_single.py --batch_id 1
```

**查看结果:**
```bash
# 查看可视化
open outputs/1/visualizations/

# 查看伪标签
cat outputs/1/pseudo_labels.json | head -50

# 查看日志
tail -50 outputs/defect_mining.log
```

---

## 🔄 快速迭代流程

```bash
# 1. 第一次运行（使用默认配置）
python scripts/run_single.py --batch_id 1

# 2. 发现问题，调试对应模块
python scripts/debug_detection.py --batch_id 1

# 3. 修改配置
vim configs/default_config.yaml

# 4. 重新测试
python scripts/run_single.py --batch_id 1

# 5. 重复 2-4 直到满意
```

---

## 💡 实用技巧

### 1. 快速测试（只处理 5 张图像）
```bash
python scripts/debug_alignment.py --batch_id 1 --max_images 5
```

### 2. 测试特定图像
```bash
python scripts/debug_detection.py --batch_id 1 --test_image_idx 3
```

### 3. 并行对比多种方法
```bash
# 对齐方法对比
python scripts/debug_alignment.py --batch_id 1 --methods orb sift ecc

# 然后查看 debug_outputs/alignment/1/ 下的各个子目录
```

### 4. 保存配置版本
```bash
# 保存当前配置为 v1
cp configs/default_config.yaml configs/config_v1.yaml

# 修改参数后保存为 v2
cp configs/default_config.yaml configs/config_v2.yaml

# 使用特定配置运行
python scripts/run_single.py --config configs/config_v1.yaml --batch_id 1
```

---

## 📊 结果判断标准

### 对齐质量
| MSE 改善 | 评级 |
|---------|------|
| > 70%   | ⭐⭐⭐ 优秀 |
| 50-70%  | ⭐⭐ 良好 |
| 20-50%  | ⭐ 一般 |
| < 20%   | ❌ 失败 |

### 模板质量
| 正常图像差异 | 评级 |
|------------|------|
| < 0.05     | ⭐⭐⭐ 优秀 |
| 0.05-0.10  | ⭐⭐ 良好 |
| 0.10-0.20  | ⭐ 一般 |
| > 0.20     | ❌ 失败 |

### 检测准确率
| 准确率 | 评级 |
|-------|------|
| > 90% | ⭐⭐⭐ 优秀 |
| 80-90%| ⭐⭐ 良好 |
| 60-80%| ⭐ 一般 |
| < 60% | ❌ 需优化 |

---

## 🎨 可视化文件速查

| 文件类型 | 用途 | 关键信息 |
|---------|------|---------|
| `overlay.png` | 检查对齐 | 青色=对齐好，红绿边缘=未对齐 |
| `diff_after.png` | 对齐质量 | 蓝绿色=差异小，黄红色=差异大 |
| `golden_template.png` | 模板质量 | 清晰=好，模糊=差 |
| `comparison.png` | 差异分布 | 正常区域蓝绿，缺陷黄红 |
| `detection.png` | 检测结果 | 检查bbox位置和数量 |
| `grid.png` | 全流程对比 | 一目了然看所有步骤 |

---

## ⏱️ 时间预估

| 批次大小 | 步骤1 | 步骤2 | 步骤3 | 步骤4 | 总计 |
|---------|------|------|------|------|------|
| 10 张   | 2分钟 | 3分钟 | 2分钟 | 5分钟 | **12分钟** |
| 20 张   | 3分钟 | 5分钟 | 3分钟 | 8分钟 | **19分钟** |
| 50 张   | 8分钟 | 12分钟| 5分钟 | 20分钟| **45分钟** |

---

## 🆘 遇到问题？

### 报错: ModuleNotFoundError
```bash
pip install -r requirements.txt
```

### 报错: No module named 'torch'
```bash
# 特征提取需要 PyTorch（可选）
pip install torch torchvision

# 或者在配置中禁用
# normal_model.method: "golden_template"
```

### 找不到批次
```bash
# 检查数据目录
ls -la data/

# 确保目录名匹配
python scripts/debug_alignment.py --batch_id 1  # 对应 data/1/
```

### 输出目录权限问题
```bash
# 创建输出目录
mkdir -p outputs debug_outputs

# 设置权限
chmod 755 outputs debug_outputs
```

---

## 📚 更多信息

- 📖 完整调试指南: `DEBUG_GUIDE.md`
- 📖 完整使用文档: `README.md`
- 💻 代码示例: `example_usage.py`

---

**开始调试吧！** 🚀

```bash
./debug_start.sh 1
```

