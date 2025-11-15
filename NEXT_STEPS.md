# 下一步调试步骤

## ✅ 已完成：图像对齐

**测试结果**：
- ✅ 对齐方法：**SIFT** 效果最好
- ✅ 参考图像：**第一张图像** 效果最好
- ✅ 配置已固定

**当前配置**：
```yaml
alignment:
  method: "sift"
  use_first_as_reference: true
```

---

## 📍 当前位置：步骤 2 - 黄金模板调试

现在对齐效果已经确认，下一步是测试黄金模板生成。

### 立即执行

```bash
# 步骤 2: 黄金模板调试
python scripts/debug_template.py --batch_id 1
```

### 查看结果

```bash
# 打开输出目录
open debug_outputs/template/1/

# 关键文件
open debug_outputs/template/1/median/golden_template.png  # 中值模板
open debug_outputs/template/1/mean/golden_template.png    # 均值模板

# 查看差异图
open debug_outputs/template/1/median/mse/
open debug_outputs/template/1/median/mae/
```

### 需要判断

1. **查看黄金模板**
   - ✅ 应该清晰、无明显噪声
   - ✅ 能看清 PCB 的细节

2. **查看差异图**
   - ✅ 正常区域应该是蓝色/绿色（低差异）
   - ✅ 缺陷区域应该是黄色/红色（高差异）

3. **选择最佳方法**
   - 对比 `mean` vs `median`
   - 对比 `mse` vs `mae`

---

## 📍 步骤 3 - 缺陷检测调试

模板确认后，继续调试检测参数。

### 执行命令

```bash
# 步骤 3: 缺陷检测调试
python scripts/debug_detection.py --batch_id 1
```

### 查看结果

```bash
# 打开输出目录
open debug_outputs/detection/1/

# 查看不同阈值方法
open debug_outputs/detection/1/*/otsu_binary.png
open debug_outputs/detection/1/*/p95_binary.png
open debug_outputs/detection/1/*/p98_binary.png

# 查看最终检测结果
open debug_outputs/detection/1/*/p95_medium_normal_detection.png
```

### 需要判断

1. **阈值是否合适**
   - 太多噪点 → 提高阈值
   - 检测不到 → 降低阈值

2. **形态学操作是否合适**
   - 缺陷分割 → 增大 closing
   - 太多噪点 → 增大 opening

3. **连通域参数是否合适**
   - 调整 min_area 和 min_confidence

---

## 📍 步骤 4 - 完整流程测试

所有参数确认后，运行完整流程。

### 执行命令

```bash
# 步骤 4: 完整流程测试
python scripts/run_single.py --batch_id 1
```

### 查看结果

```bash
# 查看可视化结果
open outputs/1/visualizations/

# 查看伪标签
cat outputs/1/pseudo_labels.json | python -m json.tool | head -100

# 查看统计
echo "检测到的缺陷数量："
grep -o '"defect_id"' outputs/1/pseudo_labels.json | wc -l

# 查看日志
tail -50 outputs/defect_mining.log
```

---

## 🔄 快速调试流程（一次执行所有步骤）

```bash
# 一行命令执行步骤 2-4
python scripts/debug_template.py --batch_id 1 && \
echo -e "\n✅ 模板调试完成，按回车继续检测调试..." && read && \
python scripts/debug_detection.py --batch_id 1 && \
echo -e "\n✅ 检测调试完成，按回车运行完整流程..." && read && \
python scripts/run_single.py --batch_id 1 && \
echo -e "\n✅ 完整流程完成！" && \
open outputs/1/visualizations/
```

---

## ⚙️ 常见参数调整

### 如果模板太模糊

```yaml
# configs/default_config.yaml
normal_model:
  golden_template:
    aggregation: "median"  # 尝试 median
    smooth_template: false  # 关闭平滑
```

### 如果检测到太多噪点

```yaml
defect_mining:
  thresholding:
    percentile: 98  # 提高到 98
  connected_components:
    min_area: 100   # 增大到 100
```

### 如果检测不到缺陷

```yaml
defect_mining:
  thresholding:
    percentile: 90  # 降低到 90
  connected_components:
    min_area: 30    # 减小到 30
```

---

## 📊 预期结果

### 步骤 2 完成后应该看到：
- ✅ 清晰的黄金模板
- ✅ 差异图中正常区域为蓝绿色
- ✅ 差异图中缺陷区域为黄红色

### 步骤 3 完成后应该看到：
- ✅ 合适的二值化结果
- ✅ 缺陷区域被正确标记
- ✅ 少量或没有噪点

### 步骤 4 完成后应该看到：
- ✅ 可视化结果中缺陷被正确标注
- ✅ 伪标签文件包含所有检测到的缺陷
- ✅ 统计信息合理

---

## 💡 调试技巧

### 1. 每次只改一个参数
```bash
# 修改参数
vim configs/default_config.yaml

# 重新运行
python scripts/run_single.py --batch_id 1

# 对比结果
```

### 2. 使用不同图像测试检测
```bash
# 测试第 0 张图像
python scripts/debug_detection.py --batch_id 1 --test_image_idx 0

# 测试第 5 张图像
python scripts/debug_detection.py --batch_id 1 --test_image_idx 5

# 对比不同图像的检测效果
```

### 3. 保存不同的配置版本
```bash
# 保存当前配置
cp configs/default_config.yaml configs/config_v1.yaml

# 实验新参数
vim configs/default_config.yaml

# 如果效果不好，恢复
cp configs/config_v1.yaml configs/default_config.yaml
```

---

## 🎯 当前任务

**立即执行**：

```bash
# 开始步骤 2
python scripts/debug_template.py --batch_id 1
```

**预计时间**：3-5 分钟

**下一步**：查看模板质量，选择最佳聚合方法和差异度量

---

**开始调试！** 🚀

