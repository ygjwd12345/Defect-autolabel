# 命令行使用指南

所有命令都可以直接在终端执行。

---

## 🚀 快速开始

### 1. 安装依赖
```bash
cd /Users/yangguanglei/Desktop/project/Defect-autolabel
pip install -r requirements.txt
```

---

## 📍 逐步调试命令

### 步骤 1: 图像对齐调试

```bash
# 测试批次 1 的图像对齐（测试 ORB、SIFT、ECC 三种方法）
python scripts/debug_alignment.py --batch_id 1 --methods orb sift ecc

# 只测试 ORB 方法
python scripts/debug_alignment.py --batch_id 1 --methods orb

# 只测试前 5 张图像（快速测试）
python scripts/debug_alignment.py --batch_id 1 --methods orb --max_images 5

# 测试批次 2
python scripts/debug_alignment.py --batch_id 2
```

**查看结果：**
```bash
# 打开输出目录
open debug_outputs/alignment/1/

# 或手动查看关键文件
open debug_outputs/alignment/1/orb/01_overlay.png
open debug_outputs/alignment/1/orb/01_comparison.png
```

**下一步：** 根据结果选择最佳对齐方法，更新配置文件

---

### 步骤 2: 黄金模板调试

```bash
# 测试黄金模板生成（会自动使用步骤1选择的对齐方法）
python scripts/debug_template.py --batch_id 1

# 使用自定义配置
python scripts/debug_template.py --batch_id 1 --config configs/default_config.yaml

# 测试批次 2
python scripts/debug_template.py --batch_id 2
```

**查看结果：**
```bash
# 打开输出目录
open debug_outputs/template/1/

# 查看模板质量
open debug_outputs/template/1/median/golden_template.png
open debug_outputs/template/1/mean/golden_template.png

# 查看差异图
open debug_outputs/template/1/median/mse/
```

**下一步：** 选择最佳聚合方法（mean/median）和差异度量（mse/mae）

---

### 步骤 3: 缺陷检测调试

```bash
# 测试缺陷检测参数（使用第 0 张图像）
python scripts/debug_detection.py --batch_id 1

# 测试特定图像（例如第 5 张）
python scripts/debug_detection.py --batch_id 1 --test_image_idx 5

# 测试批次 2 的第 3 张图像
python scripts/debug_detection.py --batch_id 2 --test_image_idx 3
```

**查看结果：**
```bash
# 打开输出目录（会自动显示图像名称）
open debug_outputs/detection/1/

# 对比不同阈值方法
open debug_outputs/detection/1/*/otsu_binary.png
open debug_outputs/detection/1/*/p95_binary.png

# 查看最终检测结果
open debug_outputs/detection/1/*/p95_medium_normal_detection.png
```

**下一步：** 根据检测效果调整配置参数

---

### 步骤 4: 完整流程测试

```bash
# 处理单个批次（批次 1）
python scripts/run_single.py --batch_id 1

# 处理批次 2
python scripts/run_single.py --batch_id 2

# 使用自定义配置
python scripts/run_single.py --batch_id 1 --config configs/default_config.yaml

# 自定义输入输出路径
python scripts/run_single.py --batch_id 1 --data_root data --output_root outputs
```

**查看结果：**
```bash
# 打开可视化结果
open outputs/1/visualizations/

# 查看伪标签
cat outputs/1/pseudo_labels.json | head -100

# 查看检测统计
cat outputs/1/pseudo_labels.json | grep "num_defects"

# 查看日志
tail -100 outputs/defect_mining.log
```

---

## 🔄 批量处理

```bash
# 处理所有批次（data/ 下的所有子目录）
python scripts/run_batch.py

# 使用自定义配置
python scripts/run_batch.py --config configs/default_config.yaml

# 自定义路径
python scripts/run_batch.py --data_root data --output_root outputs
```

**查看结果：**
```bash
# 查看汇总统计
cat outputs/summary.json

# 查看各批次结果
open outputs/1/visualizations/
open outputs/2/visualizations/

# 查看所有伪标签
cat outputs/1/pseudo_labels.json
cat outputs/2/pseudo_labels.json
```

---

## ⚙️ 配置文件修改

### 修改对齐方法
```bash
# 编辑配置文件
vim configs/default_config.yaml

# 或使用其他编辑器
nano configs/default_config.yaml
open -a TextEdit configs/default_config.yaml
```

**修改内容示例：**
```yaml
# 修改对齐方法
alignment:
  method: "sift"  # 改为 orb, sift, ecc, 或 none

# 修改聚合方法
normal_model:
  golden_template:
    aggregation: "median"  # 改为 mean 或 median

# 修改差异度量
defect_mining:
  difference_metric: "mse"  # 改为 mse 或 mae
  
  # 修改阈值方法
  thresholding:
    method: "percentile"  # 改为 otsu, percentile, fixed
    percentile: 95  # 调整百分位数
  
  # 修改形态学操作
  morphology:
    opening_kernel: 3   # 增大可去除更多噪点
    closing_kernel: 5   # 增大可填充更多孔洞
    dilation_iterations: 1  # 增大可扩展缺陷区域
  
  # 修改连通域过滤
  connected_components:
    min_area: 50        # 增大可过滤更多小区域
    min_confidence: 0.3  # 提高可减少误报
```

---

## 📊 结果查看命令

### 查看图像文件
```bash
# macOS
open outputs/1/visualizations/

# Linux
xdg-open outputs/1/visualizations/

# Windows (在 Git Bash 中)
explorer outputs/1/visualizations/
```

### 查看特定文件
```bash
# 黄金模板
open outputs/1/golden_template.png

# 参考图像
open outputs/1/reference_template.png

# 热图
open outputs/1/heatmaps/

# Masks
open outputs/1/masks/
```

### 查看文本结果
```bash
# 查看伪标签（前50行）
head -50 outputs/1/pseudo_labels.json

# 查看伪标签（格式化）
python -m json.tool outputs/1/pseudo_labels.json | head -100

# 统计缺陷数量
grep -o "defect_id" outputs/1/pseudo_labels.json | wc -l

# 查看日志
cat outputs/defect_mining.log

# 实时查看日志（运行过程中）
tail -f outputs/defect_mining.log

# 搜索错误
grep "ERROR" outputs/defect_mining.log

# 搜索警告
grep "WARNING" outputs/defect_mining.log
```

---

## 🔍 快速测试命令

### 快速测试流程（5 张图像）
```bash
# 1. 对齐测试
python scripts/debug_alignment.py --batch_id 1 --methods orb --max_images 5

# 2. 查看结果
open debug_outputs/alignment/1/orb/

# 3. 如果对齐效果好，继续测试模板
python scripts/debug_template.py --batch_id 1

# 4. 查看模板
open debug_outputs/template/1/median/golden_template.png

# 5. 测试检测
python scripts/debug_detection.py --batch_id 1 --test_image_idx 0

# 6. 查看检测结果
open debug_outputs/detection/1/

# 7. 完整测试
python scripts/run_single.py --batch_id 1
```

---

## 🛠️ 常用命令组合

### 场景 1: 第一次运行（使用默认配置）
```bash
cd /Users/yangguanglei/Desktop/project/Defect-autolabel
pip install -r requirements.txt
python scripts/run_single.py --batch_id 1
open outputs/1/visualizations/
```

### 场景 2: 检测效果不好，需要调试
```bash
# 1. 调试检测参数
python scripts/debug_detection.py --batch_id 1

# 2. 查看结果，找出问题
open debug_outputs/detection/1/

# 3. 修改配置
vim configs/default_config.yaml

# 4. 重新运行
python scripts/run_single.py --batch_id 1

# 5. 对比结果
open outputs/1/visualizations/
```

### 场景 3: 对齐失败
```bash
# 1. 测试所有对齐方法
python scripts/debug_alignment.py --batch_id 1 --methods orb sift ecc

# 2. 查看对比
open debug_outputs/alignment/1/orb/01_overlay.png
open debug_outputs/alignment/1/sift/01_overlay.png
open debug_outputs/alignment/1/ecc/01_overlay.png

# 3. 选择最佳方法，修改配置
vim configs/default_config.yaml
# 修改 alignment.method 为效果最好的方法

# 4. 重新运行
python scripts/run_single.py --batch_id 1
```

### 场景 4: 创建配置副本进行实验
```bash
# 1. 备份原配置
cp configs/default_config.yaml configs/config_backup.yaml

# 2. 创建实验配置
cp configs/default_config.yaml configs/config_experiment1.yaml

# 3. 修改实验配置
vim configs/config_experiment1.yaml

# 4. 使用实验配置运行
python scripts/run_single.py --batch_id 1 --config configs/config_experiment1.yaml

# 5. 对比不同配置的结果
python scripts/run_single.py --batch_id 1 --config configs/default_config.yaml --output_root outputs_default
python scripts/run_single.py --batch_id 1 --config configs/config_experiment1.yaml --output_root outputs_exp1

# 6. 查看对比
open outputs_default/1/visualizations/
open outputs_exp1/1/visualizations/
```

---

## 📈 常见参数调整命令

### 问题：检测到太多小噪点
```bash
# 修改配置：增大 opening_kernel 和 min_area
vim configs/default_config.yaml
# 找到并修改:
#   opening_kernel: 5  (从 3 增加到 5)
#   min_area: 100      (从 50 增加到 100)

# 重新运行
python scripts/run_single.py --batch_id 1
```

### 问题：缺陷被分割成多块
```bash
# 修改配置：增大 closing_kernel 和 dilation
vim configs/default_config.yaml
# 找到并修改:
#   closing_kernel: 7       (从 5 增加到 7)
#   dilation_iterations: 2  (从 1 增加到 2)

# 重新运行
python scripts/run_single.py --batch_id 1
```

### 问题：检测不到缺陷
```bash
# 修改配置：降低阈值
vim configs/default_config.yaml
# 找到并修改:
#   percentile: 90     (从 95 降低到 90)
#   min_area: 30       (从 50 降低到 30)
#   min_confidence: 0.2 (从 0.3 降低到 0.2)

# 重新运行
python scripts/run_single.py --batch_id 1
```

---

## 🧹 清理命令

```bash
# 清理所有输出
rm -rf outputs/* debug_outputs/*

# 只清理调试输出
rm -rf debug_outputs/*

# 只清理某个批次的输出
rm -rf outputs/1/
rm -rf debug_outputs/alignment/1/
rm -rf debug_outputs/template/1/
rm -rf debug_outputs/detection/1/

# 清理日志
rm outputs/defect_mining.log
```

---

## 📋 完整工作流示例

### 工作流 1: 从零开始（新项目）
```bash
# 步骤 1: 进入项目目录
cd /Users/yangguanglei/Desktop/project/Defect-autolabel

# 步骤 2: 安装依赖
pip install -r requirements.txt

# 步骤 3: 检查数据
ls -la data/1/
ls -la data/2/

# 步骤 4: 测试对齐
python scripts/debug_alignment.py --batch_id 1 --methods orb

# 步骤 5: 查看对齐结果
open debug_outputs/alignment/1/orb/

# 步骤 6: 如果对齐好，测试模板
python scripts/debug_template.py --batch_id 1

# 步骤 7: 查看模板
open debug_outputs/template/1/

# 步骤 8: 测试检测
python scripts/debug_detection.py --batch_id 1

# 步骤 9: 查看检测结果
open debug_outputs/detection/1/

# 步骤 10: 根据结果调整配置
vim configs/default_config.yaml

# 步骤 11: 完整运行
python scripts/run_single.py --batch_id 1

# 步骤 12: 查看最终结果
open outputs/1/visualizations/
cat outputs/1/pseudo_labels.json | python -m json.tool | head -50

# 步骤 13: 如果满意，处理其他批次
python scripts/run_single.py --batch_id 2

# 步骤 14: 或批量处理所有批次
python scripts/run_batch.py
```

### 工作流 2: 快速验证（已调试好）
```bash
cd /Users/yangguanglei/Desktop/project/Defect-autolabel
python scripts/run_batch.py
open outputs/1/visualizations/
open outputs/2/visualizations/
cat outputs/summary.json
```

---

## 🆘 故障排查命令

### 检查 Python 版本
```bash
python --version  # 需要 3.7+
```

### 检查依赖
```bash
pip list | grep -E "numpy|opencv|scikit"
```

### 重新安装依赖
```bash
pip install -r requirements.txt --upgrade
```

### 检查数据目录
```bash
ls -R data/
```

### 检查权限
```bash
ls -la outputs/
mkdir -p outputs debug_outputs
chmod 755 outputs debug_outputs
```

### 查看完整错误信息
```bash
python scripts/run_single.py --batch_id 1 2>&1 | tee error.log
cat error.log
```

---

## 📝 备忘单

**最常用的 5 个命令：**

```bash
# 1. 对齐调试
python scripts/debug_alignment.py --batch_id 1

# 2. 模板调试
python scripts/debug_template.py --batch_id 1

# 3. 检测调试
python scripts/debug_detection.py --batch_id 1

# 4. 单批次处理
python scripts/run_single.py --batch_id 1

# 5. 查看结果
open outputs/1/visualizations/
```

**一行命令快速测试：**
```bash
python scripts/run_single.py --batch_id 1 && open outputs/1/visualizations/
```

---

**保存这个文档，所有命令都可以直接复制粘贴到终端执行！** ✅

