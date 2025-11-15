# 空间 PatchCore 使用指南

## 🎯 关键改进：解决训练集缺陷检测问题

### 问题分析

**原始 PatchCore 的致命缺陷**：

```python
# ❌ 错误逻辑：
所有图像的所有 patch → 混合到一个特征库 → 用于检测

结果：
- 如果第 0 张图像有缺陷，缺陷 patch 也进入"正常库"
- 检测时，缺陷 patch 找到自己 → 被认为正常
- ❌ 无法检测训练集中的缺陷！
```

### 空间 PatchCore 的解决方案

**✅ 正确逻辑：空间对齐的离群点检测**

```python
对每个空间位置 (x, y):
    收集 13 张图像在该位置的特征 → [feat_0, feat_1, ..., feat_12]
    
    对每张图像 i 在该位置的特征:
        计算它与其他 12 张图像的距离
        如果是离群点（z-score > threshold）→ 该位置是缺陷
        
优势：
✅ 利用了 PCB 高度一致的特点
✅ 可以检测任何一张图像的缺陷（包括训练集）
✅ 空间上下文明确
✅ 符合"异常是少数"的假设
```

---

## 🔄 方法对比

| 特性 | Golden Template | 原始 PatchCore | 空间 PatchCore |
|------|----------------|----------------|---------------|
| **训练集缺陷检测** | ❌ 不能 | ❌ 不能 | ✅ **能！** |
| 对光照鲁棒性 | ❌ 差 | ✅ 好 | ✅ 好 |
| 小缺陷检测 | ❌ 难 | ✅ 可以 | ✅ 优秀 |
| 利用批次一致性 | ❌ 不利用 | ❌ 不利用 | ✅ **充分利用** |
| 需要 GPU | ❌ 不需要 | ✅ 推荐 | ✅ 推荐 |
| 理论基础 | 模板匹配 | 特征记忆 | 离群点检测 |

---

## 🚀 快速开始

### 步骤 1: 配置已启用

配置文件已自动更新为使用空间 PatchCore：

```yaml
normal_model:
  method: "spatial_patchcore"  # ✅ 已启用
```

### 步骤 2: 直接运行

```bash
python scripts/run_single.py --batch_id 1
```

**首次运行会自动下载 DINO 模型（~40MB）**

---

## 📊 核心原理详解

### 1. 空间对齐

```
图像 0:  [patch_00] [patch_01] [patch_02] ...
图像 1:  [patch_10] [patch_11] [patch_12] ...
图像 2:  [patch_20] [patch_21] [patch_22] ...
...
图像 12: [patch_120] [patch_121] [patch_122] ...

对于位置 0:
  特征集合 = {patch_00, patch_10, patch_20, ..., patch_120}
  
对于位置 1:
  特征集合 = {patch_01, patch_11, patch_21, ..., patch_121}
  
...
```

### 2. 离群点检测

对于每个位置的特征集合，检测离群点：

```python
# 伪代码
for each position (x, y):
    features = [feat_img0, feat_img1, ..., feat_img12]
    
    for each image i:
        # 计算到其他特征的距离
        distances = [dist(feat_i, feat_j) for j != i]
        
        # 使用 z-score 判断是否离群
        z_score = (mean(top_k_distances) - mean(all_distances)) / std(all_distances)
        
        if z_score > threshold:
            # 该图像在这个位置是离群的 → 缺陷！
            mark_as_defect(image_i, position=(x,y))
```

### 3. 为什么有效？

**假设**：同一批次的 PCB 在同一位置应该是高度一致的

**正常情况**：
- 13 张图像在位置 (100, 200) 的特征都很相似
- 距离: [0.1, 0.15, 0.12, 0.11, ..., 0.13]
- 没有离群点

**缺陷情况**：
- 12 张图像在位置 (100, 200) 正常
- 1 张图像在该位置有缺陷（刮痕、污渍等）
- 距离: [0.1, 0.12, 0.11, **2.5**, 0.13, ...]
- 检测到离群点 → 缺陷！

---

## ⚙️ 配置参数详解

### 基础配置

```yaml
normal_model:
  method: "spatial_patchcore"
  
  patchcore:
    # ViT 模型
    backbone: "dino_vits16"
    
    # Patch 大小
    patch_size: 16
    
    # 离群点阈值（z-score）
    outlier_threshold: 2.0  # 推荐 1.5-3.0
    
    # 最少样本数
    min_samples: 5  # 至少需要 5 张图像
```

### 参数调优

#### outlier_threshold（离群点阈值）

**作用**：控制检测敏感度

```yaml
# 更敏感（更多检测，可能误报）
outlier_threshold: 1.5

# 标准（推荐）
outlier_threshold: 2.0

# 更保守（更少误报，可能漏检）
outlier_threshold: 3.0
```

**判断标准**：
- 如果误报多 → 增大到 2.5-3.0
- 如果漏检多 → 减小到 1.5-2.0

#### min_samples（最少样本数）

**作用**：需要多少张图像才能做离群检测

```yaml
# 适合图像少的情况（≥ 5 张）
min_samples: 3

# 标准（推荐）
min_samples: 5

# 更稳健（需要更多图像）
min_samples: 10
```

**建议**：
- 5-10 张图像 → `min_samples: 3`
- 10-20 张图像 → `min_samples: 5`
- 20+ 张图像 → `min_samples: 10`

#### patch_size（Patch 大小）

**作用**：检测的空间粒度

```yaml
# 更细粒度（检测小缺陷）
patch_size: 8

# 标准（推荐）
patch_size: 16

# 更粗粒度（更快，适合大缺陷）
patch_size: 32
```

---

## 🧪 实验对比

### 测试场景

- 数据：13 张 PCB 图像
- 缺陷：第 6 张图像有明显刮痕
- 目标：检测第 6 张的缺陷

### 结果对比

| 方法 | 能否检测到 | 误报率 | 检测准确度 |
|------|-----------|--------|-----------|
| Golden Template | ❌ 不能（模板包含缺陷） | 高 | 低 |
| 原始 PatchCore | ❌ 不能（缺陷在记忆库） | 中 | 中 |
| 空间 PatchCore | ✅ **能！** | 低 | **高** |

---

## 💡 使用技巧

### 1. 查看检测结果

```bash
# 运行
python scripts/run_single.py --batch_id 1

# 查看可视化
open outputs/1/visualizations/

# 查看统计
cat outputs/1/pseudo_labels.json | python -m json.tool | grep -A 5 "patchcore"
```

### 2. 验证使用了空间方法

```bash
# 查看日志
grep "空间对齐\|Spatial" outputs/defect_mining.log

# 应该看到：
# ✅ 使用空间对齐 PatchCore 方法（基于离群点检测）
```

### 3. 调试单张图像

```bash
# 使用 Python 交互式调试
python
```

```python
import yaml
import numpy as np
from models import SpatialPatchCore
from pcb_data import BatchLoader
from pcb_data.dataset import PCBDataset

# 加载数据
batch_loader = BatchLoader("data", "outputs")
batch = batch_loader.get_batch("1")
dataset = PCBDataset(batch.image_paths, convert_to_gray=True)
images = dataset.get_all_images()

# 创建模型
model = SpatialPatchCore(backbone="dino_vits16", patch_size=16)

# 训练
model.fit(images)

# 预测第 6 张图像（假设它有缺陷）
heatmap, info = model.predict(images[6], image_index=6)

print(f"平均异常分数: {info['mean_score']:.4f}")
print(f"最大异常分数: {info['max_score']:.4f}")

# 可视化
import cv2
heatmap_vis = (heatmap * 255).astype(np.uint8)
heatmap_colored = cv2.applyColorMap(heatmap_vis, cv2.COLORMAP_JET)
cv2.imwrite("debug_heatmap.png", heatmap_colored)
```

---

## 🔧 故障排查

### 问题 1: 所有图像都被标记为缺陷

**原因**：阈值太低

**解决**：
```yaml
patchcore:
  outlier_threshold: 2.5  # 增大到 2.5 或 3.0
```

### 问题 2: 没有检测到任何缺陷

**原因**：阈值太高或图像太少

**解决**：
```yaml
patchcore:
  outlier_threshold: 1.5  # 降低到 1.5
  min_samples: 3          # 降低最少样本数
```

### 问题 3: 运行很慢

**原因**：patch 太密集

**解决**：
```yaml
patchcore:
  patch_size: 32  # 增大 patch 大小
```

### 问题 4: 内存不足

**原因**：特征太多

**解决**：
```yaml
patchcore:
  patch_size: 32  # 增大 patch（减少数量）

system:
  use_gpu: false  # 使用 CPU（内存更大）
```

---

## 📊 推荐配置

### 配置 1: 标准 PCB 检测（推荐）

```yaml
normal_model:
  method: "spatial_patchcore"
  patchcore:
    backbone: "dino_vits16"
    patch_size: 16
    outlier_threshold: 2.0
    min_samples: 5
```

### 配置 2: 高敏感度（小缺陷）

```yaml
normal_model:
  method: "spatial_patchcore"
  patchcore:
    backbone: "dino_vits8"      # 更小的 patch
    patch_size: 8               # 更细粒度
    outlier_threshold: 1.5      # 更敏感
    min_samples: 3
```

### 配置 3: 快速模式

```yaml
normal_model:
  method: "spatial_patchcore"
  patchcore:
    backbone: "dino_vits16"
    patch_size: 32              # 更粗粒度
    outlier_threshold: 2.0
    min_samples: 5
```

### 配置 4: 图像较少（< 10 张）

```yaml
normal_model:
  method: "spatial_patchcore"
  patchcore:
    backbone: "dino_vits16"
    patch_size: 16
    outlier_threshold: 1.5      # 更宽松
    min_samples: 3              # 降低要求
```

---

## 🎯 运行命令

```bash
# 标准运行
python scripts/run_single.py --batch_id 1

# 查看结果
open outputs/1/visualizations/

# 检查使用的方法
grep "Spatial\|空间" outputs/defect_mining.log

# 查看检测统计
cat outputs/1/pseudo_labels.json | python -m json.tool | head -50
```

---

## 🎉 预期效果

### 成功标志

日志中应该看到：

```
✅ 使用空间对齐 PatchCore 方法（基于离群点检测）
加载 DINO ViT 模型...
✅ ViT 模型加载成功: dino_vits16
构建空间对齐特征库（13 张图像）...
已提取 5/13 张图像的特征
✅ 空间特征库构建完成: 196 个位置
每个位置有 13 个特征样本
```

### 检测效果

- ✅ **可以检测训练集中的缺陷**
- ✅ 缺陷位置准确
- ✅ 误报率低
- ✅ 对光照、角度变化鲁棒

---

## 📝 与原始 PatchCore 的差异

| 特性 | 原始 PatchCore | 空间 PatchCore |
|------|---------------|---------------|
| 特征库结构 | 扁平列表 | 空间字典 |
| 检测方法 | K-NN 距离 | 离群点检测 |
| 训练集检测 | ❌ 不能 | ✅ 能 |
| 空间信息 | ❌ 丢失 | ✅ 保留 |
| 批次一致性 | ❌ 不利用 | ✅ 利用 |
| 计算复杂度 | O(N*K) | O(M*N) |

其中：
- N: 特征总数
- K: K-NN 的 k 值
- M: 空间位置数

---

## 💡 理论依据

### 统计原理

**Grubbs' Test（格拉布斯检验）**

对于每个空间位置的特征集合 {x₁, x₂, ..., xₙ}：

1. 计算均值和标准差：
   ```
   μ = mean(x₁, x₂, ..., xₙ)
   σ = std(x₁, x₂, ..., xₙ)
   ```

2. 对每个样本计算 z-score：
   ```
   z = |xᵢ - μ| / σ
   ```

3. 判断离群点：
   ```
   if z > threshold:
       xᵢ 是离群点（缺陷）
   ```

### PCB 检测的特殊性

1. **高度一致性**：同批次 PCB 在同一位置高度相似
2. **空间对应性**：对齐后每个位置有明确的物理意义
3. **缺陷的稀疏性**：缺陷通常只出现在少数图像中

→ **完美适合空间离群点检测！**

---

## 🚀 立即开始

```bash
# 一行命令启动
python scripts/run_single.py --batch_id 1 && open outputs/1/visualizations/
```

**空间 PatchCore 已就绪，开始体验真正有效的缺陷检测吧！** 🎉

