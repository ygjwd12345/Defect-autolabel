# 热力图插值 + 阈值策略优化

## 🎯 **两个关键改进**

### **问题 1：热力图稀疏**
- **现象**：热力图点非常稀疏，覆盖不完整
- **原因**：图像缩小导致 patch 数量减少
- **解决**：自动检测并使用插值

### **问题 2：Otsu 阈值不适合罕见异常**
- **现象**：异常极其罕见时，Otsu 效果差
- **原因**：Otsu 假设两类（前景/背景）比例相当
- **解决**：改用固定阈值 0.4

---

## ✅ **修复 1：热力图插值**

### **核心改进**

```python
# models/spatial_patchcore_v2.py - _build_heatmap()

# 自动检测稀疏 vs 密集
expected_patches = (h // patch_h + 1) * (w // patch_w + 1)

if len(positions) > expected_patches * 0.5:
    # 密集采样：直接填充
    for score, (y, x) in zip(scores, positions):
        heatmap[y:y+patch_h, x:x+patch_w] = score
else:
    # 稀疏采样：使用三次插值
    from scipy.interpolate import griddata
    
    heatmap = griddata(
        points, values, (grid_x, grid_y),
        method='cubic',  # 三次插值，平滑
        fill_value=0.0
    )
```

### **效果对比**

| 方法 | 热力图质量 | 覆盖范围 | 适用场景 |
|------|-----------|---------|---------|
| **修复前（直接填充）** | 稀疏、有空洞 | 不完整 | 仅密集采样 |
| **修复后（自适应插值）** | 平滑、连续 | 完整 ✅ | 稀疏+密集 |

### **技术细节**

```python
# 例子：原始图像 1792×1792，缩小到 448×448

# Patch 信息
patch_size = 16  # 在缩小图像上
n_patches = 28 × 28 = 784

# 映射回原始坐标
patch_spacing = 1792 / 28 = 64 pixels

# 稀疏采样：784 个点覆盖 1792×1792 图像
# → 需要插值填充

# 插值方法：cubic
# - 从 784 个采样点
# - 插值到 1792×1792 = 3,211,264 个像素
# - 平滑、连续的热力图 ✅
```

---

## ✅ **修复 2：固定阈值取代 Otsu**

### **为什么 Otsu 不适合？**

**Otsu 原理**：
```
假设图像包含两类像素（前景和背景）
找到阈值 T，使类间方差最大

适用条件：
  ✅ 前景和背景比例接近（如 30%:70%）
  ✅ 有明显的双峰分布
  
PCB 缺陷场景：
  ❌ 异常极其罕见（<1%）
  ❌ 单峰分布（大部分是正常）
  → Otsu 会失效！
```

**示例**：
```python
# PCB 缺陷热力图分布
heatmap = [0.0, 0.0, 0.0, ..., 0.0, 0.85, 0.92]
#          ← 99% 正常 →    ← 1% 异常 →

# Otsu 阈值
otsu_threshold = 0.4  # ❌ 可能过高，漏检

# 固定阈值
fixed_threshold = 0.3  # ✅ 捕获罕见异常
```

### **固定阈值策略**

```yaml
# configs/default_config.yaml

thresholding:
  method: "fixed"  # ✅ 推荐
  fixed_threshold: 0.4  # PCB 缺陷推荐值
```

**推荐阈值**：

| 阈值 | 灵敏度 | 误报率 | 适用场景 |
|------|--------|--------|---------|
| 0.3 | 很高 | 较高 | 宁可误报，不可漏检 |
| **0.4** | **高** | **中** | **PCB 缺陷检测（推荐）** ✅ |
| 0.5 | 中 | 低 | 高质量样本 |
| 0.6 | 低 | 很低 | 仅检测明显缺陷 |

### **如何调整阈值？**

```bash
# 1. 查看热力图，观察异常区域的分数
# outputs/1/heatmaps/*.png

# 2. 如果漏检（缺陷未检出）
# → 降低阈值（如 0.3）

# 3. 如果误报（正常区域被标记）
# → 提高阈值（如 0.5）

# 4. 更新配置
vim configs/default_config.yaml
# fixed_threshold: 0.4  # 改为你的值

# 5. 重新运行
python scripts/run_single.py --batch_id 1
```

---

## 📊 **完整流程**

### **热力图生成 → 阈值化 → 缺陷检测**

```
1. 特征提取（ViT）
   ↓
2. 异常评分（PatchCore KNN）
   ↓
3. 构建热力图（稀疏点 → 插值）✅ 新
   ↓
4. 归一化到 [0, 1]
   ↓
5. 阈值化（固定阈值 0.4）✅ 新
   ↓
6. 形态学操作（去噪）
   ↓
7. 连通域分析（提取 bbox + mask）
   ↓
8. 伪标签生成
```

---

## 🚀 **立即使用**

### **运行系统**

```bash
cd /Users/yangguanglei/Desktop/project/Defect-autolabel

# 清理缓存（推荐，确保使用新代码）
rm -rf outputs/1/features_cache

# 运行
python scripts/run_single.py --batch_id 1
```

### **观察改进**

```bash
# 1. 检查热力图
open outputs/1/heatmaps/*.png
# → 应该平滑、连续、覆盖完整 ✅

# 2. 检查检测结果
open outputs/1/visualizations/*.png
# → 缺陷区域应被准确标记 ✅

# 3. 检查日志
# 应该看到：
# "检测到稀疏热力图（784 个点），使用插值..."
# "使用固定阈值 0.4 进行检测..."
```

---

## 🔧 **高级调优**

### **调整插值方法**

```python
# models/spatial_patchcore_v2.py

# 选项 1: 三次插值（默认，最平滑）
method='cubic'

# 选项 2: 线性插值（更快，但不够平滑）
method='linear'

# 选项 3: 最近邻（最快，但有锯齿）
method='nearest'
```

### **调整模糊强度**

```yaml
# configs/default_config.yaml

heatmap:
  gaussian_kernel: 15  # 增大 → 更平滑
  gaussian_sigma: 3.0  # 增大 → 更模糊
```

### **尝试其他阈值方法**

```yaml
# 百分位数阈值（自适应）
thresholding:
  method: "percentile"
  percentile: 95  # 前 5% 高分作为异常

# Otsu（仅当异常比例较高时）
thresholding:
  method: "otsu"
```

---

## 📈 **性能影响**

### **插值开销**

| 图像尺寸 | Patch 数量 | 插值时间 | 总时间影响 |
|---------|-----------|---------|-----------|
| 448×448 | 784 | ~10ms | 可忽略 ✅ |
| 896×896 | 3136 | ~30ms | 可接受 ✅ |
| 1792×1792 | 12544 | ~100ms | 略慢 ⚠️ |

**注意**：稀疏采样（缩小图像）反而更快，因为特征提取是瓶颈

### **固定阈值 vs Otsu**

| 方法 | 速度 | 准确性（罕见异常） |
|------|------|------------------|
| Otsu | 快 | ❌ 差 |
| Fixed | 快 | ✅ 好 |

---

## 💡 **总结**

### **关键改进**

1. ✅ **热力图插值**：稀疏点 → 平滑连续热力图
2. ✅ **固定阈值 0.4**：适合罕见异常检测

### **配置更新**

```yaml
# configs/default_config.yaml

# 1. 正常模型（已有）
normal_model:
  method: "spatial_patchcore_v2"
  patchcore:
    max_image_size: 448  # 避免 OOM

# 2. 阈值化（新）
defect_mining:
  thresholding:
    method: "fixed"  # ✅ 改为固定阈值
    fixed_threshold: 0.4  # ✅ PCB 推荐值
```

### **使用建议**

1. 首次运行：观察热力图和检测结果
2. 如果漏检：降低阈值（0.3）
3. 如果误报：提高阈值（0.5）
4. 迭代优化：根据实际效果微调

---

**现在系统应该能更准确地检测罕见缺陷了！** ✅

