# 热力图位置修复

## 🐛 **问题描述**

**现象**：热力图只显示在图像的一角，而不是覆盖整个图像

**原因**：
1. 为了避免 GPU OOM，图像被缩小到 448×448
2. 特征提取基于缩小后的图像
3. 但位置坐标没有正确映射回原始图像尺寸
4. 导致热力图构建时尺寸不匹配

---

## ✅ **修复方案**

### **核心修复**

```python
# models/spatial_patchcore_v2.py - _extract_with_vit()

# 1. 保存原始尺寸
orig_h, orig_w = image.shape[:2]

# 2. 缩小图像（如果需要）
if max(h, w) > self.max_image_size:
    scale = self.max_image_size / max(h, w)
    new_h = int(h * scale)
    new_w = int(w * scale)
    image = cv2.resize(image, (new_w, new_h))

# 3. 提取特征（基于缩小后的图像）
features = model.get_intermediate_layers(...)

# 4. **关键**：位置坐标映射回原始尺寸
for i in range(n_patches_h):
    for j in range(n_patches_w):
        # 映射到原始图像坐标系
        y = int(i * self.patch_size * orig_h / new_h)  # 使用 orig_h
        x = int(j * self.patch_size * orig_w / new_w)  # 使用 orig_w
        positions.append((y, x))
```

---

## 🔍 **修复前后对比**

### **修复前（错误）**

```python
# 问题代码
h, w = image.shape[:2]

# 缩小图像
if max(h, w) > 448:
    image = cv2.resize(...)
    h, w = new_h, new_w  # ❌ 覆盖了原始尺寸

# 位置计算（基于缩小后的尺寸）
for i in range(n_patches_h):
    for j in range(n_patches_w):
        y = int(i * self.patch_size * h / new_h)  # ❌ h 是缩小后的
        x = int(j * self.patch_size * w / new_w)  # ❌ w 是缩小后的
        positions.append((y, x))

# 结果：positions 坐标范围只有 [0, 448]
# 而原始图像可能是 [0, 1792]
# → 热力图只在一角！
```

### **修复后（正确）**

```python
# 正确代码
orig_h, orig_w = image.shape[:2]  # ✅ 保存原始尺寸
h, w = orig_h, orig_w

# 缩小图像
if max(h, w) > 448:
    image = cv2.resize(...)
    h, w = new_h, new_w  # 临时变量

# 位置计算（映射回原始尺寸）
for i in range(n_patches_h):
    for j in range(n_patches_w):
        y = int(i * self.patch_size * orig_h / new_h)  # ✅ 使用 orig_h
        x = int(j * self.patch_size * orig_w / new_w)  # ✅ 使用 orig_w
        positions.append((y, x))

# 结果：positions 坐标范围 [0, 1792]
# 与原始图像尺寸一致
# → 热力图覆盖整个图像！✅
```

---

## 📐 **坐标映射公式**

```
原始图像: orig_h × orig_w (例如 1792×1792)
缩小图像: h × w (例如 448×448)
Patch 网格: new_h × new_w (例如 448×448)

Patch 索引: (i, j) ∈ [0, n_patches_h) × [0, n_patches_w)

映射到原始图像坐标:
  y = i × patch_size × orig_h / new_h
  x = j × patch_size × orig_w / new_w

示例:
  原始图像: 1792×1792
  缩小到: 448×448
  Patch 网格: 448×448 (patch_size=16 → 28×28 patches)
  
  Patch (14, 14) 映射到:
    y = 14 × 16 × 1792 / 448 = 896
    x = 14 × 16 × 1792 / 448 = 896
  
  ✅ 正确映射到原始图像中心
```

---

## 🚀 **验证修复**

```bash
cd /Users/yangguanglei/Desktop/project/Defect-autolabel

# 重新运行
python scripts/run_single.py --batch_id 1

# 检查输出
# 1. 日志应显示: "图像过大，缩小到 448×448 以节省内存"
# 2. 热力图应覆盖整个图像（而不是只在一角）
# 3. 检测框应准确标记缺陷位置
```

---

## 📊 **影响范围**

### **受影响的方法**

1. ✅ `SpatialPatchCoreV2._extract_with_vit()` - **已修复**
2. ✅ `SimplifiedSpatialPatchCoreV2` - **不受影响**（不缩放图像）

### **受益的功能**

- ✅ 异常热力图可视化
- ✅ 缺陷检测框定位
- ✅ Mask 生成
- ✅ 伪标签坐标

---

## 💡 **总结**

### **问题根源**

图像缩放后，位置坐标没有映射回原始尺寸

### **解决方案**

1. 保存原始图像尺寸 `orig_h, orig_w`
2. 在计算 patch 位置时，使用原始尺寸进行坐标映射
3. 确保热力图尺寸与原始图像一致

### **关键代码**

```python
# 保存原始尺寸
orig_h, orig_w = image.shape[:2]

# 计算位置时映射回原始坐标
y = int(i * self.patch_size * orig_h / new_h)
x = int(j * self.patch_size * orig_w / new_w)
```

---

**现在热力图应该正确覆盖整个图像了！** ✅

