# 特征缓存格式修复

## 🐛 **问题描述**

```
TypeError: unhashable type: 'list'
```

**原因**：
1. 特征缓存中的 `positions` 被保存为 numpy array
2. 加载时通过 `tolist()` 转换为 list of list：`[[y1, x1], [y2, x2], ...]`
3. 在构建 `spatial_features` 字典时，list 不能作为 key（不可哈希）
4. 需要转换为 tuple of tuple：`[(y1, x1), (y2, x2), ...]`

---

## ✅ **修复方案**

### **代码修复**

```python
# models/spatial_patchcore_v2.py - _load_cached_features()

# 修复前 ❌
positions = data['positions'].tolist()
# 结果: [[y1, x1], [y2, x2], ...] - list of list

# 修复后 ✅
positions_raw = data['positions'].tolist()
positions = [tuple(pos) if isinstance(pos, list) else pos for pos in positions_raw]
# 结果: [(y1, x1), (y2, x2), ...] - list of tuple
```

---

## 🔧 **清理旧缓存（推荐）**

旧的缓存格式与新代码不兼容，建议清理：

```bash
cd /Users/yangguanglei/Desktop/project/Defect-autolabel

# 删除所有批次的特征缓存
rm -rf outputs/*/features_cache

# 或者只删除特定批次
rm -rf outputs/1/features_cache
```

**注意**：删除缓存后，首次运行会重新提取特征（慢），但后续运行会很快。

---

## 🚀 **立即运行**

### **选项 1：自动重新生成缓存（推荐）**

```bash
cd /Users/yangguanglei/Desktop/project/Defect-autolabel

# 1. 清理旧缓存
rm -rf outputs/1/features_cache

# 2. 重新运行（会自动生成新缓存）
python scripts/run_single.py --batch_id 1
```

### **选项 2：不清理缓存（代码已兼容）**

如果不想删除缓存，新代码已经兼容旧格式：

```bash
cd /Users/yangguanglei/Desktop/project/Defect-autolabel

# 直接运行（代码会自动转换格式）
python scripts/run_single.py --batch_id 1
```

---

## 📋 **技术细节**

### **Python 哈希性**

```python
# list 不可哈希 ❌
pos = [10, 20]
d = {pos: "value"}  # TypeError: unhashable type: 'list'

# tuple 可哈希 ✅
pos = (10, 20)
d = {pos: "value"}  # OK
```

### **numpy array → list 转换**

```python
import numpy as np

# 保存
positions = [(10, 20), (30, 40)]
np.savez("cache.npz", positions=np.array(positions, dtype=object))

# 加载（旧代码）❌
data = np.load("cache.npz", allow_pickle=True)
positions = data['positions'].tolist()
# 结果: [[10, 20], [30, 40]] - list of list ❌

# 加载（新代码）✅
positions_raw = data['positions'].tolist()
positions = [tuple(pos) if isinstance(pos, list) else pos for pos in positions_raw]
# 结果: [(10, 20), (30, 40)] - list of tuple ✅
```

---

## 🔍 **验证修复**

```bash
# 运行系统
python scripts/run_single.py --batch_id 1

# 应该看到：
# ✅ "从缓存加载 8 张，新提取 0 张"
# ✅ "构建空间对齐的 Memory Bank..."
# ✅ "Memory Bank 构建完成: XXX 个位置"
# ✅ 没有 TypeError
```

---

## 📊 **影响范围**

### **受影响的文件**

- ✅ `models/spatial_patchcore_v2.py` - **已修复**
  - `_load_cached_features()` 方法

### **受影响的功能**

- ✅ 特征缓存加载
- ✅ Memory Bank 构建
- ✅ 异常检测

---

## 💡 **为什么会发生？**

### **缓存保存过程**

```python
# 1. 生成 positions（list of tuple）
positions = [(10, 20), (30, 40), ...]

# 2. 保存到 numpy array
np.savez_compressed(
    cache_path,
    features=features,
    positions=np.array(positions, dtype=object)  # tuple → numpy array
)
```

### **缓存加载过程（旧代码）**

```python
# 3. 加载
data = np.load(cache_path, allow_pickle=True)
positions = data['positions'].tolist()  # numpy array → list of list ❌

# 4. 使用（报错）
self.spatial_features[pos] = ...  # pos 是 list，不可哈希 ❌
```

### **缓存加载过程（新代码）**

```python
# 3. 加载 + 转换
data = np.load(cache_path, allow_pickle=True)
positions_raw = data['positions'].tolist()
positions = [tuple(pos) if isinstance(pos, list) else pos for pos in positions_raw]
# numpy array → list of list → list of tuple ✅

# 4. 使用（正常）
self.spatial_features[pos] = ...  # pos 是 tuple，可哈希 ✅
```

---

## 🎯 **总结**

### **问题**

特征缓存加载时，positions 从 tuple 变成了 list，导致字典 key 不可哈希

### **修复**

在加载缓存后，将 list of list 转换为 list of tuple

### **建议**

清理旧缓存并重新生成，确保格式一致

---

**修复已完成，现在可以正常运行了！** ✅

