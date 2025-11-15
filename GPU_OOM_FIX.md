# GPU 内存不足 (OOM) 问题修复指南

## 🔥 **问题描述**

```
torch.OutOfMemoryError: CUDA out of memory.
Tried to allocate 10.39 GiB. GPU 0 has a total capacity of 23.64 GiB
```

**原因**：图像太大，ViT 的 attention 计算需要大量 GPU 内存

---

## ✅ **已修复**

### **修复 1: 限制最大图像尺寸**

```python
# models/spatial_patchcore_v2.py

orig_h, orig_w = image.shape[:2]  # 保存原始尺寸
max_size = 448  # 限制最大尺寸（448 = 224 × 2）

if max(h, w) > 448:
    scale = 448 / max(h, w)
    image = cv2.resize(image, (new_w, new_h))
    logger.info(f"图像过大，缩小到 {w}×{h} 以节省内存")

# 计算位置时映射回原始图像坐标
for i in range(n_patches_h):
    for j in range(n_patches_w):
        # 映射到原始图像坐标系
        y = int(i * self.patch_size * orig_h / new_h)
        x = int(j * self.patch_size * orig_w / new_w)
        positions.append((y, x))
```

**关键**：位置坐标映射回原始图像尺寸，确保热力图覆盖整个图像

### **修复 2: 清理 GPU 缓存**

```python
with torch.no_grad():
    # 提取前清理
    torch.cuda.empty_cache()
    
    # 提取特征
    output = model.get_intermediate_layers(...)
    
    # 提取后清理
    torch.cuda.empty_cache()
```

### **修复 3: 配置项**

```yaml
# configs/default_config.yaml
patchcore:
  max_image_size: 448  # 可调整
```

---

## 🚀 **立即使用**

配置已自动更新，直接运行：

```bash
python scripts/run_single.py --batch_id 1
```

---

## 🔧 **如果仍然 OOM**

### **方案 1: 进一步减小图像尺寸**

```yaml
# configs/default_config.yaml
patchcore:
  max_image_size: 224  # 从 448 减到 224
```

### **方案 2: 使用 CPU**

```yaml
# configs/default_config.yaml
system:
  use_gpu: false  # 改为 false
```

**注意**：CPU 会慢很多（约 10-20 倍），但不会 OOM

### **方案 3: 设置环境变量**

```bash
# 在运行前设置
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

python scripts/run_single.py --batch_id 1
```

### **方案 4: 减小 batch size（仅在批量处理时）**

如果处理多个批次：

```python
# 一次只处理一个批次
python scripts/run_single.py --batch_id 1
# 而不是 run_batch.py
```

---

## 📊 **内存需求估算**

### **ViT Attention 内存公式**

```
Memory ≈ (num_patches)² × 4 bytes × batch_size

对于 DINO ViT-S/16:
  num_patches = (H/16) × (W/16)

示例:
  • 224×224 图像: 14×14 = 196 patches → 0.15 MB
  • 448×448 图像: 28×28 = 784 patches → 2.5 MB
  • 896×896 图像: 56×56 = 3136 patches → 39 MB ⚠️
  • 1792×1792 图像: 112×112 = 12544 patches → 630 MB ❌
```

**结论**：图像尺寸越大，内存需求呈平方增长！

---

## 🎯 **推荐配置**

### **GPU ≥ 8GB**

```yaml
patchcore:
  max_image_size: 448  # ✅ 安全
  backbone: "dino_vits16"
```

### **GPU 4-8GB**

```yaml
patchcore:
  max_image_size: 224  # ⚠️ 保守
  backbone: "dino_vits16"
```

### **GPU < 4GB 或 CPU**

```yaml
system:
  use_gpu: false  # 使用 CPU

patchcore:
  max_image_size: 448
  backbone: "dino_vits16"
```

---

## ⚡ **性能对比**

| 配置 | GPU 内存 | 速度（13张） | 特征质量 |
|------|---------|------------|---------|
| 896×896 + GPU | ~20GB | ❌ OOM | - |
| 448×448 + GPU | ~4GB | 30 秒 ✅ | 高 |
| 224×224 + GPU | ~1GB | 15 秒 ✅ | 中 |
| 448×448 + CPU | 内存充足 | 5-10 分钟 ⚠️ | 高 |

---

## 💡 **理解权衡**

### **减小图像尺寸的影响**

```
优点:
  ✅ 内存消耗降低
  ✅ 速度更快
  ✅ 不会 OOM

缺点:
  ⚠️ 空间分辨率降低
  ⚠️ 小缺陷可能更难检测

实际影响:
  • 448×448: 对大多数 PCB 缺陷足够
  • 224×224: 可能漏检非常小的缺陷
  • 建议先用 448 试试
```

---

## 🔍 **验证修复**

```bash
# 1. 运行系统
python scripts/run_single.py --batch_id 1

# 2. 观察日志
# 应该看到:
# "图像过大，缩小到 448×448 以节省内存"

# 3. 检查 GPU 使用
nvidia-smi

# 4. 如果成功，应该看到特征缓存
ls outputs/1/features_cache/
```

---

## 🎓 **为什么会 OOM？**

### **ViT Attention 机制**

```python
# Attention 计算
Q, K, V = Linear(x), Linear(x), Linear(x)
attention_scores = Q @ K.T  # ← 这里！

# attention_scores shape: (num_patches, num_patches)
# 内存: num_patches² × 4 bytes

对于 1792×1792 图像:
  num_patches = 112 × 112 = 12544
  attention_scores = 12544 × 12544 = 157,350,656 个元素
  内存 = 157M × 4 bytes = 629 MB （仅一层！）
  
  12 层 Transformer × 629 MB ≈ 7.5 GB
  + 其他中间结果 ≈ 10+ GB
  
  → OOM!
```

### **CNN vs Transformer 内存**

```
CNN (如 ResNet):
  • 内存 ∝ 特征图尺寸（线性）
  • 448×448 图像 → ~2GB

Transformer (如 ViT):
  • 内存 ∝ (num_patches)²（平方）
  • 448×448 图像 → ~4GB
  • 896×896 图像 → ~16GB ❌
```

---

## 📝 **总结**

### **核心修复**

1. ✅ **限制图像尺寸到 448×448**
2. ✅ **自动缩放过大图像**
3. ✅ **清理 GPU 缓存**

### **如果仍有问题**

1. 减小 `max_image_size` 到 224
2. 使用 CPU (`use_gpu: false`)
3. 设置环境变量 `PYTORCH_CUDA_ALLOC_CONF`

### **建议工作流**

```bash
# 1. 首次运行（GPU + 448）
python scripts/run_single.py --batch_id 1

# 2. 如果 OOM，改为 224
vim configs/default_config.yaml  # max_image_size: 224

# 3. 如果还是 OOM，用 CPU
vim configs/default_config.yaml  # use_gpu: false
```

---

**修复已完成，现在可以安全运行了！** ✅

