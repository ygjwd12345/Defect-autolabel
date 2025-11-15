# ⚡ 快速修复：缺陷检测失败

## 🎯 **问题**

热力图上能看到异常，但检测不到 → **归一化破坏了原始分数！**

---

## ✅ **已修复（配置已更新）**

```yaml
# configs/default_config.yaml

heatmap:
  normalize: false  # ✅ 关闭归一化

thresholding:
  method: "percentile"  # ✅ 改为百分位数
  percentile: 99.5  # 前 0.5% 高分

morphology:
  opening_kernel: 2  # ✅ 减小（避免删小缺陷）
  closing_kernel: 3

connected_components:
  min_area: 20  # ✅ 降低（检测小缺陷）
  min_confidence: 0.1  # ✅ 降低（减少过滤）
```

---

## 🚀 **立即运行**

```bash
cd /Users/yangguanglei/Desktop/project/Defect-autolabel

# 删除旧结果
rm -rf outputs/1/visualizations outputs/1/pseudo_labels.json

# 重新运行
python scripts/run_single.py --batch_id 1

# 查看结果
open outputs/1/visualizations/*.png
```

---

## 🔧 **如果需要调优**

### **检测太多（误报）**

```yaml
# 提高百分位数（更严格）
percentile: 99.9  # 改为 99.9（前 0.1%）

# 提高最小面积
min_area: 50  # 改回 50
```

### **检测太少（漏检）**

```yaml
# 降低百分位数（更宽松）
percentile: 99  # 改为 99（前 1%）
percentile: 98  # 或 98（前 2%）

# 降低最小面积
min_area: 10  # 改为 10
```

---

## 📋 **核心原理**

### **问题：归一化**

```
原始分数: [0.1, 0.15, 0.8, 0.9]  (0.8+ 是异常)
         ↓ 归一化
归一化后: [0.0, 0.06, 0.88, 1.0]
         ↓ 固定阈值 0.4
检测结果: 只检测 0.88, 1.0 ✓
         但如果原始分数是 [0.1, 0.12, 0.15]（无异常）
         归一化后: [0.0, 0.4, 1.0]
         → 错误检测出"异常" ❌
```

### **解决：百分位数**

```
原始分数: [0.1, 0.15, 0.8, 0.9]
         ↓ 百分位数 99.5（前 0.5% 高分）
阈值 = 0.897
检测结果: 只检测 0.9 ✓

原始分数: [0.1, 0.12, 0.15]（无异常）
         ↓ 百分位数 99.5
阈值 = 0.149
检测结果: 只检测最高分 0.15
         但因为分数整体很低，可能不标记为缺陷 ✓
```

---

## 📊 **详细文档**

- `DETECTION_FAILURE_ANALYSIS.md` - 完整的问题分析和原理

---

**配置已更新，现在直接运行即可！** ✅

