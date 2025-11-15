# 位置特征方差可视化 - 调试指南

## 🎯 **目的**

通过可视化每个位置的特征方差，判断：
1. 哪些位置在 13 张图像间有显著差异（可能有缺陷）
2. 特征方差的分布是否合理
3. PatchCore 是否能有效区分正常和异常位置

---

## 🔬 **原理**

### **核心思想**

```
假设 13 张图像已对齐，对每个空间位置 (x, y):
    
    提取 13 个 DINO 特征向量:
        features_at_(x,y) = [
            feat_img0,   # 第 0 张图像在 (x,y) 的特征
            feat_img1,   # 第 1 张图像在 (x,y) 的特征
            ...
            feat_img12   # 第 12 张图像在 (x,y) 的特征
        ]
        # shape: (13, 384) - 13 个图像，每个 384 维
    
    计算统计量:
        方差 = var(features_at_(x,y))  # 特征在不同图像间的变化程度
        
        如果方差大 → 该位置在不同图像间差异大 → 可能有缺陷
        如果方差小 → 该位置在不同图像间一致 → 可能是正常结构
```

### **为什么有效？**

```
PCB 同批次特点:
  • 正常区域: 所有图像在该位置应该高度一致
    → 特征方差小
    
  • 缺陷区域: 部分图像在该位置有异常
    → 特征方差大
    
  • 因此: 方差热图 ≈ "有问题位置" 的指示器
```

---

## 🚀 **使用方法**

### **基本运行**

```bash
python scripts/debug_position_variance.py --batch_id 1
```

### **指定显示前 k 个高方差位置**

```bash
python scripts/debug_position_variance.py --batch_id 1 --top_k 30
```

---

## 📊 **输出文件**

### **1. 主可视化 (position_variance_overview.png)**

```
┌─────────────────────────────────────────────────┐
│  Row 1: 三个热图（归一化后）                      │
│  ┌─────────┐ ┌─────────┐ ┌─────────┐            │
│  │ 特征方差 │ │ 特征标  │ │ 协方差  │            │
│  │         │ │ 准差    │ │ 矩阵迹  │            │
│  └─────────┘ └─────────┘ └─────────┘            │
│                                                   │
│  Row 2: 叠加到参考图像                           │
│  ┌─────────┐ ┌─────────┐ ┌─────────┐            │
│  │ 方差热图 │ │ 标准差  │ │ 协方差  │            │
│  │ 叠加    │ │ 热图叠加│ │ 热图叠加│            │
│  └─────────┘ └─────────┘ └─────────┘            │
└─────────────────────────────────────────────────┘

颜色编码:
  🔵 蓝色 (低值) → 特征一致 → 正常区域
  🟢 绿色 (中值) → 特征略有差异
  🟡 黄色 (高值) → 特征差异较大
  🔴 红色 (极高) → 特征差异很大 → 可能缺陷
```

### **2. 直方图分析 (variance_distribution.png)**

```
┌──────────────────────────────────────────┐
│  左图: 方差分布直方图                     │
│  • 显示所有位置的方差分布                │
│  • 标注均值和中位数                      │
│  • 用于判断方差的整体分布情况            │
│                                          │
│  右图: 标准差分布直方图                  │
│  • 显示所有位置的标准差分布              │
│  • 标注均值和中位数                      │
└──────────────────────────────────────────┘

解读:
  • 单峰分布 → 大部分位置一致，少数异常
  • 双峰分布 → 有两类明显不同的区域
  • 长尾分布 → 少数位置方差极高（可能缺陷）
```

### **3. Top-K 位置标注 (top_20_variance_positions.png)**

```
┌──────────────────────────────────────────┐
│  参考图像 + 标注                          │
│  • 红色方框: Top-20 高方差位置           │
│  • 黄色数字: 排名（1-20）               │
│  • 左上角图例: Top-10 位置坐标和方差值   │
└──────────────────────────────────────────┘

使用方法:
  1. 查看红框标注的位置
  2. 对照原始图像，检查这些位置
  3. 验证是否确实有缺陷或差异
```

### **4. 统计数据 (position_statistics.npz)**

```python
# 加载数据
data = np.load("outputs/1/debug_position_variance/position_statistics.npz", 
               allow_pickle=True)

position_variance = data['position_variance'].item()      # {(y,x): variance}
position_std = data['position_std'].item()                # {(y,x): std}
position_covariance = data['position_covariance'].item()  # {(y,x): cov_trace}
variance_heatmap = data['variance_heatmap']               # (H, W) array
std_heatmap = data['std_heatmap']                         # (H, W) array
covariance_heatmap = data['covariance_heatmap']           # (H, W) array
```

### **5. 分析报告 (analysis_report.txt)**

```
============================================================
位置特征方差分析报告
============================================================

批次 ID: 1
图像数量: 13
位置数量: 196

方差统计:
  • 最小值: 0.000123
  • 最大值: 0.008765
  • 均值: 0.001234
  • 中位数: 0.001012
  • 标准差: 0.000987
  • 25% 分位: 0.000678
  • 75% 分位: 0.001567
  • 95% 分位: 0.003456

方差最大的 Top-50 位置:
   1. 位置 (120,  80): 方差=0.008765
   2. 位置 (300, 200): 方差=0.007234
   ...
```

---

## 🔍 **如何解读结果**

### **场景 1: 理想情况（有明显缺陷）**

```
方差热图:
  • 大部分区域: 蓝色/绿色（方差小）
  • 少数区域: 黄色/红色（方差大）
  
解读:
  ✅ 高方差区域很可能是缺陷位置
  ✅ PatchCore 应该能检测到这些位置
  
下一步:
  • 对比 Top-K 位置与原始图像
  • 验证高方差位置是否确实有缺陷
```

### **场景 2: 全部低方差（无明显差异）**

```
方差热图:
  • 几乎全部是蓝色（方差都很小）
  • 没有明显的高方差区域
  
可能原因:
  1. ❌ 所有图像都非常相似（没有缺陷）
  2. ❌ 对齐不好（特征错位）
  3. ❌ 特征提取问题
  
下一步:
  • 检查原始图像是否确实有缺陷
  • 检查对齐质量
  • 调整特征提取参数
```

### **场景 3: 全部高方差（差异过大）**

```
方差热图:
  • 几乎全部是黄色/红色（方差都很大）
  • 没有明显的正常区域
  
可能原因:
  1. ❌ 对齐失败（图像错位严重）
  2. ❌ 光照差异过大
  3. ❌ 图像质量问题
  
下一步:
  • 优先检查对齐结果
  • 检查预处理步骤
  • 考虑重新拍摄图像
```

### **场景 4: 某些结构性区域高方差**

```
方差热图:
  • 某些特定结构（如边缘、孔洞）方差高
  • 这些结构在所有图像中都存在
  
解读:
  ⚠️ 这可能是正常的结构变化，不是缺陷
  ⚠️ 可能是对齐不够精确导致的
  
下一步:
  • 这些位置可能需要更高的阈值
  • 或者在后处理中过滤掉
```

---

## 📈 **方差阈值建议**

基于方差分布，可以设定 PatchCore 的阈值：

```python
# 从报告中获取统计信息
mean_variance = 0.001234
std_variance = 0.000987
percentile_95 = 0.003456

# 建议阈值设置
recommended_thresholds = {
    "保守（低误报）": percentile_95,          # 只检测方差最高的 5%
    "标准（平衡）": mean_variance + 2*std_variance,  # 超过 2σ
    "激进（高灵敏度）": mean_variance + 1*std_variance,  # 超过 1σ
}

# 在 PatchCore 配置中使用
# configs/default_config.yaml
patchcore:
  position_variance_threshold: 0.003  # 根据分析结果调整
```

---

## 🎯 **调试工作流**

### **完整流程**

```bash
# Step 1: 运行位置方差分析
python scripts/debug_position_variance.py --batch_id 1

# Step 2: 查看可视化结果
open outputs/1/debug_position_variance/position_variance_overview.png
open outputs/1/debug_position_variance/top_20_variance_positions.png

# Step 3: 阅读分析报告
cat outputs/1/debug_position_variance/analysis_report.txt

# Step 4: 对比原始图像
# 打开 Top-K 位置标注图，对照原始图像检查

# Step 5: 根据结果调整参数
# 如果方差分布合理，继续运行 PatchCore
python scripts/run_single.py --batch_id 1

# 如果方差分布不合理，检查对齐和预处理
python scripts/debug_alignment.py --batch_id 1
```

---

## 💡 **常见问题**

### **Q1: 方差值很小（<0.001）正常吗？**

```
A: 取决于特征维度和数据类型

DINO 特征:
  • 已经过归一化
  • 值域通常在 [-1, 1] 或 [0, 1]
  • 方差 0.001 在合理范围内

判断标准:
  • 看相对差异，不是绝对值
  • 关注方差分布的形状
  • Top-K 位置是否对应真实缺陷
```

### **Q2: Top-K 位置都集中在边缘，怎么办？**

```
A: 这可能是对齐问题

原因:
  • 边缘区域对齐误差大
  • 导致特征方差高

解决:
  1. 改进对齐算法
  2. 在分析时排除边缘区域
  3. 使用 ROI（感兴趣区域）
```

### **Q3: 协方差矩阵迹的含义？**

```
A: 协方差矩阵的迹 = 总体变异程度

计算:
  cov_matrix = np.cov(features)  # (13, 13)
  cov_trace = np.trace(cov_matrix)

含义:
  • trace 大 → 13 个特征向量彼此差异大
  • trace 小 → 13 个特征向量彼此相似
  
与方差的关系:
  • 类似，但考虑了特征间的协方差
  • 更全面地描述变异性
```

---

## 🔬 **高级用法**

### **加载数据进行自定义分析**

```python
import numpy as np
import matplotlib.pyplot as plt

# 加载统计数据
data = np.load("outputs/1/debug_position_variance/position_statistics.npz", 
               allow_pickle=True)

position_variance = data['position_variance'].item()
variance_heatmap = data['variance_heatmap']

# 自定义分析
variances = list(position_variance.values())

# 1. 找出异常值
threshold = np.percentile(variances, 95)
anomalous_positions = [(pos, var) for pos, var in position_variance.items() 
                       if var > threshold]

print(f"检测到 {len(anomalous_positions)} 个高方差位置")

# 2. 聚类分析
from sklearn.cluster import KMeans

positions_array = np.array([list(pos) for pos in position_variance.keys()])
variances_array = np.array(list(position_variance.values())).reshape(-1, 1)

# 将位置和方差一起聚类
features = np.hstack([positions_array, variances_array * 1000])
kmeans = KMeans(n_clusters=3)
labels = kmeans.fit_predict(features)

print(f"聚类中心:\n{kmeans.cluster_centers_}")
```

---

## 📖 **参考**

- **方差**: 描述数据离散程度的统计量
- **协方差矩阵**: 描述多变量间相关性的矩阵
- **DINO 特征**: 自监督学习的 ViT 特征，对语义信息敏感

---

**这个工具帮助您深入理解特征在空间上的分布，是调试 PatchCore 的关键步骤！** 🔍

