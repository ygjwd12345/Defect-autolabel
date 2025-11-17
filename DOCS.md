# 文档索引

本项目的文档已精简至核心内容，便于快速查阅和使用。

---

## 📚 核心文档（5个）

### 1. [START_HERE.md](START_HERE.md) ⭐ 推荐首次阅读

**最重要的文档**，包含：
- 快速开始指南
- 推荐配置说明
- 使用示例
- 数据结构说明

**适合**：所有用户，特别是新用户

---

### 2. [README.md](README.md) 

**完整的系统说明**，包含：
- 项目概述
- 功能特性
- 安装指南
- 目录结构
- 配置说明
- 使用方法

**适合**：需要了解完整系统的用户

---

### 3. [COMMANDS.md](COMMANDS.md)

**命令速查手册**，包含：
- 所有可执行命令
- 命令参数说明
- 使用示例

**适合**：需要快速查找命令的用户

---

### 4. [DEBUG_GUIDE.md](DEBUG_GUIDE.md)

**调试指南**，包含：
- 逐步调试方法
- 问题排查流程
- 常见问题解决

**适合**：遇到问题需要调试的用户

---

### 5. [CHANGELOG.md](CHANGELOG.md)

**版本变更记录**，包含：
- 版本历史
- 功能更新
- Bug修复记录

**适合**：关注版本更新的用户

---

## 🎯 当前系统说明

### 核心特性

本系统实现**无监督PCB缺陷检测**，自动生成伪标签，基于以下技术：

1. **图像对齐**：SIFT特征匹配
2. **正常模式学习**：Spatial PatchCore（位置对齐的异常检测）
3. **特征提取**：DINO ViT-Small
4. **分块处理**：保持原始分辨率的tile-based检测
5. **特征缓存**：加速重复运行

### 推荐配置

**配置文件**：`configs/default_config.yaml`

```yaml
normal_model:
  method: "spatial_patchcore_v2"  # 位置对齐PatchCore
  
  patchcore:
    backbone: "dino_vits16"       # DINO ViT-Small
    n_neighbors: 3                # KNN邻居数
    
    # 分块处理（推荐）
    use_tiling: true              # ✅ 启用
    tile_size: 448                # 块大小
    tile_overlap: 64              # 重叠区域
    
    # 特征缓存（推荐）
    use_cache: true               # ✅ 启用
    cache_dir: "features_cache"
```

### 核心优势

- ✅ **高精度**：保持原始分辨率，tile-based处理
- ✅ **可扩展**：适合大尺寸PCB图像（2K+）
- ✅ **快速迭代**：特征缓存机制
- ✅ **GPU优化**：自动分块避免OOM

### 快速使用

```bash
# 1. 安装依赖
pip install -r requirements.txt

# 2. 准备数据
# 将PCB图像放在 data/batch_id/ 目录下

# 3. 运行检测
python scripts/run_single.py --batch_id 1

# 4. 查看结果
xdg-open outputs/1/visualizations/
```

---

## 📂 项目结构

```
Defect-autolabel/
├── configs/              # 配置文件
│   └── default_config.yaml
├── data/                 # 输入数据
│   ├── 1/               # 批次1
│   └── 2/               # 批次2
├── models/              # 模型实现
│   ├── spatial_patchcore_v2.py  # Spatial PatchCore
│   └── normal_model.py          # 统一接口
├── preprocess/          # 预处理
│   ├── aligner.py      # 图像对齐
│   └── preprocessor.py # 预处理器
├── mining/             # 缺陷挖掘
│   └── defect_detector.py
├── scripts/            # 可执行脚本
│   ├── run_single.py  # 单批次处理
│   └── run_batch.py   # 批量处理
└── outputs/            # 输出结果
    └── 1/              # 批次1结果
        ├── heatmaps/
        ├── masks/
        ├── visualizations/
        └── pseudo_labels.json
```

---

## 💡 使用建议

### 对于新用户

1. **首先阅读**：[START_HERE.md](START_HERE.md)
2. **快速运行**：按照示例命令运行
3. **查看结果**：检查输出目录
4. **调整参数**：根据需要修改配置

### 对于调试

1. **遇到问题**：查看 [DEBUG_GUIDE.md](DEBUG_GUIDE.md)
2. **查找命令**：查看 [COMMANDS.md](COMMANDS.md)
3. **检查日志**：运行时会输出详细日志

### 对于参数调优

**主要参数**（`configs/default_config.yaml`）：

```yaml
# 检测敏感度
patchcore:
  n_neighbors: 3              # 增加→更严格，减少→更敏感

# 阈值化
defect_mining:
  thresholding:
    percentile: 99.9          # 越高→越严格

# GPU内存优化
patchcore:
  tile_size: 448              # 减小→节省内存
```

---

## 🔄 版本说明

**当前版本**：基于Spatial PatchCore的无监督缺陷检测

**核心方法**：
- 位置对齐的Memory Bank
- KNN异常检测
- Tile-based高分辨率处理

**已移除**：
- 两阶段检测（效果不佳）
- 各种实验性方法
- 过程性文档

---

## 📧 获取帮助

1. **查看文档**：本目录下的5个核心文档
2. **检查配置**：`configs/default_config.yaml`中有详细注释
3. **查看示例**：`START_HERE.md`中有完整示例
4. **调试模式**：`DEBUG_GUIDE.md`提供调试方法

---

**文档更新日期**：2025-11-17  
**系统版本**：1.0（精简版）  
**核心方法**：Spatial PatchCore V2

