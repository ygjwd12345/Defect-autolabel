# 🚀 从这里开始

欢迎使用 PCB 缺陷自动标注系统！

---

## 📍 您现在的位置

您已经拥有一个完整的无监督缺陷检测系统，包含：

✅ 完整的处理流程  
✅ 逐步调试工具  
✅ 详细的文档  
✅ 您的数据已准备好（data/1/ 和 data/2/）  
🆕 **两阶段检测系统**（低分辨率初筛 + 高分辨率精检，减少 60% 误报）

---

## 🎯 推荐的使用流程

### ⚡ 快速路线：直接命令行

**适合：** 喜欢直接执行命令，不想用脚本

```bash
# 1️⃣ 安装依赖
cd /Users/yangguanglei/Desktop/project/Defect-autolabel
pip install -r requirements.txt

# 2️⃣ 逐步调试（所有命令可直接复制执行）
python scripts/debug_alignment.py --batch_id 1
python scripts/debug_template.py --batch_id 1
python scripts/debug_detection.py --batch_id 1
python scripts/run_single.py --batch_id 1

# 3️⃣ 查看结果
open outputs/1/visualizations/
```

**完整命令列表：** 📋 查看 **`COMMANDS.md`** ← **所有可执行命令都在这里！**

---

### ✨ 推荐配置：分块精检（当前最佳方法）

**适合：** 所有场景，特别是大尺寸PCB图像

**特点：**
- 🎯 **保持原始分辨率**：不降采样，细节清晰
- 📈 **检测精度高**：tile-based处理，适合2K+图像
- 💾 **特征缓存**：首次运行后，后续调试快速
- ⚡ **GPU优化**：自动分块避免OOM

**快速运行**：

```bash
# 默认已启用分块处理，直接运行即可
python scripts/run_single.py --batch_id 1

# 查看结果
xdg-open outputs/1/visualizations/
```

**配置说明**（`configs/default_config.yaml`）：

```yaml
patchcore:
  use_tiling: true       # ✅ 启用分块处理（默认）
  tile_size: 448         # 块大小（根据GPU调整）
  tile_overlap: 64       # 重叠区域（避免边界问题）
  use_cache: true        # ✅ 启用特征缓存
```

---

### 🆕 交互式路线：使用调试向导（可选）

**适合：** 喜欢菜单式界面

```bash
# 启动交互式调试向导
./debug_start.sh 1

# 按照菜单选择步骤
```

**详细指南：** 阅读 `DEBUG_GUIDE.md` 或 `QUICKSTART_DEBUG.md`

---

## 📂 您的数据结构

```
data/
├── 1/          # 批次 1 (13 张 PCB 图像)
│   ├── Pic_20250928172134703.png
│   ├── Pic_20250928172147348.png
│   └── ...
└── 2/          # 批次 2 (8 张 PCB 图像)
    ├── Pic_20250928165851899.png
    └── ...
```

✅ 数据已准备就绪！

---

## 🎬 立即开始

### 选项 A：我想逐步调试（推荐新手）

```bash
./debug_start.sh 1
```

然后选择 `all` 自动执行所有调试步骤。

### 选项 B：我想快速看效果

```bash
pip install -r requirements.txt
python scripts/run_single.py --batch_id 1
```

几分钟后查看 `outputs/1/visualizations/`

### 选项 C：我想先了解系统

阅读文档：
- `README.md` - 完整使用手册
- `DEBUG_GUIDE.md` - 逐步调试详解
- `QUICKSTART_DEBUG.md` - 快速调试指南

---

## 📊 预期结果

处理完成后，您将得到：

```
outputs/1/
├── 📁 heatmaps/              异常热图
├── 📁 masks/                 缺陷 mask（每个缺陷一个文件）
├── 📁 visualizations/        可视化结果
│   ├── *_viz.png            检测结果（带bbox）
│   └── *_grid.png           对比网格图
├── 📄 pseudo_labels.json     伪标签（JSON格式）
├── 📄 pseudo_labels_coco.json 伪标签（COCO格式）
├── 📁 yolo_labels/           伪标签（YOLO格式）
├── 🖼️  golden_template.png    黄金模板
└── 🖼️  reference_template.png 对齐参考图
```

---

## 🔧 调试流程概览

```
┌─────────────────────────────────────────┐
│  步骤 1: 图像对齐调试 ⏱️ 2-5 分钟      │
│  python scripts/debug_alignment.py      │
│  → 确保图像正确对齐                     │
└─────────────────────────────────────────┘
              ↓
┌─────────────────────────────────────────┐
│  步骤 2: 黄金模板调试 ⏱️ 3-8 分钟      │
│  python scripts/debug_template.py       │
│  → 验证模板质量                          │
└─────────────────────────────────────────┘
              ↓
┌─────────────────────────────────────────┐
│  步骤 3: 缺陷检测调试 ⏱️ 2-5 分钟      │
│  python scripts/debug_detection.py      │
│  → 调优检测参数                          │
└─────────────────────────────────────────┘
              ↓
┌─────────────────────────────────────────┐
│  步骤 4: 完整流程测试 ⏱️ 5-15 分钟     │
│  python scripts/run_single.py           │
│  → 生成最终伪标签                        │
└─────────────────────────────────────────┘
```

**总耗时：** 约 15-30 分钟（取决于图像数量）

---

## 💡 常见使用场景

### 场景 1：我只想处理批次 1
```bash
python scripts/run_single.py --batch_id 1
```

### 场景 2：检测效果不好，有太多误报
```bash
# 1. 调试检测参数
python scripts/debug_detection.py --batch_id 1

# 2. 根据结果修改配置
vim configs/default_config.yaml

# 3. 重新运行
python scripts/run_single.py --batch_id 1
```

### 场景 3：图像对齐失败
```bash
# 测试不同对齐方法
python scripts/debug_alignment.py --batch_id 1 --methods orb sift ecc

# 查看结果，选择最佳方法
open debug_outputs/alignment/1/

# 更新配置
vim configs/default_config.yaml  # 修改 alignment.method
```

### 场景 4：批量处理所有批次
```bash
python scripts/run_batch.py
```

---

## 📚 文档导航

| 文档 | 用途 | 阅读时间 |
|------|------|---------|
| **START_HERE.md** _(本文)_ | 快速入门 | 5 分钟 |
| `QUICKSTART.md` | 快速使用指南 | 5 分钟 |
| `QUICKSTART_DEBUG.md` | 快速调试指南 | 10 分钟 |
| `DEBUG_GUIDE.md` | 完整调试教程 | 30 分钟 |
| `README.md` | 完整使用手册 | 45 分钟 |
| `example_usage.py` | 代码示例 | 10 分钟 |
| `CHANGELOG.md` | 版本记录 | 3 分钟 |

---

## ⚙️ 默认配置说明

当前配置：`configs/default_config.yaml`

主要参数：
- **对齐方法**: ORB（快速，适合轻微偏移）
- **聚合方法**: Median（抗干扰）
- **差异度量**: MSE（对大差异敏感）
- **阈值方法**: Otsu（自动阈值）
- **最小缺陷面积**: 50 像素

这些参数适合大多数场景，但您可能需要根据实际效果调整。

---

## 🆘 需要帮助？

### 问题：不知道从哪里开始？
**答案：** 运行 `./debug_start.sh 1` 并选择 `all`

### 问题：想快速看效果？
**答案：** 运行 `python scripts/run_single.py --batch_id 1`

### 问题：检测效果不理想？
**答案：** 阅读 `QUICKSTART_DEBUG.md` 的"常见问题快速解决"部分

### 问题：想深入理解系统？
**答案：** 阅读 `README.md` 和 `DEBUG_GUIDE.md`

### 问题：遇到报错？
**答案：** 检查 `outputs/defect_mining.log` 日志文件

---

## ✅ 快速检查清单

在开始之前，确保：

- ✅ Python 3.7+ 已安装
- ✅ 依赖包已安装（`pip install -r requirements.txt`）
- ✅ 数据目录存在且包含图像（`ls data/1/`）
- ✅ 有写入权限（`touch outputs/test.txt`）

---

## 🎉 准备好了吗？

选择您的路线：

```bash
# 路线 A: 逐步调试（推荐）
./debug_start.sh 1

# 路线 B: 快速运行
python scripts/run_single.py --batch_id 1
```

**祝您使用愉快！** 🚀

---

_有问题？查看 README.md 或 DEBUG_GUIDE.md 获取更多帮助。_

