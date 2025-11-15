#!/bin/bash
# PCB 缺陷检测系统 - 逐步调试启动脚本

echo "=========================================="
echo "PCB 缺陷检测系统 - 逐步调试向导"
echo "=========================================="
echo ""

# 检查批次ID参数
if [ -z "$1" ]; then
    echo "用法: ./debug_start.sh <batch_id>"
    echo "示例: ./debug_start.sh 1"
    echo ""
    echo "可用批次:"
    ls -d data/*/ 2>/dev/null | xargs -n 1 basename
    exit 1
fi

BATCH_ID=$1
echo "目标批次: $BATCH_ID"
echo ""

# 检查批次是否存在
if [ ! -d "data/$BATCH_ID" ]; then
    echo "❌ 错误: 批次 '$BATCH_ID' 不存在"
    echo ""
    echo "可用批次:"
    ls -d data/*/ 2>/dev/null | xargs -n 1 basename
    exit 1
fi

# 显示菜单
echo "请选择要调试的步骤:"
echo ""
echo "  1️⃣  步骤 1: 图像对齐调试"
echo "  2️⃣  步骤 2: 黄金模板调试"
echo "  3️⃣  步骤 3: 缺陷检测调试"
echo "  4️⃣  步骤 4: 完整流程测试"
echo "  🔄 全部执行（逐步调试所有步骤）"
echo "  ❓ 查看调试指南"
echo ""
read -p "请输入选项 (1/2/3/4/all/help): " choice

case $choice in
    1)
        echo ""
        echo "🔧 开始图像对齐调试..."
        echo "=========================================="
        python scripts/debug_alignment.py --batch_id $BATCH_ID
        echo ""
        echo "✅ 对齐调试完成！"
        echo "📂 结果保存在: debug_outputs/alignment/$BATCH_ID/"
        echo ""
        echo "下一步: 查看结果后，运行步骤 2"
        echo "命令: ./debug_start.sh $BATCH_ID"
        ;;
    
    2)
        echo ""
        echo "🔧 开始黄金模板调试..."
        echo "=========================================="
        python scripts/debug_template.py --batch_id $BATCH_ID
        echo ""
        echo "✅ 模板调试完成！"
        echo "📂 结果保存在: debug_outputs/template/$BATCH_ID/"
        echo ""
        echo "下一步: 查看结果后，运行步骤 3"
        echo "命令: ./debug_start.sh $BATCH_ID"
        ;;
    
    3)
        echo ""
        echo "🔧 开始缺陷检测调试..."
        echo "=========================================="
        python scripts/debug_detection.py --batch_id $BATCH_ID
        echo ""
        echo "✅ 检测调试完成！"
        echo "📂 结果保存在: debug_outputs/detection/$BATCH_ID/"
        echo ""
        echo "下一步: 根据结果调整配置，运行步骤 4"
        echo "命令: ./debug_start.sh $BATCH_ID"
        ;;
    
    4)
        echo ""
        echo "🚀 开始完整流程测试..."
        echo "=========================================="
        python scripts/run_single.py --batch_id $BATCH_ID
        echo ""
        echo "✅ 完整流程测试完成！"
        echo "📂 结果保存在: outputs/$BATCH_ID/"
        echo ""
        echo "检查结果:"
        echo "  - 查看可视化: open outputs/$BATCH_ID/visualizations/"
        echo "  - 查看伪标签: cat outputs/$BATCH_ID/pseudo_labels.json"
        echo "  - 查看日志: tail outputs/defect_mining.log"
        ;;
    
    all|ALL)
        echo ""
        echo "🔄 开始逐步调试所有步骤..."
        echo ""
        
        echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
        echo "步骤 1/4: 图像对齐调试"
        echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
        python scripts/debug_alignment.py --batch_id $BATCH_ID
        
        echo ""
        read -p "⏸️  步骤 1 完成。查看 debug_outputs/alignment/$BATCH_ID/ 后按回车继续..." dummy
        
        echo ""
        echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
        echo "步骤 2/4: 黄金模板调试"
        echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
        python scripts/debug_template.py --batch_id $BATCH_ID
        
        echo ""
        read -p "⏸️  步骤 2 完成。查看 debug_outputs/template/$BATCH_ID/ 后按回车继续..." dummy
        
        echo ""
        echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
        echo "步骤 3/4: 缺陷检测调试"
        echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
        python scripts/debug_detection.py --batch_id $BATCH_ID
        
        echo ""
        read -p "⏸️  步骤 3 完成。查看 debug_outputs/detection/$BATCH_ID/ 并调整配置后按回车继续..." dummy
        
        echo ""
        echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
        echo "步骤 4/4: 完整流程测试"
        echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
        python scripts/run_single.py --batch_id $BATCH_ID
        
        echo ""
        echo "🎉 所有步骤完成！"
        echo ""
        echo "📊 结果汇总:"
        echo "  - 对齐调试: debug_outputs/alignment/$BATCH_ID/"
        echo "  - 模板调试: debug_outputs/template/$BATCH_ID/"
        echo "  - 检测调试: debug_outputs/detection/$BATCH_ID/"
        echo "  - 最终结果: outputs/$BATCH_ID/"
        ;;
    
    help|HELP|h)
        echo ""
        echo "📖 打开调试指南..."
        if command -v open &> /dev/null; then
            open DEBUG_GUIDE.md
        elif command -v xdg-open &> /dev/null; then
            xdg-open DEBUG_GUIDE.md
        else
            cat DEBUG_GUIDE.md
        fi
        ;;
    
    *)
        echo ""
        echo "❌ 无效的选项: $choice"
        echo "请重新运行脚本"
        exit 1
        ;;
esac

echo ""
echo "=========================================="
echo "✅ 完成！"
echo "=========================================="

