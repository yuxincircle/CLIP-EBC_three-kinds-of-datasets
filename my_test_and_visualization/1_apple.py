import matplotlib.pyplot as plt
import numpy as np
import json

# ==================== 第一部分：训练过程数据提取 ====================
epochs = list(range(1, 21))

# 训练损失
train_loss = [246.60, 86.31, 87.65, 85.38, 81.99, 79.27, 71.26, 69.69, 68.51, 60.22,
              58.62, 56.33, 55.86, 52.83, 50.09, 46.10, 46.32, 42.81, 43.46, 42.38]

# 验证指标
val_mae = [672.76, 619.59, 932.90, 538.96, 719.22, 628.12, 369.81, 446.21, 426.76, 498.76,
           387.10, 385.22, 346.94, 254.45, 337.99, 234.35, 291.70, 233.78, 168.37, 125.31]
val_rmse = [673.09, 620.05, 940.38, 541.77, 726.55, 639.24, 373.58, 452.24, 431.77, 510.52,
            402.10, 395.34, 354.70, 259.09, 351.45, 242.00, 302.84, 243.04, 170.62, 127.03]

print("=" * 70)
print("MinneApple数据集训练过程分析")
print("=" * 70)
print(f"训练轮数: {len(epochs)}")
print(f"初始训练损失: {train_loss[0]:.2f}")
print(f"最终训练损失: {train_loss[-1]:.2f}")
print(f"损失下降幅度: {(1 - train_loss[-1]/train_loss[0]) * 100:.1f}%")
print(f"最佳验证MAE: {min(val_mae):.2f} (Epoch {val_mae.index(min(val_mae)) + 1})")
print(f"最佳验证RMSE: {min(val_rmse):.2f} (Epoch {val_rmse.index(min(val_rmse)) + 1})")

# ==================== 第二部分：测试结果加载与分析 ====================
with open(r'/test/apple/evaluation_results.json', 'r') as f:
    results = json.load(f)

gt_counts = [r['gt_count'] for r in results['detailed_results']]
pred_counts = [r['pred_count'] for r in results['detailed_results']]

print("\n" + "=" * 70)
print("MinneApple数据集测试结果分析")
print("=" * 70)
print(f"数据集: {results['dataset']}")
print(f"测试样本数: {results['test_samples']}")
print(f"MAE: {results['mae']:.4f}")
print(f"RMSE: {results['rmse']:.4f}")

# ==================== 第三部分：可视化分析 ====================
# 创建一个包含三个图的图表
fig, axes = plt.subplots(3, 1, figsize=(12, 18))

# 图1: 训练和测试损失曲线
ax1 = axes[0]
ax1.plot(epochs, train_loss, 'b-o', label='Training Loss', markersize=4, linewidth=2)
ax1.plot(epochs, val_mae, 'r-s', label='Validation MAE', markersize=4, linewidth=2)
ax1.set_xlabel('Epoch', fontsize=12)
ax1.set_ylabel('Loss/Error', fontsize=12)
ax1.set_title('Training Loss and Validation MAE', fontsize=14)
ax1.legend(fontsize=11)
ax1.grid(True, alpha=0.3)

# 图2: MAE和RMSE曲线
ax2 = axes[1]
ax2.plot(epochs, val_mae, 'r-o', label='MAE', markersize=4, linewidth=2)
ax2.plot(epochs, val_rmse, 'b-s', label='RMSE', markersize=4, linewidth=2)
ax2.set_xlabel('Epoch', fontsize=12)
ax2.set_ylabel('Error', fontsize=12)
ax2.set_title('Validation Metrics (MAE and RMSE)', fontsize=14)
ax2.legend(fontsize=11)
ax2.grid(True, alpha=0.3)

# 图3: 真实值 vs 预测值散点图
ax3 = axes[2]
ax3.scatter(gt_counts, pred_counts, alpha=0.6, s=30, c='steelblue', edgecolors='black', linewidth=0.5)
max_val = max(max(gt_counts), max(pred_counts))
ax3.plot([0, max_val], [0, max_val], 'r--', linewidth=2, label='Perfect Prediction')
ax3.set_xlabel('Ground Truth Count', fontsize=12)
ax3.set_ylabel('Predicted Count', fontsize=12)
ax3.set_title(f'Predictions vs Ground Truth\nMAE: {results["mae"]:.2f}, RMSE: {results["rmse"]:.2f}', fontsize=14)
ax3.legend(fontsize=11)
ax3.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('apple_analysis.png', dpi=150, bbox_inches='tight')
plt.show()

print("\n" + "=" * 70)
print("分析完成！可视化图片已保存:")
print("  - apple_analysis.png")
print("=" * 70)