import matplotlib.pyplot as plt
import numpy as np
import json

# 从train.log提取的数据 - 修正长度匹配
epochs = list(range(1, 19))  # 改为1-18，共18个epoch
train_loss = [145.96, 95.54, 83.83, 74.99, 71.78, 66.37, 60.87, 57.94, 53.80, 53.69, 
              48.57, 47.99, 45.29, 46.90, 43.87, 45.10, 43.89, 42.37]

# 评估指标 - 只取前18个epoch对应的值
val_mae = [644.72, 539.35, 465.53, 280.98, 208.35, 195.61, 202.69, 139.77, 55.74, 54.71,
           48.93, 30.05, 111.31, 92.71, 33.89, 48.87, 39.99, 145.47]
val_rmse = [655.56, 554.62, 476.24, 297.14, 223.01, 205.70, 214.64, 150.32, 74.63, 65.05,
            64.13, 48.98, 121.30, 113.69, 43.03, 60.75, 54.51, 173.31]

print(f"数据长度检查: epochs={len(epochs)}, train_loss={len(train_loss)}, val_mae={len(val_mae)}")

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

# 加载测试结果
with open(r'/test/crowd/evaluation_results.json', 'r') as f:
    results = json.load(f)

# 提取预测误差
gt_counts = [r['gt_count'] for r in results['detailed_results']]
pred_counts = [r['pred_count'] for r in results['detailed_results']]

# 图3: 真实值 vs 预测值散点图
ax3 = axes[2]
ax3.scatter(gt_counts, pred_counts, alpha=0.5, s=30)
max_val = max(max(gt_counts), max(pred_counts))
ax3.plot([0, max_val], [0, max_val], 'r--', linewidth=2, label='Perfect Prediction')
ax3.set_xlabel('Ground Truth Count', fontsize=12)
ax3.set_ylabel('Predicted Count', fontsize=12)
ax3.set_title(f'Predictions vs Ground Truth\nMAE: {results["mae"]:.2f}, RMSE: {results["rmse"]:.2f}', fontsize=14)
ax3.legend(fontsize=11)
ax3.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('crowd_analysis.png', dpi=150, bbox_inches='tight')
plt.show()

print("\n分析完成！可视化图片已保存: crowd_analysis.png")