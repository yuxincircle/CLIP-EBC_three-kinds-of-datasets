import os
import numpy as np

# 检查生成的标签文件中的GT count
def check_gt_count(output_dir):
    # 检查三个数据集划分
    splits = ['train', 'val', 'test']
    
    for split in splits:
        labels_dir = os.path.join(output_dir, split, 'labels')
        if not os.path.exists(labels_dir):
            print(f"{split}标签目录不存在: {labels_dir}")
            continue
        
        # 获取所有标签文件
        label_files = [f for f in os.listdir(labels_dir) if f.endswith('.npy')]
        print(f"\n检查 {split} 集，共 {len(label_files)} 个标签文件:")
        
        # 统计非零GT count的文件数量
        non_zero_count = 0
        total_count = 0
        
        for i, label_file in enumerate(label_files[:10]):  # 只检查前10个文件
            label_path = os.path.join(labels_dir, label_file)
            centers = np.load(label_path)
            count = len(centers)
            total_count += count
            if count > 0:
                non_zero_count += 1
                print(f"  {label_file}: GT count = {count}")
            else:
                print(f"  {label_file}: GT count = {count} (警告: 无苹果)")
        
        if len(label_files) > 10:
            print(f"  ... 还有 {len(label_files) - 10} 个文件未显示")
        
        if len(label_files) > 0:
            avg_count = total_count / len(label_files)
            print(f"  统计: {non_zero_count}/{len(label_files)} 个文件有苹果，平均每个文件 {avg_count:.2f} 个苹果")

if __name__ == "__main__":
    # 苹果数据集的输出目录
    output_dir = r"data/apple"
    check_gt_count(output_dir)
