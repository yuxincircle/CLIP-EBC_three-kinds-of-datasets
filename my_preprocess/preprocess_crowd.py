import os
import numpy as np
import scipy.io as sio
import shutil
from sklearn.model_selection import train_test_split

# 数据集路径
#INPUT_DIR = "/kaggle/input/datasets/tthien/shanghaitech/ShanghaiTech"
INPUT_DIR = r"D:\shanghaitech\ShanghaiTech"
OUTPUT_DIR = "./data/crowd"

# 创建输出目录结构
def create_output_dirs():
    for split in ['train', 'val', 'test']:
        os.makedirs(os.path.join(OUTPUT_DIR, split, 'images'), exist_ok=True)
        os.makedirs(os.path.join(OUTPUT_DIR, split, 'labels'), exist_ok=True)

# 从.mat文件中提取坐标
def extract_points_from_mat(mat_path):
    mat = sio.loadmat(mat_path)
    points = mat['image_info'][0, 0]['location'][0, 0]
    return points

# 处理ShanghaiTech数据集
def process_shanghaitech():
    create_output_dirs()
    
    # # 处理part_A和part_B
    # parts = ['part_A', 'part_B']
    # 只处理part_B
    parts = ['part_B']
    
    all_train_files = []
    all_test_files = []
    
    for part in parts:
        # 获取训练集文件
        train_images_dir = os.path.join(INPUT_DIR, part, 'train_data', 'images')
        train_gt_dir = os.path.join(INPUT_DIR, part, 'train_data', 'ground-truth')
        
        train_image_files = [f for f in os.listdir(train_images_dir) if f.endswith('.jpg')]
        for file_name in train_image_files:
            image_path = os.path.join(train_images_dir, file_name)
            gt_name = 'GT_' + file_name.replace('.jpg', '.mat')
            gt_path = os.path.join(train_gt_dir, gt_name)
            all_train_files.append((image_path, gt_path, file_name))
        
        # 获取测试集文件
        test_images_dir = os.path.join(INPUT_DIR, part, 'test_data', 'images')
        test_gt_dir = os.path.join(INPUT_DIR, part, 'test_data', 'ground-truth')
        
        test_image_files = [f for f in os.listdir(test_images_dir) if f.endswith('.jpg')]
        for file_name in test_image_files:
            image_path = os.path.join(test_images_dir, file_name)
            gt_name = 'GT_' + file_name.replace('.jpg', '.mat')
            gt_path = os.path.join(test_gt_dir, gt_name)
            all_test_files.append((image_path, gt_path, file_name))
    
    # 训练集保持不变
    train_files = all_train_files
    
    # 测试集划分为验证集和测试集 (50%:50%)
    val_files, test_files = train_test_split(all_test_files, test_size=0.5, random_state=42)
    
    # 处理训练集
    for image_path, gt_path, file_name in train_files:
        process_file(image_path, gt_path, file_name, 'train')
    
    # 处理验证集
    for image_path, gt_path, file_name in val_files:
        process_file(image_path, gt_path, file_name, 'val')
    
    # 处理测试集
    for image_path, gt_path, file_name in test_files:
        process_file(image_path, gt_path, file_name, 'test')
    
    print(f"ShanghaiTech数据集处理完成！")
    print(f"训练集: {len(train_files)} 张图片")
    print(f"验证集: {len(val_files)} 张图片")
    print(f"测试集: {len(test_files)} 张图片")

# 处理单个文件
def process_file(image_path, gt_path, file_name, split):
    # 检查文件是否存在
    if not os.path.exists(image_path) or not os.path.exists(gt_path):
        print(f"警告: 文件不存在 - {file_name}")
        return
    
    # 提取坐标
    points = extract_points_from_mat(gt_path)
    
    # 保存图像
    dest_image_path = os.path.join(OUTPUT_DIR, split, 'images', file_name)
    shutil.copy(image_path, dest_image_path)
    
    # 保存标注为.npy文件
    label_name = os.path.splitext(file_name)[0] + '.npy'
    dest_label_path = os.path.join(OUTPUT_DIR, split, 'labels', label_name)
    np.save(dest_label_path, points)

if __name__ == "__main__":
    process_shanghaitech()
