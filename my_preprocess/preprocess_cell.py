import os
import numpy as np
import cv2
import shutil

# 数据集路径
#INPUT_DIR = "/kaggle/input/datasets/nth2165/cell-counting-roboflow-segmentation-masks/Cell_Counting_dataset_from_roboflow"

INPUT_DIR = r"D:\cell\Cell_Counting_dataset_from_roboflow"

OUTPUT_DIR = "./data/cell"

# 创建输出目录结构
def create_output_dirs():
    for split in ['train', 'val', 'test']:
        os.makedirs(os.path.join(OUTPUT_DIR, split, 'images'), exist_ok=True)
        os.makedirs(os.path.join(OUTPUT_DIR, split, 'labels'), exist_ok=True)

# 从.txt文件中提取边界框中心坐标
def extract_centers_from_txt(txt_path, image_width, image_height):
    centers = []
    
    with open(txt_path, 'r') as f:
        lines = f.readlines()
    
    for line in lines:
        parts = line.strip().split()
        if len(parts) == 5:
            # 格式: class x_center y_center width height (归一化坐标)
            class_id, x_center_norm, y_center_norm, width_norm, height_norm = map(float, parts)
            
            # 转换为像素坐标
            x_center = x_center_norm * image_width
            y_center = y_center_norm * image_height
            
            centers.append([x_center, y_center])
    
    return np.array(centers)

# 处理Cell Counting数据集
def process_cell_counting():
    create_output_dirs()
    
    # 处理train、val、test三个数据集
    splits = ['train', 'valid', 'test']
    output_splits = ['train', 'val', 'test']
    
    for input_split, output_split in zip(splits, output_splits):
        images_dir = os.path.join(INPUT_DIR, input_split, 'images')
        labels_dir = os.path.join(INPUT_DIR, input_split, 'labels')
        
        image_files = [f for f in os.listdir(images_dir) if f.endswith(('.jpg', '.jpeg', '.png'))]
        
        for file_name in image_files:
            process_file(file_name, images_dir, labels_dir, output_split)
        
        print(f"{input_split} 数据集处理完成，共 {len(image_files)} 张图片")

# 处理单个文件
def process_file(file_name, images_dir, labels_dir, split):
    # 构建路径
    image_path = os.path.join(images_dir, file_name)
    txt_name = os.path.splitext(file_name)[0] + '.txt'
    txt_path = os.path.join(labels_dir, txt_name)
    
    # 检查文件是否存在
    if not os.path.exists(image_path) or not os.path.exists(txt_path):
        print(f"警告: 文件不存在 - {file_name}")
        return
    
    # 获取图像尺寸
    image = cv2.imread(image_path)
    if image is None:
        print(f"警告: 无法读取图像 - {file_name}")
        return
    height, width, _ = image.shape
    
    # 提取中心坐标
    centers = extract_centers_from_txt(txt_path, width, height)
    
    # 保存图像
    dest_image_path = os.path.join(OUTPUT_DIR, split, 'images', file_name)
    shutil.copy(image_path, dest_image_path)
    
    # 保存标注为.npy文件
    label_name = os.path.splitext(file_name)[0] + '.npy'
    dest_label_path = os.path.join(OUTPUT_DIR, split, 'labels', label_name)
    np.save(dest_label_path, centers)

if __name__ == "__main__":
    process_cell_counting()
