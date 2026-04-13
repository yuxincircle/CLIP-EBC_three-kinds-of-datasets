import os
import numpy as np
import cv2
from skimage.measure import regionprops, label
import shutil
from sklearn.model_selection import train_test_split

# 数据集路径
#INPUT_DIR = "/kaggle/input/datasets/sabrinaprity70/minneapple-detection/detection"
INPUT_DIR = r"D:\download from MicroSoft\apple\detection"
OUTPUT_DIR = r"./data/apple"

# 打印路径信息以便调试
print(f"输入目录: {INPUT_DIR}")
print(f"输出目录: {OUTPUT_DIR}")

# 创建输出目录结构
def create_output_dirs():
    for split in ['train', 'val', 'test']:
        os.makedirs(os.path.join(OUTPUT_DIR, split, 'images'), exist_ok=True)
        os.makedirs(os.path.join(OUTPUT_DIR, split, 'labels'), exist_ok=True)

# 从掩码图像中提取苹果中心坐标
def extract_centers_from_mask(mask_path):
    # 读取掩码图像
    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    if mask is None:
        return np.array([])
    
    # 计算掩码图像的最大值，动态设置阈值
    max_value = mask.max()
    if max_value == 0:
        return np.array([])
    
    # 使用自适应阈值进行二值化
    # 对于掩码图像，使用较低的阈值来确保所有苹果区域都被检测到
    _, binary_mask = cv2.threshold(mask, 1, 255, cv2.THRESH_BINARY)
    
    # 连通区域分析
    labeled_mask = label(binary_mask)
    props = regionprops(labeled_mask)
    
    # 提取每个连通区域的中心坐标
    centers = []
    for prop in props:
        # 获取质心坐标 (y, x)
        y, x = prop.centroid
        centers.append([x, y])  # 转换为 (x, y) 格式
    
    return np.array(centers)

# 处理MinneApple数据集
def process_minneapple():
    create_output_dirs()
    
    # 获取所有训练图像和掩码
    train_images_dir = os.path.join(INPUT_DIR, 'train', 'images')
    train_masks_dir = os.path.join(INPUT_DIR, 'train', 'masks')
    
    image_files = [f for f in os.listdir(train_images_dir) if f.endswith(('.png', '.jpg', '.jpeg'))]
    
    # 划分训练、验证、测试集 (60%:20%:20%)
    train_files, temp_files = train_test_split(image_files, test_size=0.4, random_state=42)
    val_files, test_files = train_test_split(temp_files, test_size=0.5, random_state=42)
    
    # 处理训练集
    for file_name in train_files:
        process_file(file_name, train_images_dir, train_masks_dir, 'train')
    
    # 处理验证集
    for file_name in val_files:
        process_file(file_name, train_images_dir, train_masks_dir, 'val')
    
    # 处理测试集
    for file_name in test_files:
        process_file(file_name, train_images_dir, train_masks_dir, 'test')
    
    print(f"MinneApple数据集处理完成！")
    print(f"训练集: {len(train_files)} 张图片")
    print(f"验证集: {len(val_files)} 张图片")
    print(f"测试集: {len(test_files)} 张图片")

# 处理单个文件
def process_file(file_name, images_dir, masks_dir, split):
    # 构建路径
    image_path = os.path.join(images_dir, file_name)
    mask_path = os.path.join(masks_dir, file_name)
    
    # 检查文件是否存在
    if not os.path.exists(image_path) or not os.path.exists(mask_path):
        print(f"警告: 文件不存在 - {file_name}")
        return
    
    # 提取中心坐标
    centers = extract_centers_from_mask(mask_path)
    
    # 保存图像
    dest_image_path = os.path.join(OUTPUT_DIR, split, 'images', file_name)
    shutil.copy(image_path, dest_image_path)
    
    # 保存标注为.npy文件
    label_name = os.path.splitext(file_name)[0] + '.npy'
    dest_label_path = os.path.join(OUTPUT_DIR, split, 'labels', label_name)
    np.save(dest_label_path, centers)

if __name__ == "__main__":
    process_minneapple()
