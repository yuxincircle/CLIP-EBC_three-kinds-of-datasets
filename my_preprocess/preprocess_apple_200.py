import os
import numpy as np
import cv2
from skimage.measure import regionprops, label
import shutil

# 数据集路径
INPUT_DIR = r"D:\download from MicroSoft\apple\detection"
OUTPUT_DIR = r"data/apple"

# 限制使用的图片数量
MAX_IMAGES = 200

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
    
    # 使用较低的阈值进行二值化，确保所有苹果区域都被检测到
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

# 处理MinneApple数据集
def process_minneapple():
    create_output_dirs()
    
    # 获取所有训练图像和掩码
    train_images_dir = os.path.join(INPUT_DIR, 'train', 'images')
    train_masks_dir = os.path.join(INPUT_DIR, 'train', 'masks')
    
    # 获取所有图像文件
    image_files = [f for f in os.listdir(train_images_dir) if f.endswith(('.png', '.jpg', '.jpeg'))]
    
    # 限制使用的图片数量
    image_files = image_files[:MAX_IMAGES]
    total_images = len(image_files)
    print(f"使用 {total_images} 张图片进行处理")
    
    # 按照3:1:1划分数据集
    # 训练集: 60%, 验证集: 20%, 测试集: 20%
    train_size = int(total_images * 0.6)
    val_size = int(total_images * 0.2)
    test_size = total_images - train_size - val_size
    
    train_files = image_files[:train_size]
    val_files = image_files[train_size:train_size+val_size]
    test_files = image_files[train_size+val_size:]
    
    print(f"训练集: {len(train_files)} 张图片")
    print(f"验证集: {len(val_files)} 张图片")
    print(f"测试集: {len(test_files)} 张图片")
    
    # 处理训练集
    print("\n处理训练集...")
    for i, file_name in enumerate(train_files):
        if i % 20 == 0:
            print(f"处理进度: {i}/{len(train_files)}")
        process_file(file_name, train_images_dir, train_masks_dir, 'train')
    
    # 处理验证集
    print("\n处理验证集...")
    for i, file_name in enumerate(val_files):
        if i % 10 == 0:
            print(f"处理进度: {i}/{len(val_files)}")
        process_file(file_name, train_images_dir, train_masks_dir, 'val')
    
    # 处理测试集
    print("\n处理测试集...")
    for i, file_name in enumerate(test_files):
        if i % 10 == 0:
            print(f"处理进度: {i}/{len(test_files)}")
        process_file(file_name, train_images_dir, train_masks_dir, 'test')
    
    print(f"\nMinneApple数据集处理完成！")
    print(f"总处理图片数: {total_images}")
    print(f"训练集: {len(train_files)} 张图片")
    print(f"验证集: {len(val_files)} 张图片")
    print(f"测试集: {len(test_files)} 张图片")

if __name__ == "__main__":
    process_minneapple()
