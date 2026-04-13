import os
import numpy as np
import cv2
from skimage.measure import regionprops, label
import shutil

# 从掩码图像中提取苹果中心坐标（使用修复后的代码）
def extract_centers_from_mask(mask_path):
    # 读取掩码图像
    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    if mask is None:
        print(f"无法读取掩码文件: {mask_path}")
        return np.array([])
    
    # 计算掩码图像的最大值，动态设置阈值
    max_value = mask.max()
    if max_value == 0:
        print(f"掩码文件全为0: {mask_path}")
        return np.array([])
    
    print(f"掩码图像最大值: {max_value}")
    print(f"掩码图像非零像素数: {np.count_nonzero(mask)}")
    
    # 使用自适应阈值进行二值化
    _, binary_mask = cv2.threshold(mask, 1, 255, cv2.THRESH_BINARY)
    print(f"二值化后非零像素数: {np.count_nonzero(binary_mask)}")
    
    # 连通区域分析
    labeled_mask = label(binary_mask)
    props = regionprops(labeled_mask)
    print(f"检测到的连通区域数量: {len(props)}")
    
    # 提取每个连通区域的中心坐标
    centers = []
    for i, prop in enumerate(props):
        # 获取质心坐标 (y, x)
        y, x = prop.centroid
        centers.append([x, y])  # 转换为 (x, y) 格式
        if i < 5:  # 只显示前5个区域
            print(f"区域 {i+1}: 质心坐标 ({x:.2f}, {y:.2f})")
    
    return np.array(centers)

# 测试单个文件
def test_single_file():
    # 选择一个掩码文件进行测试
    mask_path = r"D:\download from MicroSoft\apple\detection\train\masks\20150919_174151_image1.png"
    image_path = r"D:\download from MicroSoft\apple\detection\train\images\20150919_174151_image1.png"
    
    print(f"测试掩码文件: {mask_path}")
    print(f"测试图像文件: {image_path}")
    
    # 提取中心坐标
    centers = extract_centers_from_mask(mask_path)
    print(f"\n提取的中心坐标数量: {len(centers)}")
    
    # 保存为npy文件
    output_dir = r"./test_output"
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, "test_centers.npy")
    np.save(output_path, centers)
    print(f"\n中心坐标已保存到: {output_path}")
    
    # 验证保存的文件
    loaded_centers = np.load(output_path)
    print(f"\n从文件加载的中心坐标数量: {len(loaded_centers)}")
    print(f"加载的中心坐标: {loaded_centers[:3]}")  # 只显示前3个

if __name__ == "__main__":
    test_single_file()
