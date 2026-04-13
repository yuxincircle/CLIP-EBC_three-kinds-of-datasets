import os
import numpy as np
import cv2
from skimage.measure import regionprops, label

# 测试掩码处理函数
def test_extract_centers_from_mask(mask_path):
    # 读取掩码图像
    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    if mask is None:
        print(f"无法读取掩码文件: {mask_path}")
        return np.array([])
    
    print(f"掩码图像形状: {mask.shape}")
    print(f"掩码图像最大值: {mask.max()}")
    print(f"掩码图像最小值: {mask.min()}")
    print(f"掩码图像非零像素数: {np.count_nonzero(mask)}")
    
    # 二值化处理 - 使用修改后的阈值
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
        print(f"区域 {i+1}: 质心坐标 ({x:.2f}, {y:.2f})")
    
    return np.array(centers)

# 测试一个掩码文件
if __name__ == "__main__":
    # 选择一个掩码文件进行测试
    mask_path = r"D:\download from MicroSoft\apple\detection\train\masks\20150919_174151_image1.png"
    print(f"测试掩码文件: {mask_path}")
    
    centers = test_extract_centers_from_mask(mask_path)
    print(f"\n提取的中心坐标数量: {len(centers)}")
    print(f"中心坐标: {centers}")
