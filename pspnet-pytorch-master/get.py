import os
import cv2
import numpy as np

# 文件夹路径
folder_path = r'E:\pspnet-pytorch-master\VOCdevkit\VOC2007\SegmentationClass'  # 替换成你的文件夹路径

# 初始化一个字典用于存储像素值及其对应的数量
pixel_value_counts = {}

# 遍历文件夹中的图像文件
for filename in os.listdir(folder_path):
    if filename.endswith(('.jpg', '.jpeg', '.png')):  # 确保文件是图像文件
        # 读取灰度图像
        image_path = os.path.join(folder_path, filename)
        gray_image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

        # 将图像扁平化，以便使用 np.unique
        flat_pixels = gray_image.flatten()

        # 获取唯一的像素值及其对应的数量
        unique_values, counts = np.unique(flat_pixels, return_counts=True)

        # 将结果添加到字典中
        for value, count in zip(unique_values, counts):
            if value in pixel_value_counts:
                pixel_value_counts[value] += count
            else:
                pixel_value_counts[value] = count

# 打印结果
for value, count in pixel_value_counts.items():
    print(f"Pixel value: {value}, Count: {count}")



