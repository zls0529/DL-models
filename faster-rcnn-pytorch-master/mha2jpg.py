import os
import SimpleITK as sitk
import cv2
import numpy as np

def normalize_image(image_array):
    # 归一化图像到0-255范围
    img_min = np.min(image_array)
    img_max = np.max(image_array)
    normalized_image = (image_array - img_min) / (img_max - img_min) * 255
    return normalized_image.astype(np.uint8)

def convert_mha_to_jpg(input_folder, output_folder):
    # 确保输出文件夹存在
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    # 遍历输入文件夹中的所有 .mha 文件
    for filename in os.listdir(input_folder):
        if filename.endswith(".mha"):
            # 构建完整的文件路径
            input_path = os.path.join(input_folder, filename)
            # 读取 .mha 文件
            image = sitk.ReadImage(input_path)
            # 将 SimpleITK 图像转换为 numpy 数组
            image_array = sitk.GetArrayFromImage(image)
            # 归一化图像
            image_array = normalize_image(image_array)
            # 构建输出文件路径
            output_path = os.path.join(output_folder, filename.replace(".mha", ".jpg"))
            # 保存为 .jpg 文件
            cv2.imwrite(output_path, image_array)
            print(f"Converted {input_path} to {output_path}")


input_folder = r"C:\Users\Administrator\Desktop\faster-rcnn-pytorch-master\mha"
output_folder = r"C:\Users\Administrator\Desktop\faster-rcnn-pytorch-master\VOCdevkit\VOC2007\JPEGImages"

convert_mha_to_jpg(input_folder, output_folder)
