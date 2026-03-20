import os
from PIL import Image


def check_image_depths(directory):
    # 获取指定目录下的所有文件
    files = os.listdir(directory)

    # 过滤出所有图像文件（假设图像文件的扩展名为jpg, png, jpeg, bmp等）
    image_files = [file for file in files if file.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))]

    if not image_files:
        print("指定目录中没有找到图像文件")
        return

    # 获取第一张图像的深度
    first_image_path = os.path.join(directory, image_files[0])
    with Image.open(first_image_path) as img:
        depth = len(img.getbands())

    # 检查所有图像文件的深度是否一致
    for image_file in image_files:
        image_path = os.path.join(directory, image_file)
        with Image.open(image_path) as img:
            if len(img.getbands()) != depth:
                print("图像文件的深度不一致")
                return

    # 如果所有图像文件的深度一致，则输出深度
    print(f"所有图像文件的深度一致，深度为 {depth} 个通道")


# 使用示例
directory = r'C:\Users\Administrator\Desktop\faster-rcnn-pytorch-master\VOCdevkit\VOC2007\JPEGImages'
check_image_depths(directory)
