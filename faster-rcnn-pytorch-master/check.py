import os
from PIL import Image


def check_image_sizes(directory):
    # 获取指定目录下的所有文件
    files = os.listdir(directory)

    # 过滤出所有图像文件（假设图像文件的扩展名为jpg, png, jpeg, bmp等）
    image_files = [file for file in files if file.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))]

    if not image_files:
        print("指定目录中没有找到图像文件")
        return

    # 获取第一张图像的大小
    first_image_path = os.path.join(directory, image_files[0])
    with Image.open(first_image_path) as img:
        width, height = img.size

    # 检查所有图像文件的大小是否一致
    for image_file in image_files:
        image_path = os.path.join(directory, image_file)
        with Image.open(image_path) as img:
            if img.size != (width, height):
                print("图像文件的大小不一致")
                return

    # 如果所有图像文件的大小一致，则输出宽度和高度
    print(f"所有图像文件的大小一致，宽度为 {width} 像素，高度为 {height} 像素")


# 使用示例
directory = r'C:\Users\Administrator\Desktop\faster-rcnn-pytorch-master\VOCdevkit\VOC2007\JPEGImages'
check_image_sizes(directory)
