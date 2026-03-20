
import os
from PIL import Image
from tqdm import tqdm

#--------------------------------------------------------#
#   Origin_GrayImages_path   原始灰度图像所在的路径
#   Out_RGBImages_path       输出RGB图像所在的路径
#--------------------------------------------------------#
Origin_GrayImages_path = r"C:\Users\Administrator\Desktop\pspnet-pytorch-master\demo\hui"
############################################
#### 创一下这个show result文件夹 在miou out目录下！！！
Out_RGBImages_path = r"C:\Users\Administrator\Desktop\pspnet-pytorch-master\demo\correct"

# 指定灰度值和对应的RGB值
gray_to_rgb_map = {
    0:(0, 0, 0),  # unlabelled
    1:(60, 180, 75),  # dirt
    2:(255, 225, 25),  # mud
    3:(0, 130, 200),  # water
    4:(145, 30, 180),  # gravel
    5:(70, 240, 240),  # other-terrain
    6:(240, 50, 230),  # tree-trunk
    7:(210, 245, 60),  # tree-foliage
    8:(230, 25, 75),  # bush
    9:(0, 128, 128),  # fence
    10:(170, 110, 40),  # structure
    11:(170, 255, 195),  # rock
    12:(128, 128, 0),  # log
    13:(250, 190, 190),  # other-object
    14:(0, 0, 128),  # sky
    15:(128, 128, 128)  # grass
}

def convert_gray_to_rgb(input_folder, output_folder):
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    # 遍历输入文件夹中的所有文件和文件夹
    for root, _, files in os.walk(input_folder):
        for file in tqdm(files):
            if file.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff')):
                # 构建输入和输出文件的完整路径
                input_path = os.path.join(root, file)
                relative_path = os.path.relpath(root, input_folder)
                output_dir = os.path.join(output_folder, relative_path)
                if not os.path.exists(output_dir):
                    os.makedirs(output_dir)
                output_path = os.path.join(output_dir, os.path.splitext(file)[0] + '.png')

                # 打开灰度图像
                gray_image = Image.open(input_path).convert('L')
                gray_pixels = gray_image.load()

                # 创建一个新的RGB图像
                rgb_image = Image.new('RGB', gray_image.size)
                rgb_pixels = rgb_image.load()

                for y in range(gray_image.height):
                    for x in range(gray_image.width):
                        gray_value = gray_pixels[x, y]
                        rgb_value = gray_to_rgb_map.get(gray_value, (0, 0, 0))  # 默认值为黑色
                        rgb_pixels[x, y] = rgb_value

                rgb_image.save(output_path)

if __name__ == "__main__":
    print("正在将灰度图像转换为特定RGB图像。")
    convert_gray_to_rgb(Origin_GrayImages_path, Out_RGBImages_path)
    print("图像转换完成。")

