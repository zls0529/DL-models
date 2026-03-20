import os
from PIL import Image
from tqdm import tqdm

#--------------------------------------------------------#
#   Origin_JPEGImages_path
#   Out_JPEGImages_path
#--------------------------------------------------------#
Origin_JPEGImages_path = r"C:\Users\Administrator\Desktop\unet-pytorch-main\test\K-01\image"
Out_JPEGImages_path = r"C:\Users\Administrator\Desktop\unet-pytorch-main\test\K-01\convert"

def process_images(input_folder, output_folder):
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    for root, _, files in os.walk(input_folder):
        for file in tqdm(files):
            if file.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff')):
                # Build full paths to input and output files
                input_path = os.path.join(root, file)
                relative_path = os.path.relpath(root, input_folder)
                output_dir = os.path.join(output_folder, relative_path)
                if not os.path.exists(output_dir):
                    os.makedirs(output_dir)
                output_path = os.path.join(output_dir, os.path.splitext(file)[0] + '.jpg')

                image = Image.open(input_path)
                image = image.convert('RGB')
                image.save(output_path)

if __name__ == "__main__":
    print("正在遍历全部图片。")
    process_images(Origin_JPEGImages_path, Out_JPEGImages_path)
    print("Image processing is complete.")
