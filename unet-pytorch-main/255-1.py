import os
import cv2

folder_path = r'C:\Users\Administrator\Desktop\unet-pytorch-main\test\K-01\indexLabel'

for filename in os.listdir(folder_path):
    if filename.endswith(('.jpeg', '.png')):
        # gray_image
        image_path = os.path.join(folder_path, filename)
        gray_image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

        # replace all pixels with a pixel value of 255 with 1
        # gray_image[gray_image == 110] = 1
        # gray_image[gray_image == 126] = 2
        # gray_image[gray_image == 145] = 3
        # gray_image[gray_image == 150] = 4
        gray_image[gray_image == 1] = 0
        gray_image[gray_image == 12] = 0
        gray_image[gray_image == 13] = 0
        gray_image[gray_image == 2] = 1
        gray_image[gray_image == 3] = 2
        gray_image[gray_image == 4] = 3
        gray_image[gray_image == 5] = 4
        gray_image[gray_image == 6] = 5
        gray_image[gray_image == 7] = 6
        gray_image[gray_image == 8] = 7
        gray_image[gray_image == 9] = 8
        gray_image[gray_image == 10] = 9
        gray_image[gray_image == 11] = 10
        gray_image[gray_image == 14] = 11
        gray_image[gray_image == 15] = 12
        gray_image[gray_image == 16] = 13
        gray_image[gray_image == 17] = 14
        gray_image[gray_image == 18] = 15

        # Saving the modified image
        output_path = os.path.join(r'C:\Users\Administrator\Desktop\unet-pytorch-main\test\K-01\convert', filename)
        cv2.imwrite(output_path, gray_image)
