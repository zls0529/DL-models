import os
import cv2
import numpy as np

folder_path = r'C:\Users\Administrator\Desktop\unet-pytorch-main\VOCdevkit\VOC2007\SegmentationClass'

# Initialize a dictionary for storing pixel values and their corresponding quantities
pixel_value_counts = {}

for filename in os.listdir(folder_path):
    if filename.endswith(('.jpg', '.jpeg', '.png','.tif')):
        # gray_image
        image_path = os.path.join(folder_path, filename)
        gray_image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

        # Flatten the image to use np.unique
        flat_pixels = gray_image.flatten()

        # Get unique pixel values and their corresponding quantities
        unique_values, counts = np.unique(flat_pixels, return_counts=True)

        for value, count in zip(unique_values, counts):
            if value in pixel_value_counts:
                pixel_value_counts[value] += count
            else:
                pixel_value_counts[value] = count

for value, count in pixel_value_counts.items():
    print(f"Pixel value: {value}, Count: {count}")


'''
Pixel value: 1, Count: 1174505335
Pixel value: 6, Count: 1248926944
Pixel value: 7, Count: 4869327464
Pixel value: 11, Count: 11685734
Pixel value: 12, Count: 58143760
Pixel value: 13, Count: 9468094
Pixel value: 14, Count: 561108809
Pixel value: 15, Count: 1411899869
Pixel value: 8, Count: 220538014
Pixel value: 9, Count: 1568539
Pixel value: 4, Count: 7638569
Pixel value: 0, Count: 3487144
# 
Pixel value: 5, Count: 47
Pixel value: 3, Count: 34044202
Pixel value: 2, Count: 1372654
Pixel value: 10, Count: 282390
'''



####################################
'''
Pixel value: 1, Count: 1299624798
Pixel value: 6, Count: 1507786992
Pixel value: 7, Count: 5960695738
Pixel value: 11, Count: 11898089
Pixel value: 12, Count: 63407512
Pixel value: 13, Count: 11352749
Pixel value: 14, Count: 703266756
Pixel value: 15, Count: 1569174246
Pixel value: 8, Count: 235778001
Pixel value: 9, Count: 2589943
Pixel value: 4, Count: 20250616
Pixel value: 0, Count: 3539218
Pixel value: 5, Count: 595412
Pixel value: 3, Count: 39208212
Pixel value: 2, Count: 2919740
Pixel value: 10, Count: 10824746
'''