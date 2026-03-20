import os
import random

import numpy as np
from PIL import Image
from tqdm import tqdm

# -------------------------------------------------------#
#   To add a test set, modify trainval_percent
#   Modify train_percent to change the train/val split ratio (e.g., 9:1)
#
#   In this repository, the test set is treated as the validation set,
#   and there is no separate test split by default.
# -------------------------------------------------------#
trainval_percent = 1
train_percent = 0.9
# -------------------------------------------------------#
#   Path to the VOC dataset folder
#   Defaults to the VOC dataset under the project root directory
# -------------------------------------------------------#
VOCdevkit_path = 'VOCdevkit'

if __name__ == "__main__":
    random.seed(0)
    print("Generate txt in ImageSets.")
    segfilepath = os.path.join(VOCdevkit_path, 'VOC2007/SegmentationClass')
    saveBasePath = os.path.join(VOCdevkit_path, 'VOC2007/ImageSets/Segmentation')

    temp_seg = os.listdir(segfilepath)
    total_seg = []
    for seg in temp_seg:
        if seg.endswith(".png"):
            total_seg.append(seg)

    num = len(total_seg)
    list = range(num)
    tv = int(num * trainval_percent)
    tr = int(tv * train_percent)
    trainval = random.sample(list, tv)
    train = random.sample(trainval, tr)

    print("train and val size", tv)
    print("train size", tr)
    ftrainval = open(os.path.join(saveBasePath, 'trainval.txt'), 'w')
    ftest = open(os.path.join(saveBasePath, 'test.txt'), 'w')
    ftrain = open(os.path.join(saveBasePath, 'train.txt'), 'w')
    fval = open(os.path.join(saveBasePath, 'val.txt'), 'w')

    for i in list:
        name = total_seg[i][:-4] + '\n'
        if i in trainval:
            ftrainval.write(name)
            if i in train:
                ftrain.write(name)
            else:
                fval.write(name)
        else:
            ftest.write(name)

    ftrainval.close()
    ftrain.close()
    fval.close()
    ftest.close()
    print("Generate txt in ImageSets done.")

    print("Check datasets format, this may take a while.")
    print("Checking whether the dataset format meets the requirements. This may take some time.")
    classes_nums = np.zeros([256], np.int)
    for i in tqdm(list):
        name = total_seg[i]
        png_file_name = os.path.join(segfilepath, name)
        if not os.path.exists(png_file_name):
            raise ValueError(
                "Label image %s was not found. Please check whether the file exists under the specified path and whether the suffix is .png." % (
                    png_file_name))

        png = np.array(Image.open(png_file_name), np.uint8)
        if len(np.shape(png)) > 2:
            print(
                "The shape of label image %s is %s. It is neither a grayscale image nor an 8-bit color image. Please carefully check the dataset format." % (
                name, str(np.shape(png))))
            print(
                "Label images must be grayscale or 8-bit color images, and the value of each pixel represents the class of that pixel." % (
                name, str(np.shape(png))))

        classes_nums += np.bincount(np.reshape(png, [-1]), minlength=256)

    print("Printing pixel values and their counts.")
    print('-' * 37)
    print("| %15s | %15s |" % ("Key", "Value"))
    print('-' * 37)
    for i in range(256):
        if classes_nums[i] > 0:
            print("| %15s | %15s |" % (str(i), str(classes_nums[i])))
            print('-' * 37)

    if classes_nums[255] > 0 and classes_nums[0] > 0 and np.sum(classes_nums[1:255]) == 0:
        print("Detected that the label pixel values only contain 0 and 255. The data format is incorrect.")
        print(
            "For binary classification, you need to modify the labels so that background pixels are 0 and target pixels are 1.")
    elif classes_nums[0] > 0 and np.sum(classes_nums[1:]) == 0:
        print(
            "Detected that the labels only contain background pixels. The data format is incorrect. Please carefully check the dataset format.")

    print("Images in JPEGImages should be .jpg files, and images in SegmentationClass should be .png files.")
    print("If the format is incorrect, refer to:")
    print("https://github.com/bubbliiiing/segmentation-format-fix")