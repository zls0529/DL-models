import os

def get_filenames_without_extension(folder):
    filenames = set()
    for file in os.listdir(folder):
        if os.path.isfile(os.path.join(folder, file)):
            filenames.add(os.path.splitext(file)[0])
    return filenames

def delete_files_not_in_other_folder(folder, filenames_to_keep):
    for file in os.listdir(folder):
        file_path = os.path.join(folder, file)
        if os.path.isfile(file_path):
            if os.path.splitext(file)[0] not in filenames_to_keep:
                os.remove(file_path)
                print(f"Deleted {file_path}")

# Define the two folders
folder1 = r'C:\Users\Administrator\Desktop\faster-rcnn-pytorch-master\VOCdevkit\VOC2007\JPEGImages'
folder2 = r'C:\Users\Administrator\Desktop\faster-rcnn-pytorch-master\VOCdevkit\VOC2007\Annotations'

# Get filenames without extensions
filenames1 = get_filenames_without_extension(folder1)
filenames2 = get_filenames_without_extension(folder2)

# Determine files to keep in each folder
common_filenames = filenames1.intersection(filenames2)

# Delete files not in the common set
delete_files_not_in_other_folder(folder1, common_filenames)
delete_files_not_in_other_folder(folder2, common_filenames)
