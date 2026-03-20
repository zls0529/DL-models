import os


def get_filenames_without_extension(folder):
    filenames = {}
    for filename in os.listdir(folder):
        if filename.endswith(('.png', '.jpg')):
            name_without_ext = os.path.splitext(filename)[0]
            filenames[name_without_ext] = filename
    return filenames


def find_and_delete_different_filenames(folder1, folder2):
    filenames1 = get_filenames_without_extension(folder1)
    filenames2 = get_filenames_without_extension(folder2)

    unique_to_folder1 = filenames1.keys() - filenames2.keys()
    unique_to_folder2 = filenames2.keys() - filenames1.keys()

    for filename in unique_to_folder1:
        file_path = os.path.join(folder1, filenames1[filename])
        os.remove(file_path)
        print(f"Deleted {file_path}")

    for filename in unique_to_folder2:
        file_path = os.path.join(folder2, filenames2[filename])
        os.remove(file_path)
        print(f"Deleted {file_path}")


def main():
    folder1 = r'C:\Users\Administrator\Desktop\unet-pytorch-main\miou_out\show-results'
    folder2 = r'C:\Users\Administrator\Desktop\unet-pytorch-main\miou_out1\show'

    find_and_delete_different_filenames(folder1, folder2)


if __name__ == "__main__":
    main()
