# ----------------------------------------------------#
#   This script integrates single-image prediction, webcam/video detection,
#   and FPS testing into one Python file. You can switch modes via `mode`.
# ----------------------------------------------------#
import time

import cv2
import numpy as np
from PIL import Image

from deeplab import DeeplabV3

if __name__ == "__main__":
    # -------------------------------------------------------------------------#
    #   If you want to change the color for each class, modify `self.colors`
    #   inside the __init__ function.
    # -------------------------------------------------------------------------#
    deeplab = DeeplabV3()
    # ----------------------------------------------------------------------------------------------------------#
    #   mode specifies the running mode:
    #   'predict'           Single-image prediction. If you want to modify the prediction process
    #                       (e.g., save images, crop targets, etc.), see the detailed comments below.
    #   'video'             Video detection. Supports webcam or video file input. See comments below.
    #   'fps'               FPS test. Uses img/street.jpg by default. See comments below.
    #   'dir_predict'       Traverse a folder, run detection, and save results.
    #                       Defaults to reading from img/ and saving to img_out/. See comments below.
    #   'export_onnx'       Export the model to ONNX (requires PyTorch >= 1.7.1).
    # ----------------------------------------------------------------------------------------------------------#
    mode = "predict"
    # -------------------------------------------------------------------------#
    #   count               Whether to count pixels (i.e., area) per class and compute ratios
    #   name_classes        Class names (same as in json_to_dataset), used for printing class names and counts
    #
    #   count and name_classes are only effective when mode='predict'
    # -------------------------------------------------------------------------#
    count = False
    name_classes = ["background", "aeroplane", "bicycle", "bird", "boat", "bottle", "bus", "car", "cat", "chair", "cow",
                    "diningtable", "dog", "horse", "motorbike", "person", "pottedplant", "sheep", "sofa", "train",
                    "tvmonitor"]
    # name_classes    = ["background","cat","dog"]
    # ----------------------------------------------------------------------------------------------------------#
    #   video_path          Path to the input video. When video_path = 0, it uses the webcam.
    #                       To detect a video file, set video_path = "xxx.mp4", which reads xxx.mp4 from the root directory.
    #   video_save_path     Path to save the processed video. If video_save_path = "", it will not save.
    #                       To save, set video_save_path = "yyy.mp4", which saves yyy.mp4 to the root directory.
    #   video_fps           FPS for the saved video
    #
    #   video_path, video_save_path and video_fps are only effective when mode='video'
    #   When saving video, you need to exit with Ctrl+C or let it run to the last frame
    #   to complete the saving process properly.
    # ----------------------------------------------------------------------------------------------------------#
    video_path = 0
    video_save_path = ""
    video_fps = 25.0
    # ----------------------------------------------------------------------------------------------------------#
    #   test_interval       Number of runs when measuring FPS. In theory, larger test_interval yields more accurate FPS.
    #   fps_image_path      Path to the image used for FPS testing
    #
    #   test_interval and fps_image_path are only effective when mode='fps'
    # ----------------------------------------------------------------------------------------------------------#
    test_interval = 100
    fps_image_path = "img/street.jpg"
    # -------------------------------------------------------------------------#
    #   dir_origin_path     Folder path containing images to be processed
    #   dir_save_path       Folder path to save processed images
    #
    #   dir_origin_path and dir_save_path are only effective when mode='dir_predict'
    # -------------------------------------------------------------------------#
    dir_origin_path = "img/"
    dir_save_path = "img_out/"
    # -------------------------------------------------------------------------#
    #   simplify            Whether to use ONNX Simplify
    #   onnx_save_path      Path to save the ONNX model
    # -------------------------------------------------------------------------#
    simplify = True
    onnx_save_path = "model_data/models.onnx"

    if mode == "predict":
        '''
        Notes for predict.py:
        1. This code does not directly support batch prediction. If you want batch prediction, you can use
           os.listdir() to iterate over files and Image.open() to open each image for prediction.
           You can refer to get_miou_prediction.py, which already implements folder traversal.
        2. To save the result, call r_image.save("img.jpg").
        3. If you do not want to blend the original image and the segmentation result, you can set the blend
           parameter to False.
        4. If you want to extract regions based on the mask, you can refer to the drawing section in detect_image:
           determine the class of each pixel and then extract the corresponding region by class.
        seg_img = np.zeros((np.shape(pr)[0],np.shape(pr)[1],3))
        for c in range(self.num_classes):
            seg_img[:, :, 0] += ((pr == c)*( self.colors[c][0] )).astype('uint8')
            seg_img[:, :, 1] += ((pr == c)*( self.colors[c][1] )).astype('uint8')
            seg_img[:, :, 2] += ((pr == c)*( self.colors[c][2] )).astype('uint8')
        '''
        while True:
            img = input('Input image filename:')
            try:
                image = Image.open(img)
            except:
                print('Open Error! Try again!')
                continue
            else:
                r_image = deeplab.detect_image(image, count=count, name_classes=name_classes)
                r_image.show()

    elif mode == "video":
        capture = cv2.VideoCapture(video_path)
        if video_save_path != "":
            fourcc = cv2.VideoWriter_fourcc(*'XVID')
            size = (int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)))
            out = cv2.VideoWriter(video_save_path, fourcc, video_fps, size)

        ref, frame = capture.read()
        if not ref:
            raise ValueError(
                "Failed to read the webcam/video correctly. Please check whether the camera is installed properly (and whether the video path is correct).")

        fps = 0.0
        while (True):
            t1 = time.time()
            # Read a frame
            ref, frame = capture.read()
            if not ref:
                break
            # Convert format: BGR to RGB
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            # Convert to PIL Image
            frame = Image.fromarray(np.uint8(frame))
            # Run detection
            frame = np.array(deeplab.detect_image(frame))
            # Convert RGB to BGR for OpenCV display
            frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)

            fps = (fps + (1. / (time.time() - t1))) / 2
            print("fps= %.2f" % (fps))
            frame = cv2.putText(frame, "fps= %.2f" % (fps), (0, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

            cv2.imshow("video", frame)
            c = cv2.waitKey(1) & 0xff
            if video_save_path != "":
                out.write(frame)

            if c == 27:
                capture.release()
                break
        print("Video Detection Done!")
        capture.release()
        if video_save_path != "":
            print("Save processed video to the path :" + video_save_path)
            out.release()
        cv2.destroyAllWindows()

    elif mode == "fps":
        img = Image.open(fps_image_path)
        tact_time = deeplab.get_FPS(img, test_interval)
        print(str(tact_time) + ' seconds, ' + str(1 / tact_time) + 'FPS, @batch_size 1')

    elif mode == "dir_predict":
        import os
        from tqdm import tqdm

        img_names = os.listdir(dir_origin_path)
        for img_name in tqdm(img_names):
            if img_name.lower().endswith(
                    ('.bmp', '.dib', '.png', '.jpg', '.jpeg', '.pbm', '.pgm', '.ppm', '.tif', '.tiff')):
                image_path = os.path.join(dir_origin_path, img_name)
                image = Image.open(image_path)
                r_image = deeplab.detect_image(image)
                if not os.path.exists(dir_save_path):
                    os.makedirs(dir_save_path)
                r_image.save(os.path.join(dir_save_path, img_name))
    elif mode == "export_onnx":
        deeplab.convert_to_onnx(simplify, onnx_save_path)

    else:
        raise AssertionError("Please specify the correct mode: 'predict', 'video', 'fps' or 'dir_predict'.")