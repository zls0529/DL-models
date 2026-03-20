# DeepLabV3+ (PyTorch) with ELA Attention

This repository is a modified version of the original DeepLabV3+ PyTorch implementation by Bubbliiiing (MIT License).

## Key Changes

- Added ELA (Edge-aware Lightweight Attention) module
- Integrated attention after ASPP
- Translated code comments (Chinese → English)
- Added grayscale-to-RGB mask visualization utility
- Minor training parameter adjustments

## Environment

- Python 3.8+ (3.9 / 3.10 recommended)
- PyTorch 1.7.1+ (>= 1.10 recommended)
- CUDA (optional)

### Install Dependencies

If using requirements.txt:

```bash
pip install -r requirements.txt
```

Or manually:

```bash
pip install torch torchvision torchaudio
pip install numpy pillow opencv-python tqdm thop torchsummary
pip install labelme==3.16.7
```

## Dataset Format (VOC)

Expected structure:

```
VOCdevkit/
  VOC2007/
    JPEGImages/
    SegmentationClass/
    ImageSets/
      Segmentation/
        train.txt
        val.txt
```

Notes:

- Masks must be grayscale or 8-bit indexed PNG
- Pixel values represent class IDs
- For binary segmentation: use 0 (background) and 1 (foreground), not 255

## Training

Edit parameters in train.py:

- num_classes
- backbone
- VOCdevkit_path
- input_shape

Run:

```bash
python train.py
```

## Evaluation (mIoU)

```bash
python get_miou_prediction.py
```

## Inference

Edit mode in predict.py:

- predict
- video
- dir_predict
- fps
- export_onnx

Run:

```bash
python predict.py
```

## License

MIT License

Original Author: Bubbliiiing  
Modifications: Leshan Zhang
