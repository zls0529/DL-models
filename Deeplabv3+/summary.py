# --------------------------------------------#
#   This part of the code is used to inspect the network architecture
# --------------------------------------------#
import torch
from thop import clever_format, profile
from torchsummary import summary

from nets.deeplabv3_plus import DeepLab

if __name__ == "__main__":
    input_shape = [512, 512]
    num_classes = 21
    backbone = 'mobilenet'

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = DeepLab(num_classes=num_classes, backbone=backbone, downsample_factor=16, pretrained=False).to(device)
    summary(model, (3, input_shape[0], input_shape[1]))

    dummy_input = torch.randn(1, 3, input_shape[0], input_shape[1]).to(device)
    flops, params = profile(model.to(device), (dummy_input,), verbose=False)
    # --------------------------------------------------------#
    #   flops * 2 is used because profile does not treat convolution as two operations
    #   Some papers count convolution as two operations (multiplication + addition), so multiply by 2
    #   Some papers only count multiplications and ignore additions, so do not multiply by 2
    #   This code chooses to multiply by 2 (following YOLOX).
    # --------------------------------------------------------#
    flops = flops * 2
    flops, params = clever_format([flops, params], "%.3f")
    print('Total GFLOPS: %s' % (flops))
    print('Total params: %s' % (params))