
import torch

from models.segnet import SegNet
from models.unet import UNet


def main():

    # One sample with the CamVid image dimensions
    sample = torch.randn(1, 3, 360, 480)

    models = {
        "SegNet": SegNet(),
        "U-Net": UNet()
    }

    for name, model in models.items():

        model.eval()

        with torch.no_grad():
            output = model(sample)

        print(f"\n{name}")
        print("Input shape: ", sample.shape)
        print("Output shape:", output.shape)
        print("Parameters:  ",
              sum(p.numel() for p in model.parameters()))


if __name__ == "__main__":
    main()
