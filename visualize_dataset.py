
import numpy as np
import matplotlib.pyplot as plt

from dataset import CamVidDataset, IGNORE_INDEX


# Colors are only for displaying the grayscale labels.
PALETTE = np.array([
    [128, 128, 128],  # Sky
    [128,   0,   0],  # Building
    [192, 192, 192],  # Pole
    [128,  64, 128],  # Road
    [ 60,  40, 222],  # Pavement
    [128, 128,   0],  # Tree
    [192, 128, 128],  # SignSymbol
    [ 64,  64, 128],  # Fence
    [ 64,   0, 128],  # Car
    [ 64,  64,   0],  # Pedestrian
    [  0, 128, 192],  # Bicyclist
    [  0,   0,   0],  # Void
], dtype=np.uint8)


def main():

    dataset = CamVidDataset(split="train")

    image_tensor, mask_tensor = dataset[0]

    image = image_tensor.permute(1, 2, 0).numpy()
    mask = mask_tensor.numpy()

    colored_mask = PALETTE[mask]

    print("Image shape:", image_tensor.shape)
    print("Mask shape:", mask_tensor.shape)

    print("Classes in this image:")
    print(np.unique(mask))

    print(
        "Void pixels:",
        np.sum(mask == IGNORE_INDEX)
    )

    # Display three images
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    axes[0].imshow(image)
    axes[0].set_title("Original Image")

    axes[1].imshow(colored_mask)
    axes[1].set_title("Ground Truth Mask")

    axes[2].imshow(image)
    axes[2].imshow(colored_mask, alpha=0.45)
    axes[2].set_title("Overlay")

    for ax in axes:
        ax.axis("off")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
