
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


# Dataset location
DATASET_DIR = Path(__file__).resolve().parent / "CamVid"

# 11 semantic classes
CLASS_NAMES = [
    "Sky",
    "Building",
    "Pole",
    "Road",
    "Pavement",
    "Tree",
    "SignSymbol",
    "Fence",
    "Car",
    "Pedestrian",
    "Bicyclist",
]

NUM_CLASSES = len(CLASS_NAMES)
IGNORE_INDEX = 11

SPLITS = {
    "train": ("train", "trainannot"),
    "val": ("val", "valannot"),
    "test": ("test", "testannot"),
}

EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp"}


class CamVidDataset(Dataset):

    def __init__(self, split="train", dataset_dir=DATASET_DIR):

        if split not in SPLITS:
            raise ValueError("Split must be train, val, or test")

        image_folder, mask_folder = SPLITS[split]

        self.image_dir = Path(dataset_dir) / image_folder
        self.mask_dir = Path(dataset_dir) / mask_folder

        if not self.image_dir.exists() or not self.mask_dir.exists():
            raise FileNotFoundError(
                f"Could not find dataset folders: "
                f"{self.image_dir} or {self.mask_dir}"
            )

        images = sorted(
            p for p in self.image_dir.iterdir()
            if p.suffix.lower() in EXTENSIONS
        )

        masks = {
            p.name: p for p in self.mask_dir.iterdir()
            if p.suffix.lower() in EXTENSIONS
        }

        self.samples = []

        for image_path in images:

            if image_path.name not in masks:
                raise FileNotFoundError(
                    f"Missing annotation for {image_path.name}"
                )

            self.samples.append(
                (image_path, masks[image_path.name])
            )

        print(f"{split.upper()} dataset: {len(self.samples)} images")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):

        image_path, mask_path = self.samples[index]

        # Load RGB image
        image = Image.open(image_path).convert("RGB")

        image_array = np.asarray(
            image, dtype=np.float32
        ) / 255.0

        image_tensor = torch.from_numpy(
            image_array
        ).permute(2, 0, 1)

        # Load grayscale annotation mask
        mask = Image.open(mask_path).convert("L")

        mask_array = np.asarray(
            mask, dtype=np.int64
        )

        # Verify label values
        allowed_values = set(range(NUM_CLASSES)) | {IGNORE_INDEX}

        unexpected = set(np.unique(mask_array)) - allowed_values

        if unexpected:
            raise ValueError(
                f"Unexpected mask values: {unexpected}"
            )

        mask_tensor = torch.from_numpy(
            mask_array.copy()
        ).long()

        return image_tensor, mask_tensor
