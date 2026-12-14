from pathlib import Path
from collections import Counter
from PIL import Image
import numpy as np

# Keep this folder structure:
# CamVid-Project/
#   CamVid/
#     train/ trainannot/
#     val/   valannot/
#     test/  testannot/
#
# If your CamVid folder is somewhere else, change this path.
DATASET_DIR = Path("CamVid")

SPLITS = {
    "train": ("train", "trainannot"),
    "val": ("val", "valannot"),
    "test": ("test", "testannot"),
}

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp"}

def image_files(folder):
    return sorted(
        p for p in folder.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )

def main():
    all_mask_colors = Counter()

    for split, (image_folder_name, mask_folder_name) in SPLITS.items():
        image_dir = DATASET_DIR / image_folder_name
        mask_dir = DATASET_DIR / mask_folder_name

        print(f"\n--- {split.upper()} ---")

        images = image_files(image_dir)
        masks = image_files(mask_dir)
        print(f"Images: {len(images)}")
        print(f"Masks:  {len(masks)}")

        mask_by_name = {p.name: p for p in masks}
        matched = 0
        missing = []

        for img_path in images:
            # Most CamVid copies use identical filenames for image/mask.
            mask_path = mask_by_name.get(img_path.name)
            if mask_path is None:
                missing.append(img_path.name)
                continue

            matched += 1
            with Image.open(img_path) as im, Image.open(mask_path) as mask:
                if split == "train" and matched == 1:
                    print(f"Example image: {img_path.name}, size={im.size}, mode={im.mode}")
                    print(f"Example mask:  {mask_path.name}, size={mask.size}, mode={mask.mode}")
                if im.size != mask.size:
                    print(f"SIZE MISMATCH: {img_path.name}: image={im.size}, mask={mask.size}")

                if mask.mode == "RGB":
                    arr = np.asarray(mask.convert("RGB"))
                    colors, counts = np.unique(
                        arr.reshape(-1, 3), axis=0, return_counts=True
                    )
                    for color, count in zip(colors, counts):
                        all_mask_colors[tuple(int(v) for v in color)] += int(count)

                elif mask.mode == "P":
                    if split == "train" and matched == 1:
                        print("Mask is palette-indexed (P mode).")

                elif mask.mode == "L":
                    arr = np.asarray(mask)
                    values, counts = np.unique(arr, return_counts=True)

                    if split == "train" and matched == 1:
                        print("Unique grayscale values in first mask:")
                        print(values.tolist())

                    for value, count in zip(values, counts):
                        all_mask_colors[int(value)] += int(count)

                else:
                    if split == "train" and matched == 1:
                        print(f"Mask mode is {mask.mode}; we'll inspect this format next.")

        print(f"Filename matches: {matched}/{len(images)}")
        if missing:
            print("First unmatched image filenames:", missing[:5])

    if all_mask_colors:
        print("\n--- MOST COMMON MASK VALUES ---")
        print("These are raw colors found in the annotation masks, not yet class names.")
        for color, count in all_mask_colors.most_common(40):
            print(f"{color}: {count:,} pixels")

    print("\nInspection complete. Send the terminal output to ChatGPT before we define the class mapping.")

if __name__ == "__main__":
    main()
