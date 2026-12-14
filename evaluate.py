
import csv
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from dataset import (
    CamVidDataset,
    CLASS_NAMES,
    NUM_CLASSES,
    IGNORE_INDEX,
)

from models.segnet import SegNet
from models.unet import UNet


# -----------------------------
# Configuration
# -----------------------------

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

BATCH_SIZE = 2

RESULTS_DIR = Path("results")

CHECKPOINTS = {
    "SegNet": RESULTS_DIR / "segnet_best.pth",
    "U-Net": RESULTS_DIR / "unet_best.pth",
}


# -----------------------------
# Evaluation
# -----------------------------

def evaluate_model(model, dataloader):
    model.eval()

    confusion_matrix = torch.zeros(
        NUM_CLASSES,
        NUM_CLASSES,
        dtype=torch.int64
    )

    with torch.no_grad():

        for images, masks in dataloader:

            images = images.to(DEVICE)
            masks = masks.to(DEVICE)

            outputs = model(images)
            predictions = torch.argmax(outputs, dim=1)

            # Ignore void pixels
            valid = masks != IGNORE_INDEX

            predictions = predictions[valid]
            targets = masks[valid]

            indices = targets * NUM_CLASSES + predictions

            batch_confusion = torch.bincount(
                indices,
                minlength=NUM_CLASSES * NUM_CLASSES
            ).reshape(NUM_CLASSES, NUM_CLASSES)

            confusion_matrix += batch_confusion.cpu()

    # Calculate IoU for each class
    class_ious = []

    for class_id in range(NUM_CLASSES):

        true_positive = confusion_matrix[class_id, class_id]

        false_positive = (
            confusion_matrix[:, class_id].sum() - true_positive
        )

        false_negative = (
            confusion_matrix[class_id, :].sum() - true_positive
        )

        union = true_positive + false_positive + false_negative

        if union == 0:
            class_iou = float("nan")
        else:
            class_iou = (true_positive / union).item()

        class_ious.append(class_iou)

    # Exclude classes absent from both predictions and targets
    valid_ious = [
        value for value in class_ious
        if value == value  # Excludes NaN
    ]

    mean_iou = sum(valid_ious) / len(valid_ious)

    return mean_iou, class_ious


# -----------------------------
# Main
# -----------------------------

def main():

    print("Device:", DEVICE)

    # Load test dataset
    test_dataset = CamVidDataset(split="test")

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    print("Test images:", len(test_dataset))

    all_results = {}

    for model_name, checkpoint_path in CHECKPOINTS.items():

        print("\n" + "=" * 40)
        print("Evaluating:", model_name)
        print("=" * 40)

        if model_name == "SegNet":
            model = SegNet(num_classes=NUM_CLASSES)
        else:
            model = UNet(num_classes=NUM_CLASSES)

        model = model.to(DEVICE)

        if not checkpoint_path.exists():
            raise FileNotFoundError(
                f"Checkpoint not found: {checkpoint_path}"
            )

        checkpoint = torch.load(
            checkpoint_path,
            map_location=DEVICE
        )

        # Support either a raw state_dict or a checkpoint dictionary
        if "model_state_dict" in checkpoint:
            model.load_state_dict(checkpoint["model_state_dict"])
        else:
            model.load_state_dict(checkpoint)

        mean_iou, class_ious = evaluate_model(
            model,
            test_loader
        )

        all_results[model_name] = class_ious

        print(f"\nTest mIoU: {mean_iou:.4f} ({mean_iou * 100:.2f}%)")

        print("\nClass IoU:")

        for class_name, iou in zip(CLASS_NAMES, class_ious):

            if iou != iou:
                print(f"{class_name:<15}: N/A")
            else:
                print(f"{class_name:<15}: {iou:.4f}")

    # Save per-class results
    RESULTS_DIR.mkdir(exist_ok=True)

    csv_path = RESULTS_DIR / "test_results.csv"

    with open(csv_path, "w", newline="") as file:

        writer = csv.writer(file)

        writer.writerow(["Class", "SegNet IoU", "U-Net IoU"])

        for i, class_name in enumerate(CLASS_NAMES):

            segnet_iou = all_results["SegNet"][i]
            unet_iou = all_results["U-Net"][i]

            writer.writerow([
                class_name,
                segnet_iou,
                unet_iou
            ])

    print("\nResults saved to:", csv_path)


if __name__ == "__main__":
    main()
