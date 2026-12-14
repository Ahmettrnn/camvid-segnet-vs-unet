
import time
import csv
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from dataset import CamVidDataset, NUM_CLASSES, IGNORE_INDEX
from models.segnet import SegNet
from models.unet import UNet


#Configuration

EPOCHS = 45             # Initial speed test
BATCH_SIZE = 2
LEARNING_RATE = 0.001
NUM_WORKERS = 0
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True)

torch.set_num_threads(4)


#Metrics

def calculate_metrics(confusion_matrix):

    intersection = torch.diag(confusion_matrix)

    union = (
        confusion_matrix.sum(dim=0)
        + confusion_matrix.sum(dim=1)
        - intersection
    )

    iou = intersection.float() / union.clamp(min=1).float()

    present_classes = union > 0

    mean_iou = iou[present_classes].mean().item()

    return mean_iou, iou


def update_confusion_matrix(confusion_matrix, predictions, targets):
    predictions = predictions[targets != IGNORE_INDEX]
    targets = targets[targets != IGNORE_INDEX]

    indices = targets * NUM_CLASSES + predictions

    batch_confusion = torch.bincount(
        indices,
        minlength=NUM_CLASSES * NUM_CLASSES
    ).reshape(NUM_CLASSES, NUM_CLASSES)

    confusion_matrix += batch_confusion.cpu()

    return confusion_matrix


# ---------------- TRAINING ----------------

def train_model(model, model_name, train_loader, val_loader):

    print(f"\n{'=' * 45}")
    print(f"Training {model_name}")
    print(f"{'=' * 45}")

    model = model.to(DEVICE)

    criterion = nn.CrossEntropyLoss(
        ignore_index=IGNORE_INDEX
    )

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    best_miou = -1.0

    history = []

    for epoch in range(EPOCHS):

        start_time = time.time()

        # Training
        model.train()

        total_train_loss = 0.0

        for images, masks in train_loader:

            images = images.to(DEVICE)
            masks = masks.to(DEVICE)

            optimizer.zero_grad()

            outputs = model(images)

            loss = criterion(outputs, masks)

            loss.backward()

            optimizer.step()

            total_train_loss += loss.item()

        average_train_loss = (
            total_train_loss / len(train_loader)
        )

        # Validation
        model.eval()

        total_val_loss = 0.0

        confusion_matrix = torch.zeros(
            NUM_CLASSES,
            NUM_CLASSES,
            dtype=torch.int64
        )

        with torch.no_grad():

            for images, masks in val_loader:

                images = images.to(DEVICE)
                masks = masks.to(DEVICE)

                outputs = model(images)

                loss = criterion(outputs, masks)

                total_val_loss += loss.item()

                predictions = outputs.argmax(dim=1)

                confusion_matrix = update_confusion_matrix(
                    confusion_matrix,
                    predictions,
                    masks
                )

        average_val_loss = total_val_loss / len(val_loader)

        val_miou, class_ious = calculate_metrics(
            confusion_matrix
        )

        elapsed = time.time() - start_time

        print(f"\nEpoch {epoch + 1}/{EPOCHS}")
        print(f"Training loss:   {average_train_loss:.4f}")
        print(f"Validation loss: {average_val_loss:.4f}")
        print(f"Validation mIoU: {val_miou:.4f}")
        print(f"Time:            {elapsed / 60:.2f} minutes")

        history.append([
            epoch + 1,
            average_train_loss,
            average_val_loss,
            val_miou
        ])

        # Save latest checkpoint
        checkpoint = {
            "model_state_dict": model.state_dict(),
            "epoch": epoch + 1,
            "model_name": model_name,
            "validation_miou": val_miou,
        }

        torch.save(
            checkpoint,
            RESULTS_DIR / f"{model_name.lower()}_last.pth"
        )

        # Save best checkpoint
        if val_miou > best_miou:

            best_miou = val_miou

            torch.save(
                checkpoint,
                RESULTS_DIR / f"{model_name.lower()}_best.pth"
            )

        # Save class IoU values
        print("\nClass IoU:")
        for name, score in zip(
            [
                "Sky", "Building", "Pole", "Road", "Pavement",
                "Tree", "SignSymbol", "Fence", "Car",
                "Pedestrian", "Bicyclist"
            ],
            class_ious.tolist()
        ):
            print(f"{name:12s}: {score:.4f}")

    # Save training history
    with open(
        RESULTS_DIR / f"{model_name.lower()}_history.csv",
        "w",
        newline=""
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            "Epoch",
            "Training Loss",
            "Validation Loss",
            "Validation mIoU"
        ])

        writer.writerows(history)

    print(f"\n{model_name} training finished.")


def main():

    print("Using device:", DEVICE)

    train_dataset = CamVidDataset("train")
    val_dataset = CamVidDataset("val")

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS
    )

    print("\nTraining samples:", len(train_dataset))
    print("Validation samples:", len(val_dataset))

    # Train SegNet
    segnet = SegNet(num_classes=NUM_CLASSES)

    train_model(
        segnet,
        "SegNet",
        train_loader,
        val_loader
    )

    # Train U-Net
    unet = UNet(num_classes=NUM_CLASSES)

    train_model(
        unet,
        "UNet",
        train_loader,
        val_loader
    )

    print("\nBoth models completed training.")


if __name__ == "__main__":
    main()
