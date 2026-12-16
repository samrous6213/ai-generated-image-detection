from __future__ import annotations

import random
from io import BytesIO
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from PIL import Image
from torch.utils.data import DataLoader
from torchvision import transforms

from calibrate_midjourney_dalle import run_calibration
from src.data.midjourney_dalle import create_midjourney_dataset
from src.data.preprocessing import get_eval_transforms
from src.models.efficientnet import get_efficientnet_b0
from src.models.train import evaluate, train_one_epoch
from src.utils.reproductibility import set_seed


PROJECT_ROOT = Path(__file__).resolve().parent
IMAGES_ROOT = PROJECT_ROOT / "data" / "raw" / "midjourney_dalle_sd" / "images"
CHECKPOINT_PATH = (
    PROJECT_ROOT / "models" / "efficientnet_b0_midjourney_dalle_corrected.pth"
)


class RandomJPEGCompression:
    def __call__(self, image: Image.Image) -> Image.Image:
        buffer = BytesIO()
        image.save(buffer, format="JPEG", quality=random.randint(50, 90))
        buffer.seek(0)
        with Image.open(buffer) as compressed:
            return compressed.convert("RGB")


def get_midjourney_train_transforms() -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.RandomResizedCrop(224, scale=(0.8, 1.0)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
            transforms.RandomApply([RandomJPEGCompression()], p=0.3),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ]
    )


def main() -> None:
    set_seed(42)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Device: {device}")

    train_dir = IMAGES_ROOT / "train"
    test_dir = IMAGES_ROOT / "test"
    train_dataset = create_midjourney_dataset(
        train_dir, transform=get_midjourney_train_transforms()
    )
    test_dataset = create_midjourney_dataset(
        test_dir, transform=get_eval_transforms()
    )
    train_loader = DataLoader(
        train_dataset, batch_size=32, shuffle=True, num_workers=0
    )
    test_loader = DataLoader(
        test_dataset, batch_size=32, shuffle=False, num_workers=0
    )
    print(f"Train: {len(train_dataset)} images; test: {len(test_dataset)} images")
    print(f"ImageFolder class mapping: {train_dataset.class_to_idx}")

    model = get_efficientnet_b0(num_classes=2, freeze_backbone=False).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.0001)
    best_test_accuracy = -1.0
    CHECKPOINT_PATH.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(10):
        print(f"\n--- Epoch {epoch + 1}/10 ---")
        train_loss, train_accuracy = train_one_epoch(
            model, train_loader, criterion, optimizer, device
        )
        test_loss, test_accuracy = evaluate(
            model, test_loader, criterion, device
        )
        print(
            f"Train loss={train_loss:.4f}, accuracy={train_accuracy:.2f}% | "
            f"Test loss={test_loss:.4f}, accuracy={test_accuracy:.2f}%"
        )

        if test_accuracy > best_test_accuracy:
            best_test_accuracy = test_accuracy
            torch.save(model.state_dict(), CHECKPOINT_PATH)
            print(f"Best checkpoint saved: {CHECKPOINT_PATH}")

    print(f"\nBest test accuracy during training: {best_test_accuracy:.2f}%")
    run_calibration()


if __name__ == "__main__":
    main()
