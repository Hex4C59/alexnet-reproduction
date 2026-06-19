from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def build_train_transform(image_size=224, resize_size=256):
    return transforms.Compose(
        [
            transforms.Resize(resize_size),
            transforms.RandomCrop(image_size),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def build_val_transform(image_size=224, resize_size=256):
    return transforms.Compose(
        [
            transforms.Resize(resize_size),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def build_imagenet_datasets(data_config):
    train_dir = Path(data_config["train_dir"])
    val_dir = Path(data_config["val_dir"])
    image_size = data_config.get("image_size", 224)
    resize_size = data_config.get("resize_size", 256)

    train_dataset = datasets.ImageFolder(
        train_dir,
        transform=build_train_transform(image_size=image_size, resize_size=resize_size),
    )
    val_dataset = datasets.ImageFolder(
        val_dir,
        transform=build_val_transform(image_size=image_size, resize_size=resize_size),
    )

    return train_dataset, val_dataset


def build_imagenet_dataloaders(config):
    train_dataset, val_dataset = build_imagenet_datasets(config["data"])

    workers = config["data"].get("workers", 8)
    train_batch_size = config["train"].get("batch_size", 128)
    val_batch_size = config["eval"].get("batch_size", 256)
    pin_memory = torch.cuda.is_available()

    train_loader = DataLoader(
        train_dataset,
        batch_size=train_batch_size,
        shuffle=True,
        num_workers=workers,
        pin_memory=pin_memory,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=val_batch_size,
        shuffle=False,
        num_workers=workers,
        pin_memory=pin_memory,
    )

    return train_loader, val_loader


def load_config(path):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


if __name__ == "__main__":
    config_path = Path(__file__).resolve().parents[3] / "configs" / "alexnet_sanity.yaml"
    config = load_config(config_path)

    train_loader, val_loader = build_imagenet_dataloaders(config)
    train_images, train_labels = next(iter(train_loader))
    val_images, val_labels = next(iter(val_loader))

    print(f"train dataset size: {len(train_loader.dataset)}")
    print(f"train classes: {len(train_loader.dataset.classes)}")
    print(f"train images: {train_images.shape}")
    print(f"train labels: {train_labels.shape}")
    print(f"train label range: {train_labels.min().item()}..{train_labels.max().item()}")

    print(f"val dataset size: {len(val_loader.dataset)}")
    print(f"val classes: {len(val_loader.dataset.classes)}")
    print(f"val images: {val_images.shape}")
    print(f"val labels: {val_labels.shape}")
    print(f"val label range: {val_labels.min().item()}..{val_labels.max().item()}")
