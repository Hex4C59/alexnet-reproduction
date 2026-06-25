import argparse
import json
import sys
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from alexnet.config import load_config
from alexnet.data.imagenet import build_val_transform
from alexnet.models.alexnet import AlexNet
from alexnet.runtime import build_device
from alexnet.utils.paths import resolve_output_path


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


class FlatImageDataset(Dataset):
    def __init__(self, image_dir, transform):
        self.image_dir = Path(image_dir)
        self.transform = transform

        if not self.image_dir.is_dir():
            raise FileNotFoundError(f"Test image directory does not exist: {self.image_dir}")

        self.images = sorted(
            path
            for path in self.image_dir.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        )
        if not self.images:
            raise ValueError(f"No test images found in: {self.image_dir}")

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        image_path = self.images[index]
        with Image.open(image_path) as image:
            image = image.convert("RGB")
            image = self.transform(image)
        return image, image_path.name


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run AlexNet inference on the flat ImageNet test set."
    )
    parser.add_argument(
        "--config",
        default=str(ROOT / "configs" / "alexnet_imagenet.yaml"),
        help="Path to the YAML config file.",
    )
    parser.add_argument(
        "--checkpoint",
        required=True,
        help="Path to a trained checkpoint, for example outputs/.../checkpoints/best.pt.",
    )
    parser.add_argument(
        "--test-dir",
        help="Flat test image directory. Defaults to data.test_dir in the config.",
    )
    parser.add_argument(
        "--output",
        help="Prediction JSONL path. Defaults to outputs/test_predictions.jsonl.",
    )
    parser.add_argument("--batch-size", type=int, help="Override eval.batch_size.")
    parser.add_argument("--topk", type=int, help="Number of predictions to save per image.")
    parser.add_argument("--num-workers", type=int, help="Override data.workers.")
    parser.add_argument(
        "--limit",
        type=int,
        help="Optional maximum number of images to process for a quick sanity check.",
    )
    return parser.parse_args()


def resolve_test_dir(config, test_dir_arg):
    if test_dir_arg:
        return Path(test_dir_arg)
    if config["data"].get("test_dir"):
        return Path(config["data"]["test_dir"])
    return Path(config["data"]["train_dir"]).parent / "test"


def resolve_prediction_path(output_arg):
    if output_arg:
        output_path = Path(output_arg)
        if not output_path.is_absolute():
            output_path = ROOT / output_path
        return output_path
    return resolve_output_path("outputs/test_predictions.jsonl")


def load_class_names(train_dir, expected_num_classes):
    train_dir = Path(train_dir)
    classes = sorted(path.name for path in train_dir.iterdir() if path.is_dir())
    if len(classes) != expected_num_classes:
        raise ValueError(
            f"Expected {expected_num_classes} class directories in {train_dir}, "
            f"found {len(classes)}."
        )
    return classes


def build_model(config, checkpoint_path, device):
    checkpoint = torch.load(checkpoint_path, map_location=device)
    state_dict = checkpoint.get("model_state_dict", checkpoint)

    model = AlexNet(
        num_classes=config["data"]["num_classes"],
        dropout=config["model"].get("dropout", 0.5),
    )
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model, checkpoint


def write_predictions(model, loader, classes, output_path, device, topk):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    total = 0

    with output_path.open("w", encoding="utf-8") as f:
        with torch.inference_mode():
            for images, names in loader:
                images = images.to(device, non_blocking=True)
                probabilities = torch.softmax(model(images), dim=1)
                top_probs, top_indices = probabilities.topk(topk, dim=1)

                for name, indices, probs in zip(names, top_indices.cpu(), top_probs.cpu()):
                    index_list = [int(index) for index in indices.tolist()]
                    record = {
                        "image": name,
                        "topk_indices": index_list,
                        "topk_wnids": [classes[index] for index in index_list],
                        "topk_probs": [float(prob) for prob in probs.tolist()],
                    }
                    f.write(json.dumps(record, ensure_ascii=True) + "\n")
                    total += 1

    return total


def main():
    args = parse_args()
    config = load_config(args.config)
    device = build_device(config)

    test_dir = resolve_test_dir(config, args.test_dir)
    output_path = resolve_prediction_path(args.output)
    topk = args.topk or max(config["eval"].get("topk", [5]))
    batch_size = args.batch_size or config["eval"].get("batch_size", 256)
    num_workers = args.num_workers if args.num_workers is not None else config["data"].get("workers", 8)

    classes = load_class_names(
        train_dir=config["data"]["train_dir"],
        expected_num_classes=config["data"]["num_classes"],
    )
    transform = build_val_transform(
        image_size=config["data"].get("image_size", 224),
        resize_size=config["data"].get("resize_size", 256),
    )
    dataset = FlatImageDataset(test_dir, transform)
    if args.limit is not None:
        dataset.images = dataset.images[: args.limit]

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
    )
    model, checkpoint = build_model(config, args.checkpoint, device)
    total = write_predictions(model, loader, classes, output_path, device, topk)

    epoch = checkpoint.get("epoch", "unknown") if isinstance(checkpoint, dict) else "unknown"
    print(f"device: {device}")
    print(f"checkpoint: {args.checkpoint}")
    print(f"checkpoint epoch: {epoch}")
    print(f"test images: {total}")
    print(f"saved predictions: {output_path}")
    print("note: this test set has no local labels, so no top-1/top-5 error is computed.")


if __name__ == "__main__":
    main()
