import argparse
import json
import sys
import warnings
from datetime import datetime
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from torchvision import transforms

warnings.filterwarnings(
    "ignore",
    message="Truncated File Read",
    category=UserWarning,
    module="PIL.TiffImagePlugin",
)

try:
    from scipy.io import loadmat
except ImportError:
    loadmat = None


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from alexnet.config import load_config
from alexnet.data.imagenet import IMAGENET_MEAN, IMAGENET_STD, build_val_transform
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
    parser.add_argument("--output", help="Prediction JSONL path.")
    parser.add_argument(
        "--output-dir",
        help=(
            "Directory for predictions.jsonl, metrics.json, and summary.txt. "
            "Defaults to the checkpoint run directory under test/<eval_name>."
        ),
    )
    parser.add_argument(
        "--eval-name",
        help="Evaluation directory name under test/. Defaults to center_crop or ten_crop.",
    )
    parser.add_argument("--batch-size", type=int, help="Override eval.batch_size.")
    parser.add_argument("--topk", type=int, help="Number of predictions to save per image.")
    parser.add_argument(
        "--ten-crop",
        action="store_true",
        help="Use paper-style ten-crop prediction averaging.",
    )
    parser.add_argument(
        "--ground-truth",
        help="Path to ILSVRC2010_test_ground_truth.txt. Enables top-k error computation.",
    )
    parser.add_argument(
        "--meta",
        help="Path to ILSVRC2010 meta.mat. Required when --ground-truth is set.",
    )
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


def resolve_path(path_arg):
    path = Path(path_arg)
    if not path.is_absolute():
        path = ROOT / path
    return path


def infer_run_dir(checkpoint_path):
    checkpoint_path = resolve_path(checkpoint_path)
    if checkpoint_path.parent.name == "checkpoints":
        return checkpoint_path.parent.parent
    return resolve_output_path("outputs")


def resolve_output_dir(args):
    if args.output_dir:
        return resolve_path(args.output_dir)
    eval_name = args.eval_name or ("ten_crop" if args.ten_crop else "center_crop")
    if args.limit is not None:
        eval_name = f"{eval_name}_limit{args.limit}"
    return infer_run_dir(args.checkpoint) / "test" / eval_name


def resolve_prediction_path(output_arg, output_dir):
    if output_arg:
        return resolve_path(output_arg)
    return output_dir / "predictions.jsonl"


def load_class_names(train_dir, expected_num_classes):
    train_dir = Path(train_dir)
    classes = sorted(path.name for path in train_dir.iterdir() if path.is_dir())
    if len(classes) != expected_num_classes:
        raise ValueError(
            f"Expected {expected_num_classes} class directories in {train_dir}, "
            f"found {len(classes)}."
        )
    return classes


def build_ten_crop_transform(image_size=224, resize_size=256):
    normalize = transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
    to_tensor = transforms.ToTensor()
    return transforms.Compose(
        [
            transforms.Resize(resize_size),
            transforms.TenCrop(image_size),
            transforms.Lambda(
                lambda crops: torch.stack([normalize(to_tensor(crop)) for crop in crops])
            ),
        ]
    )


def load_id_to_wnid(meta_path):
    if loadmat is None:
        raise ImportError(
            "scipy is required to read meta.mat. Install project dependencies with "
            "`python -m pip install -r requirements.txt`."
        )

    meta = loadmat(meta_path, squeeze_me=True, struct_as_record=False)
    return {
        int(synset.ILSVRC2010_ID): str(synset.WNID)
        for synset in meta["synsets"]
        if int(synset.ILSVRC2010_ID) <= 1000
    }


def load_test_targets(ground_truth_path, meta_path, classes, image_names):
    ids = [
        int(line.strip())
        for line in Path(ground_truth_path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if len(ids) < len(image_names):
        raise ValueError(
            f"Ground truth has {len(ids)} labels, but dataset has {len(image_names)} images."
        )
    ids = ids[: len(image_names)]

    id_to_wnid = load_id_to_wnid(meta_path)
    class_to_index = {wnid: index for index, wnid in enumerate(classes)}
    targets = []
    for ilsvrc_id in ids:
        wnid = id_to_wnid[ilsvrc_id]
        targets.append(class_to_index[wnid])
    return targets


def compute_topk_counts(top_indices, targets):
    correct = top_indices.eq(targets.view(-1, 1))
    top1_correct = correct[:, :1].any(dim=1).sum().item()
    top5_correct = correct[:, :5].any(dim=1).sum().item()
    return top1_correct, top5_correct


def build_run_record(args, config, checkpoint, device, test_dir, output_dir, output_path, total, metrics):
    epoch = checkpoint.get("epoch", "unknown") if isinstance(checkpoint, dict) else "unknown"
    return {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "device": str(device),
        "checkpoint": str(resolve_path(args.checkpoint)),
        "checkpoint_epoch": epoch,
        "config": str(resolve_path(args.config)),
        "test_dir": str(test_dir),
        "output_dir": str(output_dir),
        "predictions": str(output_path),
        "num_images": total,
        "batch_size": args.batch_size or config["eval"].get("batch_size", 256),
        "topk": args.topk or max(config["eval"].get("topk", [5])),
        "ten_crop": args.ten_crop,
        "limit": args.limit,
        "ground_truth": str(resolve_path(args.ground_truth)) if args.ground_truth else None,
        "meta": str(resolve_path(args.meta)) if args.meta else None,
        "metrics": metrics,
    }


def save_run_artifacts(record, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = output_dir / "metrics.json"
    summary_path = output_dir / "summary.txt"

    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(record, f, indent=2, ensure_ascii=True)

    with summary_path.open("w", encoding="utf-8") as f:
        f.write("AlexNet test result\n")
        f.write(f"created_at: {record['created_at']}\n")
        f.write(f"device: {record['device']}\n")
        f.write(f"checkpoint: {record['checkpoint']}\n")
        f.write(f"checkpoint_epoch: {record['checkpoint_epoch']}\n")
        f.write(f"test_dir: {record['test_dir']}\n")
        f.write(f"predictions: {record['predictions']}\n")
        f.write(f"num_images: {record['num_images']}\n")
        f.write(f"batch_size: {record['batch_size']}\n")
        f.write(f"topk: {record['topk']}\n")
        f.write(f"ten_crop: {record['ten_crop']}\n")
        f.write(f"limit: {record['limit']}\n")
        if record["metrics"] is None:
            f.write("metrics: n/a\n")
        else:
            f.write(f"top1_error: {record['metrics']['top1_error']:.4f}\n")
            f.write(f"top5_error: {record['metrics']['top5_error']:.4f}\n")

    return metrics_path, summary_path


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


def write_predictions(model, loader, classes, output_path, device, topk, targets=None, desc="test"):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    total = 0
    top1_correct = 0
    top5_correct = 0

    with output_path.open("w", encoding="utf-8") as f:
        with torch.inference_mode():
            progress = tqdm(
                loader,
                total=len(loader),
                desc=desc,
                unit="batch",
                dynamic_ncols=True,
            )
            for images, names in progress:
                batch_size = images.size(0)
                if images.ndim == 5:
                    probabilities = None
                    for crop_index in range(images.size(1)):
                        crop_images = images[:, crop_index].to(device, non_blocking=True)
                        crop_probs = torch.softmax(model(crop_images), dim=1)
                        probabilities = crop_probs if probabilities is None else probabilities + crop_probs
                    probabilities = probabilities / images.size(1)
                else:
                    images = images.to(device, non_blocking=True)
                    probabilities = torch.softmax(model(images), dim=1)
                top_probs, top_indices = probabilities.topk(topk, dim=1)

                if targets is not None:
                    batch_targets = torch.tensor(
                        targets[total : total + batch_size],
                        device=top_indices.device,
                    )
                    batch_top1_correct, batch_top5_correct = compute_topk_counts(
                        top_indices,
                        batch_targets,
                    )
                    top1_correct += batch_top1_correct
                    top5_correct += batch_top5_correct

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
                postfix = {"images": total}
                if targets is not None:
                    postfix["top1_err"] = f"{100.0 * (1.0 - top1_correct / total):.2f}"
                    postfix["top5_err"] = f"{100.0 * (1.0 - top5_correct / total):.2f}"
                progress.set_postfix(postfix)

    metrics = None
    if targets is not None:
        metrics = {
            "top1_error": 100.0 * (1.0 - top1_correct / total),
            "top5_error": 100.0 * (1.0 - top5_correct / total),
        }
    return total, metrics


def main():
    args = parse_args()
    config = load_config(args.config)
    device = build_device(config)

    test_dir = resolve_test_dir(config, args.test_dir)
    output_dir = resolve_output_dir(args)
    output_path = resolve_prediction_path(args.output, output_dir)
    topk = args.topk or max(config["eval"].get("topk", [5]))
    batch_size = args.batch_size or config["eval"].get("batch_size", 256)
    num_workers = args.num_workers if args.num_workers is not None else config["data"].get("workers", 8)

    classes = load_class_names(
        train_dir=config["data"]["train_dir"],
        expected_num_classes=config["data"]["num_classes"],
    )
    transform_builder = build_ten_crop_transform if args.ten_crop else build_val_transform
    transform = transform_builder(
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
    targets = None
    if args.ground_truth:
        if not args.meta:
            raise ValueError("--meta is required when --ground-truth is set.")
        if topk < 5:
            raise ValueError("--topk must be at least 5 when computing top-5 error.")
        targets = load_test_targets(
            ground_truth_path=args.ground_truth,
            meta_path=args.meta,
            classes=classes,
            image_names=[path.name for path in dataset.images],
        )

    total, metrics = write_predictions(
        model=model,
        loader=loader,
        classes=classes,
        output_path=output_path,
        device=device,
        topk=topk,
        targets=targets,
        desc="test ten-crop" if args.ten_crop else "test",
    )

    epoch = checkpoint.get("epoch", "unknown") if isinstance(checkpoint, dict) else "unknown"
    print(f"device: {device}")
    print(f"checkpoint: {args.checkpoint}")
    print(f"checkpoint epoch: {epoch}")
    print(f"test images: {total}")
    print(f"saved predictions: {output_path}")
    if metrics is None:
        print("note: no ground truth was provided, so no top-1/top-5 error is computed.")
    else:
        print(f"top1_error: {metrics['top1_error']:.4f}")
        print(f"top5_error: {metrics['top5_error']:.4f}")

    record = build_run_record(
        args=args,
        config=config,
        checkpoint=checkpoint,
        device=device,
        test_dir=test_dir,
        output_dir=output_dir,
        output_path=output_path,
        total=total,
        metrics=metrics,
    )
    metrics_path, summary_path = save_run_artifacts(record, output_dir)
    print(f"saved metrics: {metrics_path}")
    print(f"saved summary: {summary_path}")


if __name__ == "__main__":
    main()
