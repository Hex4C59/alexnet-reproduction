import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
import yaml
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from alexnet.data.imagenet import build_imagenet_dataloaders
from alexnet.models.alexnet import AlexNet
from alexnet.training.metrics import accuracy


def parse_args():
    parser = argparse.ArgumentParser(description="Train AlexNet on ImageNet.")
    parser.add_argument(
        "--config",
        default=str(ROOT / "configs" / "alexnet_imagenet.yaml"),
        help="Path to the YAML config file.",
    )
    return parser.parse_args()


def load_config(path):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def set_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_device(config):
    runtime_config = config.get("runtime", {})
    use_cuda = runtime_config.get("use_cuda", True)
    gpu_id = int(runtime_config.get("gpu_id", 0))

    if not use_cuda or not torch.cuda.is_available():
        return torch.device("cpu")

    gpu_count = torch.cuda.device_count()
    if gpu_id < 0 or gpu_id >= gpu_count:
        raise ValueError(
            f"Invalid runtime.gpu_id={gpu_id}. "
            f"This machine has {gpu_count} visible CUDA device(s)."
        )

    return torch.device(f"cuda:{gpu_id}")


def build_optimizer(model, train_config):
    optimizer_name = train_config.get("optimizer", "sgd").lower()
    if optimizer_name != "sgd":
        raise ValueError(f"Unsupported optimizer: {optimizer_name}")

    return optim.SGD(
        model.parameters(),
        lr=train_config["learning_rate"],
        momentum=train_config.get("momentum", 0.9),
        weight_decay=train_config.get("weight_decay", 0.0005),
    )


def build_scheduler(optimizer, train_config):
    milestones = train_config.get("lr_milestones")
    if not milestones:
        return None

    return optim.lr_scheduler.MultiStepLR(
        optimizer,
        milestones=milestones,
        gamma=train_config.get("lr_gamma", 0.1),
    )


def progress_total(loader, max_steps):
    total = len(loader)
    if max_steps is not None:
        total = min(total, max_steps)
    return total


def resolve_output_path(path):
    output_path = Path(path)
    if output_path.is_absolute():
        return output_path
    return ROOT / output_path


def prepare_output_dir(config):
    output_config = config.get("outputs", {})
    root_dir = resolve_output_path(output_config.get("root", "outputs"))
    experiment_prefix = output_config.get("experiment_prefix", "alexnet_imagenet")
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = root_dir / f"{experiment_prefix}_{timestamp}"
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def plot_error_curves(history, output_path):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3), dpi=150, sharey=True)

    train_epochs = [item["iteration_1e4"] for item in history["train"]]
    train_errors = [item["top1_error"] for item in history["train"]]
    axes[0].plot(train_epochs, train_errors, color="red", linewidth=1.6)
    axes[0].set_title("training error")
    axes[0].set_xlabel("iter. (1e4)")
    axes[0].set_ylabel("top-1 error (%)")

    val_epochs = [item["iteration_1e4"] for item in history["val"]]
    val_errors = [item["top1_error"] for item in history["val"]]
    if val_epochs:
        axes[1].plot(val_epochs, val_errors, color="#c7b600", linewidth=1.6)
    axes[1].set_title("test error")
    axes[1].set_xlabel("iter. (1e4)")

    for ax in axes:
        ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.35)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def save_error_results(history, output_dir):
    history_path = output_dir / "error_history.json"
    plot_path = output_dir / "error_curves.png"

    with open(history_path, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    plot_error_curves(history, plot_path)
    return history_path, plot_path


def save_class_mappings(train_dataset, output_dir):
    class_to_idx = train_dataset.class_to_idx
    idx_to_class = {str(idx): class_name for class_name, idx in class_to_idx.items()}

    with open(output_dir / "class_to_idx.json", "w", encoding="utf-8") as f:
        json.dump(class_to_idx, f, indent=2, sort_keys=True)

    with open(output_dir / "idx_to_class.json", "w", encoding="utf-8") as f:
        json.dump(idx_to_class, f, indent=2, sort_keys=True)


def train_one_epoch(model, train_loader, criterion, optimizer, device, epoch, train_config):
    model.train()
    max_steps = train_config.get("max_steps")
    log_interval = train_config.get("log_interval", 0)
    progress = tqdm(
        enumerate(train_loader, start=1),
        total=progress_total(train_loader, max_steps),
        desc=f"train epoch {epoch:03d}",
        unit="batch",
        dynamic_ncols=True,
    )

    total_loss = 0.0
    total_samples = 0
    total_top1 = 0.0
    total_top5 = 0.0

    for step, (images, targets) in progress:
        batch_size = images.size(0)

        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        outputs = model(images)
        loss = criterion(outputs, targets)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        top1, top5 = accuracy(outputs, targets, topk=(1, 5))

        total_loss += loss.item() * batch_size
        total_samples += batch_size
        total_top1 += top1.item() * batch_size
        total_top5 += top5.item() * batch_size
        progress.set_postfix(
            loss=f"{loss.item():.4f}",
            top1=f"{top1.item():.2f}",
            top5=f"{top5.item():.2f}",
        )

        if log_interval and (step == 1 or step % log_interval == 0):
            tqdm.write(
                f"train epoch {epoch:03d} step {step:05d} "
                f"loss {loss.item():.4f} "
                f"top1 {top1.item():.2f} "
                f"top5 {top5.item():.2f}"
            )

        if max_steps is not None and step >= max_steps:
            break

    return {
        "loss": total_loss / total_samples,
        "top1": total_top1 / total_samples,
        "top5": total_top5 / total_samples,
        "steps": step,
    }


def validate(model, val_loader, criterion, device, eval_config):
    model.eval()
    max_steps = eval_config.get("max_steps")
    topk = tuple(eval_config.get("topk", [1, 5]))
    progress = tqdm(
        enumerate(val_loader, start=1),
        total=progress_total(val_loader, max_steps),
        desc="validate",
        unit="batch",
        dynamic_ncols=True,
    )

    total_loss = 0.0
    total_samples = 0
    totals = {k: 0.0 for k in topk}

    with torch.no_grad():
        for step, (images, targets) in progress:
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            batch_size = images.size(0)

            outputs = model(images)
            loss = criterion(outputs, targets)
            acc_values = accuracy(outputs, targets, topk=topk)

            total_loss += loss.item() * batch_size
            total_samples += batch_size
            for k, acc in zip(topk, acc_values):
                totals[k] += acc.item() * batch_size
            postfix = {"loss": f"{loss.item():.4f}"}
            postfix.update({f"top{k}": f"{acc.item():.2f}" for k, acc in zip(topk, acc_values)})
            progress.set_postfix(postfix)

            if max_steps is not None and step >= max_steps:
                break

    metrics = {"loss": total_loss / total_samples}
    for k in topk:
        metrics[f"top{k}"] = totals[k] / total_samples
    return metrics


def main():
    args = parse_args()
    config = load_config(args.config)

    set_seed(config.get("seed", 42))

    device = build_device(config)
    print(f"device: {device}")
    if device.type == "cuda":
        print(f"gpu name: {torch.cuda.get_device_name(device)}")
    print(f"train batch size: {config['train']['batch_size']}")
    print(f"eval batch size: {config['eval']['batch_size']}")
    print(f"workers: {config['data']['workers']}")
    print(f"config: {args.config}")

    output_dir = prepare_output_dir(config)
    print(f"output dir: {output_dir}")
    history = {"train": [], "val": []}

    train_loader, val_loader = build_imagenet_dataloaders(config)
    save_class_mappings(train_loader.dataset, output_dir)
    model = AlexNet(
        num_classes=config["data"]["num_classes"],
        dropout=config["model"].get("dropout", 0.5),
    ).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = build_optimizer(model, config["train"])
    scheduler = build_scheduler(optimizer, config["train"])
    total_train_steps = 0

    for epoch in range(1, config["train"]["epochs"] + 1):
        current_lr = optimizer.param_groups[0]["lr"]
        print(f"epoch {epoch:03d} learning_rate {current_lr:.6f}")

        train_metrics = train_one_epoch(
            model=model,
            train_loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
            epoch=epoch,
            train_config=config["train"],
        )
        print(
            f"train epoch {epoch:03d} summary "
            f"loss {train_metrics['loss']:.4f} "
            f"top1 {train_metrics['top1']:.2f} "
            f"top5 {train_metrics['top5']:.2f}"
        )
        total_train_steps += train_metrics["steps"]
        history["train"].append(
            {
                "epoch": epoch,
                "iteration": total_train_steps,
                "iteration_1e4": total_train_steps / 10000.0,
                "loss": train_metrics["loss"],
                "top1": train_metrics["top1"],
                "top5": train_metrics["top5"],
                "top1_error": 100.0 - train_metrics["top1"],
            }
        )

        eval_enabled = config["eval"].get("enabled", True)
        eval_interval = config["eval"].get("interval_epochs", 1)
        if eval_enabled and epoch % eval_interval == 0:
            val_metrics = validate(
                model=model,
                val_loader=val_loader,
                criterion=criterion,
                device=device,
                eval_config=config["eval"],
            )
            print(
                f"val epoch {epoch:03d} summary "
                f"loss {val_metrics['loss']:.4f} "
                f"top1 {val_metrics.get('top1', 0.0):.2f} "
                f"top5 {val_metrics.get('top5', 0.0):.2f}"
            )
            if "top1" in val_metrics:
                history["val"].append(
                    {
                        "epoch": epoch,
                        "iteration": total_train_steps,
                        "iteration_1e4": total_train_steps / 10000.0,
                        "loss": val_metrics["loss"],
                        "top1": val_metrics["top1"],
                        "top5": val_metrics.get("top5"),
                        "top1_error": 100.0 - val_metrics["top1"],
                    }
                )

        _, plot_path = save_error_results(history, output_dir)
        print(f"saved error curves: {plot_path}")

        if scheduler is not None:
            scheduler.step()


if __name__ == "__main__":
    main()
