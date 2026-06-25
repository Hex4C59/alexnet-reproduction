import torch
import torch.nn as nn

from alexnet.data.imagenet import build_imagenet_dataloaders
from alexnet.models.alexnet import AlexNet
from alexnet.runtime import build_device, set_seed
from alexnet.training.checkpointing import build_checkpoint_dir, save_checkpoint
from alexnet.training.loops import train_one_epoch, validate
from alexnet.training.optim import build_optimizer, build_scheduler
from alexnet.utils.artifacts import build_result_record, save_best_result, save_class_mappings, save_error_results
from alexnet.utils.paths import prepare_output_dir


def append_train_history(history, epoch, total_train_steps, train_metrics):
    history["train"].append(
        {
            "epoch": epoch,
            "iteration": total_train_steps,
            "iteration_1e4": total_train_steps / 10000.0,
            "loss": train_metrics["loss"],
            "top1_acc": train_metrics["top1_acc"],
            "top5_acc": train_metrics["top5_acc"],
            "top1_error": train_metrics["top1_error"],
            "top5_error": train_metrics["top5_error"],
        }
    )


def append_val_history(history, epoch, total_train_steps, val_metrics):
    if "top1_error" not in val_metrics:
        return

    history["val"].append(
        {
            "epoch": epoch,
            "iteration": total_train_steps,
            "iteration_1e4": total_train_steps / 10000.0,
            "loss": val_metrics["loss"],
            "top1_acc": val_metrics["top1_acc"],
            "top5_acc": val_metrics.get("top5_acc"),
            "top1_error": val_metrics["top1_error"],
            "top5_error": val_metrics.get("top5_error"),
        }
    )


def save_epoch_checkpoints(
    checkpoint_dir,
    model,
    optimizer,
    scheduler,
    epoch,
    train_metrics,
    val_metrics,
    best_val_top1_error,
    history,
    config,
):
    current_val_top1_error = val_metrics.get("top1_error") if val_metrics is not None else None
    is_best = current_val_top1_error is not None and current_val_top1_error < best_val_top1_error
    if is_best:
        best_val_top1_error = current_val_top1_error

    checkpoint_metrics = {
        "train": train_metrics,
        "val": val_metrics,
        "best_val_top1_error": best_val_top1_error,
    }
    last_checkpoint_path = checkpoint_dir / "last.pt"
    save_checkpoint(
        path=last_checkpoint_path,
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        epoch=epoch,
        metrics=checkpoint_metrics,
        history=history,
        config=config,
    )
    print(f"saved checkpoint: {last_checkpoint_path}")

    best_checkpoint_path = checkpoint_dir / "best.pt"
    if is_best:
        save_checkpoint(
            path=best_checkpoint_path,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            epoch=epoch,
            metrics=checkpoint_metrics,
            history=history,
            config=config,
        )
        print(f"saved best checkpoint: {best_checkpoint_path}")

    return best_val_top1_error, is_best, best_checkpoint_path


def run_training(config, config_path):
    set_seed(config.get("seed", 42))

    device = build_device(config)
    print(f"device: {device}")
    if device.type == "cuda":
        print(f"gpu name: {torch.cuda.get_device_name(device)}")
    print(f"train batch size: {config['train']['batch_size']}")
    print(f"eval batch size: {config['eval']['batch_size']}")
    print(f"workers: {config['data']['workers']}")
    print(f"config: {config_path}")

    output_dir = prepare_output_dir(config)
    checkpoint_dir = build_checkpoint_dir(config, output_dir)
    print(f"output dir: {output_dir}")
    print(f"checkpoint dir: {checkpoint_dir}")
    history = {"train": [], "val": []}
    best_val_top1_error = float("inf")
    best_result_record = None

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
            f"top1_error {train_metrics['top1_error']:.2f} "
            f"top5_error {train_metrics['top5_error']:.2f}"
        )
        total_train_steps += train_metrics["steps"]
        append_train_history(history, epoch, total_train_steps, train_metrics)

        eval_enabled = config["eval"].get("enabled", True)
        eval_interval = config["eval"].get("interval_epochs", 1)
        val_metrics = None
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
                f"top1_error {val_metrics.get('top1_error', 0.0):.2f} "
                f"top5_error {val_metrics.get('top5_error', 0.0):.2f}"
            )
            append_val_history(history, epoch, total_train_steps, val_metrics)

        _, plot_path = save_error_results(history, output_dir)
        print(f"saved error curves: {plot_path}")

        if scheduler is not None:
            scheduler.step()

        best_val_top1_error, is_best, best_checkpoint_path = save_epoch_checkpoints(
            checkpoint_dir=checkpoint_dir,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            epoch=epoch,
            train_metrics=train_metrics,
            val_metrics=val_metrics,
            best_val_top1_error=best_val_top1_error,
            history=history,
            config=config,
        )
        if val_metrics is not None and "top1_error" in val_metrics:
            latest_result_record = build_result_record(
                epoch=epoch,
                total_train_steps=total_train_steps,
                train_metrics=train_metrics,
                val_metrics=val_metrics,
                checkpoint_path=best_checkpoint_path,
            )
            if is_best or best_result_record is None:
                best_result_record = latest_result_record
            best_result_path = save_best_result(
                best_record=best_result_record,
                latest_record=latest_result_record,
                output_dir=output_dir,
            )
            print(f"saved best result log: {best_result_path}")
