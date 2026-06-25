import torch
from tqdm import tqdm

from alexnet.training.metrics import accuracy


def progress_total(loader, max_steps):
    total = len(loader)
    if max_steps is not None:
        total = min(total, max_steps)
    return total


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

        top1_acc, top5_acc = accuracy(outputs, targets, topk=(1, 5))
        top1_error = 100.0 - top1_acc.item()
        top5_error = 100.0 - top5_acc.item()

        total_loss += loss.item() * batch_size
        total_samples += batch_size
        total_top1 += top1_acc.item() * batch_size
        total_top5 += top5_acc.item() * batch_size
        progress.set_postfix(
            loss=f"{loss.item():.4f}",
            top1_err=f"{top1_error:.2f}",
            top5_err=f"{top5_error:.2f}",
        )

        if log_interval and (step == 1 or step % log_interval == 0):
            tqdm.write(
                f"train epoch {epoch:03d} step {step:05d} "
                f"loss {loss.item():.4f} "
                f"top1_error {top1_error:.2f} "
                f"top5_error {top5_error:.2f}"
            )

        if max_steps is not None and step >= max_steps:
            break

    top1_acc = total_top1 / total_samples
    top5_acc = total_top5 / total_samples
    return {
        "loss": total_loss / total_samples,
        "top1_acc": top1_acc,
        "top5_acc": top5_acc,
        "top1_error": 100.0 - top1_acc,
        "top5_error": 100.0 - top5_acc,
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
            postfix.update({f"top{k}_err": f"{100.0 - acc.item():.2f}" for k, acc in zip(topk, acc_values)})
            progress.set_postfix(postfix)

            if max_steps is not None and step >= max_steps:
                break

    metrics = {"loss": total_loss / total_samples}
    for k in topk:
        topk_acc = totals[k] / total_samples
        metrics[f"top{k}_acc"] = topk_acc
        metrics[f"top{k}_error"] = 100.0 - topk_acc
    return metrics
