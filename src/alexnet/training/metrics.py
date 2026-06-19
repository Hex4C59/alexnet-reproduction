import torch


def accuracy(output, target, topk=(1,)):
    """Compute top-k accuracy percentages for classification logits."""
    if output.ndim != 2:
        raise ValueError(f"Expected output shape [batch_size, num_classes], got {output.shape}")
    if target.ndim != 1:
        raise ValueError(f"Expected target shape [batch_size], got {target.shape}")
    if output.size(0) != target.size(0):
        raise ValueError(
            f"Batch size mismatch: output has {output.size(0)}, target has {target.size(0)}"
        )

    maxk = max(topk)
    if maxk > output.size(1):
        raise ValueError(f"top-k value {maxk} exceeds number of classes {output.size(1)}")

    with torch.no_grad():
        batch_size = target.size(0)
        _, pred = output.topk(maxk, dim=1, largest=True, sorted=True)
        pred = pred.t()
        correct = pred.eq(target.reshape(1, -1).expand_as(pred))

        results = []
        for k in topk:
            correct_k = correct[:k].reshape(-1).float().sum(0)
            results.append(correct_k.mul_(100.0 / batch_size))

    return results


if __name__ == "__main__":
    logits = torch.tensor(
        [
            [0.1, 0.9, 0.0, 0.2, 0.3],
            [0.8, 0.1, 0.7, 0.2, 0.0],
            [0.1, 0.2, 0.3, 0.4, 0.5],
        ]
    )
    target = torch.tensor([1, 2, 0])

    top1, top3 = accuracy(logits, target, topk=(1, 3))
    print(f"top1: {top1.item():.2f}")
    print(f"top3: {top3.item():.2f}")
