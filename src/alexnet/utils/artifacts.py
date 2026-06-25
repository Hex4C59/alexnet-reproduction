import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot_error_curves(history, output_path):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3), dpi=150)

    train_epochs = [item["iteration_1e4"] for item in history["train"]]
    train_errors = [item["top1_error"] for item in history["train"]]
    axes[0].plot(train_epochs, train_errors, color="red", linewidth=1.6, marker="o", markersize=3)
    axes[0].set_title("training error")
    axes[0].set_xlabel("iter. (1e4)")
    axes[0].set_ylabel("top-1 error (%)")

    val_epochs = [item["iteration_1e4"] for item in history["val"]]
    val_errors = [item["top1_error"] for item in history["val"]]
    if val_epochs:
        axes[1].plot(val_epochs, val_errors, color="#c7b600", linewidth=1.6, marker="o", markersize=3)
    axes[1].set_title("test error")
    axes[1].set_xlabel("iter. (1e4)")

    all_errors = train_errors + val_errors
    if all_errors:
        y_min = max(0.0, min(all_errors) - 5.0)
        y_max = min(100.0, max(all_errors) + 5.0)
        if y_min == y_max:
            y_min = max(0.0, y_min - 1.0)
            y_max = min(100.0, y_max + 1.0)
        for ax in axes:
            ax.set_ylim(y_min, y_max)

    all_epochs = train_epochs + val_epochs
    if all_epochs:
        x_min = min(all_epochs)
        x_max = max(all_epochs)
        padding = max((x_max - x_min) * 0.05, 0.1)
        for ax in axes:
            ax.set_xlim(max(0.0, x_min - padding), x_max + padding)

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


def build_result_record(epoch, total_train_steps, train_metrics, val_metrics, checkpoint_path):
    return {
        "epoch": epoch,
        "iteration": total_train_steps,
        "iteration_1e4": total_train_steps / 10000.0,
        "train": train_metrics,
        "val": val_metrics,
        "checkpoint": str(checkpoint_path),
    }


def format_metric(value, digits=4):
    if value is None:
        return "n/a"
    return f"{value:.{digits}f}"


def write_metric_block(f, title, metrics):
    f.write(f"{title}\n")
    f.write(f"  loss: {format_metric(metrics.get('loss'))}\n")
    f.write(f"  top1_error: {format_metric(metrics.get('top1_error'), digits=2)}\n")
    f.write(f"  top5_error: {format_metric(metrics.get('top5_error'), digits=2)}\n")
    f.write(f"  top1_acc: {format_metric(metrics.get('top1_acc'), digits=2)}\n")
    f.write(f"  top5_acc: {format_metric(metrics.get('top5_acc'), digits=2)}\n")


def save_best_result(best_record, latest_record, output_dir):
    output_path = output_dir / "best_result.txt"

    with open(output_path, "w", encoding="utf-8") as f:
        f.write("best validation result\n")
        f.write(f"epoch: {best_record['epoch']}\n")
        f.write(f"iteration: {best_record['iteration']}\n")
        f.write(f"iteration_1e4: {best_record['iteration_1e4']:.4f}\n")
        f.write(f"checkpoint: {best_record['checkpoint']}\n")
        write_metric_block(f, "best train metrics:", best_record["train"])
        write_metric_block(f, "best val metrics:", best_record["val"])

        f.write("\nlatest validation result\n")
        f.write(f"epoch: {latest_record['epoch']}\n")
        f.write(f"iteration: {latest_record['iteration']}\n")
        f.write(f"iteration_1e4: {latest_record['iteration_1e4']:.4f}\n")
        write_metric_block(f, "latest train metrics:", latest_record["train"])
        write_metric_block(f, "latest val metrics:", latest_record["val"])

    return output_path


def save_class_mappings(train_dataset, output_dir):
    class_to_idx = train_dataset.class_to_idx
    idx_to_class = {str(idx): class_name for class_name, idx in class_to_idx.items()}

    with open(output_dir / "class_to_idx.json", "w", encoding="utf-8") as f:
        json.dump(class_to_idx, f, indent=2, sort_keys=True)

    with open(output_dir / "idx_to_class.json", "w", encoding="utf-8") as f:
        json.dump(idx_to_class, f, indent=2, sort_keys=True)
