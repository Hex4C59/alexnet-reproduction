from datetime import datetime
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]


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
