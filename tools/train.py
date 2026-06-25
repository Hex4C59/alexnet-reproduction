import argparse
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from alexnet.config import load_config
from alexnet.training.runner import run_training


def parse_args():
    parser = argparse.ArgumentParser(description="Train AlexNet on ImageNet.")
    parser.add_argument(
        "--config",
        default=str(ROOT / "configs" / "alexnet_imagenet.yaml"),
        help="Path to the YAML config file.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    config = load_config(args.config)
    run_training(config=config, config_path=args.config)


if __name__ == "__main__":
    main()
