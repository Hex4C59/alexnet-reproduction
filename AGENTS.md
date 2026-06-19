# AlexNet Reproduction Project Notes

## Dataset

- Use the local ImageNet / ILSVRC2012 dataset at:
  `/home/aimsl/resources/datasets/CV/ILSVRC2012`
- Training split:
  `/home/aimsl/resources/datasets/CV/ILSVRC2012/train`
- Validation split:
  `/home/aimsl/resources/datasets/CV/ILSVRC2012/val`
- The validation split has already been organized into the standard
  `val/<wnid>/*.JPEG` layout for `torchvision.datasets.ImageFolder`.
- The original flat validation images are still available at:
  `/home/aimsl/resources/datasets/CV/ILSVRC2012/val_flat`
- The official ImageNet devkit is available at:
  `/home/aimsl/resources/datasets/CV/ILSVRC2012/ILSVRC2012_devkit_t12.tar.gz`

Do not re-download or re-organize the validation set unless the user explicitly
asks for it. The current `val` directory contains 1000 class directories and
50000 validation images, with 50 images per class.
