# AlexNet Reproduction

Reproduce AlexNet-style ImageNet training with PyTorch.

## Environment

Create the Conda environment from the project root:

```bash
conda env create -f environment.yml
```

If `conda` is not on `PATH`, use:

```bash
/home/aimsl/tools/miniconda3/condabin/conda env create -f environment.yml
```

Check PyTorch and CUDA:

```bash
conda run -n alexnet-reproduction python -c "import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu')"
```

## Dataset

Use the local ILSVRC2012 dataset:

```text
/home/aimsl/resources/datasets/CV/ILSVRC2012/train
/home/aimsl/resources/datasets/CV/ILSVRC2012/val
```

The validation directory is already organized for `torchvision.datasets.ImageFolder`.

## Planned Workflow

1. Implement the AlexNet model in `src/alexnet_reproduction/models/alexnet.py`.
2. Implement ImageNet dataloaders in `src/alexnet_reproduction/data/imagenet.py`.
3. Add a small sanity-check training path before running full ImageNet training.
4. Track checkpoints, logs, and TensorBoard runs under `outputs/`.

