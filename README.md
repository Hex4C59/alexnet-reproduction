# AlexNet Reproduction

PyTorch reproduction of AlexNet-style ImageNet classification training. The
project is organized as a reusable deep learning template with thin command-line
entry points under `tools/` and reusable implementation code under `src/`.

## Environment

Create the Conda environment from the project root:

```bash
/home/aimsl/tools/miniconda3/condabin/conda env create -f environment.yml
```

Check PyTorch and CUDA:

```bash
/home/aimsl/tools/miniconda3/condabin/conda run -n alexnet-reproduction \
  python -c "import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu')"
```

The dependency files pin CUDA 12.8 PyTorch wheels:

```text
torch==2.11.0+cu128
torchvision==0.26.0+cu128
torchaudio==2.11.0+cu128
```

## Project Structure

```text
configs/
  alexnet_imagenet.yaml
tools/
  train.py
  test.py
src/alexnet/
  config.py
  runtime.py
  data/
  models/
  training/
  utils/
outputs/
  alexnet_imagenet2010_<timestamp>/
    checkpoints/
    class_to_idx.json
    idx_to_class.json
    error_history.json
    error_curves.png
```

`tools/train.py` and `tools/test.py` are command-line entry points. Core logic
lives in `src/alexnet/` so it can be reused by future experiments.

## Dataset

The active config uses ILSVRC2010 classification data:

```text
/home/aimsl/resources/datasets/CV/ILSVRC/2010/CLS/extracted/train
/home/aimsl/resources/datasets/CV/ILSVRC/2010/CLS/extracted/val
/home/aimsl/resources/datasets/CV/ILSVRC/2010/CLS/extracted/test
```

Expected layout:

```text
train/<wnid>/*.JPEG
val/<wnid>/*.JPEG
test/*.JPEG
```

The train and validation splits are labeled and used for training and model
selection. The test split is flat and unlabeled locally, so the test script
exports predictions only; it does not compute top-1/top-5 error.

Labels are produced by `torchvision.datasets.ImageFolder`: WNID directory names
are sorted lexicographically and mapped to integer labels `0..999`. The train
and validation splits must share the same `class_to_idx` mapping. The validation
directory has been checked against the ILSVRC2010 devkit ground truth.

## Training

Run training:

```bash
cd /home/aimsl/code/Python/alexnet-reproduction

/home/aimsl/tools/miniconda3/condabin/conda run -n alexnet-reproduction \
  python tools/train.py \
  --config configs/alexnet_imagenet.yaml
```

The current config follows AlexNet-style training settings where practical, but
uses PyTorch default parameter initialization for stable training:

- batch size: `128`
- momentum: `0.9`
- weight decay: `0.0005`
- initial learning rate: `0.01`
- LR drops at epochs `[30, 60, 80]`
- 90 epochs
- convolution and linear layers use PyTorch default initialization
- biases use PyTorch default initialization, not the AlexNet paper's fixed `1`

Earlier experiments with the paper's `N(0, 0.01)` initialization and selected
biases set to `1` did not reliably start training in this PyTorch
implementation.

Training reports paper-style error rates:

- `top1_error`
- `top5_error`

Checkpoints are saved under:

```text
outputs/<experiment_name>/checkpoints/last.pt
outputs/<experiment_name>/checkpoints/best.pt
```

`best.pt` is selected by the lowest validation `top1_error`.

## Test Inference

Run inference on the ILSVRC2010 test split:

```bash
/home/aimsl/tools/miniconda3/condabin/conda run -n alexnet-reproduction \
  python tools/test.py \
  --checkpoint outputs/<experiment_name>/checkpoints/best.pt \
  --output outputs/test_predictions.jsonl
```

Quick sanity check on a small subset:

```bash
/home/aimsl/tools/miniconda3/condabin/conda run -n alexnet-reproduction \
  python tools/test.py \
  --checkpoint outputs/<experiment_name>/checkpoints/best.pt \
  --limit 100 \
  --output outputs/test_predictions_sample.jsonl
```

Each JSONL row contains:

```json
{"image": "ILSVRC2010_test_00000001.JPEG", "topk_indices": [0, 1, 2, 3, 4], "topk_wnids": ["n01440764", "n01443537", "n01484850", "n01491361", "n01494475"], "topk_probs": [0.1, 0.09, 0.08, 0.07, 0.06]}
```

These are predictions, not official test-set metrics. To compute test error,
a valid ground-truth label file for the test split is required.

## Useful Checks

Compile the entry points:

```bash
/home/aimsl/tools/miniconda3/condabin/conda run -n alexnet-reproduction \
  python -m py_compile tools/train.py tools/test.py
```

Show CLI options:

```bash
/home/aimsl/tools/miniconda3/condabin/conda run -n alexnet-reproduction \
  python tools/test.py --help
```
