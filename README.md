# AlexNet 复现项目

这是一个基于 PyTorch 的 AlexNet / ILSVRC2010 图像分类复现项目。项目按可复用深度学习模板组织：

```text
config -> data -> model -> training -> tools
```

命令行入口放在 `tools/`，可复用实现放在 `src/alexnet/`。

## 环境

项目默认使用 Conda 环境 `alexnet-reproduction`。

创建环境：

```bash
cd /home/aimsl/code/Python/alexnet-reproduction

/home/aimsl/tools/miniconda3/condabin/conda env create -f environment.yml
```

检查 PyTorch 和 CUDA：

```bash
/home/aimsl/tools/miniconda3/condabin/conda run -n alexnet-reproduction \
  python -c "import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu')"
```

依赖文件固定使用 CUDA 12.8 版 PyTorch wheel：

```text
torch==2.11.0+cu128
torchvision==0.26.0+cu128
torchaudio==2.11.0+cu128
```

## 项目结构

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
    test/
      center_crop/
        predictions.jsonl
        metrics.json
        summary.txt
      ten_crop/
        predictions.jsonl
        metrics.json
        summary.txt
    class_to_idx.json
    idx_to_class.json
    error_history.json
    error_curves.png
    best_result.txt
```

其中：

- `tools/train.py`：训练入口。
- `tools/test.py`：测试集推理和 top-1 / top-5 error 计算入口。
- `outputs/<experiment_name>/checkpoints/best.pt`：验证集 `top1_error` 最低的权重。
- `outputs/<experiment_name>/checkpoints/last.pt`：最后一个 epoch 的权重。
- `outputs/<experiment_name>/test/<eval_name>/`：测试集预测、指标和摘要。

## 数据集

当前配置使用本地 ILSVRC2010 分类数据：

```text
/home/aimsl/resources/datasets/CV/ILSVRC/2010/CLS/extracted/train
/home/aimsl/resources/datasets/CV/ILSVRC/2010/CLS/extracted/val
/home/aimsl/resources/datasets/CV/ILSVRC/2010/CLS/extracted/test
```

期望目录结构：

```text
train/<wnid>/*.JPEG
val/<wnid>/*.JPEG
test/*.JPEG
```

训练集和验证集是有标签的 `ImageFolder` 结构。测试集是 flat 结构，图片文件名类似：

```text
ILSVRC2010_test_00000001.JPEG
```

官方 test ground truth 当前放在：

```text
/home/aimsl/resources/datasets/CV/ILSVRC/2010/CLS/extracted/devkit-1.0/data/ILSVRC2010_test_ground_truth.txt
```

官方类别元信息放在：

```text
/home/aimsl/resources/datasets/CV/ILSVRC/2010/CLS/extracted/devkit-1.0/data/meta.mat
```

`tools/test.py` 会通过 `meta.mat` 把官方 `ILSVRC2010_ID` 映射到 WNID，再映射到模型输出的 `0..999` 类别索引。

## 训练命令

启动完整训练：

```bash
cd /home/aimsl/code/Python/alexnet-reproduction

/home/aimsl/tools/miniconda3/condabin/conda run -n alexnet-reproduction \
  python tools/train.py \
  --config configs/alexnet_imagenet.yaml
```

训练配置来自：

```text
configs/alexnet_imagenet.yaml
```

当前主要训练设置：

```text
epochs: 90
batch_size: 128
optimizer: SGD
learning_rate: 0.01
momentum: 0.9
weight_decay: 0.0005
lr_milestones: [30, 60, 80]
lr_gamma: 0.1
```

训练过程会报告论文风格的错误率：

```text
top1_error
top5_error
```

训练完成后重点查看：

```bash
cat outputs/alexnet_imagenet2010_<timestamp>/best_result.txt
```

## 测试集推理命令

如果只想在测试集上输出预测 JSONL，不计算 error：

```bash
cd /home/aimsl/code/Python/alexnet-reproduction

/home/aimsl/tools/miniconda3/condabin/conda run -n alexnet-reproduction \
  python tools/test.py \
  --checkpoint outputs/alexnet_imagenet2010_20260625_085045/checkpoints/best.pt
```

快速检查前 32 张图片：

```bash
/home/aimsl/tools/miniconda3/condabin/conda run -n alexnet-reproduction \
  python tools/test.py \
  --checkpoint outputs/alexnet_imagenet2010_20260625_085045/checkpoints/best.pt \
  --limit 32
```

如果 checkpoint 位于 `outputs/<experiment_name>/checkpoints/` 下，测试结果会默认写到同一个训练 run 的 `test/` 子目录：

```text
outputs/alexnet_imagenet2010_20260625_085045/test/center_crop/predictions.jsonl
outputs/alexnet_imagenet2010_20260625_085045/test/center_crop/metrics.json
outputs/alexnet_imagenet2010_20260625_085045/test/center_crop/summary.txt
```

带 `--limit 32` 时默认目录名会变成：

```text
outputs/alexnet_imagenet2010_20260625_085045/test/center_crop_limit32/
```

`predictions.jsonl` 每行是一张图片的预测结果：

```json
{"image": "ILSVRC2010_test_00000001.JPEG", "topk_indices": [634, 673, 596, 533, 680], "topk_wnids": ["n04233124", "n04421872", "n04102406", "n03837869", "n04458633"], "topk_probs": [0.7504, 0.0831, 0.0452, 0.0263, 0.0178]}
```

## 计算测试集 Top-1 / Top-5 Error

单中心裁剪评估：

```bash
cd /home/aimsl/code/Python/alexnet-reproduction

/home/aimsl/tools/miniconda3/condabin/conda run -n alexnet-reproduction \
  python tools/test.py \
  --checkpoint outputs/alexnet_imagenet2010_20260625_085045/checkpoints/best.pt \
  --ground-truth /home/aimsl/resources/datasets/CV/ILSVRC/2010/CLS/extracted/devkit-1.0/data/ILSVRC2010_test_ground_truth.txt \
  --meta /home/aimsl/resources/datasets/CV/ILSVRC/2010/CLS/extracted/devkit-1.0/data/meta.mat
```

论文风格十裁剪评估：

```bash
cd /home/aimsl/code/Python/alexnet-reproduction

/home/aimsl/tools/miniconda3/condabin/conda run -n alexnet-reproduction \
  python tools/test.py \
  --checkpoint outputs/alexnet_imagenet2010_20260625_085045/checkpoints/best.pt \
  --ground-truth /home/aimsl/resources/datasets/CV/ILSVRC/2010/CLS/extracted/devkit-1.0/data/ILSVRC2010_test_ground_truth.txt \
  --meta /home/aimsl/resources/datasets/CV/ILSVRC/2010/CLS/extracted/devkit-1.0/data/meta.mat \
  --ten-crop
```

十裁剪会对每张图片做 10 个 crop，并平均 softmax 概率，所以速度大约是单中心裁剪的 10 倍。脚本会显示 `tqdm` 进度条，并实时显示累计 `top1_err` / `top5_err`。

当前权重的完整十裁剪测试结果示例：

```text
test images: 150000
top1_error: 37.3613
top5_error: 17.4533
```

## 常用参数

```text
--checkpoint      权重文件路径，通常使用 checkpoints/best.pt
--config          配置文件路径，默认 configs/alexnet_imagenet.yaml
--test-dir        测试图片目录，默认读取 config.data.test_dir
--output-dir      测试产物目录，默认是当前训练 run 下的 test/<eval_name>/
--eval-name       自定义 test/<eval_name>/ 目录名
--output          只覆盖 predictions.jsonl 路径，通常不需要传
--batch-size      覆盖 eval.batch_size
--topk            每张图片保存几个预测类别
--limit           只处理前 N 张图片，适合快速 sanity check
--ground-truth    官方 test ground truth 文本文件
--meta            官方 meta.mat，用于 ILSVRC2010_ID 到 WNID 的映射
--ten-crop        启用十裁剪预测平均
```

## 结果说明

AlexNet 论文中 ILSVRC-2010 的 test error 使用了十裁剪评估协议。单中心裁剪结果通常会更差，不能直接和论文中的十裁剪结果对比。

当前实现和原论文仍存在一些复现差异，例如初始化策略、训练细节和数据增强细节。项目当前默认使用 PyTorch 的 `Conv2d` 和 `Linear` 默认初始化；不默认使用论文中的 `N(0, 0.01)` 初始化和固定 `1.0` bias。

## 常用检查命令

检查入口脚本语法：

```bash
/home/aimsl/tools/miniconda3/condabin/conda run -n alexnet-reproduction \
  python -m py_compile tools/train.py tools/test.py
```

查看测试脚本参数：

```bash
/home/aimsl/tools/miniconda3/condabin/conda run -n alexnet-reproduction \
  python tools/test.py --help
```

查看预测输出行数：

```bash
wc -l outputs/alexnet_imagenet2010_20260625_085045/test/ten_crop/predictions.jsonl
```

完整测试集应有：

```text
150000
```
