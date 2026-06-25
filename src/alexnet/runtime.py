import torch


def set_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_device(config):
    runtime_config = config.get("runtime", {})
    use_cuda = runtime_config.get("use_cuda", True)
    gpu_id = int(runtime_config.get("gpu_id", 0))

    if not use_cuda or not torch.cuda.is_available():
        return torch.device("cpu")

    gpu_count = torch.cuda.device_count()
    if gpu_id < 0 or gpu_id >= gpu_count:
        raise ValueError(
            f"Invalid runtime.gpu_id={gpu_id}. "
            f"This machine has {gpu_count} visible CUDA device(s)."
        )

    return torch.device(f"cuda:{gpu_id}")
