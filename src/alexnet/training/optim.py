import torch.optim as optim


def build_optimizer(model, train_config):
    optimizer_name = train_config.get("optimizer", "sgd").lower()
    if optimizer_name != "sgd":
        raise ValueError(f"Unsupported optimizer: {optimizer_name}")

    return optim.SGD(
        model.parameters(),
        lr=train_config["learning_rate"],
        momentum=train_config.get("momentum", 0.9),
        weight_decay=train_config.get("weight_decay", 0.0005),
    )


def build_scheduler(optimizer, train_config):
    milestones = train_config.get("lr_milestones")
    if not milestones:
        return None

    return optim.lr_scheduler.MultiStepLR(
        optimizer,
        milestones=milestones,
        gamma=train_config.get("lr_gamma", 0.1),
    )
