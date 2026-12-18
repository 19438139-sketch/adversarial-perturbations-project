"""CIFAR-10 adaptation with differentiable normalization inside the model."""

import json
from pathlib import Path

import torch
from torch import nn
from torchvision.models import resnet18


ARCHITECTURE = "torchvision_resnet18_cifar_conv3_stride1_no_maxpool_10classes_v1"


class CifarResNet18(nn.Module):
    def __init__(self, mean, std):
        super().__init__()
        self.register_buffer("mean", torch.tensor(mean, dtype=torch.float32).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(std, dtype=torch.float32).view(1, 3, 1, 1))
        self.network = resnet18(weights=None, num_classes=10)
        self.network.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.network.maxpool = nn.Identity()

    def forward(self, pixels):
        return self.network((pixels - self.mean) / self.std)


def build_model(cfg):
    return CifarResNet18(cfg["model"]["mean"], cfg["model"]["std"])


def save_checkpoint(path, model, metadata):
    path = Path(path)
    temp = path.with_suffix(".tmp")
    state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    torch.save({"state_dict": state, "metadata_json": json.dumps(metadata, allow_nan=False)}, temp)
    temp.replace(path)


def load_checkpoint(path, device):
    # Only load project-created trusted checkpoints; never enable arbitrary pickle loading.
    saved = torch.load(path, map_location="cpu", weights_only=True)
    metadata = json.loads(saved["metadata_json"])
    if metadata.get("architecture") != ARCHITECTURE:
        raise ValueError("Checkpoint architecture is not supported by this project")
    model = build_model(metadata["config"])
    model.load_state_dict(saved["state_dict"], strict=True)
    model.to(device).eval()
    return model, metadata
