"""CIFAR-10 splits and an attack subset selected before predictions are known."""

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision.datasets import CIFAR10
from torchvision import transforms

from .utils import index_hash, seed_worker, write_json


def split_path(cfg):
    n = cfg["data"]["validation_per_class"]
    return Path(cfg["data"]["root"]) / f"splits_seed{cfg['seed']}_val{n}.json"


def build_indices(targets, per_class, seed):
    rng = np.random.default_rng(seed)
    targets = np.asarray(targets)
    selected = []
    for label in range(10):
        candidates = np.flatnonzero(targets == label)
        if per_class > len(candidates):
            raise ValueError("Requested more examples than the class contains")
        selected.extend(int(i) for i in rng.permutation(candidates)[:per_class])
    return [int(i) for i in rng.permutation(selected)]


def prepare_data(cfg, download=False):
    root = cfg["data"]["root"]
    try:
        train = CIFAR10(root, train=True, download=download)
        test = CIFAR10(root, train=False, download=download)
    except RuntimeError as exc:
        raise RuntimeError("CIFAR-10 is missing. Run the prepare command with --download.") from exc
    path = split_path(cfg)
    val = build_indices(train.targets, cfg["data"]["validation_per_class"], cfg["seed"])
    selected = set(val)
    training = [i for i in range(len(train)) if i not in selected]
    if set(training) & selected or len(training) + len(val) != len(train):
        raise RuntimeError("Training/validation split integrity failure")
    record = {
        "schema_version": 1,
        "seed": cfg["seed"],
        "validation_per_class": cfg["data"]["validation_per_class"],
        "training_indices": training,
        "validation_indices": val,
        "training_hash": index_hash(training),
        "validation_hash": index_hash(val),
        "official_test_size": len(test),
    }
    if path.exists():
        existing = json.loads(path.read_text(encoding="utf-8"))
        if existing != record:
            raise RuntimeError(f"Existing split does not match the deterministic specification: {path}")
    else:
        write_json(path, record)
    return record


def training_loaders(cfg):
    split = prepare_data(cfg)
    train_transforms = []
    if cfg["training"]["augment"]:
        train_transforms.extend([transforms.RandomCrop(32, padding=4), transforms.RandomHorizontalFlip()])
    train_transforms.append(transforms.ToTensor())
    root = cfg["data"]["root"]
    train = CIFAR10(root, train=True, transform=transforms.Compose(train_transforms))
    val = CIFAR10(root, train=True, transform=transforms.ToTensor())
    generator = torch.Generator().manual_seed(cfg["seed"])
    common = {"batch_size": cfg["training"]["batch_size"], "num_workers": cfg["data"]["num_workers"], "worker_init_fn": seed_worker}
    train_loader = DataLoader(Subset(train, split["training_indices"]), shuffle=True, generator=generator, **common)
    val_loader = DataLoader(Subset(val, split["validation_indices"]), shuffle=False, **common)
    return train_loader, val_loader, split


class IndexedSubset(Dataset):
    def __init__(self, dataset, indices):
        self.dataset, self.indices = dataset, list(indices)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, position):
        original_id = self.indices[position]
        image, label = self.dataset[original_id]
        return image, label, original_id


def evaluation_loaders(cfg):
    # Dataset construction does not inspect model predictions.
    dataset = CIFAR10(cfg["data"]["root"], train=False, transform=transforms.ToTensor())
    indices = build_indices(dataset.targets, cfg["data"]["subset_per_class"], cfg["seed"] + 1)
    common = {"batch_size": cfg["data"]["batch_size"], "num_workers": cfg["data"]["num_workers"], "shuffle": False, "worker_init_fn": seed_worker}
    subset = DataLoader(IndexedSubset(dataset, indices), **common)
    full = DataLoader(IndexedSubset(dataset, range(len(dataset))), **common)
    return subset, full, indices, dataset.classes
