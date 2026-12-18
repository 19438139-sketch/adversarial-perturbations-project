"""Baseline training; checkpoint selection uses validation data only."""

import csv
from datetime import datetime, timezone
import math

import torch
from torch import nn

from .config import is_pilot
from .data import training_loaders
from .models import ARCHITECTURE, build_model, save_checkpoint
from .utils import environment_info, new_run, seed_everything, select_device, write_json


def epoch_pass(model, loader, device, optimizer=None, max_batches=None):
    model.train(optimizer is not None)
    loss_fn = nn.CrossEntropyLoss()
    total_loss, correct, count = 0.0, 0, 0
    for batch_id, (pixels, labels) in enumerate(loader):
        if max_batches is not None and batch_id >= max_batches:
            break
        pixels, labels = pixels.to(device), labels.to(device)
        with torch.set_grad_enabled(optimizer is not None):
            logits = model(pixels)
            loss = loss_fn(logits, labels)
            if not math.isfinite(loss.item()):
                raise RuntimeError("Non-finite training/validation loss")
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
        count += len(labels)
        total_loss += loss.item() * len(labels)
        correct += logits.argmax(1).eq(labels).sum().item()
    if count == 0:
        raise RuntimeError("No samples processed")
    return {"loss": total_loss / count, "accuracy": correct / count, "correct": correct, "count": count}


def train(cfg):
    seed_everything(cfg["seed"], cfg["deterministic"])
    device = select_device(cfg["device"])
    train_loader, validation_loader, split = training_loaders(cfg)
    run = new_run(cfg["output_root"], "pilot_train" if is_pilot(cfg) else "train")
    write_json(run / "config.json", cfg)
    env = environment_info()
    write_json(run / "environment.json", env)
    write_json(run / "split_metadata.json", {k: v for k, v in split.items() if not k.endswith("_indices")})
    model = build_model(cfg).to(device)
    tr = cfg["training"]
    optimizer = torch.optim.SGD(model.parameters(), lr=tr["learning_rate"], momentum=tr["momentum"], weight_decay=tr["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=tr["epochs"])
    best_accuracy, best_loss, best_epoch = -1.0, float("inf"), None
    fields = ["epoch", "learning_rate", "train_loss", "train_accuracy", "train_count", "validation_loss", "validation_accuracy", "validation_count"]
    with (run / "training.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for epoch in range(1, tr["epochs"] + 1):
            rate = optimizer.param_groups[0]["lr"]
            train_result = epoch_pass(model, train_loader, device, optimizer, tr["max_train_batches"])
            val_result = epoch_pass(model, validation_loader, device, None, tr["max_validation_batches"])
            row = {"epoch": epoch, "learning_rate": rate,
                   "train_loss": train_result["loss"], "train_accuracy": train_result["accuracy"], "train_count": train_result["count"],
                   "validation_loss": val_result["loss"], "validation_accuracy": val_result["accuracy"], "validation_count": val_result["count"]}
            writer.writerow(row)
            f.flush()
            print(f"Epoch {epoch}/{tr['epochs']}: train={train_result['accuracy']:.4f}, validation={val_result['accuracy']:.4f}", flush=True)
            improved = val_result["accuracy"] > best_accuracy or (val_result["accuracy"] == best_accuracy and val_result["loss"] < best_loss)
            if improved:
                best_accuracy, best_loss, best_epoch = val_result["accuracy"], val_result["loss"], epoch
                metadata = {"schema_version": 1, "architecture": ARCHITECTURE, "config": cfg,
                            "created_utc": datetime.now(timezone.utc).isoformat(), "epoch": epoch,
                            "validation": val_result, "is_pilot": is_pilot(cfg),
                            "training_hash": split["training_hash"], "validation_hash": split["validation_hash"],
                            "environment": env, "selection_rule": "highest validation accuracy, then lowest validation loss"}
                save_checkpoint(run / "best.pt", model, metadata)
                write_json(run / "best_checkpoint_metadata.json", metadata)
            scheduler.step()
    write_json(run / "training_summary.json", {"best_epoch": best_epoch, "best_validation_accuracy": best_accuracy, "is_pilot": is_pilot(cfg), "test_data_used_for_selection": False})
    print(f"Checkpoint: {run / 'best.pt'}", flush=True)
    return run
