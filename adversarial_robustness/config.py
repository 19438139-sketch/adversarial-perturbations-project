"""JSON configuration loading with explicit experiment limits."""

from copy import deepcopy
import json
import math
from pathlib import Path


def merge(base, override):
    result = deepcopy(base)
    for key, value in override.items():
        if key == "extends":
            continue
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = merge(result[key], value)
        else:
            result[key] = deepcopy(value)
    return result


def load_config(path, _seen=None):
    path = Path(path).resolve()
    seen = set() if _seen is None else set(_seen)
    if path in seen:
        raise ValueError("Cyclic configuration inheritance")
    seen.add(path)
    override = json.loads(path.read_text(encoding="utf-8"))
    if "extends" in override:
        base = load_config(path.parent / override["extends"], seen)
        cfg = merge(base, override)
    else:
        cfg = override
    validate(cfg)
    return cfg


def validate(cfg):
    if cfg.get("schema_version") != 1:
        raise ValueError("Unsupported configuration schema")
    required = {"data", "model", "training", "attacks", "sensitivity", "seed", "attack_seed", "device", "deterministic", "output_root", "schema_version"}
    if set(cfg) != required:
        raise ValueError(f"Configuration keys must be {sorted(required)}")
    if cfg["device"] not in {"auto", "cpu", "cuda", "mps"}:
        raise ValueError("device must be auto, cpu, cuda or mps")
    for key in ("seed", "attack_seed"):
        if not isinstance(cfg[key], int) or cfg[key] < 0:
            raise ValueError(f"{key} must be a nonnegative integer")
    data = cfg["data"]
    if not 1 <= data["validation_per_class"] < 5000:
        raise ValueError("validation_per_class must be between 1 and 4999")
    if not 1 <= data["subset_per_class"] <= 1000:
        raise ValueError("subset_per_class must be between 1 and 1000")
    if data["batch_size"] < 1 or data["num_workers"] < 0:
        raise ValueError("Invalid batch size or worker count")
    model = cfg["model"]
    if len(model["mean"]) != 3 or len(model["std"]) != 3:
        raise ValueError("Normalization needs three channel means and standard deviations")
    if not all(math.isfinite(v) for v in model["mean"] + model["std"]) or any(v <= 0 for v in model["std"]):
        raise ValueError("Normalization constants must be finite and standard deviations positive")
    tr = cfg["training"]
    if tr["epochs"] < 1 or tr["batch_size"] < 1 or tr["learning_rate"] <= 0:
        raise ValueError("Invalid training epochs, batch size or learning rate")
    for key in ("max_train_batches", "max_validation_batches"):
        if tr[key] is not None and (not isinstance(tr[key], int) or tr[key] < 1):
            raise ValueError(f"{key} must be null or a positive integer")
    attack = cfg["attacks"]
    if not attack["epsilons"] or len(set(attack["epsilons"])) != len(attack["epsilons"]):
        raise ValueError("Provide unique epsilon values")
    if any(not math.isfinite(v) or not 0 <= v <= 1 for v in attack["epsilons"]):
        raise ValueError("Pixel-space epsilon must be finite and between 0 and 1")
    if attack["pgd_iterations"] < 1 or attack["pgd_random_starts"] < 1 or attack["pgd_step_divisor"] <= 0:
        raise ValueError("Invalid PGD settings")
    if attack["bound_tolerance"] < 0 or attack["save_examples_per_setting"] < 0:
        raise ValueError("Invalid bound tolerance or example count")
    sens = cfg["sensitivity"]
    if not math.isfinite(sens["epsilon"]) or not 0 <= sens["epsilon"] <= 1:
        raise ValueError("Invalid sensitivity epsilon")
    if not sens["iterations"] or not sens["step_divisors"] or sens["random_starts"] < 1:
        raise ValueError("Sensitivity study needs iterations, divisors and random starts")
    if any(v < 1 for v in sens["iterations"]) or any(v <= 0 for v in sens["step_divisors"]):
        raise ValueError("Invalid sensitivity iterations or divisors")


def is_pilot(cfg):
    tr = cfg["training"]
    return tr["max_train_batches"] is not None or tr["max_validation_batches"] is not None
