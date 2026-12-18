"""Command-line interface. Run from the repository root."""

import argparse
import json


def main():
    parser = argparse.ArgumentParser(description="CIFAR-10 ResNet-18 adversarial perturbation project")
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ["prepare", "train", "evaluate", "sensitivity"]:
        p = sub.add_parser(name)
        p.add_argument("--config", default="configs/default.json")
        if name == "prepare":
            p.add_argument("--download", action="store_true", help="Explicitly download CIFAR-10")
        if name in {"evaluate", "sensitivity"}:
            p.add_argument("--checkpoint", required=True, help="Path to this project's best.pt")
            p.add_argument("--max-batches", type=int, default=None, help="Limit samples and label the run as a pilot")
            p.add_argument("--allow-pilot", action="store_true")
        if name == "evaluate":
            p.add_argument("--methods", nargs="+", choices=["fgsm", "pgd", "random_noise"], default=["fgsm", "pgd", "random_noise"])
    p = sub.add_parser("plot")
    p.add_argument("--metrics", required=True)
    sub.add_parser("info")
    args = parser.parse_args()
    if getattr(args, "max_batches", None) is not None and args.max_batches < 1:
        parser.error("--max-batches must be positive")
    if args.command == "plot":
        from .plotting import plot_metrics
        plot_metrics(args.metrics)
        return
    if args.command == "info":
        from .utils import environment_info
        print(json.dumps(environment_info(), indent=2))
        return
    from .config import load_config
    cfg = load_config(args.config)
    if args.command == "prepare":
        from .data import prepare_data, split_path
        record = prepare_data(cfg, download=args.download)
        print(f"Training: {len(record['training_indices'])}; validation: {len(record['validation_indices'])}; test: {record['official_test_size']}")
        print(f"Split record: {split_path(cfg)}")
    elif args.command == "train":
        from .training import train
        train(cfg)
    else:
        from .evaluation import evaluate
        evaluate(cfg, args.checkpoint, study="sensitivity" if args.command == "sensitivity" else "main",
                 methods=getattr(args, "methods", None), max_batches=args.max_batches, allow_pilot=args.allow_pilot)
