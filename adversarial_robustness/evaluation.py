"""Attack evaluation with explicit sample counts and per-example records."""

import csv
from pathlib import Path
from time import perf_counter

import torch
from PIL import Image, ImageDraw
from torchvision.transforms.functional import to_pil_image

from .attacks import bound_record, fgsm, pgd, random_noise
from .data import evaluation_loaders
from .models import load_checkpoint
from .utils import environment_info, file_hash, index_hash, new_run, seed_everything, select_device, synchronize, write_json


def clean_predictions(model, loader, device, max_batches=None):
    records = {}
    with torch.no_grad():
        for batch_id, (pixels, labels, ids) in enumerate(loader):
            if max_batches is not None and batch_id >= max_batches:
                break
            predictions = model(pixels.to(device)).argmax(1).cpu()
            for original_id, label, prediction in zip(ids.tolist(), labels.tolist(), predictions.tolist()):
                records[original_id] = {"sample_id": original_id, "label": label, "clean_prediction": prediction}
    if not records:
        raise RuntimeError("No clean evaluation samples")
    correct = sum(v["label"] == v["clean_prediction"] for v in records.values())
    return records, {"correct": correct, "count": len(records), "accuracy": correct / len(records)}


def write_rows(path, rows):
    rows = list(rows)
    if not rows:
        return
    with Path(path).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save_image_pair(path, original, attacked, label, clean_prediction, attacked_prediction, classes):
    # The display is enlarged with nearest-neighbour sampling; metrics use original tensors.
    left = to_pil_image(original.detach().cpu()).resize((192, 192), Image.Resampling.NEAREST)
    right = to_pil_image(attacked.detach().cpu()).resize((192, 192), Image.Resampling.NEAREST)
    canvas = Image.new("RGB", (400, 240), "white")
    canvas.paste(left, (4, 38))
    canvas.paste(right, (204, 38))
    draw = ImageDraw.Draw(canvas)
    draw.text((4, 4), f"True class: {classes[label]}", fill="black")
    draw.text((4, 20), f"Clean: {classes[clean_prediction]}", fill="black")
    draw.text((204, 20), f"Attack: {classes[attacked_prediction]}", fill="black")
    canvas.save(path)


def run_setting(model, loader, clean, classes, device, cfg, setting, output, max_batches=None):
    seed_everything(cfg["attack_seed"], cfg["deterministic"])
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "setting.json", setting)
    records, attack_seconds = [], 0.0
    constraint = {"min_pixel": 1.0, "max_pixel": 0.0, "max_linf": 0.0, "passed": True}
    saved = 0
    model.eval()
    for batch_id, (pixels, labels, ids) in enumerate(loader):
        if max_batches is not None and batch_id >= max_batches:
            break
        pixels, labels = pixels.to(device), labels.to(device)
        synchronize(device)
        start = perf_counter()
        if setting["attack"] == "fgsm":
            attacked = fgsm(model, pixels, labels, setting["epsilon"])
        elif setting["attack"] == "pgd":
            attacked = pgd(model, pixels, labels, setting["epsilon"], setting["iterations"], setting["step_size"], setting["random_starts"])
        elif setting["attack"] == "random_noise":
            attacked = random_noise(pixels, setting["epsilon"])
        else:
            raise ValueError("Unknown attack")
        synchronize(device)
        attack_seconds += perf_counter() - start
        linf, check = bound_record(pixels, attacked, setting["epsilon"], cfg["attacks"]["bound_tolerance"])
        constraint["min_pixel"] = min(constraint["min_pixel"], check["min_pixel"])
        constraint["max_pixel"] = max(constraint["max_pixel"], check["max_pixel"])
        constraint["max_linf"] = max(constraint["max_linf"], check["max_linf"])
        with torch.no_grad():
            predictions = model(attacked).argmax(1).cpu().tolist()
        for j, (sample_id, label, prediction, norm) in enumerate(zip(ids.tolist(), labels.cpu().tolist(), predictions, linf.cpu().tolist())):
            old = clean[sample_id]
            clean_pred = old["clean_prediction"]
            if setting["epsilon"] == 0 and prediction != clean_pred:
                raise RuntimeError("Epsilon-zero prediction differs from clean prediction")
            record = {"sample_id": sample_id, "label": label, "clean_prediction": clean_pred,
                      "attacked_prediction": prediction, "initially_correct": int(clean_pred == label),
                      "attack_success": int(clean_pred == label and prediction != label), "linf": norm}
            records.append(record)
            if saved < cfg["attacks"]["save_examples_per_setting"]:
                save_image_pair(output / f"example_{sample_id}.png", pixels[j], attacked[j], label, clean_pred, prediction, classes)
                saved += 1
    count = len(records)
    if count == 0:
        raise RuntimeError("No attack evaluation samples")
    clean_correct = sum(r["initially_correct"] for r in records)
    attacked_correct = sum(r["attacked_prediction"] == r["label"] for r in records)
    successes = sum(r["attack_success"] for r in records)
    summary = {**setting, "count": count, "clean_correct": clean_correct, "attacked_correct": attacked_correct,
               "successful_attacks": successes, "clean_accuracy": clean_correct / count,
               "accuracy_under_attack": attacked_correct / count,
               "attack_success_rate": successes / clean_correct if clean_correct else None,
               "accuracy_reduction_pp": 100 * (clean_correct - attacked_correct) / count,
               "attack_seconds": attack_seconds, "attack_seconds_per_image": attack_seconds / count}
    write_rows(output / "predictions.csv", records)
    write_json(output / "metrics.json", summary)
    write_json(output / "constraint_checks.json", constraint)
    per_class = []
    for label in range(10):
        group = [r for r in records if r["label"] == label]
        nc = sum(r["initially_correct"] for r in group)
        ns = sum(r["attack_success"] for r in group)
        per_class.append({"label": label, "class_name": classes[label], "count": len(group), "clean_correct": nc,
                          "attacked_correct": sum(r["attacked_prediction"] == label for r in group),
                          "successful_attacks": ns, "attack_success_rate": ns / nc if nc else None})
    write_rows(output / "per_class.csv", per_class)
    print(f"{setting['attack']} epsilon={setting['epsilon']:.6f}: accuracy={summary['accuracy_under_attack']:.4f}, ASR={summary['attack_success_rate']}", flush=True)
    return summary


def build_settings(cfg, study, methods):
    if study == "sensitivity":
        s = cfg["sensitivity"]
        return [{"attack": "pgd", "epsilon": s["epsilon"], "iterations": k,
                 "step_size": s["epsilon"] / divisor, "step_divisor": divisor, "random_starts": s["random_starts"]}
                for k in s["iterations"] for divisor in s["step_divisors"]]
    settings = []
    for method in methods:
        for epsilon in cfg["attacks"]["epsilons"]:
            is_pgd = method == "pgd"
            settings.append({"attack": method, "epsilon": epsilon,
                             "iterations": cfg["attacks"]["pgd_iterations"] if is_pgd else 1,
                             "step_size": epsilon / cfg["attacks"]["pgd_step_divisor"] if is_pgd else epsilon,
                             "step_divisor": cfg["attacks"]["pgd_step_divisor"] if is_pgd else None,
                             "random_starts": cfg["attacks"]["pgd_random_starts"] if is_pgd else 0})
    return settings


def evaluate(cfg, checkpoint, study="main", methods=None, max_batches=None, allow_pilot=False):
    methods = ["fgsm", "pgd", "random_noise"] if methods is None else methods
    seed_everything(cfg["seed"], cfg["deterministic"])
    device = select_device(cfg["device"])
    model, checkpoint_metadata = load_checkpoint(checkpoint, device)
    if checkpoint_metadata["is_pilot"] and not allow_pilot:
        raise ValueError("This checkpoint is from a limited pilot. Pass --allow-pilot for an explicitly labelled pilot evaluation.")
    if checkpoint_metadata["config"]["model"] != cfg["model"]:
        raise ValueError("Evaluation normalization differs from checkpoint configuration")
    subset_loader, full_loader, requested_indices, classes = evaluation_loaders(cfg)
    pilot = checkpoint_metadata["is_pilot"] or max_batches is not None or len(requested_indices) != 1000
    run = new_run(cfg["output_root"], ("pilot_" if pilot else "") + study)
    write_json(run / "config.json", cfg)
    write_json(run / "environment.json", environment_info())
    write_json(run / "checkpoint_metadata.json", checkpoint_metadata)
    write_json(run / "requested_subset_indices.json", requested_indices)
    clean, clean_summary = clean_predictions(model, subset_loader, device, max_batches)
    full, full_summary = clean_predictions(model, full_loader, device, max_batches)
    evaluated_ids = list(clean)
    write_json(run / "evaluated_subset_indices.json", evaluated_ids)
    write_rows(run / "subset_clean_predictions.csv", clean.values())
    write_rows(run / "test_clean_predictions.csv", full.values())
    settings = build_settings(cfg, study, methods)
    manifest = {"schema_version": 1, "study": study, "is_pilot": pilot,
                "checkpoint_name": Path(checkpoint).name, "checkpoint_sha256": file_hash(checkpoint),
                "device": str(device), "batch_size": cfg["data"]["batch_size"],
                "subset_index_hash": index_hash(evaluated_ids), "subset_clean": clean_summary,
                "test_clean": {**full_summary, "scope": "official_full_test" if len(full) == 10000 else "limited_test_prefix_pilot"},
                "settings": settings, "status": "in_progress",
                "timing_definition": "attack generation only, synchronized; excludes data loading, device transfer and output writing"}
    write_json(run / "manifest.json", manifest)
    rows = []
    for position, setting in enumerate(settings):
        slug = f"{position:02d}_{setting['attack']}_eps{setting['epsilon']:.8f}"
        summary = run_setting(model, subset_loader, clean, classes, device, cfg, setting, run / slug, max_batches)
        if summary["count"] != len(clean):
            raise RuntimeError("Attack sample count differs from the clean comparison sample")
        rows.append(summary)
        write_rows(run / "metrics.csv", rows)
    manifest["status"] = "completed"
    write_json(run / "manifest.json", manifest)
    print(f"Evaluation output: {run}", flush=True)
    return run
