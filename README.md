# Investigating Robustness under Adversarial Perturbations

CIFAR-10, a CIFAR-adapted ResNet-18, FGSM, PGD and a random-noise control.

**Status:** AI-assisted source code created on **18 December 2026**. No model has been trained and no experiments have been run as part of generating this repository. It is not evidence of implementation completed by the progress-report cut-off of 3 December. Read [the provenance record](docs/PROVENANCE.md).

中文说明：[README.zh-CN.md](README.zh-CN.md).

## Research scope

1. How does perturbation budget affect classification accuracy?
2. How do FGSM and PGD differ under the same constraint?
3. How do PGD iteration count and step size affect measured accuracy and runtime?

The threat model is **untargeted, white-box, L-infinity bounded**. All constraints apply to raw `[0,1]` pixel values. Normalization happens inside the model and remains differentiable to the attacker.

This is a research implementation requiring review, not a certified robustness tool. No defence training, public service or AutoAttack experiment is included.

## Contents

```text
adversarial_robustness/
  config.py       JSON configuration and pilot identification
  data.py         fixed stratified train/validation split and attack subset
  models.py       ResNet-18 adaptation and checkpoint handling
  attacks.py      FGSM, PGD, random noise and perturbation-bound checks
  training.py     baseline training selected on validation data
  evaluation.py   clean/attacked metrics, per-image records and examples
  plotting.py     plots generated from real metrics CSV files
  cli.py          command-line interface
configs/
  default.json    proposed main-study settings
  pilot.json      deliberately small, explicitly labelled pilot
docs/
  EXPERIMENT_PROTOCOL.md
  PROVENANCE.md
  REFERENCES.md
  STATUS.md
```

## Installation

Use a dedicated Python **3.11 or 3.12** environment. From the repository root on Windows:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
```

Choose a compatible CPU/CUDA PyTorch and TorchVision pair from the [official installation selector](https://pytorch.org/get-started/locally/). Do not guess a CUDA build from the GPU name alone. Install that pair into `.venv`, then install the remaining requirements:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip freeze > requirements-lock.txt
.\.venv\Scripts\python.exe -m adversarial_robustness info
```

`requirements.txt` defines compatible ranges, not a verified environment lock. Commit the actual generated `requirements-lock.txt` after installation; run records also save package versions, hardware and the Git commit. Installation, CUDA availability and runtime compatibility have not been verified for this repository.

On Linux/macOS, replace `.\.venv\Scripts\python.exe` with `.venv/bin/python`. The commands below use `python`; use the full `.venv` interpreter path if the environment is not activated.

## 1. Prepare CIFAR-10

The following command explicitly permits the dataset download (roughly 160 MB compressed):

```powershell
python -m adversarial_robustness prepare --config configs/default.json --download
```

Default split: 45,000 training images and 5,000 validation images, with 500 validation images per class. The official 10,000 test images remain separate. Split indices, seed and hashes are saved under `data/`. They are regenerated deterministically and checked against any existing split file.

The 1,000-image attack subset is sampled separately from test labels, with 100 examples per class, before checking predictions. Both attacks use those same original sample IDs.

## 2. Run a small pilot first

```powershell
python -m adversarial_robustness train --config configs/pilot.json
```

This deliberately processes only a few batches for two epochs. **It does not produce a valid trained baseline for the main study.** It writes a new timestamped directory such as `runs/<actual timestamp>_pilot_train_<id>/`. Use the real `best.pt` path printed by the command:

```powershell
python -m adversarial_robustness evaluate --config configs/pilot.json --checkpoint "runs/YOUR_PILOT_RUN/best.pt" --allow-pilot --max-batches 1
```

`YOUR_PILOT_RUN` is a placeholder to replace, not an existing result. Pilot checkpoints are marked in metadata and require `--allow-pilot` for evaluation. Batch limits and small evaluation subsets also mark the evaluation as a pilot. No sample metrics are supplied in the repository.

## 3. Train the main baseline

Review the proposed optimizer and epoch budget with the supervisor, then:

```powershell
python -m adversarial_robustness train --config configs/default.json
```

The proposed starting recipe is 100 epochs of SGD, learning rate 0.1, momentum 0.9, weight decay 0.0005 and cosine scheduling. Training augmentation uses random cropping and horizontal flips. These are configurable starting choices, not validated performance claims.

ResNet-18 uses a 3-by-3, stride-1 input convolution, no initial max-pooling, ten output classes and no ImageNet weights. The checkpoint is selected by highest validation accuracy, with lowest validation loss breaking ties. Test accuracy is not consulted during checkpoint selection.

Each training run saves:

- `training.csv`: actual epoch losses, accuracies and sample counts.
- `best.pt`: selected model state and metadata.
- `best_checkpoint_metadata.json`: training configuration, split hashes and validation information.
- `config.json`, `environment.json` and `training_summary.json`.

An interrupted run may leave partial logs. It must not be described as a completed training experiment.

## 4. Evaluate the attacks

Replace the checkpoint path with the one from your actual main training run:

```powershell
python -m adversarial_robustness evaluate --config configs/default.json --checkpoint "runs/YOUR_TRAIN_RUN/best.pt"
```

Default comparison:

| Setting | Value |
| --- | --- |
| Attacks | FGSM, PGD, random noise |
| Epsilon | 0, 2/255, 4/255, 8/255 |
| PGD iterations | 20 |
| PGD step size | epsilon/4 |
| PGD random starts | 5 |
| Attack subset | 1,000 fixed test images, 100 per class |
| Clean evaluation | Shared subset and full 10,000-image test set |

PGD retains a successful candidate **per image** across iterations and starts, and includes the unmodified input as a candidate. FGSM returns its single updated input. The run reports actual attacked predictions; initially incorrect inputs are excluded from the ASR denominator, not removed from the attack subset.

Output includes `metrics.csv`, `manifest.json`, actual subset indices and their hash, clean-prediction CSV files and per-setting directories containing `predictions.csv`, `per_class.csv`, `constraint_checks.json`, parameters and a few image pairs. An incomplete evaluation manifest retains `status: in_progress`; the status changes only after all settings finish.

## 5. PGD sensitivity study

```powershell
python -m adversarial_robustness sensitivity --config configs/default.json --checkpoint "runs/YOUR_TRAIN_RUN/best.pt"
```

At epsilon 8/255, this compares 10, 20 and 50 iterations, step sizes epsilon/4 and epsilon/8, and five random starts. The same attack seed is reset for every setting. For a fixed batch size and sample order, settings start from the same pseudorandom sequence. Wider parameter searches or a second independently trained model should follow available resources.

## 6. Plot actual results

```powershell
python -m adversarial_robustness plot --metrics "runs/YOUR_EVALUATION_RUN/metrics.csv"
```

Plots are generated only from a metrics file produced by an actual evaluation. Main runs plot accuracy, ASR and time against epsilon; sensitivity runs plot them against iteration count. Plots are saved as PNG and PDF.

## Metrics

- **Clean accuracy:** correctly predicted original samples / evaluated samples.
- **Accuracy under attack:** correctly predicted attacked samples / evaluated samples.
- **Attack success rate:** initially correct samples made incorrect / initially correct samples. Undefined ASR is saved as JSON `null` / a blank CSV field.
- **Accuracy reduction:** `(clean_accuracy - accuracy_under_attack) * 100`, in percentage points, using the same subset.
- **Runtime:** synchronized attack generation time, excluding data loading, device transfers and result writing. It includes the method's gradient and search calculations. There is no automatic warm-up or repeated timing, so initial device overhead may affect results; use repeated runs for stronger timing conclusions.

The full-test clean accuracy has its own sample count and is not used to calculate the subset accuracy reduction. Limited pilots explicitly identify the limited clean-test scope.

## Runtime checks and limitations

The code performs split-integrity, epsilon-zero, finite-value, pixel-range and perturbation-bound checks when the corresponding commands are run. These checks have **not** been executed during code generation. They do not replace independent review of the attack implementations.

Deterministic settings and metadata help repetition; bitwise identity across devices or PyTorch releases is not guaranteed. A finite PGD run is not guaranteed to find the strongest possible perturbation. No experimental accuracy or successful attack rate is promised. Read [the experiment protocol](docs/EXPERIMENT_PROTOCOL.md).

## Version control and storage

Commit code, documentation, chosen configuration and the actual dependency lock. `data/`, `runs/`, model checkpoints and `.env` files are excluded from Git. Back up actual experiment records in the approved project storage folder and record its URL separately. A GitHub repository URL is not a substitute for a data-storage URL.

No open-source licence has been selected for the original project code. Keep the repository private until the ownership, assessment and release arrangements are agreed. Third-party libraries and datasets retain their own terms. The paper references and software documentation are listed in [REFERENCES.md](docs/REFERENCES.md).
