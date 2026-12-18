# Experiment protocol

## Decisions to confirm before the main study

- Supervisor agreement on scope and the permitted use of AI-assisted material.
- Available GPU/CPU resources and a measured pilot runtime.
- Training optimizer, learning rate, epoch budget, augmentation and seeds.
- Validation-based checkpoint and attack-parameter selection.
- Ethics-review status, data provenance and approved backup location.

## Separation of data

The default split is stratified: 500 images per class are held out from CIFAR-10's official training data for validation. The remaining 45,000 images are training data. The official test data is reserved for evaluation. A separate seeded stratified selection produces 100 test examples per class, regardless of the model's correctness.

Never select the attack subset by keeping only examples the model predicts correctly. ASR uses the initially correct subset as its denominator; clean and attacked accuracies use every selected evaluation example. Save the sample IDs and index hash so that the comparison can be audited.

## Architecture and preprocessing

The network starts from TorchVision's ResNet-18 architecture with no pretrained weights. Its initial convolution is changed to 3×3, stride 1, padding 1; the initial max-pool is replaced by identity; the final output has ten classes. Inputs remain in [0,1]. A channel-wise normalization layer inside the model is visible to gradient-based attacks.

The default normalization constants are fixed configuration choices, not newly estimated statistics from these experiments. Record any change and keep the same normalization for clean inputs and both attacks.

## Attack definitions

- FGSM uses the sign of the cross-entropy loss gradient and one step of size epsilon, followed by pixel clipping.
- PGD initializes five independent random offsets by default, projects each candidate into both the epsilon box and [0,1], and performs the configured number of gradient-sign steps.
- PGD retains a successful candidate independently for each image, even if a later step or start is unsuccessful. Among equally successful/unsuccessful candidates it uses the higher cross-entropy loss. It includes the original image as a candidate. This defines the precise search procedure used here.
- Random noise is sampled uniformly within the epsilon box then clipped to [0,1]. It is a control, not a security guarantee.

Main epsilon values are 0, 2/255, 4/255 and 8/255. The initial PGD recipe is 20 iterations, step size epsilon/4 and five random starts. Sensitivity settings are the Cartesian product of iterations {10,20,50} and step divisors {4,8} at epsilon 8/255. Report all settings, not only the setting that supports an expected conclusion.

## Checks to complete during actual development

| Check | Evidence to retain |
| --- | --- |
| Training/validation indices are disjoint and cover the training data | Split JSON and hashes |
| Epsilon zero preserves inputs and predictions | Constraint records and prediction comparison |
| Pixel values and L-infinity norms obey bounds | Per-setting checks and per-image norms |
| Model is evaluated under consistent inference conditions | Evaluation-mode review and configurations |
| Metric counts use the intended denominators | Manually worked example compared with recorded counts |
| PGD retains successful per-image candidates | Independent source review and appropriate controlled examples |
| Stronger search settings do not reveal unexplained weaknesses | Iteration/step-size study and investigation notes |

The runtime checks cover only part of this list. They do not establish that PGD is optimally configured or that the full implementation is correct. No checks are claimed to have passed before a real run.

## Timing and repetition

The timer surrounds attack generation after inputs have been moved to the target device, with CUDA/MPS synchronization. It excludes data loading, output images and metric-file writing. It includes attack search overhead and gradient calculations. The current implementation does not perform device warm-up or timing repetitions automatically; record this limitation and repeat measurements when drawing runtime conclusions.

Each setting resets the attack seed. Within one study, the subset and batch order are unchanged. Hardware, software versions, batch size, checkpoint hash, Git commit and dirty-state flag are saved. Fixed seeds are not a guarantee of identical results across platforms or releases.

If two independent training runs are feasible, create a second configuration with a different training seed and evaluate its own saved checkpoint. PGD random starts do not count as independent training runs. The test subset should remain the same for a controlled cross-model comparison; retain the same evaluation seed/indices and document any split change. Do not silently treat different subsets as identical.

## Interpretation

Report clean accuracy on the full test set separately from clean accuracy on the attack subset. Compute accuracy reduction using the same subset. Preserve ASR as undefined when its denominator is zero. Accuracy and ASR may tell different stories because already-incorrect inputs remain in the accuracy denominator.

Small-sample pilots and partly trained checkpoints should be labelled clearly. A completed evaluation means the requested computation finished; it does not certify robustness. Conclusions apply to these models, images and constraints, and must discuss sampling, attack search and training variability.
