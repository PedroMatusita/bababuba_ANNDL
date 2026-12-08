# AN2DL Pipeline Diagnosis

**Status:** repository review only; no retraining or code changes were made.  
**Metric:** validation weighted F1. The repository does not contain Kaggle leaderboard scores for these runs.

## Results

| Model / experiment | Validation weighted F1 | Notes |
|---|---:|---|
| Baseline CNN (notebook 02) | 0.3809 | Best epoch 11; input size 128 |
| EfficientNet-B0 head-only (notebook 03) | 0.3301 | Input size 160 |
| EfficientNet-B0 fine-tuning — reference | 0.3839 | Two top backbone stages unfrozen |
| EfficientNet-B0 fine-tuning — lower learning rate | 0.3492 | Two top stages unfrozen |
| EfficientNet-B0 fine-tuning — higher learning rate | 0.4029 | Two top stages unfrozen |
| EfficientNet-B0 fine-tuning — three stages unfrozen | **0.4195** | Best recorded experiment |
| EfficientNet-B0 fine-tuning — more dropout | 0.3824 | Two top stages unfrozen |
| Scratch residual CNN (notebook 04) | Not recorded | Checkpoint files exist, but no saved comparison CSV or notebook outputs with validation scores were found |

These are saved validation results, not estimates of Kaggle performance. Since the validation split is used to select checkpoints and configurations, the best score is a tuning result and may be optimistic.

## Diagnosis checks

1. **Validation versus leaderboard:** the recorded validation scores are low (0.33–0.42), so the repository evidence points first to a training/generalization problem rather than an obvious test-only failure. Kaggle scores for notebooks 02–04 are unavailable in the repository, so the validation-to-leaderboard gap cannot be quantified.
2. **Preprocessing parity:** notebook 03 uses RGB conversion, resize to 160×160, scaling to `[0, 1]`, then ImageNet mean/std normalization for each dataset. Training adds augmentation before normalization; validation and test do not. This looks consistent in code. Per-batch tensor shape/statistics were not recorded, so runtime parity was not independently measured.
3. **Submission ordering and inference:** notebook 03 constructs test records in `sample_submission.csv` order, disables training mode with `eval()`, uses `torch.inference_mode()`, and checks prediction IDs, count, label range, and written row order. No ordering or inference-mode bug is evident in the saved code.
4. **Labels and split:** labels are read into integer records, the notebook checks that all ten classes are represented, and the split uses stratification with the configured seed 42. The validation run contains 857 examples. No shuffled-label mismatch is evident in the code.
5. **Tiny-batch overfit:** not run or recorded. This remains an unverified sanity check.
6. **Cleaning impact:** 45 of 4,283 training images are marked `remove` in `submissions/flagged_images.csv` (about 1.05%). Their class counts are: class 0: 6, 1: 7, 2: 6, 3: 3, 4: 3, 5: 2, 6: 5, 7: 2, 8: 5, 9: 6. The removals are spread across classes rather than concentrated in one class.
7. **Fine-tuning setup:** EfficientNet-B0 uses 160×160 input rather than the suggested 224–256. The head-only run freezes the feature stages; the fine-tuning sweep unfreezes only the top two or three stages. BatchNorm layers are held in evaluation mode. The notebook applies flips, rotations, and mild brightness/contrast/saturation augmentation to training data only. These choices may limit performance, but the reviewed code does not establish that augmentation is corrupting images.

## Bugs found / suspected causes / evidence

1. **No confirmed test-pipeline bug found.** Test preprocessing and submission ordering appear consistent in notebook 03.
2. **Most likely issue from available evidence: weak model performance / underpowered training configuration.** Validation scores are low for both the baseline and EfficientNet; the EfficientNet input size is 160, and only its top stages are fine-tuned. These are potential causes, not a confirmed implementation bug.
3. **Cleaning is a lower-priority suspect.** Only 45 images are removed, with no strong class concentration. A comparison trained without these removals has not been recorded.
4. **Scratch-model performance and tiny-batch overfit remain unknown.** Notebook 04 has checkpoints but no saved validation comparison output in the repository.

## Evidence files

- `notebooks/02_baseline.ipynb`
- `notebooks/03_final_model.ipynb`
- `notebooks/04_scratch_cnn_experiments.ipynb`
- `submissions/baseline_experiment.csv`
- `submissions/experiment_comparison.csv`
- `submissions/flagged_images.csv`

