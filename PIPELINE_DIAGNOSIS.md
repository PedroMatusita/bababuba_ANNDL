# AN2DL Pipeline Diagnosis

**Status (2026-12-08):** Steps 1–2 are complete. Step 3 is prepared but blocked on a CUDA-enabled runtime; no new full fine-tuning score is available yet.
**Metric:** validation weighted F1. The repository does not contain Kaggle leaderboard scores for these runs.

## Current status and next actions

| Step | Status | Outcome / next action |
|---|---|---|
| 1. Tiny-batch sanity test | Complete | The retry reached 100% training accuracy with backbone LR `1e-4` and classifier LR `1e-3`. |
| 2. Existing-model error analysis | Complete | The saved EfficientNet checkpoint reproduces weighted F1 `0.4195`; largest confusion is classes 5↔6. |
| 3. Full fine-tuning | Prepared; not run | Run `notebooks/07_full_finetune.ipynb` in a CUDA-enabled Kaggle/Colab session with the challenge `data/` and `submissions/` files available. Save its checkpoint, probabilities, and experiment-log row back into this repository. |
| 4. Ablations | Not started | Only consider after Step 3: try the color-jitter ablation first if time permits; otherwise prioritize resolution 256 only if GPU time remains. Do not spend remaining time on multiple architectures if the first run does not improve clearly. |
| 5. Final assembly | Not started | Compare validation results; use the best available model(s), add TTA/ensemble only when saved probabilities are available, validate `fix_submission.csv`, then execute the final notebook and finish the report/email before the deadline. |

**Immediate blocker:** the local project environment uses CPU-only PyTorch (`torch.cuda.is_available() == False`). Do not start the full-data 224px run on this CPU. The prepared notebook checks for CUDA and stops explicitly; notebook 04 and its outputs remain untouched.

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
5. **Tiny-batch overfit:** the follow-up test passed at 100% training accuracy with a lower backbone learning rate; see Step 1 below.
6. **Cleaning impact:** 45 of 4,283 training images are marked `remove` in `submissions/flagged_images.csv` (about 1.05%). Their class counts are: class 0: 6, 1: 7, 2: 6, 3: 3, 4: 3, 5: 2, 6: 5, 7: 2, 8: 5, 9: 6. The removals are spread across classes rather than concentrated in one class.
7. **Fine-tuning setup:** EfficientNet-B0 uses 160×160 input rather than the suggested 224–256. The head-only run freezes the feature stages; the fine-tuning sweep unfreezes only the top two or three stages. BatchNorm layers are held in evaluation mode. The notebook applies flips, rotations, and mild brightness/contrast/saturation augmentation to training data only. These choices may limit performance, but the reviewed code does not establish that augmentation is corrupting images.

## Bugs found / suspected causes / evidence

1. **No confirmed test-pipeline bug found.** Test preprocessing and submission ordering appear consistent in notebook 03.
2. **Most likely issue from available evidence: weak model performance / underpowered training configuration.** Validation scores are low for both the baseline and EfficientNet; the EfficientNet input size is 160, and only its top stages are fine-tuned. These are potential causes, not a confirmed implementation bug.
3. **Cleaning is a lower-priority suspect.** Only 45 images are removed, with no strong class concentration. A comparison trained without these removals has not been recorded.
4. **Scratch-model performance remains unknown.** Notebook 04 has checkpoints but no saved validation comparison output in the repository.

## Tiny-batch sanity test (Step 1)

The executed notebook `notebooks/05_sanity_overfit.ipynb` selected 64 examples from the same cleaned, stratified seed-42 training partition and applied notebook 03's RGB resize, `[0, 1]` scaling, and ImageNet normalization without augmentation.

| Run | Optimizer setup | Final training accuracy | Runtime | Result |
|---|---|---:|---:|---|
| Initial | AdamW, all parameters at `1e-3`, no weight decay | 15.625% | ~16.6 min | Unstable: loss spiked above 300 |
| Retry | AdamW, backbone `1e-4`, classifier `1e-3`, no weight decay | **100.000%** | 14.7 min | Tiny batch overfit passed |

The initial run's erratic loss and low accuracy indicated that `1e-3` was too aggressive for the entire pretrained backbone. Lowering only the backbone learning rate fixed the sanity test. The successful run supports that label alignment, preprocessing, cross-entropy, and gradient flow are functional; no label or normalization bug was found. Validation metrics are not applicable to this deliberately overfit diagnostic.

The run log is `submissions/fix_experiment_log.csv`. Checkpoints and test probability arrays use distinct `fix_sanity_overfit_*` filenames; the initial run was preserved separately.

## Existing-model error analysis (Step 2)

The saved three-stage EfficientNet-B0 checkpoint was evaluated on the same cleaned, stratified seed-42 split (857 validation images). Its weighted F1 was **0.4195**, matching the recorded notebook 03 result; macro F1 was **0.4200**.

| Class | Precision | Recall | F1 | Support |
|---:|---:|---:|---:|---:|
| 0 | 0.1558 | 0.2927 | 0.2034 | 41 |
| 1 | 0.3671 | 0.4265 | 0.3946 | 68 |
| 2 | 0.5614 | 0.4324 | 0.4885 | 148 |
| 3 | 0.6122 | 0.2190 | 0.3226 | 137 |
| 4 | 0.1754 | 0.6250 | 0.2740 | 16 |
| 5 | 0.4143 | 0.2500 | 0.3118 | 116 |
| 6 | 0.2965 | 0.4554 | 0.3592 | 112 |
| 7 | 0.3644 | 0.4526 | 0.4038 | 95 |
| 8 | 0.7213 | 0.8148 | 0.7652 | 54 |
| 9 | 0.7333 | 0.6286 | 0.6769 | 70 |

The most frequent two-way confusion pairs were:

1. **Class 5 ↔ 6:** 71 errors (5→6: 49; 6→5: 22).
2. **Class 2 ↔ 3:** 51 errors (2→3: 16; 3→2: 35).
3. **Class 6 ↔ 7:** 39 errors (6→7: 25; 7→6: 14).

Visual inspection of 12 examples per pair suggests that these errors are **primarily morphological**: central-object shape, apparent size, and structure overlap. Color varies substantially within each pair and does not appear to be a reliable separator in these examples; background noise/texture and image quality may also contribute. This is a qualitative assessment of the displayed samples, not a verified class definition. Errors are concentrated in the three pairs above, but performance is weak across several classes too: classes 0, 3, 4, 5, and 6 have F1 below 0.36. Class 4's estimate is especially uncertain because it has only 16 validation examples.

The executed analysis and inline image grids are in `notebooks/06_error_analysis.ipynb`. Machine-readable metrics and confusion counts are in `submissions/fix_error_analysis_per_class.csv` and `submissions/fix_error_analysis_confusion.csv`. Exported grids: `submissions/fix_error_analysis_pair_5_6.png`, `submissions/fix_error_analysis_pair_2_3.png`, and `submissions/fix_error_analysis_pair_6_7.png`.

## Full fine-tuning (Step 3)

`notebooks/07_full_finetune.ipynb` is prepared with EfficientNet-B0, all layers trainable from epoch 1, 224×224 inputs, training-mode BatchNorm, AdamW with separate early/later/head learning rates, one-epoch warm-up and cosine decay, class-weighted cross entropy with 0.05 label smoothing, and flips/rotations without color jitter. It uses AMP and pinned memory on CUDA, validation weighted-F1 early stopping, and separate checkpoint/probability paths.

**This experiment has not been run.** The available project environment reports `torch.cuda.is_available() == False`; the notebook explicitly stops rather than attempting a full-data 224-pixel fine-tune on CPU. No Step 3 validation score, checkpoint, test probabilities, or experiment-log row exists yet. The next step is to run it in a CUDA-enabled Kaggle/Colab environment and compare its validation weighted F1 with the `0.4195` reference. If it does not improve clearly, stop training experiments and move to final assembly rather than spending the remaining time on a large architecture sweep.

## Evidence files

- `notebooks/02_baseline.ipynb`
- `notebooks/03_final_model.ipynb`
- `notebooks/04_scratch_cnn_experiments.ipynb`
- `submissions/baseline_experiment.csv`
- `submissions/experiment_comparison.csv`
- `submissions/flagged_images.csv`
- `notebooks/05_sanity_overfit.ipynb`
- `notebooks/06_error_analysis.ipynb`
- `notebooks/07_full_finetune.ipynb`
- `submissions/fix_experiment_log.csv`
- `submissions/fix_error_analysis_per_class.csv`
- `submissions/fix_error_analysis_confusion.csv`
- `submissions/fix_error_analysis_pair_5_6.png`
- `submissions/fix_error_analysis_pair_2_3.png`
- `submissions/fix_error_analysis_pair_6_7.png`
