# Notebook Guide

The challenge notebooks are in `notebooks/` and are designed to be run in order. The `past_notebooks/` folder contains course exercises used as a style reference; it is not part of the challenge workflow.

## 1. `notebooks/01_data_exploration.ipynb` — Explore and review the data

This notebook checks that the image and label files are present and readable. It shows how many examples belong to each class, displays sample images, and calculates basic image statistics.

It also looks for possible duplicates and unusual images. The alien-image search uses `train_02998.png` as an example: each training image is compared with grayscale versions of that example rotated in 5-degree steps. Images with a similarity score of at least 0.70 are shown for visual review and marked for removal from training. This is a dataset-specific visual matching rule, not a general alien detector. Other unusual images, such as images with many near-white pixels, are flagged for review rather than automatically removed.

The notebook writes its findings to `submissions/flagged_images.csv`. The later training notebooks use rows explicitly marked `remove` and keep images marked `keep` or `review`.

## 2. `notebooks/02_baseline.ipynb` — Train a simple CNN

This notebook creates a first model using a small convolutional neural network trained from scratch. It reads the training labels and the review file from notebook 01, excludes the images marked for removal, and divides the remaining data into stratified training and validation sets.

It trains the model, plots its learning progress, and evaluates its predictions using weighted F1, per-class results, and a confusion matrix. It then predicts labels for the test images and checks that the baseline submission CSV has the required format.

The baseline score is saved in `submissions/baseline_experiment.csv` so it can be compared with the later model.

## 3. `notebooks/03_final_model.ipynb` — Use transfer learning

This notebook builds on the baseline by using an ImageNet-pretrained EfficientNet-B0 model. It first trains the classification head while keeping the pretrained feature extractor fixed, then runs a controlled fine-tuning sweep from the same head checkpoint. The sweep compares a reference setup with a lower/higher learning rate, one additional unfrozen backbone stage, and higher classifier dropout. It plots each trial's validation weighted-F1 curve, ranks the best scores, and compares all trials with the head-only and baseline results. The best fine-tuning checkpoint is selected by validation weighted F1 and compared with the head-only model before submission.

The validation split is repeatedly used to compare settings and select a checkpoint, so its winning score is a tuning result and may be optimistic. Keep the validation split fixed for these comparisons and use the Kaggle leaderboard as a separate generalization check. The sweep uses five fine-tuning runs and will take longer than the former single fine-tuning run.

The notebook evaluates the model with the same main metrics as the baseline, compares recorded experiments, and creates and validates a final test submission CSV.

## 4. `notebooks/04_scratch_cnn_experiments.ipynb` — Train a custom CNN from scratch

This notebook preserves notebook 03 as the record of the transfer-learning attempt and tests a separate residual CNN trained from random initialization. It uses no pretrained architecture or weights. The model has four residual stages (32 to 192 channels), two residual blocks per stage, global average pooling, and a dropout classification head.

The notebook runs these four experiments in order:

| Run | Input size | Training augmentation | Classifier dropout | Comparison |
|---|---:|---|---:|---|
| `rescnn_128_no_aug` | 128 × 128 | None | 0.25 | Reference run |
| `rescnn_128_aug` | 128 × 128 | Mild | 0.25 | Isolates augmentation vs. the reference |
| `rescnn_192_aug` | 192 × 192 | Mild | 0.25 | Tests higher resolution vs. the 128-pixel augmented run |
| `rescnn_192_dropout` | 192 × 192 | Mild | 0.40 | Tests stronger dropout vs. the 192-pixel augmented run |

“Mild” augmentation is applied to training images only: random horizontal and vertical flips, random rotation up to 180 degrees, and brightness/contrast jitter of 0.10. Validation images are not augmented. All runs use the same cleaned data and seed-42 stratified 80/20 train/validation split, architecture, class-weighted cross-entropy loss, AdamW optimizer (learning rate `1e-3`, weight decay `1e-4`), batch size 32, and maximum of 20 epochs. A validation-loss scheduler reduces the learning rate on plateaus, and training can stop early after five epochs without improvement.

For each run, the notebook saves the checkpoint from its best validation weighted-F1 epoch. It compares the runs using validation weighted F1, then evaluates the selected run with validation weighted/macro F1, per-class metrics, a confusion matrix, and misclassified examples. The comparison is written to `submissions/scratch_cnn_experiment_comparison.csv`; checkpoints are written as `submissions/rescnn_128_no_aug_best.pt`, `submissions/rescnn_128_aug_best.pt`, `submissions/rescnn_192_aug_best.pt`, and `submissions/rescnn_192_dropout_best.pt`. Finally, it uses the selected checkpoint to generate and validate `submissions/scratch_cnn_submission.csv`. These separate filenames leave notebook 03's submission and results untouched.

The validation split is used both to choose each run's checkpoint and to select the winning configuration, so these scores are tuning results—not an independent test estimate. The notebook is designed for GPU training; running all four experiments on CPU may take a long time.

## Recommended order

1. Run notebook 01 to inspect the data and create the image review CSV.
2. Run notebook 02 to train and evaluate the baseline.
3. Run notebook 03 to train and evaluate the transfer-learning model and create the final submission.
4. Run notebook 04 to compare custom scratch-trained CNN experiments without changing notebook 03.
5. Run notebook 05 to check whether the EfficientNet-B0 setup can overfit a small, unaugmented training subset.
6. Run notebook 06 to inspect the saved three-stage EfficientNet-B0 checkpoint's validation errors and most-confused image pairs without retraining.
7. Run notebook 07 in a CUDA-enabled environment for the full 224-pixel EfficientNet-B0 fine-tuning experiment.

The training notebooks need the challenge data and their Python dependencies installed. A notebook’s code and outputs should be run in the target environment before treating its training metrics or submission as current.

Notebooks 05 and 06 write only to separate `fix_*` paths under `submissions/`; they do not overwrite the original data or notebook 04 experiment outputs.
Notebook 07 also writes to separate `fix_full_finetune_*` paths and stops with an explicit message if no CUDA GPU is available.
