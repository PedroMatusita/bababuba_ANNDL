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

## Recommended order

1. Run notebook 01 to inspect the data and create the image review CSV.
2. Run notebook 02 to train and evaluate the baseline.
3. Run notebook 03 to train and evaluate the transfer-learning model and create the final submission.

The training notebooks need the challenge data and their Python dependencies installed. A notebook’s code and outputs should be run in the target environment before treating its training metrics or submission as current.
