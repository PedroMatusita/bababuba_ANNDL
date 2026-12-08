# AN2DL Pipeline Diagnosis

**Repository sweep: 2026-12-08**
**Scope:** all tracked project documentation, challenge notebooks 01–07, the ten `past_notebooks/` course references, and the available data/result artifacts. Challenge data is present in the local checkout but is ignored by Git.
**Metric:** validation weighted F1. No Kaggle leaderboard scores are stored in the repository.

## Executive summary

- The baseline and EfficientNet experiments are recorded. The best saved validation result is **0.4195 weighted F1** from the three-stage EfficientNet-B0 fine-tuning run.
- The saved final submission has the expected two columns, all **14,736** test rows in `sample_submission.csv` order, and labels in the range 0–9. This verifies its format and ordering, not its predictive quality.
- The tiny-batch diagnostic reached 100% training accuracy on 64 examples. This shows that the model can memorize that subset; it does not establish generalization or independently validate every part of the full pipeline.
- Notebook 06 reproduces the selected checkpoint's validation score and identifies substantial class confusions, especially 5↔6.
- The scratch-CNN experiment notebook (04) and full fine-tuning notebook (07) have no saved executions. Notebook 07 is prepared for CUDA; there is no recorded full fine-tuning result.
- No confirmed submission-order, label-range, or obvious preprocessing defect is evident in the reviewed code/artifacts. The leading evidence is weak validation performance and class-specific confusion, not a confirmed implementation bug.

## Dataset and cleaning

The local challenge data contains **4,328 labeled training images** and **14,736 test images**. Training labels are imbalanced: class 2 has 744 examples, while class 4 has 83 (about 8.96:1). The fixed cleaned dataset contains **4,283 examples**, after excluding the 45 entries marked `remove` in `submissions/flagged_images.csv` (about 1.04% of the original training set).

The review CSV has 309 flagged rows: 261 `keep`, 45 `remove`, and 3 `review`. The removals are distributed across all classes: class 0: 6; 1: 7; 2: 6; 3: 3; 4: 3; 5: 2; 6: 5; 7: 2; 8: 5; 9: 6. The exercise-specific search for rotated matches to `train_02998` is a triage heuristic, not a general corruption detector. A comparison trained with the 45 removals restored is not recorded, so the cleaning rule's impact on model quality is unknown.

The 80/20 stratified split uses seed 42. The reproduced validation partition has 857 examples. Class 4 has only 16 validation examples, so its per-class metrics are particularly uncertain.

## Recorded results

All listed scores are validation weighted F1 on the fixed split, as recorded in `submissions/experiment_comparison.csv`.

| Model / experiment | Input | Best validation weighted F1 | Evidence / note |
|---|---:|---:|---|
| Baseline CNN | 128 | 0.3809 | Best epoch 11; from scratch |
| EfficientNet-B0 head-only | 160 | 0.3301 | ImageNet backbone frozen |
| EfficientNet-B0 fine-tuning — reference | 160 | 0.3839 | Top 2 stages unfrozen; best epoch 7 |
| EfficientNet-B0 fine-tuning — lower LR | 160 | 0.3492 | Top 2 stages; LR `3e-6`; best epoch 8 |
| EfficientNet-B0 fine-tuning — higher LR | 160 | 0.4029 | Top 2 stages; LR `3e-5`; best epoch 6 |
| EfficientNet-B0 fine-tuning — 3 stages | 160 | **0.4195** | Best recorded; best epoch 5 |
| EfficientNet-B0 fine-tuning — more dropout | 160 | 0.3824 | Top 2 stages; dropout 0.5; best epoch 8 |
| Scratch residual CNN experiments | 128/192 | Not recorded | Notebook 04 has no executed cells; no comparison CSV or scratch submission is present |

These are tuning results, not an independent test estimate: the same validation split is used to select checkpoints and configurations. No Kaggle leaderboard scores are present, so the validation-to-leaderboard gap cannot be assessed.

## Pipeline review

1. **Data and labels:** notebooks 02–07 use the same cleaned manifest convention and stratified seed-42 split. Notebook 06 independently reproduces the 857-example validation set and loads the best saved checkpoint strictly. No shuffled-label mismatch was identified in the reviewed pipeline.
2. **Preprocessing:** notebook 03 uses RGB images, resizes to 160×160, scales and applies ImageNet normalization; augmentation is applied to training data only. The baseline uses 128×128 inputs. Notebook 07 proposes 224×224 inputs and a modified full-fine-tuning setup. The code review found no obvious train/validation/test preprocessing mismatch, but saved per-batch tensor statistics are not available.
3. **Inference and submission:** notebook 03 builds test records from `sample_submission.csv` order, switches to evaluation mode, uses inference mode, and checks row count, IDs, label range, and output order. Independent checks of both tracked submission CSVs confirm 14,736 rows, `id,label` headers, matching sample order, and labels from 0 to 9. These checks do not validate predictions against hidden test labels.
4. **Model training:** the recorded EfficientNet sweep uses class-weighted loss, augmentation on training data, and fine-tunes only the top two or three stages with BatchNorm held in evaluation mode. The winning input resolution is 160, below the challenge's 256-pixel source resolution; this and the limited unfrozen backbone are reasonable experiment limitations, not established causes of the score.
5. **Tiny-batch sanity test:** notebook 05's retry memorized 64 unaugmented examples to 100% training accuracy using backbone LR `1e-4` and classifier LR `1e-3`. The initial all-parameter LR `1e-3` run performed poorly. This confirms the retry can fit the selected examples, but is not evidence that the full-data model generalizes. The retry duration is inconsistent across artifacts: the experiment log records 884.68 seconds, while the notebook's displayed epoch progress ends at about 5.3 minutes; treat the runtime as unverified.
6. **Error analysis:** notebook 06 reproduces weighted F1 0.4195 and macro F1 0.4200. Per-class F1 ranges from 0.2034 (class 0) to 0.7652 (class 8); classes 0, 3, 4, 5, and 6 are below 0.36. The most frequent two-way confusions are 5↔6 (71 errors: 49 from 5 to 6, 22 from 6 to 5), 2↔3 (51), and 6↔7 (39). The notebook's visual assessment suggests morphology/shape overlap, but is qualitative rather than a verified class explanation.
7. **Scratch experiments:** notebook 04 defines residual-CNN experiments, but has zero executed cells. Three checkpoint files are present, while the documented comparison CSV, fourth checkpoint, and `scratch_cnn_submission.csv` are absent. Those checkpoint files alone do not provide comparable validation results or prove that the notebook completed.
8. **Full fine-tuning:** notebook 07 has zero executed cells. Its proposed run uses EfficientNet-B0 with all layers trainable, 224×224 inputs, training-mode BatchNorm, AdamW with separate learning rates, warm-up/cosine decay, class-weighted cross entropy with label smoothing, and CUDA AMP. No checkpoint, validation score, test probabilities, or experiment-log row for this run is present. The notebook requires a CUDA-enabled runtime; the saved diagnostic notebooks 05 and 06 report CPU-only PyTorch.
9. **Historical course notebooks:** all ten notebooks in `past_notebooks/` are reference exercises, not evidence of challenge results. `notebooks/CONVENTIONS.md` correctly identifies PyTorch and the course's common data/model patterns.

## Findings and interpretation

- **No confirmed test-pipeline bug found.** The saved inference code and both submission files pass ordering, schema, count, and label-range checks.
- **Primary measured issue is weak validation performance.** The best recorded score is 0.4195, with several weak classes and recurring confusions. The repository does not establish whether higher resolution, broader fine-tuning, augmentation changes, or cleaning choices would improve it.
- **No evidence supports attributing the score to a single cause.** The tiny-subset fit makes a basic inability to optimize less likely, but does not rule out split difficulty, overfitting, dataset-specific issues, or other training limitations.
- **No independent leaderboard evidence.** Public/private Kaggle performance is unknown from repository artifacts.

## Repository/report consistency

- `README.md` still contains placeholder results and generic framework text, despite the saved PyTorch results and submissions.
- `report/template.tex` still has `--` result placeholders and states that training runs are not recorded; that statement is stale relative to the CSVs and checkpoints. It also contains unfinished team metadata and mandatory AI/tools disclosure prompts.
- `NOTEBOOK_GUIDE.md` describes scratch outputs that are not currently present, including the comparison CSV and scratch submission. Update it after deciding whether notebook 04 will be run or retired.
- The challenge data directory is present locally but excluded from version control by `.gitignore`; no original data files are tracked.

## Recommended next actions

1. If GPU time is available, execute notebook 07 in a CUDA-enabled environment and record its validation score, checkpoint, test probabilities, runtime, and experiment-log row. Compare directly with 0.4195 on the same split.
2. If notebook 07 does not improve clearly, stop broad architecture exploration and prioritize final assembly; do not treat unexecuted notebook 04 or its partial checkpoint files as measured results.
3. Before submission, update the LaTeX report with verified experiments and leaderboard results (if available), complete team metadata and the AI/tools disclosure, and ensure the delivered notebooks have the required executed outputs.
4. Bring `README.md` and `NOTEBOOK_GUIDE.md` into line with the actual results/artifacts, or clearly label planned versus completed work.

## Evidence inventory

- Pipeline and experiment notebooks: `notebooks/01_data_exploration.ipynb` through `notebooks/07_full_finetune.ipynb`.
- Review and comparison records: `submissions/flagged_images.csv`, `submissions/baseline_experiment.csv`, `submissions/experiment_comparison.csv`, `submissions/fix_experiment_log.csv`.
- Fine-tuning histories and checkpoints: `submissions/efficientnet_b0_*_history.json`, `submissions/efficientnet_b0_*_best.pt`.
- Error-analysis artifacts: `submissions/fix_error_analysis_per_class.csv`, `submissions/fix_error_analysis_confusion.csv`, and the corresponding confusion/pair visualization PNGs.
- Submission files: `submissions/baseline_cnn_submission.csv` and `submissions/final_submission.csv`.
