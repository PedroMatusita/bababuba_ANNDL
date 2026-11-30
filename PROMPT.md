# Prompt – AN2DL Challenge "Flying SPAGHETTI" (team bababuba)

You are helping a 4-person university team develop their solution for the **AN2DL 2026/2027 Kaggle challenge** (Politecnico di Milano). Read this whole prompt before writing any code.

---

## 1. Context

- **Task:** image classification. 256×256 RGB images from the (fictional) SPAGHETTI-1 telescope, **10 classes** (labels 0–9).
- **Twist:** the dataset contains **corrupted observations** (visual artifacts, color distortions, suspiciously systematic disturbances). Finding and handling them is part of the challenge.
- **Metric:** weighted F1-score → `sklearn.metrics.f1_score(y_true, y_pred, average="weighted")`.
- **Leaderboard:** the public score uses only a subset of the test set; the final ranking uses a different subset. **Trust local validation over the public leaderboard.**
- **Deadline:** December 8, 2026, 23:59 CET.
- **Submission:** CSV with header, one row per test image:
  ```
  id,label
  test_00000,3
  test_00001,7
  ```
- **Final deliverables:** a PDF report (max 3 pages, official LaTeX template) **and** a zip with **fully executed** notebooks (all outputs visible, well commented, reproducible) that demonstrate the models described in the report.

---

## 2. Repository layout

```
.
├── notebooks/        # Challenge notebooks (you create these)
├── data/             # Challenge data – NOT versioned, never commit it
├── past_notebooks/   # Exercises done in class – THE STYLE REFERENCE
├── submissions/      # Generated .csv files
├── report/           # Final report
├── requirements.txt
└── README.md
```

---

## 3. Step 0 – Study the class notebooks FIRST (mandatory)

Before writing anything, read **every notebook in `past_notebooks/`** and extract the team's conventions. The challenge must use **the same frameworks and patterns seen in class**: the course explicitly asks students to use the frameworks from the practical sessions.

Write a short `notebooks/CONVENTIONS.md` covering:

1. **Framework and versions**: TensorFlow/Keras or PyTorch, and which libraries are imported and how (aliases, import order).
2. **Notebook structure**: section titles, markdown style, how cells are organized, the language of comments.
3. **Reproducibility setup**: how seeds are set, GPU checks, environment setup (Colab/Kaggle/local paths, Google Drive mounting).
4. **Data pipeline**: how data is loaded, normalized, split, and batched (e.g. `tf.data`, `ImageDataGenerator`, `Dataset`/`DataLoader`).
5. **Model building**: functional vs sequential API vs `nn.Module` classes, naming, how pretrained backbones are loaded (e.g. `keras.applications`, `torchvision.models`, `timm`).
6. **Augmentation**: which layers and transforms are used.
7. **Training**: optimizers, losses, callbacks (early stopping, LR scheduling, checkpoints), the training loop style.
8. **Evaluation and plots**: how learning curves, confusion matrices, and metrics are shown.
9. **Hyperparameter style**: constants declared at the top, config dicts, etc.

**Stop after Step 0** and show me `CONVENTIONS.md` for approval before continuing.

From then on, every notebook must look like it was written by the same people who wrote the class exercises. Reuse their helper functions and patterns whenever possible instead of inventing new ones.

---

## 4. Notebooks to build (in order)

Each notebook must be self-contained, run top-to-bottom without errors, and start with the same setup block (imports, seeds, paths, GPU check) in the class style. Put all hyperparameters as constants at the top. Every main step needs a short markdown cell explaining **what** is being done and **why**, because the content will feed the report.

### `01_data_exploration.ipynb`
- Inspect the structure of `data/` (file formats, label files, number of images) and document it.
- Plot the class distribution and flag any imbalance.
- Show sample grids per class.
- **Investigate corrupted images**: look for outliers in simple statistics (mean/std per channel, color histograms, brightness), near-duplicates, images that don't look like stellar observations, and systematic patterns (same artifact repeated). Visualize the suspicious ones.
- Produce a list/CSV of flagged images and a recommendation (remove, keep, or use as augmentation), with justification.

### `02_baseline.ipynb`
- Clean the data according to notebook 01.
- Stratified train/validation split with a fixed seed.
- A **simple CNN from scratch**, in the class style.
- Report: learning curves, validation weighted F1, per-class F1, confusion matrix.
- Generate a first submission in `submissions/` to validate the CSV format.

### `03_final_model.ipynb`
- **Transfer learning** with a pretrained backbone, in the style used in class: first train only the head, then fine-tune the top layers with a lower learning rate.
- Data augmentation (flips, rotations, brightness/contrast; justify each choice for star images).
- Handling class imbalance if needed (class weights or oversampling).
- Regularization: dropout, weight decay, early stopping, LR scheduling.
- Optional, if time allows: test-time augmentation and an ensemble.
- Same evaluation as the baseline, plus a **comparison table** of all experiments (model, key settings, validation weighted F1).
- Generate the final submission CSV.

---

## 5. Rules for you

- **Never commit or modify the original data**. Keep `data/` and `*.zip` in `.gitignore`.
- Use only frameworks and libraries already used in `past_notebooks/`, unless I approve something else. Add anything new to `requirements.txt`.
- Keep experiments logged (a simple table/CSV in the notebook is enough). The report is only 3 pages, so we need clear numbers to choose what to include.
- Code should run on **free GPUs (Colab/Kaggle)**: mind memory and training time, and save checkpoints.
- Comment the code clearly, explaining the role of functions, variables, and main steps.
- Ask me before making architectural decisions that deviate from what was seen in class.
- After each notebook, stop and give me a short summary: what was done, the results, and the suggested next step.