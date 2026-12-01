# Class Notebook Conventions

These conventions were extracted from all ten notebooks in `past_notebooks/`:

- `Advancements_in_Convolutional_Block_Design.ipynb`
- `Convolutional_Neural_Networks.ipynb`
- `Cross_Validation_and_Tuning.ipynb`
- `Feedforward_Neural_Networks.ipynb`
- `Image_Augmentation_and_Image_Retrieval.ipynb`
- `Overfitting_and_Regularisation.ipynb`
- `Timeseries_Classification.ipynb`
- `Timeseries_Forecasting.ipynb`
- `Transfer_Learning_and_Fine_Tuning.ipynb`
- `Weakly_Supervised_Segmentation_and_Explainability.ipynb`

## 1. Frameworks, imports, and versions

The class exercises use **PyTorch**, not TensorFlow/Keras. For image tasks they also use `torchvision`, including its models and `torchvision.transforms.v2`. Common supporting libraries are NumPy, pandas, Matplotlib, seaborn, scikit-learn, and IPython; `torchinfo` and `torchview` are used for model summaries and diagrams.

The common import order is standard-library modules first, then NumPy/pandas/plotting/IPython, then scikit-learn, followed by PyTorch and its utilities, and finally torchvision. Imports are grouped with blank lines. Not every notebook imports every library.

Notebook metadata identifies a Python 3 kernel but does **not** pin Python or package versions. The exercises sometimes install `torchinfo` and `torchview` in a notebook cell; they do not establish fixed package versions.

## 2. Notebook structure and writing style

Notebooks use English markdown and comments, descriptive section headings, and short explanatory markdown before major stages. Headings are commonly bold. The recurring flow is setup/imports, data loading, exploration, preprocessing, model building, hyperparameters, training experiments, result comparison, and inference.

Code is organized in cells by task. Reusable training, scoring, and plotting helpers are grouped together rather than spread across experiment cells. Experiment cells make the changed configuration clear, then save the model state or add results to a comparison structure.

## 3. Reproducibility and environment setup

The standard seed is `SEED = 42`. Exercises seed Python's `random`, NumPy, and PyTorch generators, and some also create a NumPy `default_rng(SEED)`. The compute device is selected with `torch.device('cuda' if torch.cuda.is_available() else 'cpu')`.

Most exercises are written for Google Colab: a setup cell imports `google.colab.drive`, mounts Drive at `/gdrive`, sets a lecture-specific `current_dir`, and changes into it. That mount/path is a Colab convention, not a local-data-path standard. Challenge notebooks should retain the recognizable setup pattern while making the challenge data path usable in Colab, Kaggle, and local runs.

## 4. Data loading and preprocessing

Data loading follows the task dataset's existing format, with a message describing the dataset and its dimensions. Image exercises inspect class counts and display sample grids. Splits are made with scikit-learn's `train_test_split`, generally using `random_state=SEED` and `stratify=y` for classification.

For image models, arrays commonly begin in `(N, H, W, C)` uint8 form, are converted to float tensors in `(N, C, H, W)` order, and scaled to `[0, 1]`. Transfer-learning examples normalize with ImageNet channel means and standard deviations. A custom `Dataset` handles per-image conversion/normalization and optional on-the-fly transforms; `DataLoader` batches the data, shuffling training data but not validation or test data. Image loaders commonly use pinned memory and two workers.

## 5. Model building

Models are defined as `torch.nn.Module` classes, with layers organized using `nn.Sequential` and an explicit `forward` method. The CNN exercise builds convolution, activation, pooling, flattening, dropout, and linear classification layers.

The transfer-learning pattern in class uses `torchvision.models.efficientnet_b0` with `EfficientNet_B0_Weights.IMAGENET1K_V1`, replaces the classifier for the task's number of classes, and freezes the backbone for head-only training. Fine-tuning unfreezes selected top feature stages and uses a lower learning rate; the example can keep frozen stages and batch-normalization layers in evaluation mode.

## 6. Augmentation

Image augmentations use `torchvision.transforms.v2` and are applied on the fly to training images only. The image exercises demonstrate horizontal/vertical flips, light affine rotation/translation/scale, `ColorJitter` for brightness/contrast/saturation, and `RandomErasing`. Validation and test images are not randomly augmented. The transfer-learning exercise uses ImageNet normalization after its training transforms.

## 7. Training

Training is implemented with PyTorch loops (often collected in a reusable `fit` helper), not the Keras `.fit` API. The common multi-class loss is `nn.CrossEntropyLoss`, and Adam is the standard optimizer. Experiments may use AdamW for decoupled weight decay. The training helper tracks training and validation loss/metrics, keeps the best validation checkpoint, and applies patience-based early stopping. A `ReduceLROnPlateau` scheduler appears in the forecasting exercise; it is not universal.

Model parameters are commonly saved with `torch.save(model.state_dict(), ...)`. Transfer learning and fine-tuning use separate training phases, with only trainable parameters passed to the optimizer and a lower learning rate for fine-tuning.

## 8. Evaluation and plots

Exercises report classification metrics from scikit-learn, including accuracy and F1, and visualize confusion matrices with Matplotlib/seaborn. Learning histories are plotted as training and validation curves, with the best epoch marked when available. Image notebooks also use labeled sample grids and side-by-side model result comparisons.

The class notebooks often monitor **macro** F1. This challenge's required selection/submission metric is **weighted** F1, so challenge evaluations must explicitly compute and report `f1_score(..., average='weighted')` while preserving the class-style plots and diagnostics.

## 9. Hyperparameters

Hyperparameters are declared together in a dedicated cell/section, using uppercase constants such as `BATCH_SIZE`, `LEARNING_RATE`, `EPOCHS`, `PATIENCE`, and `DROPOUT_RATE`. Experiments reuse those constants and change only the settings being tested. Config dictionaries are used when comparing a set of configurations or running a search.
