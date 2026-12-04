# Skin Cancer Detection (ISIC 2024)

[ISIC 2024 Kaggle competition](https://www.kaggle.com/competitions/isic-2024-challenge).

The task is to predict a probability of malignancy for each skin lesion image. This template provides interfaces and code structure. Complete the `TODO` sections to build your solution.

## Setup

Use Python 3.10 or later.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Download the competition files from the [Data Page](https://www.kaggle.com/competitions/isic-2024-challenge/data).

## Tasks

Complete the files in this order:

1. `dataset.py`: Read metadata, split by patient, decode images, and define transforms.
2. `model.py`: Define a binary image classifier.
3. `main.py`: Connect the components, save/load a checkpoint, and export predictions.

Function docstrings specify the expected inputs and outputs.

Keep all images from each patient in one split. Inspect class imbalance, use augmentation only during training, and select your checkpoint using validation results.

The competition evaluates partial ROC AUC above a true positive rate of 0.80. Refer to the [official metric implementation](https://github.com/ISIC-Research/Challenge-2024-Metrics). Ordinary ROC AUC is
not the competition score.

## ResNet50 Baseline

### Training configuration

- Architecture: ResNet50 with pretrained ImageNet weights
- Input image size: 224 × 224
- Batch size: 32
- Learning rate: 0.0001
- Optimizer: AdamW
- Loss function: weighted BCEWithLogitsLoss
- Training precision: FP32
- Gradient clipping: maximum norm of 1.0
- Random seed: 42
- Number of epochs: 10
- Patient-level split: StratifiedGroupKFold (5 folds, first fold used for validation)
- Training augmentation: random horizontal flip and random rotation (10°)
- Normalization: ImageNet mean and standard deviation
- Checkpoint selection: highest validation pAUC

### Baseline results

The best model was obtained at epoch 9.

| Metric | Value |
|---|---:|
| Validation loss | 5.7294 |
| ROC AUC | 0.8973 |
| pAUC | 0.1240 |
| Average Precision | 0.0438 |

These results are based on the validation set, not an independent test set. The `pr_auc` column in `history.csv` represents Average Precision.

### Using the baseline

The selected model weights are stored locally in `results/resnet50_baseline/best_model.pt`.

The trained model can be reused for inference and preprocessing experiments without retraining. For comparable validation results, use the same patient-level split, seed and input image size.

To generate test predictions:

```bash
python main.py --mode predict --data-dir "PATH_TO_DATA" --checkpoint results/resnet50_baseline/best_model.pt --output-dir outputs/resnet50_test
```

If the model weights are distributed through Git LFS, run `git lfs pull` after cloning the repository.