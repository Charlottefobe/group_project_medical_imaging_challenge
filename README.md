# Skin Cancer Detection (ISIC 2024)

[ISIC 2024 Kaggle competition](https://www.kaggle.com/competitions/isic-2024-challenge)

This project investigates image-based and metadata-based classification models to distinguish malignant skin lesions from benign lesions using the SLICE-3D dataset.

## Setup

Use Python 3.10 or later.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows PowerShell, activate the virtual environment using:

```powershell
.\.venv\Scripts\Activate.ps1
```

Download the competition files from the [Data Page](https://www.kaggle.com/competitions/isic-2024-challenge/data).

## Repository overview

- `dataset.py`: metadata loading, patient-level splitting, image decoding and transformations.
- `model.py`: binary image classifier.
- `main.py`: model training and prediction.
- `train.py`: training and evaluation procedures.
- `metadata_*.py`: metadata analysis, feature selection, feature engineering and model development.
- `multimodal_fusion_*.py`: development and evaluation of multimodal ensembles.

The competition evaluates the partial ROC AUC above a true positive rate of 0.80. Refer to the [official metric implementation](https://github.com/ISIC-Research/Challenge-2024-Metrics). Ordinary ROC AUC is not the competition score.

## ResNet50 Baseline

### Training configuration

- Architecture: ResNet50 with pretrained ImageNet weights
- Input image size: 224 × 224 pixels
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

## Final multimodal model

The final model combines two metadata-based models and two image-based models using weighted rank averaging.

### Ensemble configuration

| Model | Input | Ensemble weight |
|---|---|---:|
| Logistic Regression | Metadata | 0.392 |
| XGBoost | Metadata | 0.168 |
| DenseNet121 | Images | 0.176 |
| EfficientNetV2-B0 | Images | 0.264 |

Each model's predictions are converted into percentile ranks before calculating their weighted sum.

The final prediction score is calculated as:

```python
final_score = (
    0.392 * logistic_predictions.rank(pct=True)
    + 0.168 * xgboost_predictions.rank(pct=True)
    + 0.176 * densenet_predictions.rank(pct=True)
    + 0.264 * efficientnetv2_predictions.rank(pct=True)
)
```

### Image preprocessing

- Input image size: 224 × 224 pixels
- RGB conversion
- ImageNet normalization
- CLAHE for DenseNet121 only
- No test-time augmentation in the reported final model

### Final model performance

| Metric | pAUC |
|---|---:|
| ResNet50 baseline (validation) | 0.124035 |
| Final ensemble (validation) | 0.165274 |
| Public test set | 0.16823 |
| Private test set | 0.15660 |

The final ensemble achieved a relative improvement of 33.3% over the baseline on the validation set.

The ensemble weights were optimized on the same validation set used for the bootstrap analyses. Statistical comparisons should therefore be considered exploratory.

### Model weights

The trained models are available through the following Kaggle datasets:

- [Image model checkpoints](https://www.kaggle.com/datasets/annaneirynck/isic-cnn-checkpoints)
- [Metadata models](https://www.kaggle.com/datasets/annaneirynck/isic-2024-metadata-inference)

### Relevant implementation files

- `image_inference/image_inference.py`: inference for the image-based models.
- `metadata_inference/metadata_inference.py`: inference for the metadata-based models.
- `metadata_inference/inference_features.py`: metadata feature preparation.
- `multimodal_fusion_reproduction.py`: reproduction of multimodal ensemble results.
- `multimodal_fusion_weight_optimization.py`: ensemble weight optimization.
- `bootstrap_ensemble.py`: paired patient-level bootstrap analysis.
- `bootstrap_holm.py`: correction for multiple statistical comparisons.

Other scripts in this repository correspond to intermediate development stages and additional experiments.


### Running the final model

The `final_submission.ipynb` notebook contains the inference pipeline for the final multimodal ensemble reported in this project.

To reproduce the submission:

1. Open the notebook in Kaggle.
2. Add the ISIC 2024 competition dataset.
3. Add both model datasets linked above.
4. Enable a GPU accelerator.
5. Run all notebook cells.

The notebook loads the trained models, generates image-based and metadata-based predictions, combines them using weighted rank averaging and exports `submission.csv`.

No additional model training is required.
