\# Metadata model predictions



This folder contains the final validation predictions of three trained metadata models.



| Model | File | Validation pAUC |

|---|---|---:|

| Logistic Regression | `lr\_predictions.csv` | 0.148945 |

| CatBoost | `catboost\_predictions.csv` | 0.150254 |

| XGBoost | `xgboost\_predictions.csv` | 0.143160 |



\## CSV structure



All three files contain the following columns:



\- `isic\_id`: unique lesion identifier

\- `patient\_id`: patient identifier

\- `target`: ground truth (0 = benign, 1 = malignant)

\- `probability`: predicted probability of malignancy



\## Validation set



\- Split seed: 42

\- 71,164 lesions

\- 207 patients

\- 83 malignant lesions

\- Patient-level separation between training and validation sets



\## Combining metadata and CNN predictions



The metadata models do not need to be retrained when experimenting with new CNN models.



To perform multimodal fusion:



1\. Load the desired metadata and CNN prediction files.

2\. Align predictions using `isic\_id`, not row order.

3\. Verify that lesion identifiers and targets match exactly.

4\. Experiment with probability averaging, percentile rank averaging and weighted fusion.

5\. Evaluate the combinations using the ISIC 2024 pAUC metric (minimum TPR = 0.80).



For weighted fusion:



`final\_score = w\_image \* image\_score + w\_metadata \* metadata\_score`



The weights must sum to 1. Multiple models within each modality can be averaged before combining the modalities.



\## Best result obtained so far



\- Image model: EfficientNet-B0

\- Metadata models: Logistic Regression + CatBoost + XGBoost

\- Fusion method: probability averaging

\- Image weight: 90%

\- Metadata weight: 10%

\- Validation pAUC: 0.162816



Further optimization on the same validation set should be considered exploratory.

