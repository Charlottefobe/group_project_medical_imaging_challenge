from pathlib import Path

import pandas as pd
from torch.utils.data import Dataset
from torchvision import transforms
import h5py
import io
from PIL import Image
import numpy as np
from sklearn.model_selection import StratifiedGroupKFold
import torch
import cv2
from sklearn.preprocessing import StandardScaler

def read_metadata(path, training=True):
    """Read metadata and return a pandas DataFrame.

    Required columns:
        Training: isic_id, patient_id, target
        Test: isic_id
    """
    df= pd.read_csv(path)
    if training:
        required_columns = ["isic_id", "patient_id", "target"]
        if not all(col in df.columns for col in required_columns):
            raise ValueError(f"Missing required columns: {required_columns}")
        if df["isic_id"].isnull().any() or df["patient_id"].isnull().any() or df["target"].isnull().any():
            raise ValueError("Missing identifiers in training metadata")
        if not set(df["target"].unique()).issubset({0, 1}):
            raise ValueError("Training targets must contain only 0 and 1")

    # TODO: Read the CSV file.
    # TODO: Check required columns and missing identifiers.
    # TODO: Check that training targets contain only 0 and 1.
    return df

DATA_DIR = Path("isic-2024-challenge")
metadata = read_metadata(
    DATA_DIR / "train-metadata.csv",
    training=True
)
metadata.head()
metadata.info()
metadata["target"].value_counts()
print(metadata.describe())
print(metadata.isnull().mean().sort_values(ascending=False))
print(pd.crosstab(
    metadata["iddx_full"],
    metadata["target"]
))  #data leakage
print(pd.crosstab(
    metadata["iddx_1"],
    metadata["target"]
)) #data leakage


metadata = metadata.drop(
    ["target",          # niet als input gebruiken
    "isic_id",          # identifier
    "patient_id",       # identifier
    "lesion_id",        # 94.5% missing

    # data leakage
    "iddx_full",
    "iddx_1",
    "iddx_2",
    "iddx_3",
    "iddx_4",
    "iddx_5",

    # bijna volledig missing
    "mel_mitotic_index",
    "mel_thick_mm",

    # waarschijnlijk niet relevant
    "copyright_license",
    "attribution"
]
) #droppen
#aanvullen
numerieke_cols = metadata.select_dtypes(include=["int64", "float64"]).columns
for col in numerieke_cols:
    metadata[col] = metadata[col].fillna(metadata[col].median())

categorische_cols = metadata.select_dtypes(include=["object", "string"]).columns
for col in categorische_cols:
    metadata[col] = metadata[col].fillna("unknown")

#encodering van categorische kolommen
metadata = pd.get_dummies(
    metadata,
    columns=categorische_cols,
    drop_first=True
)

#normaliseren
scaler = StandardScaler()
metadata_scaled = pd.DataFrame(
    scaler.fit_transform(metadata),
    columns=metadata.columns,
    index=metadata.index
)

def keep_lesion_only(image):
    img = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)

    L, A, B = cv2.split(img)

    _, mask = cv2.threshold(
        L,
        0,
        255,
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )

    kernel = np.ones((5,5), np.uint8)

    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_CLOSE,
        kernel
    )

    result = image.copy()

    result[mask == 0] = 255

    return result

"""
Een nauwkeurigere versie van de keep lesion only:
num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask)

largest = 1 + np.argmax(
    stats[1:, cv2.CC_STAT_AREA]
)

mask = (labels == largest).astype(np.uint8)

result = image.copy()
result[mask == 0] = 255

weet niet of dit beter zou zijn. misschien testje doen.
"""

def split_metadata(metadata_scaled, seed=42):
    """Return training and validation DataFrames.

    Requirements:
        - No patient appears in both splits.
        - Both splits contain both target classes.
        - Every input row belongs to exactly one split.
        - The split is reproducible.
    """
    # TODO: Split the data using patient_id as the grouping variable.
    # Hint: Consider sklearn.model_selection.StratifiedGroupKFold.
    # TODO: Check patient overlap and class distributions.
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    #eerste fold = validatie, de rest = training
    train_idx, val_idx = next(
        sgkf.split(metadata_scaled, metadata_scaled["target"], groups=metadata_scaled["patient_id"])
    )

    train_df = metadata_scaled.iloc[train_idx].reset_index(drop=True)
    val_df = metadata_scaled.iloc[val_idx].reset_index(drop=True)
    # Check op patiëntoverlap
    train_patients = set(train_df["patient_id"])
    val_patients = set(val_df["patient_id"])
    if train_patients.intersection(val_patients):
        raise ValueError("Patient overlap between training and validation sets")
    else:
        print("geen overlap")

    # Check that both splits contain both classes
    if set(train_df["target"].unique()) != {0, 1}:
        raise ValueError("Training set does not contain both classes")

    if set(val_df["target"].unique()) != {0, 1}:
        raise ValueError("Validation set does not contain both classes")

    # Check that every row belongs to exactly one split
    all_idx = np.concatenate([train_idx, val_idx])

    if not np.array_equal(np.sort(all_idx), np.arange(len(metadata_scaled))):
        raise ValueError("Invalid train-validation split")

    return train_df, val_df

splited_metadata=split_metadata(metadata_scaled, seed=42)

def build_transforms(image_size=224, training=True):
    """Return a transform mapping an RGB PIL image to a tensor [3, H, W]."""
    # TODO: Resize the image.
    # TODO: Apply augmentation only during training.
    # TODO: Convert to a tensor and normalize.
    if training:
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(10),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.5, 0.5, 0.5],
                std=[0.5, 0.5, 0.5]
            ),
        ])
    else:
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.5, 0.5, 0.5],
                std=[0.5, 0.5, 0.5]
            ),
        ])

    return transform


class ISICDataset(Dataset):
    """Load images from a competition HDF5 file.

    Each item must contain:
        image: float32 tensor with shape [3, H, W]
        isic_id: string

    Training items must also contain:
        target: scalar float32 tensor

    After batching, images have shape [B, 3, H, W] and targets have
    shape [B].
"""


def __init__(self, metadata, image_path, transform, training=True):
    self.metadata = metadata.reset_index(drop=True).copy()
    self.image_path = Path(image_path)
    self.transform = transform
    self.training = training


def __len__(self):
    return len(self.metadata)


def __getitem__(self, index):
    row = self.metadata.iloc[index]
    isic_id = row["isic_id"]

    if self.training:
        target = row["target"]

    # TODO: Open the HDF5 file using h5py.File.
    with h5py.File(
    DATA_DIR / "train-image.hdf5",
    "r") as f:
        #print(type(f))
        #print(list(f.keys())[:10])
        #print(list(f.keys()))
        #for key in f.keys():
            #print(key, f[key])
    # TODO: Read the encoded image bytes using isic_id as the key.
        image_bytes = f[isic_id][()]
    # Hint: Decode the bytes using io.BytesIO and PIL.Image.
        image = Image.open(io.BytesIO(image_bytes))

        print(image.size)
        image.show()
    # TODO: Convert the image to RGB and apply self.transform.
    image = image.convert("RGB")
    if self.transform:
        image = self.transform(image)

    # TODO: Return a dictionary following the contract above.
    # Include target only when self.training is True.
    sample = {
        "image": image,
        "isic_id": isic_id,
    }

    if self.training:
        sample["target"] = target

    return sample
    # Use a context manager for the HDF5 file. Do not share an
    # open file handle between DataLoader workers.


