
from pathlib import Path
import io

import cv2
import h5py
import numpy as np
import pandas as pd
import torch
import timm

from PIL import Image
from torch import nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torchvision.models import densenet121
from tqdm import tqdm


MODEL_DIR = Path(__file__).resolve().parent


# ============================================================
# 1. ORIGINAL PREPROCESSING
# ============================================================

def apply_clahe(image):

    lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)

    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )

    l = clahe.apply(l)
    lab = cv2.merge([l, a, b])

    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


def build_transforms():

    return transforms.Compose([
        transforms.Resize(
            (224, 224),
            interpolation=transforms.InterpolationMode.BILINEAR,
            antialias=True
        ),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])


# ============================================================
# 2. IMAGE DATASET
# ============================================================

class ISICInferenceDataset(Dataset):

    def __init__(
        self,
        metadata,
        image_path,
        preprocessing=None
    ):

        self.metadata = metadata.reset_index(drop=True).copy()
        self.image_path = Path(image_path)
        self.preprocessing = preprocessing
        self.transform = build_transforms()
        self.h5_file = None

    def __len__(self):
        return len(self.metadata)

    def __getitem__(self, index):

        isic_id = self.metadata.iloc[index]["isic_id"]

        if self.h5_file is None:
            self.h5_file = h5py.File(self.image_path, "r")

        image_bytes = self.h5_file[isic_id][()]

        image = Image.open(io.BytesIO(image_bytes))
        image = image.convert("RGB")

        if self.preprocessing is not None:
            image = self.preprocessing(np.array(image))
            image = Image.fromarray(image)

        image = self.transform(image)

        return {
            "image": image,
            "isic_id": isic_id
        }

    def close(self):
        if self.h5_file is not None:
            self.h5_file.close()
            self.h5_file = None


# ============================================================
# 3. ORIGINAL MODEL ARCHITECTURES
# ============================================================

class DenseNetClassifier(nn.Module):

    def __init__(self):
        super().__init__()

        self.backbone = densenet121(weights=None)

        num_features = self.backbone.classifier.in_features

        self.backbone.classifier = nn.Linear(
            num_features, 1
        )

    def forward(self, images):
        return self.backbone(images).squeeze(1)


class EfficientNetV2Classifier(nn.Module):

    def __init__(self):
        super().__init__()

        self.backbone = timm.create_model(
            "tf_efficientnetv2_b0.in1k",
            pretrained=False,
            num_classes=1
        )

    def forward(self, images):
        return self.backbone(images).squeeze(1)


# ============================================================
# 4. LOAD ORIGINAL CHECKPOINTS
# ============================================================

def load_model(model_name, device="cpu"):

    if model_name == "densenet":

        model = DenseNetClassifier()

    elif model_name == "efficientnetv2":

        model = EfficientNetV2Classifier()

    else:
        raise ValueError(f"Unknown model: {model_name}")

    checkpoint_path = (
        MODEL_DIR / model_name / "best_model.pt"
    )

    state_dict = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True
    )

    model.load_state_dict(
        state_dict,
        strict=True
    )

    model = model.to(device)
    model.eval()

    print(f"{model_name}: checkpoint loaded successfully")

    return model


# ============================================================
# 5. SINGLE MODEL INFERENCE
# ============================================================

def predict_single_model(
    metadata,
    image_path,
    model_name,
    batch_size=32,
    num_workers=0,
    device=None
):

    if device is None:
        device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
    else:
        device = torch.device(device)

    if model_name == "densenet":
        preprocessing = apply_clahe

    elif model_name == "efficientnetv2":
        preprocessing = None

    else:
        raise ValueError(f"Unknown model: {model_name}")

    dataset = ISICInferenceDataset(
        metadata=metadata,
        image_path=image_path,
        preprocessing=preprocessing
    )

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers
    )

    model = load_model(model_name, device)

    isic_ids = []
    probabilities = []

    try:
        with torch.no_grad():

            for batch in tqdm(
                loader,
                desc=f"Inference {model_name}"
            ):

                images = batch["image"].to(device)

                logits = model(images)
                probs = torch.sigmoid(logits.float())

                isic_ids.extend(batch["isic_id"])
                probabilities.extend(
                    probs.cpu().numpy().tolist()
                )
    finally:
        dataset.close()

    predictions = pd.DataFrame({
        "isic_id": isic_ids,
        model_name: probabilities
    })

    assert len(predictions) == len(metadata)
    assert predictions["isic_id"].is_unique

    assert np.array_equal(
        predictions["isic_id"].to_numpy(),
        metadata["isic_id"].to_numpy()
    )

    assert np.isfinite(predictions[model_name]).all()
    assert predictions[model_name].between(0, 1).all()

    del model

    if device.type == "cuda":
        torch.cuda.empty_cache()

    return predictions


# ============================================================
# 6. COMBINED IMAGE INFERENCE
# ============================================================

def predict_images(
    metadata,
    image_path,
    batch_size=32,
    num_workers=0,
    device=None
):

    if not metadata["isic_id"].is_unique:
        raise ValueError("Duplicate ISIC IDs detected")

    dense_predictions = predict_single_model(
        metadata=metadata,
        image_path=image_path,
        model_name="densenet",
        batch_size=batch_size,
        num_workers=num_workers,
        device=device
    )

    efficient_predictions = predict_single_model(
        metadata=metadata,
        image_path=image_path,
        model_name="efficientnetv2",
        batch_size=batch_size,
        num_workers=num_workers,
        device=device
    )

    predictions = dense_predictions.merge(
        efficient_predictions,
        on="isic_id",
        validate="one_to_one"
    )

    assert len(predictions) == len(metadata)

    return predictions


# ============================================================
# 7. CHECKPOINT LOADING TEST
# ============================================================

if __name__ == "__main__":

    print("Testing original CNN checkpoints on CPU")
    print("PyTorch version:", torch.__version__)
    print("timm version:", timm.__version__)

    for model_name in ["densenet", "efficientnetv2"]:

        model = load_model(
            model_name,
            device="cpu"
        )

        n_parameters = sum(
            p.numel() for p in model.parameters()
        )

        print(f"Parameters: {n_parameters:,}")

        with torch.no_grad():

            dummy_image = torch.zeros(
                1, 3, 224, 224
            )

            logits = model(dummy_image)
            probability = torch.sigmoid(logits)

        assert logits.shape == (1,)
        assert torch.isfinite(probability).all()

        print("Output shape:", logits.shape)
        print("Forward pass: PASSED")
        print()

        del model

    print("ALL CHECKPOINT TESTS PASSED")
