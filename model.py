from torch import nn
import torch
from torchvision.models import resnet50, ResNet50_Weights
from torchvision.models import (
    efficientnet_b3,
    EfficientNet_B3_Weights,
)


class SkinLesionClassifier(nn.Module):

    def __init__(self):

        super().__init__()

        # TODO: Define a small CNN or adapt a torchvision backbone.
        self.backbone = efficientnet_b3(
            weights=EfficientNet_B3_Weights.DEFAULT
        )

        # Aantal features van de classifier opvragen
        num_features = self.backbone.classifier[1].in_features

        # TODO: Define a classification head with one output per image.
        self.backbone.classifier[1] = nn.Linear(num_features, 1)

    def forward(self, images):

        """Return raw logits.

        Args:
            images: float tensor with shape [B, 3, H, W].

        Returns:
            Float tensor with shape [B], including when B equals 1.
        """

        # TODO: Extract image features.
        logits = self.backbone(images)

        # TODO: Apply the classification head.
        # (already included in self.backbone.fc)

        # TODO: Return logits with the required shape.
        logits = logits.squeeze(1)

        # Do not apply sigmoid here when using BCEWithLogitsLoss.
        return logits


def predict(model, loader, device):

    """Generate predictions.

    Returns:
        A tuple (isic_ids, probabilities) containing aligned lists.
        Each probability must be a finite number in [0, 1].
    """

    # TODO: Enable evaluation mode and disable gradient computation.
    model.eval()

    isic_ids = []
    probabilities = []

    with torch.no_grad():

        for batch in loader:

            images = batch["image"].to(device)

            # TODO: Compute logits and convert them to probabilities.
            logits = model(images)
            probs = torch.sigmoid(logits)

            # TODO: Preserve the association between image IDs and predictions.
            isic_ids.extend(batch["isic_id"])
            probabilities.extend(
                probs.cpu().numpy().tolist()
            )

    return isic_ids, probabilities