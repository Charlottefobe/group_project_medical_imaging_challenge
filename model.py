from torch import nn
import torch


class SkinLesionClassifier(nn.Module):
    def __init__(self):
        super().__init__()

        # TODO: Define a small CNN or adapt a torchvision backbone.
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.AdaptiveAvgPool2d(1)
        )

        # TODO: Define a classification head with one output per image.
        self.classifier = nn.Linear(128, 1)
        

    def forward(self, images):
        """Return raw logits.

        Args:
            images: float tensor with shape [B, 3, H, W].

        Returns:
            Float tensor with shape [B], including when B equals 1.
        """
        # TODO: Extract image features.
        features = self.features(images)
        # TODO: Apply the classification head.
        features = features.flatten(1)
        logits = self.classifier(features)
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

            logits = model(images)
            probs = torch.sigmoid(logits)

            isic_ids.extend(batch["isic_id"])
            probabilities.extend(probs.cpu().numpy().flatten())

  return (isic_ids, probabilities)
    # TODO: Compute logits and convert them to probabilities.
    
    # TODO: Preserve the association between image IDs and predictions.
