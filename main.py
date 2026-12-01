import argparse
from pathlib import Path
from dataset import (
    ISICDataset,
    build_transforms,
    read_metadata,
    split_metadata,
)
from model import SkinLesionClassifier
import torch
from torch import nn
from torch.utils.data import DataLoader
from train import train_one_epoch

def run_training(args):
    """Build the training pipeline."""

    # 1. Set seed and device
    torch.manual_seed(args.seed)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print(f"Using device: {device}")

    # 2. Read and split metadata
    metadata = read_metadata(
        args.data_dir / "train-metadata.csv",
        training=True
    )

    train_df, val_df = split_metadata(
        metadata, seed=args.seed
    )

    # 3. Create training dataset
    train_dataset = ISICDataset(
        metadata=train_df,
        image_path=args.data_dir / "train-image.hdf5",
        transform=build_transforms(
            image_size=args.image_size,
            training=True
        ),
        training=True
    )

    # 4. Create DataLoader
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers
    )

    # 5. Initialize model
    model = SkinLesionClassifier().to(device)
    if torch.cuda.device_count() > 1:
       print(f"Using {torch.cuda.device_count()} GPUs")
       model = nn.DataParallel(model)

    # 6. Define loss function
    n_negative = (train_df["target"] == 0).sum()
    n_positive = (train_df["target"] == 1).sum()

    pos_weight = torch.tensor(
        [n_negative / n_positive],
        dtype=torch.float32,
        device=device
    )

    criterion = nn.BCEWithLogitsLoss(
        pos_weight=pos_weight
    )

    # 7. Define optimizer
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr
    )

    # 8. Train model
    for epoch in range(args.epochs):

        train_loss = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            device
        )

        print(
            f"Epoch {epoch + 1}/{args.epochs} "
            f"- Train loss: {train_loss:.4f}"
        )

def run_prediction(args):
  """Load a checkpoint and export submission.csv."""
  # TODO:



if __name__ == "__main__":

  parser = argparse.ArgumentParser(description="ISIC 2024 student lab")

  parser.add_argument(
      "--mode", choices=("train", "predict"), default="train"
  )
  parser.add_argument("--data-dir", type=Path, default=Path("data"))
  parser.add_argument(
      "--checkpoint", type=Path, default=Path("outputs/model.pt")
  )
  parser.add_argument(
      "--output-dir", type=Path, default=Path("outputs")
  )
  parser.add_argument("--epochs", type=int, default=5)
  parser.add_argument("--batch-size", type=int, default=32)
  parser.add_argument("--image-size", type=int, default=224)
  parser.add_argument("--lr", type=float, default=1e-3)
  parser.add_argument("--seed", type=int, default=42)
  parser.add_argument("--num-workers", type=int, default=0)

  args = parser.parse_args()

  if args.mode == "train":
      run_training(args)
  else:
      run_prediction(args)
