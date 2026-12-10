
import argparse
from pathlib import Path
import pandas as pd
import numpy as np
import random
from model import SkinLesionClassifier, predict

import torch
from torch import nn
from torch.utils.data import DataLoader
from train import train_one_epoch, validate



from dataset import (
    ISICDataset,
    build_transforms,
    read_metadata,
    split_metadata,
    apply_clahe,
)
class FocalLoss(nn.Module):
    def __init__(self, alpha=0.25, gamma=2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, logits, targets):
        targets = targets.float()
        bce = nn.functional.binary_cross_entropy_with_logits(
            logits, targets, reduction="none"
        )
        pt = torch.exp(-bce)
        alpha_t = self.alpha * targets + (1 - self.alpha) * (1 - targets)
        loss = alpha_t * (1 - pt) ** self.gamma * bce
        return loss.mean()


def run_training(args):
    """Build the training pipeline."""

    # 1. Set seed and device
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print(f"Using device: {device}")

    args.output_dir.mkdir(parents=True, exist_ok=True)

    # 2. Read and split metadata
    metadata = read_metadata(
        args.data_dir / "train-metadata.csv",
        training=True
    )

    train_df, val_df = split_metadata(
        metadata, seed=args.seed
    )

    #Neem slechts 10% van de metadata
    train_df = train_df.sample(frac=0.1, random_state=args.seed)
    # 3. Create datasets

    train_dataset = ISICDataset(
    metadata=train_df,
    image_path=args.data_dir / "train-image.hdf5",
    transform=build_transforms(
        image_size=args.image_size,
        training=True
    ),
    training=True,
    preprocessing=apply_clahe
)
    val_dataset = ISICDataset(
    metadata=val_df,
    image_path=args.data_dir / "train-image.hdf5",
    transform=build_transforms(
        image_size=args.image_size,
        training=False
    ),
    training=True,
    preprocessing=apply_clahe
)


    # 4. Create DataLoaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers
    )

    # 5. Initialize model
    model = SkinLesionClassifier().to(device)

    # 6. Define loss function
    n_negative = (train_df["target"] == 0).sum()
    n_positive = (train_df["target"] == 1).sum()

    pos_weight = torch.tensor(
        [n_negative / n_positive],
        dtype=torch.float32,
        device=device
    )

    criterion = FocalLoss(alpha=0.75, gamma=2.0)

    # 7. Define optimizer and GradScaler
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr
    )

    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=False
    )

    # 8. Initialize training state
    start_epoch = 0
    best_pauc = -float("inf")
    epochs_without_improvement = 0
    history = []

    # 9. Resume training if requested
    if args.resume:

        checkpoint = torch.load(
            args.resume,
            map_location="cpu",
            weights_only=False
        )

        model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        optimizer.load_state_dict(
            checkpoint["optimizer_state_dict"]
        )

        scaler.load_state_dict(
            checkpoint["scaler_state_dict"]
        )

        start_epoch = checkpoint["epoch"] + 1
        best_pauc = checkpoint["best_pauc"]

        epochs_without_improvement = checkpoint[
            "epochs_without_improvement"
        ]

        history = checkpoint["history"]

        torch.set_rng_state(checkpoint["torch_rng_state"])
        np.random.set_state(checkpoint["numpy_rng_state"])
        random.setstate(checkpoint["python_rng_state"])

        if device.type == "cuda" and checkpoint["cuda_rng_state"] is not None:
            torch.cuda.set_rng_state(
                checkpoint["cuda_rng_state"],
                device=device
            )

        print(f"Resuming from epoch {start_epoch + 1}")

    # 10. Train and validate model
    for epoch in range(start_epoch, args.epochs):

        train_loss = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            device,
            scaler
        )

        metrics, predictions = validate(
            model,
            val_loader,
            criterion,
            device
        )

        # Print results
        print(f"\nEpoch {epoch + 1}/{args.epochs}")
        print(f"Train loss: {train_loss:.4f}")
        print(f"Validation loss: {metrics['val_loss']:.4f}")
        print(f"ROC AUC: {metrics['roc_auc']:.4f}")
        print(f"pAUC: {metrics['pauc']:.4f}")
        print(f"Average precision: {metrics['pr_auc']:.4f}")

        # 11. Save training history
        history.append({
            "epoch": epoch + 1,
            "train_loss": train_loss,
            **metrics
        })

        pd.DataFrame(history).to_csv(
            args.output_dir / "history.csv",
            index=False
        )

        # 12. Save best model
        if metrics["pauc"] > best_pauc:

            best_pauc = metrics["pauc"]
            epochs_without_improvement = 0

            torch.save(
                model.state_dict(),
                args.output_dir / "best_model.pt"
            )

            predictions_df = pd.DataFrame(predictions)

            predictions_df = predictions_df.merge(
                val_df[["isic_id", "patient_id"]],
                on="isic_id",
                validate="one_to_one"
            )

            predictions_df.to_csv(
                args.output_dir / "best_predictions.csv",
                index=False
            )

            print("New best model saved!")

        else:
            epochs_without_improvement += 1

        # 13. Save latest checkpoint
        torch.save({
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scaler_state_dict": scaler.state_dict(),
            "best_pauc": best_pauc,
            "epochs_without_improvement":
                epochs_without_improvement,
            "history": history,
            "torch_rng_state": torch.get_rng_state(),
            "numpy_rng_state": np.random.get_state(),
            "python_rng_state": random.getstate(),
            "cuda_rng_state": (
                torch.cuda.get_rng_state(device)
                if device.type == "cuda"
                else None
            )
        }, args.output_dir / "last_checkpoint.pt")

        # 14. Early stopping (optional)
        if args.patience > 0 and epochs_without_improvement >= args.patience:

          print("Early stopping triggered.")
          break

    if history:
       best_epoch = max(history, key=lambda x: x["pauc"])

       print(f"\nBest epoch: {best_epoch['epoch']}")
       print(f"Best validation pAUC: {best_pauc:.4f}")


def run_prediction(args):
    """Load a checkpoint and export submission.csv."""
    # 1. Set device
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    print(f"Using device: {device}")

    # 2. Read test metadata
    test_df = read_metadata(
        args.data_dir / "test-metadata.csv",
        training=False
    )

    # 3. Create test dataset
    test_dataset = ISICDataset(
        metadata=test_df,
        image_path=args.data_dir / "test-image.hdf5",
        transform=build_transforms(
            image_size=args.image_size,
            training=False
        ),
        training=False
    )

    # 4. Create DataLoader
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers
    )

    # 5. Load trained model
    model = SkinLesionClassifier().to(device)

    model.load_state_dict(
        torch.load(
            args.checkpoint,
            map_location=device,
            weights_only=True
        )
    )

    model.eval()
    print("Model loaded successfully!")

    # 6. Generate predictions
    isic_ids, probabilities = predict(
        model, test_loader, device
    )

    if not np.isfinite(probabilities).all():
        raise ValueError("Non-finite predictions detected")

    # 7. Save predictions
    submission = pd.DataFrame({
        "isic_id": isic_ids,
        "target": probabilities
    })

    args.output_dir.mkdir(parents=True, exist_ok=True)

    submission.to_csv(
        args.output_dir / "submission.csv",
        index=False
    )

    print(f"Predictions saved: {len(submission)}")
    print(f"Submission saved to {args.output_dir / 'submission.csv'}")


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="ISIC 2024 student lab"
    )

    parser.add_argument(
        "--mode",
        choices=("train", "predict"),
        default="train"
    )

    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data")
    )

    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("outputs/model.pt")
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs")
    )

    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=0)

    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--resume", type=Path, default=None)

    args = parser.parse_args()

    if args.mode == "train":
        run_training(args)
    else:
        run_prediction(args)
