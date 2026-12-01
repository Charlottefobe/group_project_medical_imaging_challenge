
import torch
from tqdm import tqdm
from sklearn.metrics import roc_auc_score, average_precision_score


def train_one_epoch(model, loader, criterion, optimizer, device, scaler):

    model.train()
    running_loss = 0.0

    use_amp = device.type == "cuda"

    for batch in tqdm(loader, desc="Training"):

        images = batch["image"].to(device)
        targets = batch["target"].to(device)

        optimizer.zero_grad()

        with torch.autocast(device_type=device.type, enabled=use_amp):
            logits = model(images)
            loss = criterion(logits, targets)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        running_loss += loss.item() * images.size(0)

    return running_loss / len(loader.dataset)


def calculate_pauc(targets, probabilities, min_tpr=0.8):

    max_fpr = 1 - min_tpr

    standardized_pauc = roc_auc_score(
        1 - targets,
        1 - probabilities,
        max_fpr=max_fpr
    )

    min_area = 0.5 * max_fpr**2
    max_area = max_fpr

    pauc = min_area + (
        max_area - min_area
    ) * (standardized_pauc - 0.5) / 0.5

    return pauc


def validate(model, loader, criterion, device):

    model.eval()
    running_loss = 0.0

    all_targets = []
    all_probs = []
    all_ids = []

    use_amp = device.type == "cuda"

    with torch.no_grad():

        for batch in tqdm(loader, desc="Validation"):

            images = batch["image"].to(device)
            targets = batch["target"].to(device)

            with torch.autocast(
                device_type=device.type,
                enabled=use_amp
            ):
                logits = model(images)
                loss = criterion(logits, targets)

            probs = torch.sigmoid(logits.float())

            running_loss += loss.item() * images.size(0)

            all_targets.append(targets.cpu())
            all_probs.append(probs.cpu())
            all_ids.extend(batch["isic_id"])

    all_targets = torch.cat(all_targets).numpy()
    all_probs = torch.cat(all_probs).numpy()

    val_loss = running_loss / len(loader.dataset)

    metrics = {
        "val_loss": val_loss,
        "roc_auc": roc_auc_score(all_targets, all_probs),
        "pauc": calculate_pauc(all_targets, all_probs),
        "pr_auc": average_precision_score(all_targets, all_probs)
    }

    predictions = {
        "isic_id": all_ids,
        "target": all_targets,
        "probability": all_probs
    }

    return metrics, predictions
