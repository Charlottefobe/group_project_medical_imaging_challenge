def train_one_epoch(model, loader, criterion, optimizer, device):

    model.train()
    running_loss = 0.0

    for batch in loader:

        images = batch["image"].to(device)
        targets = batch["target"].to(device)

        optimizer.zero_grad()

        logits = model(images)
        loss = criterion(logits, targets)

        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)

        print(f"Batch loss: {loss.item():.4f}")
        return loss.item()

    return running_loss / len(loader.dataset)