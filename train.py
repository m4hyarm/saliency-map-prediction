
import time
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim import lr_scheduler
from tqdm import tqdm
import numpy as np


def setup_training(model, lr=1e-4, momentum=0.9, weight_decay=1e-4, step_size=10, gamma=0.1):
    """
    Setup loss function, optimizer, and scheduler.
    """
    loss_func = nn.MSELoss()
    optimizer = optim.SGD(
        model.parameters(), lr=lr, momentum=momentum, weight_decay=weight_decay
    )
    scheduler = lr_scheduler.StepLR(optimizer, step_size=step_size, gamma=gamma)
    return loss_func, optimizer, scheduler


def train_model(
    model,
    train_loader,
    val_loader,
    loss_func,
    optimizer,
    scheduler,
    device,
    num_epochs=20,
    save_path="saliency_model",
):
    """
    Train and validate model.
    """

    history = {"train_loss": [], "val_loss": []}
    model.to(device)

    start_time = time.time()

    for epoch in range(num_epochs):
        print(f"\nEpoch {epoch + 1}/{num_epochs}")

        # ---------- Training ----------
        model.train()
        running_loss = 0.0
        samples = 0

        with tqdm(train_loader, desc="Train") as t:
            for images, masks in t:
                images, masks = images.to(device), masks.to(device)

                outputs = model(images)
                loss = loss_func(outputs, masks)

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                running_loss += loss.item() * images.size(0)
                samples += images.size(0)
                t.set_postfix(loss=running_loss / samples, lr=optimizer.param_groups[0]["lr"])

        train_loss = running_loss / samples
        history["train_loss"].append(train_loss)

        # ---------- Validation ----------
        model.eval()
        val_loss = 0.0
        val_samples = 0

        with torch.no_grad():
            with tqdm(val_loader, desc="  Val") as t:
                for images, masks in t:
                    images, masks = images.to(device), masks.to(device)

                    outputs = model(images)
                    loss = loss_func(outputs, masks)

                    val_loss += loss.item() * images.size(0)
                    val_samples += images.size(0)
                    t.set_postfix(loss=val_loss / val_samples)

        val_loss /= val_samples
        history["val_loss"].append(val_loss)

        # Step LR scheduler
        scheduler.step()

        # print(f"Epoch {epoch+1}: Train Loss={train_loss:.4f}, Val Loss={val_loss:.4f}")

    # ---------- Save Model ----------
    torch.save(model.state_dict(), f"{save_path}.pth")
    np.save(f"{save_path}_history.npy", history)
    print(f"\n[INFO] Training complete. Model saved to {save_path}.pth")
    print(f"[INFO] Total training time: {time.time() - start_time:.2f}s")

    return model, history
