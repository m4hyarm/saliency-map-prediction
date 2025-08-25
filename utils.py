
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import torch


def plot_loss(history, save_path=None):
    """
    Plot training and validation loss curves.
    
    Args:
        history (dict): Dictionary with keys "train_loss" and "val_loss".
        save_path (str): If provided, saves the plot to this path.
    """
    epochs = range(1, len(history["train_loss"]) + 1)

    plt.figure(figsize=(13, 5))
    plt.plot(epochs, history["train_loss"], "r-", label="Train")
    plt.plot(epochs, history["val_loss"], "g-", label="Validation")
    plt.xlabel("Epochs")
    plt.ylabel("Loss")
    plt.title("Training & Validation Loss", fontsize=25, pad=15)
    sns.despine()
    plt.grid(True)

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.show()


def invert_normalization(tensor, mean=0.5, std=0.5):
    """
    Reverts normalization for visualization.
    
    Args:
        tensor (Tensor): Normalized tensor (C, H, W).
        mean (float or tuple): Mean used in normalization.
        std (float or tuple): Std used in normalization.
    
    Returns:
        np.ndarray (H, W, C) ready for plotting with matplotlib.
    """
    if isinstance(mean, float):
        mean = [mean] * tensor.shape[0]
    if isinstance(std, float):
        std = [std] * tensor.shape[0]

    np_img = tensor.cpu().numpy().transpose((1, 2, 0))
    np_img = np_img * std + mean
    np_img = np.clip(np_img, 0, 1)
    return np_img


def plot_predictions(model, dataloader, device="cpu", num_samples=3):
    """
    Plot predictions vs ground truth saliency maps.

    Args:
        model (nn.Module): Trained model.
        dataloader (DataLoader): DataLoader for test set.
        device (str): Device ("cpu" or "cuda").
        num_samples (int): Number of samples to visualize.
    """
    model.eval()
    model.to(device)

    fig, axes = plt.subplots(num_samples, 3, figsize=(12, 3 * num_samples))
    if num_samples == 1:
        axes = [axes]  # make iterable if single row

    with torch.no_grad():
        for i, (images, masks) in enumerate(dataloader):
            if i >= num_samples:
                break

            images, masks = images.to(device), masks.to(device)
            outputs = model(images)

            img = invert_normalization(images[0].cpu())
            mask = invert_normalization(masks[0].cpu())
            pred = invert_normalization(outputs[0].cpu())

            axes[i][0].imshow(img)
            axes[i][0].axis("off")

            axes[i][1].imshow(mask.squeeze(), cmap="gray")
            axes[i][1].axis("off")

            axes[i][2].imshow(pred.squeeze(), cmap="gray")
            axes[i][2].axis("off")

            if i == 0:
                axes[i][0].set_title("Original")
                axes[i][1].set_title("Ground Truth")
                axes[i][2].set_title("Prediction")

    plt.tight_layout(pad=0.5)
    plt.show()
