
import argparse
import glob
from pathlib import Path
import torch

from data import split_dataset, SaliencyDataset, create_dataloaders
from model import SaliencyNet, init_weights
from train import setup_training, train_model
import utils


def parse_args():
    parser = argparse.ArgumentParser(description="Train Saliency Map Prediction Model")

    parser.add_argument("--data-dir", type=str, default="./trainSet/Stimuli",
                        help="Path to dataset (Stimuli folder)")
    parser.add_argument("--batch-size", type=int, default=4, help="Batch size for training")
    parser.add_argument("--epochs", type=int, default=5, help="Number of training epochs")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate")
    parser.add_argument("--momentum", type=float, default=0.9, help="SGD momentum")
    parser.add_argument("--weight-decay", type=float, default=1e-4, help="Weight decay")
    parser.add_argument("--step-size", type=int, default=10, help="LR scheduler step size")
    parser.add_argument("--gamma", type=float, default=0.1, help="LR scheduler gamma")
    parser.add_argument("--num-workers", type=int, default=2, help="Number of DataLoader workers")
    parser.add_argument("--save-model", type=str, default="saliency_model", help="Path to save trained model")

    return parser.parse_args()


def main():
    args = parse_args()

    # ---------- Dataset ----------
    classes_dir = glob.glob(str(Path(args.data_dir) / "*"))
    train_files, test_files = split_dataset(classes_dir, train_ratio=0.85, use_full_dataset=True)

    train_dataset = SaliencyDataset(train_files)
    test_dataset = SaliencyDataset(test_files)

    train_loader, test_loader = create_dataloaders(
        train_dataset, test_dataset, batch_size=args.batch_size, num_workers=args.num_workers
    )

    # ---------- Model ----------
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SaliencyNet()
    model.apply(lambda m: init_weights(m, std=1e-5))

    # ---------- Training Setup ----------
    loss_func, optimizer, scheduler = setup_training(
        model,
        lr=args.lr,
        momentum=args.momentum,
        weight_decay=args.weight_decay,
        step_size=args.step_size,
        gamma=args.gamma,
    )

    # ---------- Train ----------
    model, history = train_model(
        model,
        train_loader,
        test_loader,
        loss_func,
        optimizer,
        scheduler,
        device,
        num_epochs=args.epochs,
        save_path=args.save_model,
    )

    # ---------- Results ----------
    utils.plot_loss(history)
    utils.plot_predictions(model, test_loader, device=device, num_samples=3)


if __name__ == "__main__":
    main()
