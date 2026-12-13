import os
import argparse
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import torchvision.transforms.functional as TF
from model import CharacterCNN, EMNIST_BALANCED_CLASSES


def fix_emnist_orientation(img):
    """EMNIST images in torchvision are stored transposed; rotate & flip to upright."""
    img = TF.rotate(img, -90)
    img = TF.hflip(img)
    return img


def train(epochs: int = 8, batch_size: int = 256, lr: float = 1e-3, dataset_name: str = "emnist"):
    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Training on device: {device} | Dataset: {dataset_name.upper()}")

    if dataset_name == "emnist":
        train_transform = transforms.Compose([
            transforms.Lambda(fix_emnist_orientation),
            transforms.RandomAffine(degrees=10, translate=(0.08, 0.08), scale=(0.9, 1.1)),
            transforms.ToTensor(),
            transforms.Normalize((0.1751,), (0.3332,)),
        ])
        test_transform = transforms.Compose([
            transforms.Lambda(fix_emnist_orientation),
            transforms.ToTensor(),
            transforms.Normalize((0.1751,), (0.3332,)),
        ])
        train_ds = datasets.EMNIST(root="./data", split="balanced", train=True, download=True, transform=train_transform)
        test_ds = datasets.EMNIST(root="./data", split="balanced", train=False, download=True, transform=test_transform)
        num_classes = len(EMNIST_BALANCED_CLASSES)
        save_path = "emnist_cnn.pth"
    else:
        train_transform = transforms.Compose([
            transforms.RandomAffine(degrees=10, translate=(0.08, 0.08), scale=(0.9, 1.1)),
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,)),
        ])
        test_transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,)),
        ])
        train_ds = datasets.MNIST(root="./data", train=True, download=True, transform=train_transform)
        test_ds = datasets.MNIST(root="./data", train=False, download=True, transform=test_transform)
        num_classes = 10
        save_path = "mnist_cnn.pth"

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    model = CharacterCNN(num_classes=num_classes).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_acc = 0.0
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for imgs, labels in train_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer.zero_grad()
            out = model(imgs)
            loss = criterion(out, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * imgs.size(0)

        scheduler.step()

        # Evaluation
        model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for imgs, labels in test_loader:
                imgs, labels = imgs.to(device), labels.to(device)
                preds = model(imgs).argmax(dim=1)
                correct += (preds == labels).sum().item()
                total += labels.size(0)

        acc = 100.0 * correct / total
        avg_loss = total_loss / len(train_ds)
        print(f"Epoch [{epoch}/{epochs}] | Loss: {avg_loss:.4f} | Test Accuracy: {acc:.2f}%")

        if acc > best_acc:
            best_acc = acc
            torch.save({
                "model_state": model.state_dict(),
                "dataset": dataset_name,
                "num_classes": num_classes,
                "accuracy": best_acc,
            }, save_path)

    print(f"\nSaved best model ({best_acc:.2f}%) to {os.path.abspath(save_path)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=8, help="Number of training epochs")
    parser.add_argument("--dataset", type=str, default="emnist", choices=["emnist", "mnist"])
    args = parser.parse_args()
    train(epochs=args.epochs, dataset_name=args.dataset)