import torch
from model import FashionCNN
from dataset import get_dataloaders
from utils import load_checkpoint
import multiprocessing as mp

def main(checkpoint_path):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    _, test_loader = get_dataloaders()

    model = FashionCNN().to(device)
    load_checkpoint(checkpoint_path, model)
    model.eval()

    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            preds = outputs.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

    print(f"Test Accuracy: {100 * correct / total:.2f}%")

if __name__ == "__main__":
    mp.freeze_support()
    main("checkpoints/cnn_epoch_10.pt")
