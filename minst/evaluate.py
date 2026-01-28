import torch
from config import Config
from model import MNISTModel
from dataset import get_dataloaders
from utils import load_checkpoint

def evaluate(checkpoint_path):
    cfg = Config()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    _, test_loader = get_dataloaders(cfg.batch_size)

    model = MNISTModel(
        cfg.input_size, cfg.hidden_dim, cfg.num_classes
    ).to(device)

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

    accuracy = 100.0 * correct / total
    print(f"Test Accuracy: {accuracy:.2f}%")

if __name__ == "__main__":
    evaluate("checkpoints/mnist_epoch_10.pt")
