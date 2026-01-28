import torch
from tqdm import tqdm
from config import Config
from model import MNISTModel
from dataset import get_dataloaders
from utils import set_seed, save_checkpoint

def train():
    cfg = Config()
    set_seed(cfg.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_loader, test_loader = get_dataloaders(cfg.batch_size)

    model = MNISTModel(
        cfg.input_size, cfg.hidden_dim, cfg.num_classes
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay
    )
    criterion = torch.nn.CrossEntropyLoss()

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        running_loss = 0.0

        loop = tqdm(train_loader, desc=f"Epoch {epoch}")
        for images, labels in loop:
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            loop.set_postfix(loss=loss.item())

        avg_loss = running_loss / len(train_loader)
        print(f"Epoch {epoch} | Train Loss: {avg_loss:.4f}")

        save_checkpoint(
            model, optimizer, epoch,
            f"{cfg.checkpoint_dir}/mnist_epoch_{epoch}.pt"
        )

if __name__ == "__main__":
    train()
