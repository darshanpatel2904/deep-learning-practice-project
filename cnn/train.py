# train.py (EDITED)
import torch
import torch.nn as nn
from tqdm import tqdm
from config import Config
from utils import set_seed, save_checkpoint
from dataset import get_dataloaders
from model import FashionCNN
import multiprocessing as mp

def main():
    cfg = Config()
    set_seed(cfg.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_loader, _ = get_dataloaders()

    model = FashionCNN().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate)

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        total_loss = 0.0

        for images, labels in tqdm(train_loader, desc=f"Epoch {epoch}"):
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        print(f"Epoch {epoch} | Loss: {total_loss / len(train_loader):.4f}")
        
        save_checkpoint(
            model, optimizer, epoch,
            f"{cfg.checkpoint_dir}/cnn_epoch_{epoch}.pt"
        )


if __name__ == "__main__":
    mp.freeze_support()
    main()
