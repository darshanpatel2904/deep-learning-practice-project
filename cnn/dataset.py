# dataset.py (EDITED)
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from config import Config

cfg = Config()

def get_dataloaders():
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((cfg.mean,), (cfg.std,))
    ])

    train_ds = datasets.FashionMNIST(
        root=cfg.data_dir, train=True, download=True, transform=transform
    )
    test_ds = datasets.FashionMNIST(
        root=cfg.data_dir, train=False, download=True, transform=transform
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers
    )

    test_loader = DataLoader(
        test_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers
    )

    return train_loader, test_loader
