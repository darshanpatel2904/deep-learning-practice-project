from dataclasses import dataclass

@dataclass
class Config:
    # Data
    data_dir: str = "./data"
    mean: float = 0.2860
    std: float = 0.3530

    # Training
    batch_size: int = 64
    epochs: int = 10
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4

    # System
    seed: int = 42
    device: str = "cuda"
    checkpoint_dir: str = "checkpoints"
    num_workers = 1
