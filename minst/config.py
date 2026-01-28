from dataclasses import dataclass

@dataclass
class Config:
    # Training
    batch_size: int = 64
    epochs: int = 10
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4

    # Model
    input_size: int = 28 * 28
    num_classes: int = 10
    hidden_dim: int = 256

    # System
    seed: int = 42
    device: str = "cuda"
    checkpoint_dir: str = "checkpoints"
