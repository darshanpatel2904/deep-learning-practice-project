# MNIST Training Project

A simple PyTorch implementation for training a neural network on the MNIST dataset.

## Setup

1. Install dependencies:

```bash
pip install -r requirements.txt
```

## Usage

### Training

To train the model:

```bash
python train.py
```

This will:

- Train for 10 epochs (configurable in [`config.py`](config.py))
- Save checkpoints to `checkpoints/` directory
- Display training progress with loss values

### Evaluation

To evaluate a trained model:

```bash
python evaluate.py
```

This will load the checkpoint from `checkpoints/mnist_epoch_10.pt` and display the test accuracy.

## Configuration

Modify [`config.py`](config.py) to adjust:

- Batch size, learning rate, epochs
- Model architecture (hidden dimensions, dropout)
- Paths and device settings

## Project Structure

- [`train.py`](train.py) - Training script
- [`evaluate.py`](evaluate.py) - Evaluation script
- [`model.py`](model.py) - Neural network architecture
- [`config.py`](config.py) - Configuration parameters
- [`utils.py`](utils.py) - Utility functions for checkpointing and seeding
- [`dataset.py`](dataset.py) - Data loading
