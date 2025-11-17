# Vision Transformer (ViT) from Scratch

A simple, modular implementation of Vision Transformer (ViT) using PyTorch, trained on the MNIST dataset.

## Architecture

The implementation consists of the following modules:

- **PatchEmbedding**: Splits images into patches and embeds them
- **MultiHeadAttention**: Self-attention mechanism with multiple heads
- **MLP**: Multi-layer perceptron with GELU activation
- **TransformerBlock**: Complete transformer encoder block
- **VisionTransformer**: Full ViT model with classification head

## Project Structure

```
.
├── patch_embedding.py      # Patch embedding module
├── transformer_blocks.py    # Transformer components (attention, MLP, blocks)
├── vit_model.py            # Main ViT model
├── train.py                # Training script
├── requirements.txt        # Dependencies
└── README.md              # This file
```

## Installation

1. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

### Training

Train the model with default parameters:
```bash
python train.py
```

Train with custom parameters:
```bash
python train.py --epochs 20 --batch_size 128 --lr 0.0001 --embed_dim 256 --depth 6 --num_heads 8 --patch_size 7
```

### Parameters

- `--epochs`: Number of training epochs (default: 10)
- `--batch_size`: Batch size (default: 64)
- `--lr`: Learning rate (default: 0.001)
- `--embed_dim`: Embedding dimension (default: 128)
- `--depth`: Number of transformer blocks (default: 4)
- `--num_heads`: Number of attention heads (default: 8)
- `--patch_size`: Size of each patch (default: 7)

## Model Details

- **Input**: 28x28 grayscale MNIST images
- **Patches**: 7x7 patches (4 patches per image)
- **Class Token**: Learnable token for classification
- **Positional Embedding**: Learnable positional embeddings
- **Output**: 10 classes (digits 0-9)

## Example

The model will automatically download the MNIST dataset on first run. Training progress and validation accuracy will be displayed during training. The best model will be saved as `best_vit_model.pth`.

