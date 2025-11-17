"""
Simple example to test the ViT model on a single image.
"""
import torch
from torchvision import datasets, transforms
from vit_model import VisionTransformer

# Load a sample image from MNIST
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
])

# Download and load a single image
test_dataset = datasets.MNIST(root='./data', train=False, download=True, transform=transform)
sample_image, sample_label = test_dataset[0]

# Create model
model = VisionTransformer(
    img_size=28,
    patch_size=7,
    in_channels=1,
    num_classes=10,
    embed_dim=128,
    depth=4,
    num_heads=8
)

# Set to evaluation mode
model.eval()

# Add batch dimension and make prediction
with torch.no_grad():
    image_batch = sample_image.unsqueeze(0)  # (1, 1, 28, 28)
    output = model(image_batch)
    predicted = output.argmax(dim=1).item()
    probabilities = torch.softmax(output, dim=1)

print(f'True label: {sample_label}')
print(f'Predicted label: {predicted}')
print(f'Confidence: {probabilities[0][predicted].item():.4f}')
print(f'\nAll class probabilities:')
for i, prob in enumerate(probabilities[0]):
    print(f'  Class {i}: {prob.item():.4f}')

