#!/usr/bin/env python3
"""Show random CIFAR-10 test samples with ViT predictions."""
import random
import json
import argparse
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from torchvision import datasets, transforms
from model import VisionTransformer
import torch
import numpy as np

DEVICE = 'cpu'

CIFAR_MEAN = [0.4914, 0.4822, 0.4465]
CIFAR_STD = [0.2470, 0.2435, 0.2616]
CLASSES = ['airplane', 'auto', 'bird', 'cat', 'deer',
           'dog', 'frog', 'horse', 'ship', 'truck']


def get_config():
    parser = argparse.ArgumentParser(description='CIFAR-10 ViT test predictions')
    parser.add_argument('--config', type=str, default=None,
                        help='Path to JSON config')
    parser.add_argument('--model_path', type=str, default='./model/cifar10/ViT_model.pt',
                        help='Fallback model path')
    args = parser.parse_args()
    if args.config:
        with open(args.config) as f:
            cfg = json.load(f)
        model_path = f"./results/{cfg['dataset']}_{cfg['name']}/models/ViT_model.pt"
        return model_path, cfg
    return args.model_path, None


def build_model(cfg):
    if cfg is None:
        return VisionTransformer(
            n_channels=3, embed_dim=128, n_layers=4, n_attention_heads=4,
            forward_mul=2, image_size=32, patch_size=8, n_classes=10, dropout=0.1,
        )
    return VisionTransformer(
        n_channels=cfg.get('n_channels', 3), embed_dim=cfg.get('embed_dim', 128),
        n_layers=cfg.get('n_layers', 4), n_attention_heads=cfg.get('n_attention_heads', 4),
        forward_mul=cfg.get('forward_mul', 2), image_size=cfg.get('image_size', 32),
        patch_size=cfg.get('patch_size', 8), n_classes=cfg.get('n_classes', 10),
        dropout=cfg.get('dropout', 0.1),
    )


model_path, cfg = get_config()

# Dataset
data_path = cfg['data_path'] + '/' + cfg['dataset'] if cfg else './data/cifar10'
image_size = cfg.get('image_size', 32) if cfg else 32
transform = transforms.Compose([
    transforms.Resize([image_size, image_size]),
    transforms.ToTensor(),
    transforms.Normalize(CIFAR_MEAN, CIFAR_STD),
])
dataset = datasets.CIFAR10(data_path, train=False, download=False, transform=transform)

model = build_model(cfg)
model.load_state_dict(torch.load(model_path, map_location=DEVICE))
model.eval()

random.seed(42)
indices = random.sample(range(len(dataset)), 5)
images, true_labels = [], []
for idx in indices:
    img, label = dataset[idx]
    images.append(img)
    true_labels.append(label)

batch = torch.stack(images)
with torch.no_grad():
    logits = model(batch)
    pred_labels = logits.max(1)[1].cpu()


def denormalize(tensor):
    img = tensor.numpy().transpose(1, 2, 0)
    for c in range(3):
        img[:, :, c] = img[:, :, c] * CIFAR_STD[c] + CIFAR_MEAN[c]
    return np.clip(img, 0, 1)


fig, axes = plt.subplots(1, 5, figsize=(16, 3.5))
for i, ax in enumerate(axes):
    img = denormalize(images[i])
    ax.imshow(img)
    color = 'green' if pred_labels[i] == true_labels[i] else 'red'
    ax.set_title(f'Pred: {CLASSES[pred_labels[i]]}\nTrue: {CLASSES[true_labels[i]]}',
                 color=color, fontsize=11)
    ax.axis('off')

fig.suptitle('CIFAR-10 ViT Predictions (green=correct, red=wrong)', fontsize=15, y=1.02)
plt.tight_layout()
plt.savefig('predictions_cifar10.png', dpi=200, bbox_inches='tight')
plt.close()

correct = sum(p == t for p, t in zip(pred_labels, true_labels))
print(f'Saved to predictions_cifar10.png')
print(f'Indices: {indices}')
print(f'Predictions: {[CLASSES[p] for p in pred_labels]}')
print(f'True labels: {[CLASSES[t] for t in true_labels]}')
print(f'Accuracy: {correct}/5')
