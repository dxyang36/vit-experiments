#!/usr/bin/env python3
"""
CIFAR-10 ViT Attention Visualization.

Usage:
  python src/visualize_attention_cifar10.py
  python src/visualize_attention_cifar10.py --config src/configs/vit_learned_pe.json
"""
import argparse
import json
import os
import torch
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from torchvision import datasets, transforms
from model import VisionTransformer

CIFAR_MEAN = [0.4914, 0.4822, 0.4465]
CIFAR_STD = [0.2470, 0.2435, 0.2616]
CIFAR_CLASSES = ['airplane', 'auto', 'bird', 'cat', 'deer',
                 'dog', 'frog', 'horse', 'ship', 'truck']


def make_red_cmap():
    colors = [(0.0, 0.0, 0.0, 0.0), (1.0, 0.5, 0.5, 0.15),
              (1.0, 0.1, 0.1, 0.55), (0.5, 0.0, 0.0, 0.85)]
    positions = [0.0, 0.3, 0.6, 1.0]
    return LinearSegmentedColormap.from_list('red_gradient', list(zip(positions, colors)), N=256)


def get_config():
    parser = argparse.ArgumentParser(description='CIFAR-10 ViT attention viz')
    parser.add_argument('--config', type=str, default=None, help='JSON config')
    parser.add_argument('--model_path', type=str, default='./model/cifar10/ViT_model.pt')
    parser.add_argument('--samples', type=int, default=3, help='Number of test samples')
    parser.add_argument('--cols', nargs='+', default=['3:all'],
                        help='Layer:head specs, e.g. 0:all 2:1 3:all')
    parser.add_argument('--classes', type=int, nargs='*', default=None)
    parser.add_argument('--output', type=str, default=None)
    args = parser.parse_args()
    if args.config:
        with open(args.config) as f:
            cfg = json.load(f)
        model_path = f"./results/{cfg['dataset']}_{cfg['name']}/models/ViT_model.pt"
        return model_path, cfg, args
    return args.model_path, None, args


def parse_col_specs(specs):
    parsed = []
    for spec in specs:
        if ':' not in spec:
            parsed.append((int(spec), 'all'))
        else:
            l_str, h_str = spec.split(':', 1)
            parsed.append((int(l_str), 'all' if h_str.lower() == 'all' else int(h_str)))
    return parsed


model_path, cfg, args = get_config()

if cfg:
    N_CHANNELS = cfg.get('n_channels', 3)
    EMBED_DIM = cfg.get('embed_dim', 128)
    N_LAYERS = cfg.get('n_layers', 4)
    N_HEADS = cfg.get('n_attention_heads', 4)
    PATCH_SIZE = cfg.get('patch_size', 8)
    IMAGE_SIZE = cfg.get('image_size', 32)
    N_CLASSES = cfg.get('n_classes', 10)
    FORWARD_MUL = cfg.get('forward_mul', 2)
    DROPOUT = cfg.get('dropout', 0.1)
    data_path = cfg['data_path'] + '/' + cfg['dataset']
else:
    N_CHANNELS, EMBED_DIM, N_LAYERS = 3, 128, 4
    N_HEADS, PATCH_SIZE, IMAGE_SIZE = 4, 8, 32
    N_CLASSES, FORWARD_MUL, DROPOUT = 10, 2, 0.1
    data_path = './data/cifar10'

GRID_SIZE = IMAGE_SIZE // PATCH_SIZE

col_specs = parse_col_specs(args.cols)
n_cols = len(col_specs)
n_rows = args.samples

OUTPUT_DIR = './results/figures'
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Dataset
transform = transforms.Compose([
    transforms.Resize([IMAGE_SIZE, IMAGE_SIZE]),
    transforms.ToTensor(),
    transforms.Normalize(CIFAR_MEAN, CIFAR_STD),
])
dataset = datasets.CIFAR10(data_path, train=False, download=False, transform=transform)


def pick_samples(dataset, n, classes=None):
    images, labels = [], []
    if classes is not None:
        needed = list(classes)
        for idx in range(len(dataset)):
            img, lbl = dataset[idx]
            if lbl in needed:
                images.append(img)
                labels.append(lbl)
                needed.remove(lbl)
            if len(images) == n:
                break
    else:
        indices = torch.randperm(len(dataset))[:n].tolist()
        for idx in indices:
            img, lbl = dataset[idx]
            images.append(img)
            labels.append(lbl)
    return torch.stack(images), torch.tensor(labels)


def denormalize(tensor):
    img = tensor.numpy().transpose(1, 2, 0)
    for c in range(3):
        img[:, :, c] = img[:, :, c] * CIFAR_STD[c] + CIFAR_MEAN[c]
    return np.clip(img, 0, 1)


images, labels = pick_samples(dataset, n_rows, args.classes)

# Model
model = VisionTransformer(
    n_channels=N_CHANNELS, embed_dim=EMBED_DIM, n_layers=N_LAYERS,
    n_attention_heads=N_HEADS, forward_mul=FORWARD_MUL,
    image_size=IMAGE_SIZE, patch_size=PATCH_SIZE,
    n_classes=N_CLASSES, dropout=DROPOUT,
)
model.load_state_dict(torch.load(model_path, map_location='cpu'))
model.eval()


def patch_attention(model):
    maps, restore = {}, []
    for layer_idx, block in enumerate(model.encoder):
        orig = block.attention.forward
        restore.append((layer_idx, orig))

        def make_fn(l_idx):
            def fn(self, x):
                b, s, e = x.shape
                xq = self.queries(x).reshape(b, s, self.n_attention_heads, self.head_embed_dim)
                xq = xq.permute(0, 2, 1, 3)
                xk = self.keys(x).reshape(b, s, self.n_attention_heads, self.head_embed_dim)
                xk = xk.permute(0, 2, 1, 3)
                xv = self.values(x).reshape(b, s, self.n_attention_heads, self.head_embed_dim)
                xv = xv.permute(0, 2, 1, 3)
                xk_t = xk.permute(0, 1, 3, 2)
                score = torch.matmul(xq, xk_t) / float(self.head_embed_dim) ** 0.5
                attn = torch.softmax(score, dim=-1)
                maps[l_idx] = attn.detach().cpu()
                x = torch.matmul(attn, xv)
                x = x.permute(0, 2, 1, 3).reshape(b, s, e)
                x = self.out_projection(x)
                return x
            return fn

        block.attention.forward = make_fn(layer_idx).__get__(
            block.attention, type(block.attention))
    return maps, restore


def restore_attention(restore, model):
    for layer_idx, orig in restore:
        model.encoder[layer_idx].attention.forward = orig


attn_maps, restore_list = patch_attention(model)

with torch.no_grad():
    logits = model(images)
    preds = logits.max(1)[1].numpy()

restore_attention(restore_list, model)


def extract_heatmap(attn_tensor, img_idx, head_spec):
    if head_spec == 'all':
        cls_attn = attn_tensor[img_idx, :, 0, 1:].mean(dim=0)
    else:
        cls_attn = attn_tensor[img_idx, head_spec, 0, 1:]
    hm = cls_attn.reshape(GRID_SIZE, GRID_SIZE).numpy()
    h_min, h_max = hm.min(), hm.max()
    return (hm - h_min) / (h_max - h_min + 1e-8) if h_max > h_min else np.zeros_like(hm)


red_cmap = make_red_cmap()
fig, axes = plt.subplots(n_rows, n_cols + 1, figsize=(4 * (n_cols + 1), 4 * n_rows))
if n_rows == 1:
    axes = axes.reshape(1, -1)

for row in range(n_rows):
    img_display = denormalize(images[row])
    ax = axes[row, 0]
    ax.imshow(img_display)
    true_label = labels[row].item()
    pred_label = preds[row]
    color = 'green' if true_label == pred_label else 'red'
    ax.set_title(f'True: {CIFAR_CLASSES[true_label]}\nPred: {CIFAR_CLASSES[pred_label]}',
                 color=color, fontsize=10)
    ax.axis('off')

    for col, (layer, head) in enumerate(col_specs):
        ax = axes[row, col + 1]
        heatmap = extract_heatmap(attn_maps[layer], row, head)
        heatmap_up = np.kron(heatmap, np.ones((PATCH_SIZE, PATCH_SIZE)))
        ax.imshow(img_display)
        ax.imshow(heatmap_up, cmap=red_cmap, alpha=0.7)
        head_label = f'H{head}' if isinstance(head, int) else 'Avg'
        mark = '✓' if true_label == pred_label else '✗'
        ax.set_title(f'L{layer} {head_label} | {mark}', fontsize=10)
        ax.axis('off')

plt.suptitle('CIFAR-10 ViT Attention — CLS Token to Patches', fontsize=14, y=1.01)
plt.tight_layout()

output_path = args.output or os.path.join(OUTPUT_DIR, 'attention_cifar10.png')
plt.savefig(output_path, dpi=200, bbox_inches='tight')
plt.close()
print(f'Saved to {output_path}')
print(f'Labels: {labels.tolist()} ({", ".join(CIFAR_CLASSES[l] for l in labels)})')
print(f'Predictions: {preds.tolist()} ({", ".join(CIFAR_CLASSES[p] for p in preds)})')
