import torch
import json
import argparse
import random
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from torchvision import datasets, transforms
from model import VisionTransformer

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
OUTPUT_DIR = './results'


def get_config():
    parser = argparse.ArgumentParser(description='ViT attention visualization')
    parser.add_argument('--config', type=str, default=None,
                        help='Path to JSON config')
    parser.add_argument('--model_path', type=str, default='./model/mnist/ViT_model.pt',
                        help='Fallback model path')
    parser.add_argument('--output', type=str, default=f'{OUTPUT_DIR}/attention_map.png',
                        help='Output image path')
    args = parser.parse_args()
    if args.config:
        with open(args.config) as f:
            cfg = json.load(f)
        model_path = f"./results/{cfg['dataset']}_{cfg['name']}/models/ViT_model.pt"
        return model_path, cfg, args
    return args.model_path, None, args


model_path, cfg, args = get_config()

# Architecture parameters
if cfg:
    N_CHANNELS = cfg.get('n_channels', 1)
    EMBED_DIM = cfg.get('embed_dim', 64)
    N_LAYERS = cfg.get('n_layers', 6)
    N_HEADS = cfg.get('n_attention_heads', 4)
    PATCH_SIZE = cfg.get('patch_size', 4)
    IMAGE_SIZE = cfg.get('image_size', 28)
    N_CLASSES = cfg.get('n_classes', 10)
    FORWARD_MUL = cfg.get('forward_mul', 2)
    DROPOUT = cfg.get('dropout', 0.1)
    data_path = cfg['data_path'] + '/' + cfg['dataset']
    mean_std = [0.5] * N_CHANNELS
else:
    N_CHANNELS, EMBED_DIM, N_LAYERS = 1, 64, 6
    N_HEADS, PATCH_SIZE, IMAGE_SIZE = 4, 4, 28
    N_CLASSES, FORWARD_MUL, DROPOUT = 10, 2, 0.1
    data_path = './data/mnist/'
    mean_std = [0.5]

HEAD_EMBED_DIM = EMBED_DIM // N_HEADS
N_PATCHES = (IMAGE_SIZE // PATCH_SIZE) ** 2
GRID_SIZE = IMAGE_SIZE // PATCH_SIZE
SEQ_LEN = N_PATCHES + 1

# --- Load test set ---
test_transform = transforms.Compose([
    transforms.Resize([IMAGE_SIZE, IMAGE_SIZE]),
    transforms.ToTensor(),
    transforms.Normalize(mean_std, mean_std),
])
test_dataset = datasets.MNIST(data_path if data_path.endswith('/') else data_path + '/',
                              train=False, download=False, transform=test_transform)

# --- Load model ---
model = VisionTransformer(
    n_channels=N_CHANNELS, embed_dim=EMBED_DIM, n_layers=N_LAYERS,
    n_attention_heads=N_HEADS, forward_mul=FORWARD_MUL,
    image_size=IMAGE_SIZE, patch_size=PATCH_SIZE,
    n_classes=N_CLASSES, dropout=DROPOUT,
)
model.load_state_dict(torch.load(model_path, map_location=DEVICE))
model.to(DEVICE)
model.eval()

# --- Monkey-patch SelfAttention to capture attention ---
attention_maps = {}
restore_list = []

for layer_idx, block in enumerate(model.encoder):
    orig_fn = block.attention.forward
    restore_list.append((layer_idx, orig_fn))

    def make_patched(l_idx):
        def patched_forward(self, x):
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
            attention_maps[l_idx] = attn.detach().cpu()
            x = torch.matmul(attn, xv)
            x = x.permute(0, 2, 1, 3).reshape(b, s, e)
            x = self.out_projection(x)
            return x
        return patched_forward

    block.attention.forward = make_patched(layer_idx).__get__(
        block.attention, type(block.attention)
    )

# --- Pick 3 specific digits ---
target_digits = [7, 4, 0]
selected = []
for idx in range(len(test_dataset)):
    _, label = test_dataset[idx]
    if label in target_digits and label not in [s[1] for s in selected]:
        selected.append((idx, label))
    if len(selected) == 3:
        break

images, labels = [], []
for idx, label in selected:
    img, lbl = test_dataset[idx]
    images.append(img)
    labels.append(lbl)

# --- Forward pass ---
batch = torch.stack(images).to(DEVICE)
with torch.no_grad():
    logits = model(batch)
    preds = logits.max(1)[1].cpu().numpy()

# --- Restore original forwards ---
for layer_idx, orig_fn in restore_list:
    model.encoder[layer_idx].attention.forward = orig_fn

# --- Visualize: last-layer CLS attention to patches ---
last_layer_attn = attention_maps[N_LAYERS - 1]

# Create a custom red-hot colormap for attention overlay
colors = [(0, 0, 0, 0), (1, 0, 0, 0.7)]
red_cmap = LinearSegmentedColormap.from_list('red_hot', colors, N=256)

fig, axes = plt.subplots(3, 3, figsize=(10, 10))

for img_idx in range(3):
    img = images[img_idx].squeeze().numpy()
    img_denorm = (img * 0.5) + 0.5

    ax = axes[img_idx, 0]
    ax.imshow(img_denorm, cmap='gray')
    ax.set_title(f'True: {labels[img_idx]}  Pred: {preds[img_idx]}', fontsize=11)
    ax.axis('off')

    ax = axes[img_idx, 1]
    cls_attn = last_layer_attn[img_idx, :, 0, 1:].mean(dim=0)
    attn_map = cls_attn.reshape(GRID_SIZE, GRID_SIZE).numpy()
    attn_resized = np.kron(attn_map, np.ones((PATCH_SIZE, PATCH_SIZE)))
    attn_norm = (attn_resized - attn_resized.min()) / (attn_resized.max() - attn_resized.min() + 1e-8)
    ax.imshow(img_denorm, cmap='gray')
    ax.imshow(attn_norm, cmap='hot', alpha=0.55)
    ax.set_title(f'Layer {N_LAYERS} CLS Attention', fontsize=11)
    ax.axis('off')

    ax = axes[img_idx, 2]
    head_grid = np.zeros((GRID_SIZE * 2, GRID_SIZE * 2))
    for h in range(N_HEADS):
        h_attn = last_layer_attn[img_idx, h, 0, 1:].reshape(GRID_SIZE, GRID_SIZE).numpy()
        row, col = h // 2, h % 2
        head_grid[row*GRID_SIZE:(row+1)*GRID_SIZE, col*GRID_SIZE:(col+1)*GRID_SIZE] = h_attn
    ax.imshow(head_grid, cmap='hot', aspect='equal')
    for r in range(1, 2):
        ax.axhline(r * GRID_SIZE - 0.5, color='white', linewidth=1)
    for c in range(1, 2):
        ax.axvline(c * GRID_SIZE - 0.5, color='white', linewidth=1)
    ax.set_title('4 Heads (H0 H1 / H2 H3)', fontsize=11)
    ax.axis('off')

fig.suptitle('ViT Attention Visualization — Last Encoder Layer', fontsize=14, y=1.01)
plt.tight_layout()

import os
os.makedirs(OUTPUT_DIR, exist_ok=True)
plt.savefig(args.output, dpi=200, bbox_inches='tight')
plt.close()
print(f'Saved to {args.output}')
print(f'Images: labels={labels}, predictions={preds.tolist()}')
