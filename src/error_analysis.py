import torch
import random
import json
import argparse
import numpy as np
import matplotlib.pyplot as plt
from torchvision import datasets, transforms
from model import VisionTransformer

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
random.seed(42)


def get_config():
    parser = argparse.ArgumentParser(description='ViT error analysis')
    parser.add_argument('--config', type=str, default=None,
                        help='Path to JSON config')
    parser.add_argument('--model_path', type=str, default='./model/mnist/ViT_model.pt',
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
            n_channels=1, embed_dim=64, n_layers=6, n_attention_heads=4,
            forward_mul=2, image_size=28, patch_size=4, n_classes=10, dropout=0.1,
        )
    return VisionTransformer(
        n_channels=cfg.get('n_channels', 1), embed_dim=cfg.get('embed_dim', 64),
        n_layers=cfg.get('n_layers', 6), n_attention_heads=cfg.get('n_attention_heads', 4),
        forward_mul=cfg.get('forward_mul', 2), image_size=cfg.get('image_size', 28),
        patch_size=cfg.get('patch_size', 4), n_classes=cfg.get('n_classes', 10),
        dropout=cfg.get('dropout', 0.1),
    )


model_path, cfg = get_config()

# Dataset
if cfg:
    data_path = cfg['data_path'] + '/' + cfg['dataset']
    image_size = cfg.get('image_size', 28)
    mean_std = [0.5] * cfg.get('n_channels', 1)
else:
    data_path, image_size = './data/mnist/', 28
    mean_std = [0.5]

test_transform = transforms.Compose([
    transforms.Resize([image_size, image_size]),
    transforms.ToTensor(),
    transforms.Normalize(mean_std, mean_std),
])
test_dataset = datasets.MNIST(data_path if data_path.endswith('/') else data_path + '/',
                              train=False, download=False, transform=test_transform)
test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=512, shuffle=False, num_workers=0)

model = build_model(cfg)
model.load_state_dict(torch.load(model_path, map_location=DEVICE))
model.to(DEVICE)
model.eval()

# Full test inference
all_labels, all_preds = [], []
all_images = []
with torch.no_grad():
    for x, y in test_loader:
        logits = model(x.to(DEVICE))
        preds = logits.max(1)[1].cpu()
        all_labels.append(y)
        all_preds.append(preds)
        all_images.append(x)

all_labels = torch.cat(all_labels).numpy()
all_preds = torch.cat(all_preds).numpy()
all_images = torch.cat(all_images)

# Find all errors
error_mask = all_labels != all_preds
error_indices = np.where(error_mask)[0]
total_errors = len(error_indices)

# 4->9 and 9->4
four_to_nine = np.where((all_labels == 4) & (all_preds == 9))[0]
nine_to_four = np.where((all_labels == 9) & (all_preds == 4))[0]
four_nine_errors = len(four_to_nine) + len(nine_to_four)

print(f'MNIST test set size: {len(all_labels)}')
print(f'Total errors: {total_errors}')
print(f'Test accuracy: {1 - total_errors/len(all_labels):.2%}')
print(f'  4 -> 9: {len(four_to_nine)} samples')
print(f'  9 -> 4: {len(nine_to_four)} samples')
print(f'  4<->9 total: {four_nine_errors}, {four_nine_errors/total_errors:.1%} of all errors')

# Show up to 16 errors
n_show = min(16, total_errors)
selected = random.sample(list(error_indices), n_show)

fig, axes = plt.subplots(4, 4, figsize=(10, 11))
for i, ax in enumerate(axes.flat):
    if i < n_show:
        idx = selected[i]
        img = all_images[idx].squeeze().numpy()
        img = (img * 0.5) + 0.5
        true_lbl = all_labels[idx]
        pred_lbl = all_preds[idx]
        ax.imshow(img, cmap='gray')
        color = '#c0392b' if (true_lbl == 4 and pred_lbl == 9) or (true_lbl == 9 and pred_lbl == 4) else '#2c3e50'
        ax.set_title(f'True: {true_lbl} -> Pred: {pred_lbl}', fontsize=11, color=color, fontweight='bold')
    else:
        ax.axis('off')
    ax.axis('off')

fig.suptitle(f'ViT Error Analysis (Total Errors: {total_errors}, 4<->9: {four_nine_errors})', fontsize=15, y=1.01)
plt.tight_layout()
plt.savefig('./results/error_analysis.png', dpi=200, bbox_inches='tight')
plt.close()
print('Saved: ./results/error_analysis.png')
