import torch
import random
import json
import argparse
import matplotlib.pyplot as plt
from torchvision import datasets, transforms
from model import VisionTransformer

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
LABEL_NAMES = [str(i) for i in range(10)]


def get_config():
    parser = argparse.ArgumentParser(description='ViT test predictions')
    parser.add_argument('--config', type=str, default=None,
                        help='Path to JSON config (reads model path & architecture)')
    parser.add_argument('--model_path', type=str, default='./model/mnist/ViT_model.pt',
                        help='Fallback model path when --config not given')
    args = parser.parse_args()

    if args.config:
        with open(args.config) as f:
            cfg = json.load(f)
        model_path = f"./results/{cfg['dataset']}_{cfg['name']}/models/ViT_model.pt"
        return model_path, cfg
    return args.model_path, None


def build_model(cfg):
    if cfg is None:
        # Fallback defaults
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


def get_dataset(cfg):
    if cfg is None:
        data_path, image_size = './data/mnist/', 28
        mean, std = [0.5], [0.5]
    else:
        data_path = cfg.get('data_path', './data') + '/' + cfg['dataset']
        image_size = cfg.get('image_size', 28)
        n_channels = cfg.get('n_channels', 1)
        mean = [0.5] * n_channels
        std = [0.5] * n_channels
    transform = transforms.Compose([
        transforms.Resize([image_size, image_size]),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    return datasets.MNIST(data_path + '/' if not data_path.endswith('/') else data_path,
                          train=False, download=False, transform=transform)


model_path, cfg = get_config()
test_dataset = get_dataset(cfg)

model = build_model(cfg)
model.load_state_dict(torch.load(model_path, map_location=DEVICE))
model.to(DEVICE)
model.eval()

# --- Randomly sample 5 images ---
indices = random.sample(range(len(test_dataset)), 5)
images, true_labels = [], []
for idx in indices:
    img, label = test_dataset[idx]
    images.append(img)
    true_labels.append(label)

# --- Predict ---
batch = torch.stack(images).to(DEVICE)
with torch.no_grad():
    logits = model(batch)
    pred_labels = logits.max(1)[1].cpu()

# --- Plot ---
fig, axes = plt.subplots(1, 5, figsize=(14, 3.5))
for i, ax in enumerate(axes):
    img = images[i].squeeze().numpy()
    img = (img * 0.5) + 0.5  # denormalize from mean=0.5, std=0.5
    ax.imshow(img, cmap='gray')
    color = 'green' if pred_labels[i] == true_labels[i] else 'red'
    ax.set_title(f'Pred: {pred_labels[i].item()}\nTrue: {true_labels[i]}', color=color, fontsize=13)
    ax.axis('off')

fig.suptitle('ViT Predictions on MNIST (green=correct, red=wrong)', fontsize=15, y=1.02)
plt.tight_layout()
plt.savefig('predictions_sample.png', dpi=200, bbox_inches='tight')
plt.close()
print(f'Saved to predictions_sample.png (indices: {indices})')
print(f'Predictions: {pred_labels.tolist()}')
print(f'True labels: {true_labels}')
print(f'Accuracy: {sum(p == t for p, t in zip(pred_labels, true_labels))}/5')
