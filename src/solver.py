import os
import json
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import optim
import matplotlib.pyplot as plt
from data_loader import get_loader, cutmix_batch
from sklearn.metrics import confusion_matrix, accuracy_score
from model import VisionTransformer, VisionTransformer_pytorch
from cnn_model import SimpleCNN
from convit_model import ConViT


class Solver(object):
    def __init__(self, args):
        self.args = args

        # Get data loaders
        self.train_loader, self.test_loader = get_loader(args)

        # Create object of the Vision Transformer

        if hasattr(args, 'model_type') and args.model_type == 'cnn':
            # CNN model
            self.model = SimpleCNN(n_channels=args.n_channels, n_classes=args.n_classes)
            print("Using CNN model")
        elif hasattr(args, 'model_type') and args.model_type == 'convit':
            n_gpsa_layers = getattr(args, 'n_gpsa_layers', min(2, args.n_layers))
            locality_strength = getattr(args, 'locality_strength', 1.5)
            self.model = ConViT(
                n_channels=self.args.n_channels,
                embed_dim=self.args.embed_dim,
                n_layers=self.args.n_layers,
                n_attention_heads=self.args.n_attention_heads,
                forward_mul=self.args.forward_mul,
                image_size=self.args.image_size,
                patch_size=self.args.patch_size,
                n_classes=self.args.n_classes,
                dropout=self.args.dropout,
                n_gpsa_layers=n_gpsa_layers,
                locality_strength=locality_strength,
            )
            print(f"Using ConViT (GPSA layers: {n_gpsa_layers}, locality: {locality_strength})")
        elif getattr(self.args, 'use_torch_transformer_layers', False):
            # Uses new Pytorch inbuilt transformer encoder layers
            pe = getattr(self.args, 'pos_enc_type', 'learned')
            if pe == 'learned' and getattr(self.args, 'use_rope', False):
                pe = 'rope'
            self.model = VisionTransformer_pytorch(n_channels=self.args.n_channels, embed_dim=self.args.embed_dim,
                                                   n_layers=self.args.n_layers,
                                                   n_attention_heads=self.args.n_attention_heads,
                                                   forward_mul=self.args.forward_mul, image_size=self.args.image_size,
                                                   patch_size=self.args.patch_size, n_classes=self.args.n_classes,
                                                   dropout=self.args.dropout, pos_enc_type=pe)
            print("Using ViT with PyTorch transformer layers")
        else:
            # model from Scratch
            pe = getattr(self.args, 'pos_enc_type', 'learned')
            # Backward compat: use_rope=True overrides
            if pe == 'learned' and getattr(self.args, 'use_rope', False):
                pe = 'rope'
            init_scheme = getattr(self.args, 'init_scheme', 'default')
            self.model = VisionTransformer(n_channels=self.args.n_channels, embed_dim=self.args.embed_dim,
                                           n_layers=self.args.n_layers, n_attention_heads=self.args.n_attention_heads,
                                           forward_mul=self.args.forward_mul, image_size=self.args.image_size,
                                           patch_size=self.args.patch_size, n_classes=self.args.n_classes,
                                           dropout=self.args.dropout, pos_enc_type=pe,
                                           init_scheme=init_scheme)
            print(f"Using ViT from scratch (PE: {pe}, init: {init_scheme})")

        # Push to GPU
        if self.args.is_cuda:
            self.model = self.model.cuda()

        # Display Vision Transformer
        print('--------Network--------')
        print(self.model)

        # Training parameters stats
        n_parameters = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        print(f"Number of trainable parameters in the model: {n_parameters:,}")

        # Calculate model size in MB
        model_size_mb = n_parameters * 4 / (1024 * 1024)
        print(f"Model size: {model_size_mb:.2f} MB")

        # Option to load pretrained model
        if getattr(self.args, 'load_model', False):
            print("Using pretrained model")
            self.model.load_state_dict(torch.load(os.path.join(self.args.model_path, 'ViT_model.pt')))

        # Training loss function
        self.loss_fn = nn.CrossEntropyLoss()

        # Arrays to record training progression
        self.train_losses = []
        self.test_losses = []
        self.train_accuracies = []
        self.test_accuracies = []

        # Create results directory for this experiment
        self.results_dir = os.path.join('./results', f"{args.dataset}_{args.name}")
        os.makedirs(self.results_dir, exist_ok=True)
        os.makedirs(os.path.join(self.results_dir, 'logs'), exist_ok=True)
        os.makedirs(os.path.join(self.results_dir, 'models'), exist_ok=True)
        os.makedirs(os.path.join(self.results_dir, 'figures'), exist_ok=True)

        # Knowledge distillation setup
        self.teacher = None
        self.distill_temp = getattr(args, 'distill_temp', 4.0)
        self.distill_alpha = getattr(args, 'distill_alpha', 0.5)
        teacher_name = getattr(args, 'teacher_name', None)
        if teacher_name:
            self._load_teacher(args, teacher_name)

    def _load_teacher(self, args, teacher_name):
        """Load teacher model from a previous experiment."""
        teacher_config_path = os.path.join('./results', f"{args.dataset}_{teacher_name}", 'logs', 'experiment_log.json')
        teacher_model_path = os.path.join('./results', f"{args.dataset}_{teacher_name}", 'models', 'ViT_model.pt')

        if not os.path.exists(teacher_config_path) or not os.path.exists(teacher_model_path):
            print(f"Warning: Teacher checkpoint not found at {teacher_model_path}, skipping distillation")
            return

        with open(teacher_config_path) as f:
            teacher_log = json.load(f)
        t_cfg = teacher_log['config']

        t_pe = t_cfg.get('pos_enc_type', 'learned')
        if t_pe == 'learned' and t_cfg.get('use_rope', False):
            t_pe = 'rope'

        teacher = VisionTransformer(
            n_channels=t_cfg['n_channels'], embed_dim=t_cfg['embed_dim'],
            n_layers=t_cfg['n_layers'], n_attention_heads=t_cfg['n_attention_heads'],
            forward_mul=t_cfg['forward_mul'], image_size=t_cfg['image_size'],
            patch_size=t_cfg['patch_size'], n_classes=t_cfg['n_classes'],
            dropout=t_cfg.get('dropout', 0.1), pos_enc_type=t_pe,
        )
        teacher.load_state_dict(torch.load(teacher_model_path, map_location='cpu'))
        if args.is_cuda:
            teacher = teacher.cuda()
        teacher.eval()
        for p in teacher.parameters():
            p.requires_grad = False

        self.teacher = teacher
        print(f"Loaded teacher from {teacher_model_path}")

    def test_dataset(self, loader):
        # Set Vision Transformer to evaluation mode
        self.model.eval()

        # Arrays to record all labels and logits
        all_labels = []
        all_logits = []

        # Testing loop
        for (x, y) in loader:
            if self.args.is_cuda:
                x = x.cuda()

            # Avoid capturing gradients in evaluation time for faster speed
            with torch.no_grad():
                logits = self.model(x)

            all_labels.append(y)
            all_logits.append(logits.cpu())

        # Convert all captured variables to torch
        all_labels = torch.cat(all_labels)
        all_logits = torch.cat(all_logits)
        all_pred = all_logits.max(1)[1]

        # Compute loss, accuracy and confusion matrix
        loss = self.loss_fn(all_logits, all_labels).item()
        acc = accuracy_score(y_true=all_labels, y_pred=all_pred)
        cm = confusion_matrix(y_true=all_labels, y_pred=all_pred, labels=range(self.args.n_classes))

        return acc, cm, loss

    def test(self, train=True):
        if train:
            # Test using train loader
            acc, cm, loss = self.test_dataset(self.train_loader)
            print(f"Train acc: {acc:.2%}\tTrain loss: {loss:.4f}\nTrain Confusion Matrix:")
            print(cm)

        # Test using test loader
        acc, cm, loss = self.test_dataset(self.test_loader)
        print(f"Test acc: {acc:.2%}\tTest loss: {loss:.4f}\nTest Confusion Matrix:")
        print(cm)

        # Plot confusion matrix
        try:
            self.plot_confusion_matrix(cm, title='Test Confusion Matrix')
        except Exception as e:
            print(f"Could not plot confusion matrix: {e}")

        return acc, loss

    def train(self):
        iters_per_epoch = len(self.train_loader)

        # Define optimizer for training the model
        optimizer = optim.AdamW(self.model.parameters(), lr=self.args.lr, weight_decay=1e-3)

        # scheduler for linear warmup of lr and then cosine decay to 1e-5
        linear_warmup = optim.lr_scheduler.LinearLR(optimizer, start_factor=1 / self.args.warmup_epochs, end_factor=1.0,
                                                    total_iters=self.args.warmup_epochs - 1, last_epoch=-1,
                                                    verbose=True)
        cos_decay = optim.lr_scheduler.CosineAnnealingLR(optimizer=optimizer,
                                                         T_max=self.args.epochs - self.args.warmup_epochs, eta_min=1e-5,
                                                         verbose=True)

        # Variable to capture best test accuracy
        best_acc = 0

        # Training loop
        for epoch in range(self.args.epochs):

            # Set model to training mode
            self.model.train()

            # Arrays to record epoch loss and accuracy
            train_epoch_loss = []
            train_epoch_accuracy = []

            # Loop on loader
            for i, (x, y) in enumerate(self.train_loader):

                # Push to GPU
                if self.args.is_cuda:
                    x, y = x.cuda(), y.cuda()

                # Optional CutMix augmentation
                cutmix_alpha = getattr(self.args, 'cutmix_alpha', 0.0)
                cutmix_applied = False
                if cutmix_alpha > 0 and np.random.random() < 0.5:
                    x, y_a, y_b, lam = cutmix_batch(x, y, cutmix_alpha)
                    cutmix_applied = True

                # Get output logits from the model
                logits = self.model(x)

                # Compute training loss
                if cutmix_applied:
                    loss = lam * self.loss_fn(logits, y_a) + (1 - lam) * self.loss_fn(logits, y_b)
                elif self.teacher is not None:
                    with torch.no_grad():
                        t_logits = self.teacher(x)
                    kl = F.kl_div(
                        F.log_softmax(logits / self.distill_temp, dim=1),
                        F.softmax(t_logits / self.distill_temp, dim=1),
                        reduction='batchmean',
                    ) * (self.distill_temp ** 2)
                    loss = self.distill_alpha * self.loss_fn(logits, y) + (1 - self.distill_alpha) * kl
                else:
                    loss = self.loss_fn(logits, y)

                # Updating the model
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                # Batch metrics
                batch_pred = logits.max(1)[1]
                batch_accuracy = (y == batch_pred).float().mean()
                train_epoch_loss += [loss.item()]
                train_epoch_accuracy += [batch_accuracy.item()]

                # Log training progress
                if i % 50 == 0 or i == (iters_per_epoch - 1):
                    print(
                        f'Ep: {epoch + 1}/{self.args.epochs}\tIt: {i + 1}/{iters_per_epoch}\tbatch_loss: {loss:.4f}\tbatch_accuracy: {batch_accuracy:.2%}')

            # Test the test set after every epoch
            test_acc, test_loss = self.test(train=((epoch + 1) % 25 == 0))

            # Capture best test accuracy
            best_acc = max(test_acc, best_acc)
            print(f"Best test acc: {best_acc:.2%}\n")

            # Save model
            torch.save(self.model.state_dict(), os.path.join(self.results_dir, 'models', "ViT_model.pt"))

            # Update learning rate using schedulers
            if epoch < self.args.warmup_epochs:
                linear_warmup.step()
            else:
                cos_decay.step()

            # Update training progression metric arrays
            self.train_losses += [sum(train_epoch_loss) / iters_per_epoch]
            self.test_losses += [test_loss]
            self.train_accuracies += [sum(train_epoch_accuracy) / iters_per_epoch]
            self.test_accuracies += [test_acc]

            # Save experiment log after each epoch
            self.save_experiment_log()

    def save_experiment_log(self):
        """Save experiment results to JSON file."""
        import json

        log_data = {
            'config': {k: v for k, v in vars(self.args).items()},
            'train_losses': self.train_losses,
            'test_losses': self.test_losses,
            'train_accuracies': self.train_accuracies,
            'test_accuracies': self.test_accuracies,
            'best_test_accuracy': max(self.test_accuracies) if self.test_accuracies else 0,
        }

        log_path = os.path.join(self.results_dir, 'logs', 'experiment_log.json')
        with open(log_path, 'w') as f:
            json.dump(log_data, f, indent=2, default=str)

    def plot_graphs(self):
        # Plot graph of loss values
        plt.figure(figsize=(10, 6))
        plt.plot(self.train_losses, color='b', label='Train')
        plt.plot(self.test_losses, color='r', label='Test')

        plt.ylabel('Loss', fontsize=18)
        plt.yticks(fontsize=16)
        plt.xlabel('Epoch', fontsize=18)
        plt.xticks(fontsize=16)
        plt.legend(fontsize=15, frameon=False)
        plt.grid(True, alpha=0.3)

        plt.savefig(os.path.join(self.results_dir, 'figures', 'graph_loss.png'), dpi=150, bbox_inches='tight')
        plt.close('all')

        # Plot graph of accuracies
        plt.figure(figsize=(10, 6))
        plt.plot(self.train_accuracies, color='b', label='Train')
        plt.plot(self.test_accuracies, color='r', label='Test')

        plt.ylabel('Accuracy', fontsize=18)
        plt.yticks(fontsize=16)
        plt.xlabel('Epoch', fontsize=18)
        plt.xticks(fontsize=16)
        plt.legend(fontsize=15, frameon=False)
        plt.grid(True, alpha=0.3)

        plt.savefig(os.path.join(self.results_dir, 'figures', 'graph_accuracy.png'), dpi=150, bbox_inches='tight')
        plt.close('all')

    def plot_confusion_matrix(self, cm, title='Confusion Matrix'):
        """Plot and save confusion matrix."""
        try:
            import seaborn as sns
        except ImportError:
            print("seaborn not installed. Install with: pip install seaborn")
            return

        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                    xticklabels=range(self.args.n_classes),
                    yticklabels=range(self.args.n_classes))
        plt.title(title, fontsize=16)
        plt.xlabel('Predicted Label', fontsize=14)
        plt.ylabel('True Label', fontsize=14)
        plt.tight_layout()
        plt.savefig(os.path.join(self.results_dir, 'figures', 'confusion_matrix.png'), dpi=150, bbox_inches='tight')
        plt.close('all')
