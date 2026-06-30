import math
import torch
import torch.nn as nn


class ConViTPatchEmbed(nn.Module):
    """Patch embedding with learned positional embeddings and a CLS token."""

    def __init__(self, n_channels, embed_dim, image_size, patch_size, dropout=0.1):
        super().__init__()
        self.proj = nn.Conv2d(n_channels, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.grid_size = image_size // patch_size
        self.n_patches = self.grid_size ** 2
        self.pos_embedding = nn.Parameter(torch.zeros(1, self.n_patches, embed_dim))
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.dropout = nn.Dropout(dropout)

        self.reset_parameters()

    def reset_parameters(self):
        nn.init.kaiming_normal_(self.proj.weight, mode='fan_out')
        if self.proj.bias is not None:
            nn.init.zeros_(self.proj.bias)
        nn.init.trunc_normal_(self.cls_token, mean=0.0, std=0.02)
        nn.init.trunc_normal_(self.pos_embedding, mean=0.0, std=0.02)

    def forward(self, x):
        batch_size = x.shape[0]
        x = self.proj(x)
        x = x.flatten(2).transpose(1, 2)
        x = x + self.pos_embedding
        cls = self.cls_token.expand(batch_size, -1, -1)
        x = torch.cat([cls, x], dim=1)
        return self.dropout(x)


class StandardSelfAttention(nn.Module):
    def __init__(self, embed_dim, n_attention_heads, dropout=0.1):
        super().__init__()
        self.embed_dim = embed_dim
        self.n_attention_heads = n_attention_heads
        self.head_dim = embed_dim // n_attention_heads
        self.scale = self.head_dim ** -0.5

        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        self.attn_dropout = nn.Dropout(dropout)

        self.reset_parameters()

    def reset_parameters(self):
        for layer in (self.q_proj, self.k_proj, self.v_proj, self.out_proj):
            nn.init.trunc_normal_(layer.weight, mean=0.0, std=0.02)
            if layer.bias is not None:
                nn.init.zeros_(layer.bias)

    def forward(self, x):
        batch_size, seq_len, _ = x.shape
        q = self.q_proj(x).view(batch_size, seq_len, self.n_attention_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(batch_size, seq_len, self.n_attention_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(batch_size, seq_len, self.n_attention_heads, self.head_dim).transpose(1, 2)

        attn = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        attn = torch.softmax(attn, dim=-1)
        attn = self.attn_dropout(attn)

        out = torch.matmul(attn, v).transpose(1, 2).reshape(batch_size, seq_len, self.embed_dim)
        return self.out_proj(out)


class GPSAAttention(nn.Module):
    """
    Minimal ConViT-style GPSA block.
    Blends content attention with a learned locality prior over patch tokens.
    """

    def __init__(self, embed_dim, n_attention_heads, image_size, patch_size,
                 dropout=0.1, locality_strength=1.5):
        super().__init__()
        self.embed_dim = embed_dim
        self.n_attention_heads = n_attention_heads
        self.head_dim = embed_dim // n_attention_heads
        self.scale = self.head_dim ** -0.5
        self.grid_size = image_size // patch_size
        self.seq_len = self.grid_size ** 2 + 1

        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        self.attn_dropout = nn.Dropout(dropout)

        self.locality_gate = nn.Parameter(torch.full((n_attention_heads,), 1.5))
        self.locality_temperature = nn.Parameter(torch.full((n_attention_heads,), locality_strength))
        self.register_buffer('locality_prior', self._build_locality_prior())

        self.reset_parameters()

    def _build_locality_prior(self):
        coords = []
        for y in range(self.grid_size):
            for x in range(self.grid_size):
                coords.append((x, y))
        coords = torch.tensor(coords, dtype=torch.float32)

        patch_dist = torch.cdist(coords, coords, p=2) ** 2
        patch_prior = -patch_dist

        seq_len = self.seq_len
        prior = torch.zeros(seq_len, seq_len, dtype=torch.float32)
        prior[1:, 1:] = patch_prior

        # Allow CLS token to interact globally but weakly bias it toward patches.
        prior[0, 1:] = -0.5
        prior[1:, 0] = -0.5
        return prior

    def reset_parameters(self):
        for layer in (self.q_proj, self.k_proj, self.v_proj, self.out_proj):
            nn.init.trunc_normal_(layer.weight, mean=0.0, std=0.02)
            if layer.bias is not None:
                nn.init.zeros_(layer.bias)

    def forward(self, x):
        batch_size, seq_len, _ = x.shape
        q = self.q_proj(x).view(batch_size, seq_len, self.n_attention_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(batch_size, seq_len, self.n_attention_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(batch_size, seq_len, self.n_attention_heads, self.head_dim).transpose(1, 2)

        content_logits = torch.matmul(q, k.transpose(-2, -1)) * self.scale

        prior = self.locality_prior[:seq_len, :seq_len].unsqueeze(0).unsqueeze(0)
        prior = prior * self.locality_temperature.view(1, self.n_attention_heads, 1, 1)

        gate = torch.sigmoid(self.locality_gate).view(1, self.n_attention_heads, 1, 1)
        attn_logits = (1.0 - gate) * content_logits + gate * prior
        attn = torch.softmax(attn_logits, dim=-1)
        attn = self.attn_dropout(attn)

        out = torch.matmul(attn, v).transpose(1, 2).reshape(batch_size, seq_len, self.embed_dim)
        return self.out_proj(out)


class ConViTBlock(nn.Module):
    def __init__(self, embed_dim, n_attention_heads, forward_mul, image_size, patch_size,
                 dropout=0.1, use_gpsa=True, locality_strength=1.5):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        if use_gpsa:
            self.attention = GPSAAttention(
                embed_dim,
                n_attention_heads,
                image_size=image_size,
                patch_size=patch_size,
                dropout=dropout,
                locality_strength=locality_strength,
            )
        else:
            self.attention = StandardSelfAttention(embed_dim, n_attention_heads, dropout=dropout)

        self.dropout1 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.fc1 = nn.Linear(embed_dim, embed_dim * forward_mul)
        self.activation = nn.GELU()
        self.fc2 = nn.Linear(embed_dim * forward_mul, embed_dim)
        self.dropout2 = nn.Dropout(dropout)

        nn.init.trunc_normal_(self.fc1.weight, mean=0.0, std=0.02)
        nn.init.trunc_normal_(self.fc2.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.fc1.bias)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, x):
        x = x + self.dropout1(self.attention(self.norm1(x)))
        x = x + self.dropout2(self.fc2(self.activation(self.fc1(self.norm2(x)))))
        return x


class ConViTClassifier(nn.Module):
    def __init__(self, embed_dim, n_classes):
        super().__init__()
        self.fc1 = nn.Linear(embed_dim, embed_dim)
        self.activation = nn.Tanh()
        self.fc2 = nn.Linear(embed_dim, n_classes)
        nn.init.trunc_normal_(self.fc1.weight, mean=0.0, std=0.02)
        nn.init.trunc_normal_(self.fc2.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.fc1.bias)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, x):
        cls = x[:, 0, :]
        return self.fc2(self.activation(self.fc1(cls)))


class ConViT(nn.Module):
    """Minimal ConViT for CIFAR-scale experiments."""

    def __init__(self, n_channels, embed_dim, n_layers, n_attention_heads, forward_mul,
                 image_size, patch_size, n_classes, dropout=0.1,
                 n_gpsa_layers=2, locality_strength=1.5):
        super().__init__()
        self.embedding = ConViTPatchEmbed(n_channels, embed_dim, image_size, patch_size, dropout=dropout)
        self.blocks = nn.ModuleList([
            ConViTBlock(
                embed_dim=embed_dim,
                n_attention_heads=n_attention_heads,
                forward_mul=forward_mul,
                image_size=image_size,
                patch_size=patch_size,
                dropout=dropout,
                use_gpsa=(layer_idx < n_gpsa_layers),
                locality_strength=locality_strength,
            )
            for layer_idx in range(n_layers)
        ])
        self.norm = nn.LayerNorm(embed_dim)
        self.classifier = ConViTClassifier(embed_dim, n_classes)

    def forward(self, x):
        x = self.embedding(x)
        for block in self.blocks:
            x = block(x)
        x = self.norm(x)
        return self.classifier(x)
