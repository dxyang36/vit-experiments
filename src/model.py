import math
import torch
import torch.nn as nn


def _make_headwise_identity(embed_dim, n_heads, neighbor_mix=0.0):
    """Build a block-diagonal matrix with one identity block per attention head."""
    head_dim = embed_dim // n_heads
    weight = torch.zeros(embed_dim, embed_dim)

    for head_idx in range(n_heads):
        start = head_idx * head_dim
        end = start + head_dim

        for idx in range(start, end):
            weight[idx, idx] = 1.0
            if neighbor_mix > 0:
                if idx - 1 >= start:
                    weight[idx, idx - 1] = neighbor_mix
                if idx + 1 < end:
                    weight[idx, idx + 1] = neighbor_mix

    row_sum = weight.abs().sum(dim=1, keepdim=True).clamp_min(1.0)
    return weight / row_sum


def _init_linear_bias_zero(linear):
    if linear.bias is not None:
        nn.init.zeros_(linear.bias)


def _init_structured_attention(q_proj, k_proj, v_proj, out_proj, embed_dim, n_heads,
                               init_scheme='default', noise_std=1e-3):
    """
    Minimal structured initialization for attention projections.
    - default : standard truncated normal init
    - impulse : head-wise identity prior
    - mimetic : head-wise identity prior with local smoothing
    """
    if init_scheme == 'default':
        nn.init.trunc_normal_(q_proj.weight, mean=0.0, std=0.02)
        nn.init.trunc_normal_(k_proj.weight, mean=0.0, std=0.02)
        nn.init.trunc_normal_(v_proj.weight, mean=0.0, std=0.02)
        nn.init.trunc_normal_(out_proj.weight, mean=0.0, std=0.02)
        _init_linear_bias_zero(q_proj)
        _init_linear_bias_zero(k_proj)
        _init_linear_bias_zero(v_proj)
        _init_linear_bias_zero(out_proj)
        return

    if init_scheme == 'impulse':
        base = _make_headwise_identity(embed_dim, n_heads, neighbor_mix=0.0)
    elif init_scheme == 'mimetic':
        base = _make_headwise_identity(embed_dim, n_heads, neighbor_mix=0.15)
    else:
        raise ValueError(f"Unknown init_scheme: {init_scheme}")

    with torch.no_grad():
        q_proj.weight.copy_(base + noise_std * torch.randn_like(base))
        k_proj.weight.copy_(base + noise_std * torch.randn_like(base))
        nn.init.trunc_normal_(v_proj.weight, mean=0.0, std=0.02)
        out_eye = torch.eye(embed_dim, dtype=out_proj.weight.dtype, device=out_proj.weight.device)
        out_proj.weight.copy_(out_eye + noise_std * torch.randn_like(out_proj.weight))
        _init_linear_bias_zero(q_proj)
        _init_linear_bias_zero(k_proj)
        _init_linear_bias_zero(v_proj)
        _init_linear_bias_zero(out_proj)


def _init_pos_embedding_smooth(pos_embedding, image_size, patch_size):
    """Initialize learned positional embeddings with a smooth 2D coordinate prior."""
    with torch.no_grad():
        _, n_patches, embed_dim = pos_embedding.shape
        side = image_size // patch_size
        if side * side != n_patches:
            raise ValueError("Patch grid is not square; smooth positional init expects a square grid.")

        ys, xs = torch.meshgrid(
            torch.linspace(-1.0, 1.0, side),
            torch.linspace(-1.0, 1.0, side),
            indexing='ij',
        )
        coords = torch.stack([xs.reshape(-1), ys.reshape(-1)], dim=1)

        pos_init = torch.zeros(n_patches, embed_dim)
        for dim_idx in range(embed_dim):
            mode = dim_idx % 4
            if mode == 0:
                pos_init[:, dim_idx] = coords[:, 0]
            elif mode == 1:
                pos_init[:, dim_idx] = coords[:, 1]
            elif mode == 2:
                pos_init[:, dim_idx] = coords[:, 0] * coords[:, 1]
            else:
                pos_init[:, dim_idx] = coords[:, 0] ** 2 + coords[:, 1] ** 2

        pos_init = pos_init / pos_init.abs().max().clamp_min(1e-6)
        pos_embedding.copy_(0.02 * pos_init.unsqueeze(0))


def apply_rotary_pos_emb(q, k, freqs):
    """
    Apply Rotary Position Embedding to queries and keys.

    Args:
        q: queries tensor of shape (B, H, S, HE)
        k: keys tensor of shape (B, H, S, HE)
        freqs: precomputed frequency tensor of shape (S, HE/2)

    Returns:
        q_rot, k_rot: rotated queries and keys
    """

    def rotate_half(x):
        x1, x2 = x.chunk(2, dim=-1)
        return torch.cat((-x2, x1), dim=-1)

    cos = freqs.cos().unsqueeze(0).unsqueeze(0).repeat_interleave(2, dim=-1)
    sin = freqs.sin().unsqueeze(0).unsqueeze(0).repeat_interleave(2, dim=-1)

    q_rot = (q * cos) + (rotate_half(q) * sin)
    k_rot = (k * cos) + (rotate_half(k) * sin)

    return q_rot, k_rot


def precompute_freqs_cis(dim, end, theta=10000.0):
    """
    Precompute frequency tensor for rotary position embedding.

    Args:
        dim: embedding dimension per head
        end: maximum sequence length
        theta: base value for frequency computation

    Returns:
        freqs: frequency tensor of shape (end, dim/2)
    """
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2)[: (dim // 2)].float() / dim))
    t = torch.arange(end, device=freqs.device)
    freqs = torch.outer(t, freqs)
    return freqs


# B --> Batch Size
# C --> Number of Input Channels
# IH --> Image Height
# IW --> Image Width
# P --> Patch Size
# E --> Embedding Dimension
# N --> Number of Patches = IH/P * IW/P
# S --> Sequence Length   = IH/P * IW/P + 1 or N + 1 (extra 1 is of Classification Token)
# Q --> Query Sequence length (equal to S for self-attention)
# K --> Key Sequence length   (equal to S for self-attention)
# V --> Value Sequence length (equal to S for self-attention)
# H --> Number of heads
# HE --> Head Embedding Dimension = E/H
# CL --> Number of Classes

class EmbedLayer(nn.Module):
    """
    Class for Embedding an Image.
    It breaks image into patches and embeds patches using a Conv2D Operation (Works same as the Linear layer).
    Next, a learnable positional embedding vector is added to all the patch embeddings to provide spatial position.
    Finally, a classification token is added which is used to classify the image.

    Parameters:
        n_channels (int) : Number of channels of the input image
        embed_dim  (int) : Embedding dimension
        image_size (int) : Image size
        patch_size (int) : Patch size
        dropout  (float) : dropout value

    Input:
        x (tensor): Image Tensor of shape B, C, IW, IH

    Returns:
        Tensor: Embedding of the image of shape B, S, E
    """

    def __init__(self, n_channels, embed_dim, image_size, patch_size, dropout=0.0, pos_enc_type='learned',
                 init_scheme='default'):
        super().__init__()
        self.conv1 = nn.Conv2d(n_channels, embed_dim, kernel_size=patch_size, stride=patch_size)

        n_patches = (image_size // patch_size) ** 2
        self.pos_enc_type = pos_enc_type
        self.init_scheme = init_scheme
        self.image_size = image_size
        self.patch_size = patch_size

        if pos_enc_type == 'learned':
            self.pos_embedding = nn.Parameter(torch.zeros(1, n_patches, embed_dim), requires_grad=True)
        elif pos_enc_type == 'sinusoidal':
            self.register_buffer('pos_embedding', self._make_sinusoidal(n_patches, embed_dim))
        # else 'rope': no positional embedding (handled in SelfAttention)

        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim), requires_grad=True)
        self.dropout = nn.Dropout(dropout)

    @staticmethod
    def _make_sinusoidal(seq_len, embed_dim):
        pe = torch.zeros(seq_len, embed_dim)
        position = torch.arange(seq_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, embed_dim, 2, dtype=torch.float) *
                             -(math.log(10000.0) / embed_dim))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        return pe.unsqueeze(0)  # (1, seq_len, embed_dim)

    def forward(self, x):
        B = x.shape[0]
        x = self.conv1(x)
        x = x.reshape([B, x.shape[1], -1])
        x = x.permute(0, 2, 1)
        if self.pos_enc_type != 'rope':
            x = x + self.pos_embedding
        x = torch.cat((torch.repeat_interleave(self.cls_token, B, 0), x), dim=1)
        x = self.dropout(x)
        return x


class SelfAttention(nn.Module):
    """
    Class for computing self attention Self-Attention

    Parameters:
        embed_dim (int)        : Embedding dimension
        n_attention_heads (int): Number of attention heads to use for performing MultiHeadAttention
        use_rope (bool)        : Whether to use Rotary Position Embedding

    Input:
        x (tensor): Tensor of shape B, S, E

    Returns:
        Tensor: Output after Self-Attention Module of shape B, S, E
    """

    def __init__(self, embed_dim, n_attention_heads, use_rope=False, init_scheme='default'):
        super().__init__()
        self.embed_dim = embed_dim
        self.n_attention_heads = n_attention_heads
        self.head_embed_dim = embed_dim // n_attention_heads
        self.use_rope = use_rope
        self.init_scheme = init_scheme

        self.queries = nn.Linear(self.embed_dim, self.head_embed_dim * self.n_attention_heads)
        self.keys = nn.Linear(self.embed_dim, self.head_embed_dim * self.n_attention_heads)
        self.values = nn.Linear(self.embed_dim, self.head_embed_dim * self.n_attention_heads)
        self.out_projection = nn.Linear(self.head_embed_dim * self.n_attention_heads, self.embed_dim)

        if self.init_scheme != 'default':
            self.queries.skip_default_init = True
            self.keys.skip_default_init = True
            self.values.skip_default_init = True
            self.out_projection.skip_default_init = True

        if self.use_rope:
            self.register_buffer('freqs', precompute_freqs_cis(self.head_embed_dim, 512))

        self._reset_parameters()

    def _reset_parameters(self):
        _init_structured_attention(
            self.queries,
            self.keys,
            self.values,
            self.out_projection,
            embed_dim=self.embed_dim,
            n_heads=self.n_attention_heads,
            init_scheme=self.init_scheme,
        )

    def forward(self, x):
        b, s, e = x.shape

        xq = self.queries(x).reshape(b, s, self.n_attention_heads, self.head_embed_dim)
        xq = xq.permute(0, 2, 1, 3)
        xk = self.keys(x).reshape(b, s, self.n_attention_heads, self.head_embed_dim)
        xk = xk.permute(0, 2, 1, 3)
        xv = self.values(x).reshape(b, s, self.n_attention_heads, self.head_embed_dim)
        xv = xv.permute(0, 2, 1, 3)

        if self.use_rope:
            freqs = self.freqs[:s, :]
            xq, xk = apply_rotary_pos_emb(xq, xk, freqs)

        xk = xk.permute(0, 1, 3, 2)
        x_attention = torch.matmul(xq, xk)

        x_attention /= float(self.head_embed_dim) ** 0.5

        x_attention = torch.softmax(x_attention, dim=-1)

        x = torch.matmul(x_attention, xv)

        x = x.permute(0, 2, 1, 3)
        x = x.reshape(b, s, e)

        x = self.out_projection(x)
        return x


class Encoder(nn.Module):
    """
    Class for creating an encoder layer

    Parameters:
        embed_dim (int)         : Embedding dimension
        n_attention_heads (int) : Number of attention heads to use for performing MultiHeadAttention
        forward_mul (float)     : Used to calculate dimension of the hidden fc layer = embed_dim * forward_mul
        dropout (float)         : Dropout parameter
        use_rope (bool)         : Whether to use Rotary Position Embedding

    Input:
        x (tensor): Tensor of shape B, S, E

    Returns:
        Tensor: Output of the encoder block of shape B, S, E
    """

    def __init__(self, embed_dim, n_attention_heads, forward_mul, dropout=0.0, use_rope=False,
                 init_scheme='default'):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attention = SelfAttention(embed_dim, n_attention_heads, use_rope=use_rope, init_scheme=init_scheme)
        self.dropout1 = nn.Dropout(dropout)

        self.norm2 = nn.LayerNorm(embed_dim)
        self.fc1 = nn.Linear(embed_dim, embed_dim * forward_mul)
        self.activation = nn.GELU()
        self.fc2 = nn.Linear(embed_dim * forward_mul, embed_dim)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, x):
        x = x + self.dropout1(self.attention(self.norm1(x)))
        x = x + self.dropout2(self.fc2(self.activation(self.fc1(self.norm2(x)))))
        return x


class Classifier(nn.Module):
    """
    Classification module of the Vision Transformer. Uses the embedding of the classification token to generate logits.

    Parameters:
        embed_dim (int) : Embedding dimension
        n_classes (int) : Number of classes

    Input:
        x (tensor): Tensor of shape B, S, E

    Returns:
        Tensor: Logits of shape B, CL
    """

    def __init__(self, embed_dim, n_classes):
        super().__init__()
        self.fc1 = nn.Linear(embed_dim, embed_dim)
        self.activation = nn.Tanh()
        self.fc2 = nn.Linear(embed_dim, n_classes)

    def forward(self, x):
        x = x[:, 0, :]
        x = self.fc1(x)
        x = self.activation(x)
        x = self.fc2(x)
        return x


class VisionTransformer(nn.Module):
    """
    Vision Transformer Class.

    Parameters:
        n_channels (int)        : Number of channels of the input image
        embed_dim  (int)        : Embedding dimension
        n_layers   (int)        : Number of encoder blocks to use
        n_attention_heads (int) : Number of attention heads to use for performing MultiHeadAttention
        forward_mul (float)     : Used to calculate dimension of the hidden fc layer = embed_dim * forward_mul
        image_size (int)        : Image size
        patch_size (int)        : Patch size
        n_classes (int)         : Number of classes
        dropout  (float)        : dropout value
        use_rope (bool)         : Whether to use Rotary Position Embedding

    Input:
        x (tensor): Image Tensor of shape B, C, IW, IH

    Returns:
        Tensor: Logits of shape B, CL
    """

    def __init__(self, n_channels, embed_dim, n_layers, n_attention_heads, forward_mul, image_size, patch_size,
                 n_classes, dropout=0.1, use_rope=False, pos_enc_type='learned', init_scheme='default'):
        super().__init__()
        # Backward compatibility: use_rope overrides pos_enc_type
        if use_rope:
            pos_enc_type = 'rope'
        self.init_scheme = init_scheme
        self.embedding = EmbedLayer(n_channels, embed_dim, image_size, patch_size, dropout=dropout,
                                    pos_enc_type=pos_enc_type, init_scheme=init_scheme)
        self.encoder = nn.ModuleList(
            [Encoder(embed_dim, n_attention_heads, forward_mul, dropout=dropout, use_rope=(pos_enc_type == 'rope'),
                     init_scheme=init_scheme)
             for _ in range(n_layers)])
        self.norm = nn.LayerNorm(embed_dim)
        self.classifier = Classifier(embed_dim, n_classes)

        self.use_rope = (pos_enc_type == 'rope')
        self.apply(vit_init_weights)

    def forward(self, x):
        x = self.embedding(x)
        for block in self.encoder:
            x = block(x)
        x = self.norm(x)
        x = self.classifier(x)
        return x


class VisionTransformer_pytorch(nn.Module):
    """
    Vision Transformer Class with Pytorch transformer layers.

    Parameters:
        n_channels (int)        : Number of channels of the input image
        embed_dim  (int)        : Embedding dimension
        n_layers   (int)        : Number of encoder blocks to use
        n_attention_heads (int) : Number of attention heads to use for performing MultiHeadAttention
        forward_mul (float)     : Used to calculate dimension of the hidden fc layer = embed_dim * forward_mul
        image_size (int)        : Image size
        patch_size (int)        : Patch size
        n_classes (int)         : Number of classes
        dropout  (float)        : dropout value

    Input:
        x (tensor): Image Tensor of shape B, C, IW, IH

    Returns:
        Tensor: Logits of shape B, CL
    """

    def __init__(self, n_channels, embed_dim, n_layers, n_attention_heads, forward_mul, image_size, patch_size,
                 n_classes, dropout=0.1, pos_enc_type='learned', init_scheme='default'):
        super().__init__()
        self.init_scheme = init_scheme
        self.embedding = EmbedLayer(n_channels, embed_dim, image_size, patch_size, dropout=dropout,
                                    pos_enc_type=pos_enc_type, init_scheme=init_scheme)
        encoder_layer = nn.TransformerEncoderLayer(d_model=embed_dim,
                                                   nhead=n_attention_heads,
                                                   dim_feedforward=forward_mul * embed_dim,
                                                   dropout=dropout,
                                                   activation=nn.GELU(),
                                                   batch_first=True,
                                                   norm_first=True)
        self.encoder = nn.TransformerEncoder(encoder_layer, n_layers, norm=nn.LayerNorm(embed_dim))
        self.classifier = Classifier(embed_dim, n_classes)

        self.apply(vit_init_weights)

    def forward(self, x):
        x = self.embedding(x)
        x = self.encoder(x)
        x = self.classifier(x)
        return x


def vit_init_weights(m):
    """
    Initialize weights based on positional encoding type.
    - learned: init cls_token and pos_embedding
    - sinusoidal: init cls_token only (pos_embedding is a buffer, not a param)
    - rope: init cls_token only (no pos_embedding buffer/param)
    """

    if getattr(m, 'skip_default_init', False):
        return

    if isinstance(m, nn.Conv2d) or isinstance(m, nn.Linear):
        nn.init.trunc_normal_(m.weight, mean=0.0, std=0.02)
        if m.bias is not None:
            nn.init.constant_(m.bias, 0)

    elif isinstance(m, nn.LayerNorm):
        nn.init.constant_(m.weight, 1)
        nn.init.constant_(m.bias, 0)

    elif isinstance(m, EmbedLayer):
        nn.init.trunc_normal_(m.cls_token, mean=0.0, std=0.02)
        if m.pos_enc_type == 'learned':
            if m.init_scheme in ('impulse', 'mimetic'):
                _init_pos_embedding_smooth(m.pos_embedding, m.image_size, m.patch_size)
            else:
                nn.init.trunc_normal_(m.pos_embedding, mean=0.0, std=0.02)
