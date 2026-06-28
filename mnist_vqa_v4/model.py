import torch
import torch.nn as nn


class PositionalEncoding2D(nn.Module):
    """Learnable 2D positional encoding cho CNN feature maps."""

    def __init__(self, channels: int, height: int, width: int):
        super().__init__()
        self.pos_encoding = nn.Parameter(torch.randn(1, channels, height, width) * 0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pos_encoding


class ImageEncoder(nn.Module):
    """
    CNN → Spatial tokens với positional encoding.
    """

    def __init__(self, d_model: int = 256, grid_size: int = 6, dropout: float = 0.2):
        super().__init__()
        self.grid_size = grid_size
        self.cnn = nn.Sequential(
            # Block 1: 150 → 75
            nn.Conv2d(1, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),
            # Block 2: 75 → 37
            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),
            # Block 3: 37 → 18
            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.Conv2d(128, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.AdaptiveAvgPool2d((grid_size, grid_size)),  # (B, 128, 6, 6)
        )
        self.pos_encoding = PositionalEncoding2D(128, grid_size, grid_size)
        self.proj = nn.Linear(128, d_model)
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.cnn(x)  # (B, 128, 6, 6)
        feat = self.pos_encoding(feat)  # + pos
        B, C, H, W = feat.shape
        feat = feat.flatten(2).transpose(1, 2)  # (B, 36, 128)
        feat = self.proj(feat)  # (B, 36, d_model)
        feat = self.norm(feat)
        return self.dropout(feat)


class QuestionEncoder(nn.Module):
    """
    BiGRU question encoder (2-layer, bidirectional) → output question tokens.
    """

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 128,
        hidden_dim: int = 128,
        d_model: int = 256,
        dropout: float = 0.25,
    ):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.gru = nn.GRU(
            embed_dim,
            hidden_dim,
            num_layers=2,  # 2 layers (dataset 2-9 digits phức tạp hơn)
            batch_first=True,
            bidirectional=True,
            dropout=0.15,  # inter-layer dropout (hoạt động với >=2 layers)
        )
        self.proj = nn.Linear(hidden_dim * 2, d_model)
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e = self.embed(x)  # (B, S, E)
        output, _ = self.gru(e)  # (B, S, 2H)
        output = self.proj(output)  # (B, S, d_model)
        output = self.norm(output)
        return self.dropout(output)


class SpatialCrossAttention(nn.Module):
    """
    Multi-Head Cross-Attention: Question attends to Image spatial tokens.
    """

    def __init__(self, d_model: int = 256, num_heads: int = 8, dropout: float = 0.3):
        super().__init__()
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.attn_out_norm = nn.LayerNorm(d_model)
        self.norm1 = nn.LayerNorm(d_model)

        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
        )
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, q_tokens: torch.Tensor, img_tokens: torch.Tensor) -> torch.Tensor:
        # Cross-attention: question queries → image keys/values
        attn_out, _ = self.cross_attn(q_tokens, img_tokens, img_tokens)
        attn_out = self.attn_out_norm(attn_out)
        q_tokens = self.norm1(q_tokens + self.dropout(attn_out))

        # Feed-forward
        ffn_out = self.ffn(q_tokens)
        q_tokens = self.norm2(q_tokens + self.dropout(ffn_out))

        return q_tokens.mean(dim=1)  # (B, d_model)


class VQAModelV4(nn.Module):
    """
    VQA Model V4: CNN + BiGRU (2-layer) + SpatialCrossAttention (8 heads) + Classifier

    So với V3:
    - BiLSTM 1-layer → BiGRU 2-layer (hierarchical question understanding)
    - Attention heads: 4 → 8 (finer spatial attention cho 7-9 digits)
    - Classifier giữ nguyên (đã proven tốt)
    """

    def __init__(self, vocab_size: int, num_answers: int = 22, d_model: int = 256):
        super().__init__()
        self.img_enc = ImageEncoder(d_model=d_model, dropout=0.2)
        self.q_enc = QuestionEncoder(vocab_size, d_model=d_model, dropout=0.25)
        self.fusion = SpatialCrossAttention(d_model=d_model, num_heads=8, dropout=0.3)

        self.classifier = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(0.4),
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(d_model // 2, num_answers),
        )

    def forward(
        self,
        img: torch.Tensor,  # (B, 1, 150, 150)
        q: torch.Tensor,  # (B, seq_len) long
    ) -> torch.Tensor:  # (B, num_answers)
        img_tokens = self.img_enc(img)  # (B, 36, d_model)
        q_tokens = self.q_enc(q)  # (B, seq_len, d_model)
        fused = self.fusion(q_tokens, img_tokens)  # (B, d_model)
        return self.classifier(fused)  # (B, num_answers)
