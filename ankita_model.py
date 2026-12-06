import torch
import torch.nn as nn


class AkitaDilatedBlock(nn.Module):
    """Akita/Basenji-inspired dilated residual block for genomic tracks."""
    def __init__(self, channels: int, kernel_size: int = 5, dilation: int = 1, dropout: float = 0.2):
        super().__init__()
        padding = (kernel_size - 1) * dilation // 2
        self.net = nn.Sequential(
            nn.BatchNorm1d(channels),
            nn.GELU(),
            nn.Conv1d(channels, channels, kernel_size=kernel_size, padding=padding, dilation=dilation, bias=False),
            nn.BatchNorm1d(channels),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(channels, channels, kernel_size=1, bias=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class GatedMultiHeadAnchorPool(nn.Module):
    """
    Position-aware 4-head gated attention pooling + center-summit max pooling.
    Maps (B, C, L) -> (B, 2C) while separating summit vs. flank and multiple motif types.
    """
    def __init__(self, channels: int, num_heads: int = 4):
        super().__init__()
        assert channels % num_heads == 0, "hidden_dim must be divisible by num_heads"
        self.num_heads = num_heads
        self.head_dim = channels // num_heads

        # +1 channel for normalized coordinate [-1, 1] (0 = anchor midpoint)
        in_dim = channels + 1
        self.attn_v = nn.Conv1d(in_dim, channels, kernel_size=1)
        self.attn_u = nn.Conv1d(in_dim, channels, kernel_size=1)
        self.attn_scores = nn.Conv1d(channels, num_heads, kernel_size=1)
        self.out_proj = nn.Linear(channels, channels)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        B, C, L = h.shape
        pos = torch.linspace(-1.0, 1.0, steps=L, device=h.device, dtype=h.dtype)
        pos = pos.view(1, 1, L).expand(B, 1, L)
        h_pos = torch.cat([h, pos], dim=1)  # (B, C + 1, L)

        # Gated attention mechanism: tanh(V h) * sigmoid(U h)
        gated = torch.tanh(self.attn_v(h_pos)) * torch.sigmoid(self.attn_u(h_pos))
        scores = self.attn_scores(gated) / (self.head_dim ** 0.5)
        weights = torch.softmax(scores, dim=-1)  # (B, num_heads, L)

        h_heads = h.view(B, self.num_heads, self.head_dim, L)
        attn_pooled = (h_heads * weights.unsqueeze(2)).sum(dim=-1).reshape(B, C)
        attn_pooled = self.out_proj(attn_pooled)

        # Center-summit max pool (middle 40% of anchor) instead of noisy full-10kb max
        c_start, c_end = int(L * 0.3), int(L * 0.7)
        center_max = h[:, :, c_start:c_end].amax(dim=-1)  # (B, C)

        return torch.cat([attn_pooled, center_max], dim=-1)  # (B, 2C)


class AkitaAnchorEncoder(nn.Module):
    """
    Encodes a 10 kb anchor at 1 bp resolution -> L=10,000 bins (or L=200 at 50 bp).
    Input channels: [A, C, G, T, NT_ATAC] -> shape (B, 5, L).
    """
    def __init__(self, in_channels: int = 5, hidden_dim: int = 128, dropout: float = 0.2, num_heads: int = 4):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(in_channels, hidden_dim, kernel_size=7, padding=3, bias=False),
            nn.BatchNorm1d(hidden_dim),
            nn.GELU(),
        )
        # 11 dilated residual blocks covering an 8,191 bp receptive field at 1 bp resolution
        self.tower = nn.Sequential(
            AkitaDilatedBlock(hidden_dim, kernel_size=5, dilation=1, dropout=dropout),
            AkitaDilatedBlock(hidden_dim, kernel_size=5, dilation=2, dropout=dropout),
            AkitaDilatedBlock(hidden_dim, kernel_size=5, dilation=4, dropout=dropout),
            AkitaDilatedBlock(hidden_dim, kernel_size=5, dilation=8, dropout=dropout),
            AkitaDilatedBlock(hidden_dim, kernel_size=5, dilation=16, dropout=dropout),
            AkitaDilatedBlock(hidden_dim, kernel_size=5, dilation=32, dropout=dropout),
            AkitaDilatedBlock(hidden_dim, kernel_size=5, dilation=64, dropout=dropout),
            AkitaDilatedBlock(hidden_dim, kernel_size=5, dilation=128, dropout=dropout),
            AkitaDilatedBlock(hidden_dim, kernel_size=5, dilation=256, dropout=dropout),
            AkitaDilatedBlock(hidden_dim, kernel_size=5, dilation=512, dropout=dropout),
            AkitaDilatedBlock(hidden_dim, kernel_size=5, dilation=1024, dropout=dropout),
        )
        self.pool = GatedMultiHeadAnchorPool(channels=hidden_dim, num_heads=num_heads)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.tower(self.stem(x))  # (B, C, L)
        return self.pool(h)           # (B, 2C)


class SiameseAkita10kbMultiTask(nn.Module):
    """
    Siamese Akita-style network for 10 kb anchors with:
    - Position-aware 4-head gated attention pooling
    - Signed & unsigned pairwise anchor interactions: [f_l + f_r, |f_l - f_r|, f_l - f_r]
    - Anchor GC content, ATAC summit/mean context, and inter-anchor log_distance
    - Primary classification head (C1-C5) + secondary differential regression head
    """
    def __init__(
        self,
        in_channels: int = 5,
        hidden_dim: int = 128,
        num_classes: int = 4,
        num_reg_targets: int = 3,
        dropout: float = 0.25,
    ):
        super().__init__()
        self.encoder = AkitaAnchorEncoder(in_channels=in_channels, hidden_dim=hidden_dim, dropout=dropout)
        emb_dim = hidden_dim * 2  # 256

        # Context features: [gc_sum, gc_diff, atac_sum, atac_diff, center_atac_sum, log_distance] -> 6 scalars
        self.context_mlp = nn.Sequential(
            nn.Linear(6, 32),
            nn.LayerNorm(32),
            nn.GELU(),
        )

        # Shared trunk: [f_l + f_r (2C), |f_l - f_r| (2C), f_l - f_r (2C), context (32)] -> 6C + 32
        fusion_dim = emb_dim * 3 + 32
        self.shared_trunk = nn.Sequential(
            nn.Linear(fusion_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        self.cls_head = nn.Linear(hidden_dim, num_classes)
        self.reg_head = nn.Linear(hidden_dim, num_reg_targets) if num_reg_targets > 0 else None

    def forward(self, left_x: torch.Tensor, right_x: torch.Tensor, log_distance: torch.Tensor):
        f_l = self.encoder(left_x)
        f_r = self.encoder(right_x)

        L = left_x.shape[-1]
        c_start, c_end = int(L * 0.3), int(L * 0.7)

        # Exact whole-anchor GC content from channels 1 (C) and 2 (G)
        gc_l = left_x[:, 1:3, :].sum(dim=1).mean(dim=-1, keepdim=True)
        gc_r = right_x[:, 1:3, :].sum(dim=1).mean(dim=-1, keepdim=True)

        # Whole-anchor and center-summit ATAC signal from channel 4
        atac_l = left_x[:, 4, :].mean(dim=-1, keepdim=True)
        atac_r = right_x[:, 4, :].mean(dim=-1, keepdim=True)
        center_atac_l = left_x[:, 4, c_start:c_end].mean(dim=-1, keepdim=True)
        center_atac_r = right_x[:, 4, c_start:c_end].mean(dim=-1, keepdim=True)

        if log_distance.ndim == 1:
            log_distance = log_distance.unsqueeze(-1)

        ctx = torch.cat([
            gc_l + gc_r,
            torch.abs(gc_l - gc_r),
            atac_l + atac_r,
            torch.abs(atac_l - atac_r),
            center_atac_l + center_atac_r,
            log_distance,
        ], dim=-1)  # (B, 6)

        ctx_emb = self.context_mlp(ctx)
        fused = torch.cat([
            f_l + f_r,
            torch.abs(f_l - f_r),
            f_l - f_r,
            ctx_emb,
        ], dim=-1)
        h = self.shared_trunk(fused)

        cls_logits = self.cls_head(h)
        if self.reg_head is not None:
            return cls_logits, self.reg_head(h)
        return cls_logits, None