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


class AkitaAnchorEncoder(nn.Module):
    """
    Encodes a 10 kb anchor at 1 bp resolution -> L=10,000 bins.
    Input channels: [A, C, G, T, NT_ATAC] -> shape (B, 5, 10000).
    """
    def __init__(self, in_channels: int = 5, hidden_dim: int = 128, dropout: float = 0.2):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(in_channels, hidden_dim, kernel_size=7, padding=3, bias=False),
            nn.BatchNorm1d(hidden_dim),
            nn.GELU(),
        )
        # Scaled from (1..16) for L=200 to (1..1024) for L=10,000 (1 bp resolution)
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
        self.attn_proj = nn.Conv1d(hidden_dim, 1, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.tower(self.stem(x))                     # (B, C, 10000)
        weights = torch.softmax(self.attn_proj(h), dim=-1)
        attn_pool = (h * weights).sum(dim=-1)            # (B, C)
        max_pool = h.amax(dim=-1)                        # (B, C)
        return torch.cat([attn_pool, max_pool], dim=-1)  # (B, 2C)


class SiameseAkita10kbMultiTask(nn.Module):
    """
    Siamese Akita-style network for 10 kb anchors (1 bp DNA + ATAC) with:
    - Anchor GC content (computed directly from C+G channels)
    - Inter-anchor log_distance
    - Primary classification head (C1-C5)
    - Secondary auxiliary regression head (continuous scores / fold-changes)
    """
    def __init__(
        self,
        in_channels: int = 5,
        hidden_dim: int = 128,
        num_classes: int = 5,
        num_reg_targets: int = 4,
        dropout: float = 0.25,
    ):
        super().__init__()
        self.encoder = AkitaAnchorEncoder(in_channels=in_channels, hidden_dim=hidden_dim, dropout=dropout)
        emb_dim = hidden_dim * 2

        # Context features: [gc_sum, gc_diff, atac_sum, atac_diff, log_distance] -> 5 scalars
        self.context_mlp = nn.Sequential(
            nn.Linear(5, 32),
            nn.LayerNorm(32),
            nn.GELU(),
        )

        # Shared trunk: [f_l + f_r (2C), |f_l - f_r| (2C), context (32)] -> 4C + 32
        fusion_dim = emb_dim * 2 + 32
        self.shared_trunk = nn.Sequential(
            nn.Linear(fusion_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        # Primary head: class logits (C1-C5)
        self.cls_head = nn.Linear(hidden_dim, num_classes)
        # Secondary head: auxiliary continuous score regression
        self.reg_head = nn.Linear(hidden_dim, num_reg_targets) if num_reg_targets > 0 else None

    def forward(self, left_x: torch.Tensor, right_x: torch.Tensor, log_distance: torch.Tensor):
        f_l = self.encoder(left_x)
        f_r = self.encoder(right_x)

        # Exact whole-anchor GC content from channels 1 (C) and 2 (G)
        gc_l = left_x[:, 1:3, :].sum(dim=1).mean(dim=-1, keepdim=True)   # (B, 1)
        gc_r = right_x[:, 1:3, :].sum(dim=1).mean(dim=-1, keepdim=True)  # (B, 1)

        # Whole-anchor mean ATAC signal from channel 4
        atac_l = left_x[:, 4, :].mean(dim=-1, keepdim=True)              # (B, 1)
        atac_r = right_x[:, 4, :].mean(dim=-1, keepdim=True)             # (B, 1)

        if log_distance.ndim == 1:
            log_distance = log_distance.unsqueeze(-1)

        ctx = torch.cat([
            gc_l + gc_r,
            torch.abs(gc_l - gc_r),
            atac_l + atac_r,
            torch.abs(atac_l - atac_r),
            log_distance,
        ], dim=-1)  # (B, 5)

        ctx_emb = self.context_mlp(ctx)
        fused = torch.cat([f_l + f_r, torch.abs(f_l - f_r), ctx_emb], dim=-1)
        h = self.shared_trunk(fused)

        cls_logits = self.cls_head(h)
        if self.reg_head is not None:
            reg_preds = self.reg_head(h)
            return cls_logits, reg_preds
        return cls_logits, None