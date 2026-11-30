import torch
import torch.nn as nn
import torch.nn.functional as F


class ResConv1D(nn.Module):
    """Pre-activation 1D residual block with configurable kernel size and dilation."""
    def __init__(self, channels, kernel_size=7, dilation=1, dropout=0.15):
        super().__init__()
        padding = (kernel_size - 1) * dilation // 2
        self.net = nn.Sequential(
            nn.BatchNorm1d(channels),
            nn.GELU(),
            nn.Conv1d(
                channels, channels,
                kernel_size=kernel_size,
                dilation=dilation,
                padding=padding,
                bias=False,
            ),
            nn.Dropout(dropout),
            nn.BatchNorm1d(channels),
            nn.GELU(),
            nn.Conv1d(
                channels, channels,
                kernel_size=kernel_size,
                dilation=1,
                padding=kernel_size // 2,
                bias=False,
            ),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return x + self.net(x)


class AttentionPool1D(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.attn = nn.Conv1d(channels, 1, kernel_size=1)

    def forward(self, x):
        weights = F.softmax(self.attn(x), dim=-1)
        return (x * weights).sum(dim=-1)


class SiameseAkita10kbMultiTask(nn.Module):
    """
    Multi-scale 1bp motif + 50bp ATAC-preserving Siamese encoder for (B, 5, 10000) anchors:
      - Stage 1 (1 bp, L=10000): k=15 motif scanner + dilated blocks [1, 2, 4] + direct 1bp motif max-skip
      - Stage 2 (4 bp, L=2500) : k=9 spacing conv + dilated blocks [1, 2, 4, 8]
      - Stage 3 (50 bp, L=200) : aligns with 50bp ATAC + injects un-normalized 50bp ATAC skip
      - Stage 4 (50 bp, L=200) : Akita dilated tower [1, 2, 4, 8, 16] (>10 kb RF)
    """
    def __init__(
        self,
        in_channels=5,
        hidden_dim=128,
        num_classes=5,
        num_reg_targets=3,
        dropout=0.35,
    ):
        super().__init__()
        c1 = max(48, hidden_dim // 2)         # 1 bp motif channels (64)
        c2 = max(64, (hidden_dim * 3) // 4)   # 4 bp spacing channels (96)
        c3 = hidden_dim                       # 50 bp context channels (128)

        # Stage 1: Exact 1 bp motif scanner (DNA + local ATAC)
        self.stage1_1bp = nn.Sequential(
            nn.Conv1d(in_channels, c1, kernel_size=15, padding=7, bias=False),
            *[ResConv1D(c1, kernel_size=7, dilation=d, dropout=dropout * 0.4) for d in (1, 2, 4)],
            nn.BatchNorm1d(c1),
            nn.GELU(),
        )

        # Stage 2: 4 bp motif-pair spacing & orientation
        self.stage2_4bp = nn.Sequential(
            nn.MaxPool1d(kernel_size=4, stride=4),
            nn.Conv1d(c1, c2, kernel_size=9, padding=4, bias=False),
            *[ResConv1D(c2, kernel_size=7, dilation=d, dropout=dropout * 0.5) for d in (1, 2, 4, 8)],
            nn.BatchNorm1d(c2),
            nn.GELU(),
        )

        # Stage 3: 20 bp -> 50 bp transition (L = 200)
        self.stage3_to_50bp = nn.Sequential(
            nn.MaxPool1d(kernel_size=5, stride=5),
            nn.Conv1d(c2, c3, kernel_size=7, padding=3, bias=False),
            nn.BatchNorm1d(c3),
            nn.GELU(),
            nn.AdaptiveAvgPool1d(200),
        )

        # Direct 50 bp ATAC residual injection so BatchNorm never washes out summit height
        self.atac_50bp_proj = nn.Conv1d(1, c3, kernel_size=3, padding=1, bias=False)

        # Stage 4: Akita dilated tower at 50 bp (dilations 1..16 span >10 kb cleanly)
        self.tower = nn.Sequential(
            *[ResConv1D(c3, kernel_size=5, dilation=d, dropout=dropout) for d in (1, 2, 4, 8, 16)]
        )
        self.tower_norm = nn.Sequential(
            nn.BatchNorm1d(c3),
            nn.GELU(),
        )

        # Anchor pooling: [50bp_mean (c3), 50bp_max (c3), 50bp_attn (c3), 1bp_motif_max (c1)]
        self.attn_pool = AttentionPool1D(c3)
        emb_dim = c3 * 3 + c1

        # Symmetric pair fusion: [l + r, |l - r|, l * r, dist]
        pair_dim = emb_dim * 3 + 1
        self.head_shared = nn.Sequential(
            nn.Linear(pair_dim, hidden_dim * 2),
            nn.LayerNorm(hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.cls_head = nn.Linear(hidden_dim * 2, num_classes)
        self.reg_head = nn.Linear(hidden_dim * 2, num_reg_targets) if num_reg_targets > 0 else None

    def encode_anchor(self, x):
        h1 = self.stage1_1bp(x)                         # (B, c1, 10000)
        motif_1bp_max = h1.amax(dim=-1)                 # (B, c1) -> preserves sharpest 1bp motif hit

        h2 = self.stage2_4bp(h1)                        # (B, c2, 2500)
        h3 = self.stage3_to_50bp(h2)                    # (B, c3, 200)

        # Re-inject exact 50bp ATAC signal (channel 4 downsampled 50x -> L=200)
        atac_50bp = F.avg_pool1d(x[:, 4:5, :], kernel_size=50, stride=50)
        h3 = h3 + self.atac_50bp_proj(atac_50bp)

        h = self.tower_norm(self.tower(h3))
        h_mean = h.mean(dim=-1)
        h_max = h.amax(dim=-1)
        h_attn = self.attn_pool(h)
        return torch.cat([h_mean, h_max, h_attn, motif_1bp_max], dim=-1)

    def forward(self, l_x, r_x, dist):
        l_emb = self.encode_anchor(l_x)
        r_emb = self.encode_anchor(r_x)

        if dist.ndim == 1:
            dist = dist.unsqueeze(-1)

        pair_feat = torch.cat([
            l_emb + r_emb,
            torch.abs(l_emb - r_emb),
            l_emb * r_emb,
            dist,
        ], dim=-1)

        z = self.head_shared(pair_feat)
        logits = self.cls_head(z)
        reg_preds = self.reg_head(z) if self.reg_head is not None else None
        return logits, reg_preds