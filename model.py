import torch
import torch.nn as nn
import torch.nn.functional as F


# =====================================================================
# 1. ATTENTION POOLING, ADAPTIVE POOLING & SQUEEZE-EXCITE
# =====================================================================

class SqueezeExcite(nn.Module):
    """Squeeze-and-Excitation block for 1D genomic convolutions."""
    def __init__(self, channels, reduction=4):
        super().__init__()
        reduced = max(1, channels // reduction)
        self.fc1 = nn.Linear(channels, reduced)
        self.fc2 = nn.Linear(reduced, channels)

    def forward(self, x):
        se = x.mean(dim=-1) + x.amax(dim=-1)  # Global average pooling across sequence length
        se = F.silu(self.fc1(se))
        se = torch.sigmoid(self.fc2(se)).unsqueeze(-1)
        return x * se


class AttentionPooling1d(nn.Module):
    def __init__(self, in_channels, attn_dropout=0.2):
        super().__init__()
        self.attn = nn.Sequential(
            nn.Conv1d(in_channels, max(1, in_channels // 2), kernel_size=1),
            nn.SiLU(),
            nn.Conv1d(max(1, in_channels // 2), 1, kernel_size=1),
        )
        self.attn_dropout = nn.Dropout(attn_dropout)

    def forward(self, x, return_weights=False):
        logits = self.attn(x)
        weights = torch.softmax(logits, dim=-1)
        weights = self.attn_dropout(weights)      # <-- Forces model to use multiple motifs
        pooled = torch.sum(x * weights, dim=-1)
        if return_weights:
            return pooled, weights
        return pooled


class AdaptivePooling1d(nn.Module):
    """Wrapper around PyTorch AdaptiveAvgPool1d / AdaptiveMaxPool1d matching AttentionPooling1d API."""
    def __init__(self, mode="avg"):
        super().__init__()
        if mode == "avg":
            self.pool = nn.AdaptiveAvgPool1d(1)
        elif mode == "max":
            self.pool = nn.AdaptiveMaxPool1d(1)
        else:
            raise ValueError(f"Unsupported adaptive pool mode: {mode}")

    def forward(self, x, return_weights=False):
        pooled = self.pool(x).squeeze(-1)  # (Batch, Channels)
        if return_weights:
            # Uniform placeholder weights for API compatibility
            weights = torch.full((x.size(0), 1, x.size(-1)), 1.0 / x.size(-1), device=x.device)
            return pooled, weights
        return pooled


# =====================================================================
# 2. DILATED LEGNET BLOCK
# =====================================================================

class LegNetBlock(nn.Module):
    """
    Inverted residual block supporting Dilated Depthwise Convolutions.
    Dilation expands receptive field exponentially without increasing parameter counts.
    """
    def __init__(self, in_channels, out_channels, expand_factor=2, kernel_size=7, dilation=1):
        super().__init__()
        self.use_res_connect = (in_channels == out_channels)
        hidden_dim = in_channels * expand_factor

        # Maintain exact spatial length across dilations
        padding = (kernel_size // 2) * dilation

        layers = []
        if expand_factor != 1:
            layers.extend([
                nn.Conv1d(in_channels, hidden_dim, kernel_size=1, bias=False),
                nn.BatchNorm1d(hidden_dim),
                nn.SiLU()
            ])

        layers.extend([
            nn.Conv1d(
                hidden_dim, hidden_dim, kernel_size=kernel_size,
                padding=padding, dilation=dilation, groups=hidden_dim, bias=False
            ),
            nn.BatchNorm1d(hidden_dim),
            nn.SiLU(),
            SqueezeExcite(hidden_dim),
            nn.Conv1d(hidden_dim, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm1d(out_channels)
        ])

        self.block = nn.Sequential(*layers)

    def forward(self, x):
        if self.use_res_connect:
            return x + self.block(x)
        return self.block(x)


# =====================================================================
# 3. PARAMETERIZED ENCODER
# =====================================================================

class LegNetEncoder(nn.Module):
    """
    Single-sequence feature extractor with configurable dilation rates and pooling.
    """
    def __init__(
        self,
        in_channels=4,
        stem_channels=64,
        block_channels=[64, 128, 256],
        kernel_size=7,
        use_dilation=True,
        pool_type="attn",
        pool_size=2
    ):
        super().__init__()

        self.stem = nn.Sequential(
            nn.Conv1d(in_channels, stem_channels, kernel_size=kernel_size, padding=kernel_size // 2, bias=False),
            nn.BatchNorm1d(stem_channels),
            nn.SiLU()
        )

        # Dynamically match dilation schedule to number of blocks
        if use_dilation:
            dilations = [2 ** i for i in range(len(block_channels))]  # e.g., [1, 2, 4]
        else:
            dilations = [1 for _ in block_channels]

        layers = []
        curr_channels = stem_channels
        for i, (out_ch, dil) in enumerate(zip(block_channels, dilations)):
            layers.append(
                LegNetBlock(curr_channels, out_ch, expand_factor=2, kernel_size=kernel_size, dilation=dil))
            if pool_size is not None and i < len(block_channels) - 1:
                layers.append(nn.MaxPool1d(kernel_size=pool_size))

            curr_channels = out_ch

        self.blocks = nn.Sequential(*layers)
        self.drop = nn.Dropout1d(0.2)
        if pool_type == "attn":
            self.global_pool = AttentionPooling1d(block_channels[-1])
        elif pool_type in ("avg", "max"):
            self.global_pool = AdaptivePooling1d(mode=pool_type)
        else:
            raise ValueError(f"Unknown pool_type '{pool_type}'. Choose from 'attn', 'avg', 'max'.")

    def forward(self, x, return_weights=False):
        x = self.stem(x)
        x = self.blocks(x)
        x = self.drop(x)
        return self.global_pool(x, return_weights=return_weights)


# =====================================================================
# 4. SHARED REGRESSION HEAD BUILDER
# =====================================================================

def _build_mlp_head(fusion_dim, num_targets=4, dropout=0.4):
    return nn.Sequential(
        nn.LayerNorm(fusion_dim),          # <-- Equalizes sum, diff, and prod scales
        nn.Dropout(dropout),               
        nn.Linear(fusion_dim, 128),        
        nn.BatchNorm1d(128),
        nn.SiLU(),
        nn.Dropout(dropout),
        nn.Linear(128, num_targets)
    )


def _fuse_anchor_features(feat_left, feat_right, fusion_type="symmetric"):
    if fusion_type == "symmetric":
        sum_feat = feat_left + feat_right
        diff_feat = torch.abs(feat_left - feat_right)
        prod_feat = feat_left * feat_right
        return torch.cat([sum_feat, diff_feat, prod_feat], dim=1)
    elif fusion_type == "concat":
        return torch.cat([feat_left, feat_right], dim=1)
    else:
        raise ValueError(f"Unknown fusion_type: {fusion_type}")


# =====================================================================
# 5. PAIRED SIAMESE LEGNET VARIANTS
# =====================================================================

class PairedLegNet(nn.Module):
    """Sequence-only Siamese LegNet."""
    def __init__(
        self,
        in_channels=4,
        block_channels=[64, 128, 256],
        num_targets=4,
        fusion_type="symmetric",
        pool_type="attn",
        use_dilation=True,
        dropout=0.3
    ):
        super().__init__()
        self.fusion_type = fusion_type
        self.encoder = LegNetEncoder(
            in_channels=in_channels,
            block_channels=block_channels,
            use_dilation=use_dilation,
            pool_type=pool_type
        )
        feature_dim = block_channels[-1]
        fusion_dim = feature_dim * 3 if fusion_type == "symmetric" else feature_dim * 2
        self.head = _build_mlp_head(fusion_dim, num_targets=num_targets, dropout=dropout)

    def forward(self, left_seq, right_seq, return_weights=False):
        if return_weights:
            feat_left, w_left = self.encoder(left_seq, return_weights=True)
            feat_right, w_right = self.encoder(right_seq, return_weights=True)
        else:
            feat_left = self.encoder(left_seq)
            feat_right = self.encoder(right_seq)

        fused = _fuse_anchor_features(feat_left, feat_right, self.fusion_type)
        out = self.head(fused)

        if return_weights:
            return out, (w_left, w_right)
        return out


class PairedLegNetWithGC(nn.Module):
    """Siamese LegNet + explicit Left/Right GC content."""
    def __init__(
        self,
        in_channels=4,
        block_channels=[64, 128, 256],
        num_targets=4,
        fusion_type="symmetric",
        pool_type="attn",
        use_dilation=True,
        dropout=0.3
    ):
        super().__init__()
        self.fusion_type = fusion_type
        self.encoder = LegNetEncoder(
            in_channels=in_channels,
            block_channels=block_channels,
            use_dilation=use_dilation,
            pool_type=pool_type
        )
        feature_dim = block_channels[-1]
        base_fusion_dim = feature_dim * 3 if fusion_type == "symmetric" else feature_dim * 2
        fusion_dim = base_fusion_dim + 2  # +2 for left_gc and right_gc

        self.head = _build_mlp_head(fusion_dim, num_targets=num_targets, dropout=dropout)

    def forward(self, left_seq, right_seq, return_weights=False):
        left_gc = (left_seq[:, [1, 2], :].sum(dim=(1, 2)) / left_seq.shape[-1]).unsqueeze(1)
        right_gc = (right_seq[:, [1, 2], :].sum(dim=(1, 2)) / right_seq.shape[-1]).unsqueeze(1)

        if return_weights:
            feat_left, w_left = self.encoder(left_seq, return_weights=True)
            feat_right, w_right = self.encoder(right_seq, return_weights=True)
        else:
            feat_left = self.encoder(left_seq)
            feat_right = self.encoder(right_seq)

        base_fused = _fuse_anchor_features(feat_left, feat_right, self.fusion_type)
        fused = torch.cat([base_fused, left_gc, right_gc], dim=1)
        out = self.head(fused)

        if return_weights:
            return out, (w_left, w_right)
        return out


class PairedLegNetWithContext(nn.Module):
    """Siamese LegNet + explicit GC content + log10 genomic distance."""
    def __init__(
        self,
        in_channels=4,
        block_channels=[64, 128, 256],
        num_targets=3,
        fusion_type="symmetric",
        pool_type="attn",
        use_dilation=True,
        dropout=0.3
    ):
        super().__init__()
        self.fusion_type = fusion_type
        self.encoder = LegNetEncoder(
            in_channels=in_channels,
            block_channels=block_channels,
            use_dilation=use_dilation,
            pool_type=pool_type
        )
        feature_dim = block_channels[-1]
        base_fusion_dim = feature_dim * 3 if fusion_type == "symmetric" else feature_dim * 2
        fusion_dim = base_fusion_dim + 2 + 1  # +2 GC content, +1 log_distance

        self.head = _build_mlp_head(fusion_dim, num_targets=num_targets, dropout=dropout)

    def forward(self, left_seq, right_seq, log_distance, return_weights=False):
        left_gc = (left_seq[:, [1, 2], :].sum(dim=(1, 2)) / left_seq.shape[-1]).unsqueeze(1)
        right_gc = (right_seq[:, [1, 2], :].sum(dim=(1, 2)) / right_seq.shape[-1]).unsqueeze(1)

        if return_weights:
            feat_left, w_left = self.encoder(left_seq, return_weights=True)
            feat_right, w_right = self.encoder(right_seq, return_weights=True)
        else:
            feat_left = self.encoder(left_seq)
            feat_right = self.encoder(right_seq)

        base_fused = _fuse_anchor_features(feat_left, feat_right, self.fusion_type)
        fused = torch.cat([base_fused, left_gc, right_gc, log_distance], dim=1)
        out = self.head(fused)

        if return_weights:
            return out, (w_left, w_right)
        return out