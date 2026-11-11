import torch
import torch.nn as nn
import torch.nn.functional as F

# =====================================================================
# 1. LEGNET BUILDING BLOCKS (Convolutional Backbone)
# =====================================================================

class SqueezeExcite(nn.Module):
    """Squeeze-and-Excitation block for 1D genomic convolutions."""
    def __init__(self, channels, reduction=4):
        super().__init__()
        reduced = max(1, channels // reduction)
        self.fc1 = nn.Linear(channels, reduced)
        self.fc2 = nn.Linear(reduced, channels)

    def forward(self, x):
        # x shape: (B, C, L)
        b, c, _ = x.size()
        se = x.mean(dim=-1) # Global average pooling
        se = F.silu(self.fc1(se))
        se = torch.sigmoid(self.fc2(se)).unsqueeze(-1)
        return x * se

class AttentionPooling1d(nn.Module):
    """Learns which spatial regions of the sequence to focus on."""
    def __init__(self, in_channels):
        super().__init__()
        self.attn = nn.Sequential(
            nn.Conv1d(in_channels, 1, kernel_size=1),
            nn.Softmax(dim=-1)
        )

    def forward(self, x):
        # x shape: (B, C, L)
        weights = self.attn(x) # (B, 1, L)
        return torch.sum(x * weights, dim=-1) # (B, C) weighted sum
    
class LegNetBlock(nn.Module):
    """Inverted residual block with expanding depthwise 1D conv + SE."""
    def __init__(self, in_channels, out_channels, expand_factor=2, kernel_size=7):
        super().__init__()
        self.use_res_connect = (in_channels == out_channels)
        hidden_dim = in_channels * expand_factor

        layers = []
        # Expansion phase
        if expand_factor != 1:
            layers.extend([
                nn.Conv1d(in_channels, hidden_dim, kernel_size=1, bias=False),
                nn.BatchNorm1d(hidden_dim),
                nn.SiLU()
            ])

        # Depthwise Conv
        layers.extend([
            nn.Conv1d(
                hidden_dim, hidden_dim, kernel_size=kernel_size,
                padding=kernel_size // 2, groups=hidden_dim, bias=False
            ),
            nn.BatchNorm1d(hidden_dim),
            nn.SiLU(),
            SqueezeExcite(hidden_dim),
            # Pointwise linear projection
            nn.Conv1d(hidden_dim, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm1d(out_channels)
        ])

        self.block = nn.Sequential(*layers)

    def forward(self, x):
        if self.use_res_connect:
            return x + self.block(x)
        return self.block(x)


class LegNetEncoder(nn.Module):
    """Single-sequence feature extractor (Weights are shared in Siamese setup)."""
    def __init__(self, in_channels=4, stem_channels=64, block_channels=[64, 128, 256]):
        super().__init__()
        
        # Initial stem convolution (1-hot sequence input)
        self.stem = nn.Sequential(
            nn.Conv1d(in_channels, stem_channels, kernel_size=7, padding=3, bias=False),
            nn.BatchNorm1d(stem_channels),
            nn.SiLU()
        )

        # Sequence of residual blocks
        layers = []
        curr_channels = stem_channels
        for out_ch in block_channels:
            layers.append(LegNetBlock(curr_channels, out_ch, expand_factor=2, kernel_size=7))
            curr_channels = out_ch
            
        self.blocks = nn.Sequential(*layers)
        
        # Pooling to produce fixed-length vector per anchor
        #self.global_pool = nn.AdaptiveAvgPool1d(1)
        self.global_pool = AttentionPooling1d(curr_channels)
        
    def forward(self, x):
        # Input shape: (Batch, 4, 200)
        x = self.stem(x)
        x = self.blocks(x)
        x = self.global_pool(x).squeeze(-1) # Output shape: (Batch, 256)
        return x


# =====================================================================
# 2. PAIRED SIAMESE LEGNET (Dual Input -> 4 Targets)
# =====================================================================

class PairedLegNet(nn.Module):
    """
    Siamese LegNet for predicting Hi-C loop intensity across 4 conditions.
    Enforces symmetric fusion between left and right anchor sequence representations.
    """
    def __init__(
        self, 
        in_channels=4, 
        block_channels=[64, 128, 256], 
        num_targets=4,
        fusion_type="symmetric" # 'symmetric' or 'concat'
    ):
        super().__init__()
        self.fusion_type = fusion_type
        
        # Shared single-sequence feature extractor
        self.encoder = LegNetEncoder(in_channels=in_channels, block_channels=block_channels)
        
        feature_dim = block_channels[-1]

        # Calculate dimension after fusion
        if fusion_type == "symmetric":
            # Using |A - B| and (A + B) or (A * B) ensures symmetry: f(A, B) == f(B, A)
            fusion_dim = feature_dim * 3 # [Element-wise Sum, Difference, Product]
        else:
            fusion_dim = feature_dim * 2 # Direct concatenation [A, B]

        # Multi-task regression head
        self.head = nn.Sequential(
            nn.Linear(fusion_dim, 256),
            nn.BatchNorm1d(256),
            nn.SiLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.SiLU(),
            nn.Dropout(0.2),
            nn.Linear(128, num_targets) # Output shape: (Batch, 4)
        )

    def forward(self, left_seq, right_seq):
        """
        left_seq:  (Batch, 4, 200) - 1-hot encoded DNA sequence for left anchor
        right_seq: (Batch, 4, 200) - 1-hot encoded DNA sequence for right anchor
        """
        # Pass both sequences through the exact same shared encoder
        feat_left = self.encoder(left_seq)   # (Batch, 256)
        feat_right = self.encoder(right_seq) # (Batch, 256)

        # Fuse anchor representations
        if self.fusion_type == "symmetric":
            sum_feat = feat_left + feat_right
            diff_feat = torch.abs(feat_left - feat_right)
            prod_feat = feat_left * feat_right
            fused = torch.cat([sum_feat, diff_feat, prod_feat], dim=1)
        else:
            fused = torch.cat([feat_left, feat_right], dim=1)

        # Output predictions for 4 target conditions
        out = self.head(fused)
        return out