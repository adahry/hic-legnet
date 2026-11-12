import torch
import torch.nn as nn
import torch.nn.functional as F

# =====================================================================
# 1. ATTENTION POOLING & SQUEEZE-EXCITE
# =====================================================================

class SqueezeExcite(nn.Module):
    """Squeeze-and-Excitation block for 1D genomic convolutions."""
    def __init__(self, channels, reduction=4):
        super().__init__()
        reduced = max(1, channels // reduction)
        self.fc1 = nn.Linear(channels, reduced)
        self.fc2 = nn.Linear(reduced, channels)

    def forward(self, x):
        se = x.mean(dim=-1) # Global average pooling
        se = F.silu(self.fc1(se))
        se = torch.sigmoid(self.fc2(se)).unsqueeze(-1)
        return x * se


class AttentionPooling1d(nn.Module):
    """
    Attention-based Pooling to replace flat global average pooling.
    Learns spatial weights over sequence length (L) to focus on motif peaks
    and ignore uninformative background DNA in longer 500bp/1000bp windows.
    """
    def __init__(self, in_channels):
        super().__init__()
        self.attn = nn.Sequential(
            nn.Conv1d(in_channels, in_channels // 2, kernel_size=1),
            nn.SiLU(),
            nn.Conv1d(in_channels // 2, 1, kernel_size=1),
            nn.Softmax(dim=-1)
        )

    def forward(self, x):
        # x shape: (Batch, Channels, Length)
        weights = self.attn(x)                 # Shape: (Batch, 1, Length)
        pooled = torch.sum(x * weights, dim=-1) # Weighted spatial sum -> (Batch, Channels)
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
        # Expansion phase
        if expand_factor != 1:
            layers.extend([
                nn.Conv1d(in_channels, hidden_dim, kernel_size=1, bias=False),
                nn.BatchNorm1d(hidden_dim),
                nn.SiLU()
            ])

        # Depthwise Conv with Dilation
        layers.extend([
            nn.Conv1d(
                hidden_dim, hidden_dim, kernel_size=kernel_size,
                padding=padding, dilation=dilation, groups=hidden_dim, bias=False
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


# =====================================================================
# 3. ENCODER WITH DILATED RECEPTIVE FIELD
# =====================================================================

class LegNetEncoder(nn.Module):
    """
    Single-sequence feature extractor with expanding dilation rates (1, 2, 4, 8)
    to cover large sequence windows (500bp to 1000bp+).
    """
    def __init__(self, in_channels=4, stem_channels=64, block_channels=[64, 128, 256]):
        super().__init__()
        
        # Initial stem convolution
        self.stem = nn.Sequential(
            nn.Conv1d(in_channels, stem_channels, kernel_size=7, padding=3, bias=False),
            nn.BatchNorm1d(stem_channels),
            nn.SiLU()
        )

        # Progressively increase dilation rate in deeper layers
        dilations = [1, 2, 4]
        
        layers = []
        curr_channels = stem_channels
        for out_ch, dil in zip(block_channels, dilations):
            layers.append(
                LegNetBlock(curr_channels, out_ch, expand_factor=2, kernel_size=7, dilation=dil)
            )
            curr_channels = out_ch
            
        self.blocks = nn.Sequential(*layers)
        
        # Spatial Attention pooling replaces flat average pooling
        self.global_pool = AttentionPooling1d(block_channels[-1])

    def forward(self, x):
        # Input shape: (Batch, 4, L)
        x = self.stem(x)
        x = self.blocks(x)
        x = self.global_pool(x) # Output shape: (Batch, 256)
        return x


# =====================================================================
# 4. PAIRED SIAMESE LEGNET
# =====================================================================

class PairedLegNet(nn.Module):
    def __init__(
        self, 
        in_channels=4, 
        block_channels=[64, 128, 256], 
        num_targets=4,
        fusion_type="symmetric"
    ):
        super().__init__()
        self.fusion_type = fusion_type
        
        # Shared encoder instance
        self.encoder = LegNetEncoder(in_channels=in_channels, block_channels=block_channels)
        feature_dim = block_channels[-1]

        if fusion_type == "symmetric":
            fusion_dim = feature_dim * 3 # [Sum, Abs Difference, Product]
        else:
            fusion_dim = feature_dim * 2

        # Regression MLP head
        self.head = nn.Sequential(
            nn.Linear(fusion_dim, 256),
            nn.BatchNorm1d(256),
            nn.SiLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.SiLU(),
            nn.Dropout(0.2),
            nn.Linear(128, num_targets)
        )

    def forward(self, left_seq, right_seq):
        # Share weights between left and right inputs
        feat_left = self.encoder(left_seq)   # (Batch, 256)
        feat_right = self.encoder(right_seq) # (Batch, 256)

        if self.fusion_type == "symmetric":
            sum_feat = feat_left + feat_right
            diff_feat = torch.abs(feat_left - feat_right)
            prod_feat = feat_left * feat_right
            fused = torch.cat([sum_feat, diff_feat, prod_feat], dim=1)
        else:
            fused = torch.cat([feat_left, feat_right], dim=1)

        return self.head(fused)

# Modified Head in PairedLegNet:
class PairedLegNetWithGC(nn.Module):
    def __init__(self, in_channels=4, block_channels=[64, 128, 256], num_targets=4):
        super().__init__()
        self.encoder = LegNetEncoder(in_channels=in_channels, block_channels=block_channels)
        feature_dim = block_channels[-1]
        
        # 3 * feature_dim from symmetric fusion + 2 channels for left/right GC content
        fusion_dim = (feature_dim * 3) + 2

        self.head = nn.Sequential(
            nn.Linear(fusion_dim, 256),
            nn.BatchNorm1d(256),
            nn.SiLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.SiLU(),
            nn.Dropout(0.2),
            nn.Linear(128, num_targets)
        )

    def forward(self, left_seq, right_seq):
        # Sum along channel indices 1 and 2 (C and G) and divide by sequence length
        # Shape of left_gc & right_gc becomes (Batch, 1) [2D tensor]
        left_gc = left_seq[:, [1, 2], :].sum(dim=(1, 2)) / left_seq.shape[-1]   # (Batch,)
        right_gc = right_seq[:, [1, 2], :].sum(dim=(1, 2)) / right_seq.shape[-1] # (Batch,)
        
        # Unsqueeze to make shapes (Batch, 1) and concatenate to (Batch, 2)
        left_gc = left_gc.unsqueeze(1)
        right_gc = right_gc.unsqueeze(1)
        gc_features = torch.cat([left_gc, right_gc], dim=1) # (Batch, 2)

        # Encode left and right sequences -> (Batch, 256)
        feat_left = self.encoder(left_seq)
        feat_right = self.encoder(right_seq)

        # Symmetric fusion -> each is (Batch, 256)
        sum_feat = feat_left + feat_right
        diff_feat = torch.abs(feat_left - feat_right)
        prod_feat = feat_left * feat_right
        
        # All tensors are now 2D: (Batch, 256*3 + 2) -> (Batch, 770)
        fused = torch.cat([sum_feat, diff_feat, prod_feat, gc_features], dim=1)

        return self.head(fused)

class PairedLegNetWithContext(nn.Module):
    def __init__(self, in_channels=4, block_channels=[64, 128, 256], num_targets=4):
        super().__init__()
        self.encoder = LegNetEncoder(in_channels=in_channels, block_channels=block_channels)
        feature_dim = block_channels[-1]
        
        # 3 * feature_dim (fusion) + 2 (GC content) + 1 (log distance)
        fusion_dim = (feature_dim * 3) + 2 + 1

        self.head = nn.Sequential(
            nn.Linear(fusion_dim, 256),
            nn.BatchNorm1d(256),
            nn.SiLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.SiLU(),
            nn.Dropout(0.2),
            nn.Linear(128, num_targets)
        )

    def forward(self, left_seq, right_seq, log_distance):
        # 1. Sequence GC features
        left_gc = (left_seq[:, [1, 2], :].sum(dim=(1, 2)) / left_seq.shape[-1]).unsqueeze(1)
        right_gc = (right_seq[:, [1, 2], :].sum(dim=(1, 2)) / right_seq.shape[-1]).unsqueeze(1)
        
        # 2. Sequence representations
        feat_left = self.encoder(left_seq)
        feat_right = self.encoder(right_seq)

        # 3. Symmetric fusion
        sum_feat = feat_left + feat_right
        diff_feat = torch.abs(feat_left - feat_right)
        prod_feat = feat_left * feat_right
        
        # Concatenate sequence features + GC content + Log Distance
        fused = torch.cat([sum_feat, diff_feat, prod_feat, left_gc, right_gc, log_distance], dim=1)

        return self.head(fused)