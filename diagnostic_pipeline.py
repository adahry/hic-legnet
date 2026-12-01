import glob
import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

import data_loader
import model as model_module

# ==============================================================================
# CONFIG
# ==============================================================================
DATA_DIR = "/home/ada_h/hic_mesc_project/HiC_LegNet_preprocessing_1000bp"
CSV_PATH = os.path.join(DATA_DIR, "hic_anchor_mapping_and_loops_classification.csv")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Auto-detect the FASTA file in DATA_DIR
fasta_candidates = glob.glob(os.path.join(DATA_DIR, "*.fa")) + glob.glob(os.path.join(DATA_DIR, "*.fasta"))
if not fasta_candidates:
    raise FileNotFoundError(f"No .fa or .fasta file found in {DATA_DIR}")
FASTA_PATH = fasta_candidates[0]

print(f"Device:     {DEVICE}")
print(f"CSV Path:   {CSV_PATH}")
print(f"FASTA Path: {FASTA_PATH}")

# ==============================================================================
# 1. LOAD DATA USING YOUR EXACT DATA_LOADER FUNCTIONS
# ==============================================================================
df = pd.read_csv(CSV_PATH)
train_df = df[df["split"] == "train"].copy()
fasta_dict = data_loader.parse_fasta(FASTA_PATH)

print(f"Loaded train rows: {len(train_df)} | FASTA entries: {len(fasta_dict)}")

train_ds = data_loader.HiCLoopDataset(
    df=train_df,
    fasta_dict=fasta_dict,
    label_col="class_label",
    augment_rc=False,
)

loader = DataLoader(train_ds, batch_size=128, shuffle=True)
batch = next(iter(loader))

# Unpack batch (supports (left, right, label) or (left, right, dist, label))
left_seq = batch[0].to(DEVICE)
right_seq = batch[1].to(DEVICE)
labels = batch[-1].to(DEVICE)

# ==============================================================================
# CHECK 1: TENSOR SHAPES, ONE-HOT SUMS, GC CONTENT & LABEL DTYPES
# ==============================================================================
print("\n" + "=" * 60)
print("CHECK 1: TENSOR & ONE-HOT INTEGRITY")
print("=" * 60)
print(f"left_seq shape:  {tuple(left_seq.shape)} | dtype: {left_seq.dtype}")
print(f"right_seq shape: {tuple(right_seq.shape)} | dtype: {right_seq.dtype}")
print(f"labels shape:    {tuple(labels.shape)} | dtype: {labels.dtype}")

assert left_seq.ndim == 3 and left_seq.shape[1] == 4, (
    f"BUG FOUND: Expected (B, 4, L), got {tuple(left_seq.shape)}!"
)

left_pos_sums = left_seq.sum(dim=1)
zero_bases_frac = (left_pos_sums == 0).float().mean().item()
print(f"Fraction of all-zero (N / missing FASTA) positions: {zero_bases_frac:.4f}")
if zero_bases_frac > 0.5:
    print(">>> CRITICAL BUG: >50% of bases are all-zero! Check FASTA header keys vs CSV IDs.")

left_gc = left_seq[:, [1, 2], :].sum(dim=(1, 2)) / left_seq.shape[-1]
print(f"Left GC content -> mean: {left_gc.mean().item():.4f}, std: {left_gc.std().item():.4f}, min: {left_gc.min().item():.4f}, max: {left_gc.max().item():.4f}")
print(f"Unique labels in batch: {torch.unique(labels).tolist()}")

# ==============================================================================
# CHECK 2: GRADIENT FLOW & ZERO-GRADIENT LAYER AUDIT
# ==============================================================================
print("\n" + "=" * 60)
print("CHECK 2: GRADIENT FLOW AUDIT")
print("=" * 60)
net = model_module.PairedLegNetWithGC(
    in_channels=4,
    block_channels=[64, 128, 256],
    num_targets=5,
    dropout=0.0,
    pool_type="attn",
    use_dilation=True,
).to(DEVICE)

net.train()
criterion = nn.CrossEntropyLoss()
logits = net(left_seq, right_seq)
loss = criterion(logits, labels)
loss.backward()

dead_layers = [
    name for name, param in net.named_parameters()
    if param.requires_grad and (param.grad is None or param.grad.abs().max().item() == 0.0)
]

print(f"Initial logits std across samples: {logits.std(dim=0).detach().cpu().numpy().round(4)}")
print(f"Parameters with ZERO/None gradient: {len(dead_layers)}")
if dead_layers:
    print(">>> DEAD LAYERS:", dead_layers[:10])
else:
    print("All layers receiving non-zero gradients.")

# ==============================================================================
# CHECK 3: 1-BATCH MEMORIZATION TEST (100 STEPS)
# ==============================================================================
print("\n" + "=" * 60)
print("CHECK 3: 1-BATCH OVERFIT TEST (100 STEPS)")
print("=" * 60)
net_overfit = model_module.PairedLegNetWithGC(
    in_channels=4,
    block_channels=[64, 128, 256],
    num_targets=5,
    dropout=0.0,
    pool_type="attn",
    use_dilation=True,
).to(DEVICE)

opt = torch.optim.AdamW(net_overfit.parameters(), lr=1e-3, weight_decay=0.0)
net_overfit.train()

for step in range(1, 101):
    opt.zero_grad()
    out = net_overfit(left_seq, right_seq)
    l = criterion(out, labels)
    l.backward()
    opt.step()
    if step in {1, 10, 25, 50, 100}:
        acc = (out.argmax(dim=1) == labels).float().mean().item()
        print(f"Step {step:3d} | Loss: {l.item():.4f} | Batch Acc: {acc:.4f}")

# ==============================================================================
# CHECK 4: FAST 4-MER + GC LINEAR BASELINE ON LOADED TENSORS (10,000 LOOPS)
# ==============================================================================
print("\n" + "=" * 60)
print("CHECK 4: NON-NEURAL 4-MER + GC BASELINE (10,000 LOOPS)")
print("=" * 60)
def extract_kmer_features(seq_batch_cpu):
    B, _, L = seq_batch_cpu.shape
    base_idx = seq_batch_cpu.argmax(dim=1).numpy()
    kmer_idx = (
        base_idx[:, :-3] * 64
        + base_idx[:, 1:-2] * 16
        + base_idx[:, 2:-1] * 4
        + base_idx[:, 3:]
    )
    feats = np.zeros((B, 256), dtype=np.float32)
    for i in range(B):
        feats[i] = np.bincount(kmer_idx[i], minlength=256) / max(1, L - 3)
    return feats

X_list, y_list = [], []
for i, b in enumerate(loader):
    l_f = extract_kmer_features(b[0])
    r_f = extract_kmer_features(b[1])
    X_list.append(np.hstack([l_f + r_f, np.abs(l_f - r_f)]))
    y_list.append(b[-1].numpy())
    if (i + 1) * 128 >= 10000:
        break

X_all = np.vstack(X_list)
y_all = np.concatenate(y_list)
split_idx = int(0.8 * len(X_all))
X_tr, X_te = X_all[:split_idx], X_all[split_idx:]
y_tr, y_te = y_all[:split_idx], y_all[split_idx:]

clf = LogisticRegression(max_iter=500, class_weight="balanced")
clf.fit(X_tr, y_tr)
preds = clf.predict(X_te)
print(f"4-mer LogReg (8k train / 2k val) -> Acc: {accuracy_score(y_te, preds):.4f} | Macro F1: {f1_score(y_te, preds, average='macro'):.4f}")