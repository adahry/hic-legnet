import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

# =====================================================================
# 1. FASTA & ONE-HOT HELPERS
# =====================================================================

def parse_fasta(fasta_file):
    sequences = {}
    current_id = None
    current_seq = []
    with open(fasta_file, 'r') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if current_id is not None:
                    sequences[current_id] = "".join(current_seq)
                current_id = line[1:].split()[0]
                current_seq = []
            else:
                current_seq.append(line.upper())
        if current_id is not None:
            sequences[current_id] = "".join(current_seq)
    return sequences


def dna_to_onehot(seq):
    mapping = {
        'A': [1.0, 0.0, 0.0, 0.0],
        'C': [0.0, 1.0, 0.0, 0.0],
        'G': [0.0, 0.0, 1.0, 0.0],
        'T': [0.0, 0.0, 0.0, 1.0]
    }
    seq_list = [mapping.get(base, [0.0, 0.0, 0.0, 0.0]) for base in seq]
    arr = np.array(seq_list, dtype=np.float32).T # Shape: (4, L)
    return torch.tensor(arr, dtype=torch.float32)


def reverse_complement_onehot(tensor):
    rc_tensor = torch.flip(tensor, dims=[1])
    rc_tensor = rc_tensor[[3, 2, 1, 0], :]
    return rc_tensor


# =====================================================================
# 2. TARGET TRANSFORM SCALER (LOG1P + Z-SCORE)
# =====================================================================

class TargetScaler:
    """
    Applies log1p followed by Z-score standardization:
    y_scaled = (log1p(y) - mean) / std
    """
    def __init__(self):
        self.means = None
        self.stds = None
        self.is_fitted = False

    def fit(self, targets_array):
        """Fit scaler using ONLY training data targets array (N, 3)."""
        log_targets = np.log1p(np.maximum(0, targets_array))
        self.means = np.mean(log_targets, axis=0)
        self.stds = np.std(log_targets, axis=0) + 1e-8 # Avoid division by zero
        self.is_fitted = True

    def transform(self, targets_array):
        if not self.is_fitted:
            raise RuntimeError("TargetScaler must be fitted on training data before calling transform()!")
        log_targets = np.log1p(np.maximum(0, targets_array))
        return (log_targets - self.means) / self.stds

    def inverse_transform(self, scaled_targets_array):
        """Reverts predictions back to original target scale for evaluation."""
        log_targets = (scaled_targets_array * self.stds) + self.means
        return np.expm1(log_targets)


# =====================================================================
# 3. DATASET CLASS
# =====================================================================
class ScaledHiCLoopDataset(Dataset):
    def __init__(self, df, fasta_dict, scaler, target_cols=None, augment_rc=False):
        self.df = df.reset_index(drop=True)
        self.fasta_dict = fasta_dict
        self.scaler = scaler
        self.augment_rc = augment_rc

        if target_cols is None:
            self.target_cols = ["NT", "minusATP", "minusRad", "minusATPRAD"]
        else:
            self.target_cols = target_cols

        raw_targets = self.df[self.target_cols].values.astype(np.float32)
        self.scaled_targets = self.scaler.transform(raw_targets)

        # Pre-extract log distances as a float32 numpy array
        self.log_distances = self.df["log_distance"].values.astype(np.float32)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        
        left_tensor = dna_to_onehot(self.fasta_dict[row["left"]])
        right_tensor = dna_to_onehot(self.fasta_dict[row["right"]])

        if self.augment_rc:
            if torch.rand(1).item() > 0.5:
                left_tensor = reverse_complement_onehot(left_tensor)
            if torch.rand(1).item() > 0.5:
                right_tensor = reverse_complement_onehot(right_tensor)

        # FIX: Access the pre-calculated log_distance directly by index
        dist_tensor = torch.tensor([self.log_distances[idx]], dtype=torch.float32)
        targets_tensor = torch.tensor(self.scaled_targets[idx], dtype=torch.float32)
        
        return left_tensor, right_tensor, dist_tensor, targets_tensor

# =====================================================================
# 4. DATALOADER FACTORY FUNCTION
# =====================================================================

def get_scaled_hic_dataloaders(
    mapping_csv,
    mapping_long_csv, 
    fasta_file, 
    batch_size=64, 
    num_workers=4,
    augment_train_rc=True
):
    print("Parsing FASTA file...")
    fasta_dict = parse_fasta(fasta_file)

    print("Reading mapping CSV...")
    df = pd.read_csv(mapping_csv)

    df_wide = pd.read_csv(mapping_csv)

    # Load long mapping table (has bed_start coordinates)
    df_long = pd.read_csv(mapping_long_csv)

    # 1. Pivot long table to get left and right coordinates on the same row
    coords = df_long.pivot(index="loop_id", columns="side", values="bed_start").reset_index()

    # 2. Compute genomic distance
    coords["distance_bp"] = (coords["right"] - coords["left"]).abs()
    coords["log_distance"] = np.log10(coords["distance_bp"] + 1.0)

    # 3. Merge log_distance directly into your wide dataframe
    df = pd.merge(df_wide, coords[["loop_id", "log_distance"]], on="loop_id", how="left")
    target_cols = ["minusATP", "minusRad", "minusATPRAD"]
    epsilon = 1e-8

    #df[target_cols] = np.log2((df[target_cols] + epsilon).div(df["NT"] + epsilon, axis=0))
    df[target_cols] = df[target_cols].sub(df["NT"], axis=0)
    train_df = df[df["split"] == "train"].reset_index(drop=True)
    val_df   = df[df["split"] == "val"].reset_index(drop=True)
    test_df  = df[df["split"] == "test"].reset_index(drop=True)

    # Fit scaler STRICTLY on training split targets
    scaler = TargetScaler()
    train_raw_targets = train_df[target_cols].values.astype(np.float32)
    scaler.fit(train_raw_targets)

    print(f"Target Scaler fitted on Train. Means: {scaler.means.round(4)}, Stds: {scaler.stds.round(4)}")

    # Instantiate datasets with shared fitted scaler
    train_dataset = ScaledHiCLoopDataset(train_df, fasta_dict, scaler, target_cols, augment_rc=augment_train_rc)
    val_dataset   = ScaledHiCLoopDataset(val_df, fasta_dict, scaler, target_cols, augment_rc=False)
    test_dataset  = ScaledHiCLoopDataset(test_df, fasta_dict, scaler, target_cols, augment_rc=False)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True, drop_last=True)
    val_loader   = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    test_loader  = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)

    return train_loader, val_loader, test_loader, scaler