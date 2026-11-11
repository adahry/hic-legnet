import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np

# =====================================================================
# 1. HELPER FUNCTIONS FOR FASTA & ONE-HOT ENCODING
# =====================================================================

def parse_fasta(fasta_file):
    """
    Parses a FASTA file into a dictionary: {sequence_id: DNA_string}.
    Handles multi-line sequence records cleanly.
    """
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
                current_id = line[1:].split()[0]  # Take ID before any space
                current_seq = []
            else:
                current_seq.append(line.upper())
        if current_id is not None:
            sequences[current_id] = "".join(current_seq)

    return sequences


def dna_to_onehot(seq):
    """
    Converts a DNA string of length L into a (4, L) PyTorch FloatTensor.
    Mapping: A -> [1,0,0,0], C -> [0,1,0,0], G -> [0,0,1,0], T -> [0,0,0,1]
    Ambiguous bases (N, etc.) map to all zeros [0,0,0,0].
    """
    mapping = {
        'A': [1.0, 0.0, 0.0, 0.0],
        'C': [0.0, 1.0, 0.0, 0.0],
        'G': [0.0, 0.0, 1.0, 0.0],
        'T': [0.0, 0.0, 0.0, 1.0]
    }
    
    # Fast vectorized conversion using numpy
    seq_list = [mapping.get(base, [0.0, 0.0, 0.0, 0.0]) for base in seq]
    arr = np.array(seq_list, dtype=np.float32).T  # Shape: (4, L)
    return torch.tensor(arr, dtype=torch.float32)


def reverse_complement_onehot(tensor):
    """
    Computes the reverse complement directly on a 1-hot tensor (4, L).
    Reverse along length axis (dim 1), swap A<->T and C<->G (dim 0).
    """
    # Channel mapping: 0: A, 1: C, 2: G, 3: T
    # Complement mapping flips rows: [3, 2, 1, 0]
    rc_tensor = torch.flip(tensor, dims=[1])
    rc_tensor = rc_tensor[[3, 2, 1, 0], :]
    return rc_tensor


# =====================================================================
# 2. PYTORCH DATASET CLASS
# =====================================================================

class HiCLoopDataset(Dataset):
    """
    PyTorch Dataset for paired Hi-C anchor 200-bp sequences and 4 regression targets.
    """
    def __init__(self, df, fasta_dict, target_cols=None, augment_rc=False):
        """
        Args:
            df (pd.DataFrame): Dataframe containing 'left', 'right' mapping IDs and target columns.
            fasta_dict (dict): Dictionary mapping sequence_id -> DNA string.
            target_cols (list): List of target column names.
            augment_rc (bool): If True, randomly applies reverse-complement augmentation.
        """
        self.df = df.reset_index(drop=True)
        self.fasta_dict = fasta_dict
        self.augment_rc = augment_rc
        
        if target_cols is None:
            self.target_cols = ["NT", "minusATP", "minusRad", "minusATPRAD"]
        else:
            self.target_cols = target_cols

        # Pre-verify that all sequence IDs exist in the FASTA dictionary
        missing_left = set(self.df["left"]) - set(self.fasta_dict.keys())
        missing_right = set(self.df["right"]) - set(self.fasta_dict.keys())
        if missing_left or missing_right:
            raise ValueError(f"Found missing IDs in FASTA dict! Left missing: {len(missing_left)}, Right missing: {len(missing_right)}")

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        
        left_id = row["left"]
        right_id = row["right"]
        
        # 1. Fetch DNA strings
        seq_left_str = self.fasta_dict[left_id]
        seq_right_str = self.fasta_dict[right_id]
        
        # 2. One-hot encode sequences (Shape: 4, 200)
        left_tensor = dna_to_onehot(seq_left_str)
        right_tensor = dna_to_onehot(seq_right_str)
        
        # 3. Optional Reverse Complement Data Augmentation
        if self.augment_rc:
            # Independent 50% chance to flip each anchor
            if torch.rand(1).item() > 0.5:
                left_tensor = reverse_complement_onehot(left_tensor)
            if torch.rand(1).item() > 0.5:
                right_tensor = reverse_complement_onehot(right_tensor)

        # 4. Extract regression target values (Shape: 4,)
        targets = row[self.target_cols].values.astype(np.float32)
        targets_tensor = torch.tensor(targets, dtype=torch.float32)
        
        return left_tensor, right_tensor, targets_tensor


# =====================================================================
# 3. DATALOADER CREATION FACTORY FUNCTION
# =====================================================================

def get_hic_dataloaders(
    mapping_csv, 
    fasta_file, 
    batch_size=64, 
    num_workers=4,
    augment_train_rc=True
):
    """
    Helper function to load data, partition by split column, and return 
    train, val, and test PyTorch DataLoaders.
    """
    print("Parsing FASTA file...")
    fasta_dict = parse_fasta(fasta_file)
    print(f"Loaded {len(fasta_dict)} FASTA records.")

    print("Reading mapping CSV...")
    df = pd.read_csv(mapping_csv)
    
    if "split" not in df.columns:
        raise KeyError("Column 'split' not found in mapping CSV. Make sure you ran the chromosome split logic in R.")

    # Split DataFrames based on R assignment
    train_df = df[df["split"] == "train"]
    val_df   = df[df["split"] == "val"]
    test_df  = df[df["split"] == "test"]

    print(f"Dataset split counts -> Train: {len(train_df)} | Val: {len(val_df)} | Test: {len(test_df)}")

    target_cols = ["NT", "minusATP", "minusRad", "minusATPRAD"]

    # Build Datasets
    train_dataset = HiCLoopDataset(train_df, fasta_dict, target_cols=target_cols, augment_rc=augment_train_rc)
    val_dataset   = HiCLoopDataset(val_df, fasta_dict, target_cols=target_cols, augment_rc=False)
    test_dataset  = HiCLoopDataset(test_df, fasta_dict, target_cols=target_cols, augment_rc=False)

    # Build DataLoaders
    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, 
        num_workers=num_workers, pin_memory=True, drop_last=True
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False, 
        num_workers=num_workers, pin_memory=True
    )
    test_loader = DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False, 
        num_workers=num_workers, pin_memory=True
    )

    return train_loader, val_loader, test_loader