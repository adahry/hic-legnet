import torch
from model import PairedLegNet
from data_loader import get_hic_dataloaders

# Paths from your R output directory
MAPPING_CSV = "/home/ada_h/hic_mesc_project/HiC_LegNet_preprocessing_500bp/hic_anchor_mapping.csv"
FASTA_FILE  = "/home/ada_h/hic_mesc_project/HiC_LegNet_preprocessing_500bp/hic_anchor_sequences.fasta"

if __name__ == "__main__":
    # 1. Create DataLoaders
    train_loader, val_loader, test_loader = get_hic_dataloaders(
        mapping_csv=MAPPING_CSV,
        fasta_file=FASTA_FILE,
        batch_size=64,
        num_workers=2,
        augment_train_rc=True
    )

    # 2. Instantiate Model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = PairedLegNet(in_channels=4, num_targets=4, fusion_type="symmetric").to(device)

    # 3. Test a single mini-batch
    for left_seq, right_seq, targets in train_loader:
        left_seq = left_seq.to(device)   # Shape: (64, 4, 200)
        right_seq = right_seq.to(device) # Shape: (64, 4, 200)
        targets = targets.to(device)     # Shape: (64, 4)

        # Forward pass
        outputs = model(left_seq, right_seq) # Shape: (64, 4)

        print("\n--- SANITY CHECK PASSED ---")
        print(f"Left batch tensor shape:  {left_seq.shape}")
        print(f"Right batch tensor shape: {right_seq.shape}")
        print(f"Target batch shape:       {targets.shape}")
        print(f"Model prediction shape:   {outputs.shape}")
        break