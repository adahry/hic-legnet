import os
import torch
import torch.nn as nn
import numpy as np
import pandas as pd

from model import PairedLegNet
from data_loader import get_hic_dataloaders
from train import compute_metrics

# =====================================================================
# 1. MASKING EVALUATION FUNCTION
# =====================================================================

@torch.no_grad()
def evaluate_with_masking(model, dataloader, criterion, device, target_names, core_win=200):
    """
    Evaluates the model under 3 conditions:
      1. Intact (Full 1000 bp input)
      2. Flanks Masked (Zero out everything outside central core_win)
      3. Center Masked (Zero out central core_win, keep flanks)
    """
    model.eval()

    outputs_dict = {
        "intact": {"preds": [], "targets": []},
        "flanks_masked": {"preds": [], "targets": []},
        "center_masked": {"preds": [], "targets": []}
    }

    for left_seq, right_seq, targets in dataloader:
        left_seq = left_seq.to(device)   # Shape: (B, 4, L)
        right_seq = right_seq.to(device) # Shape: (B, 4, L)
        targets_np = targets.numpy()

        seq_len = left_seq.size(-1)
        
        # Calculate central core boundaries
        start_idx = (seq_len - core_win) // 2
        end_idx = start_idx + core_win

        # -------------------------------------------------------------
        # Condition 1: Intact (Original 1000 bp)
        # -------------------------------------------------------------
        preds_intact = model(left_seq, right_seq).cpu().numpy()
        outputs_dict["intact"]["preds"].append(preds_intact)
        outputs_dict["intact"]["targets"].append(targets_np)

        # -------------------------------------------------------------
        # Condition 2: Flanks Masked (Zero out flanks, keep center 200 bp)
        # -------------------------------------------------------------
        left_flanks_masked = left_seq.clone()
        right_flanks_masked = right_seq.clone()

        # Zero out 0:start_idx and end_idx:L
        left_flanks_masked[:, :, :start_idx] = 0.0
        left_flanks_masked[:, :, end_idx:] = 0.0
        right_flanks_masked[:, :, :start_idx] = 0.0
        right_flanks_masked[:, :, end_idx:] = 0.0

        preds_flanks_masked = model(left_flanks_masked, right_flanks_masked).cpu().numpy()
        outputs_dict["flanks_masked"]["preds"].append(preds_flanks_masked)
        outputs_dict["flanks_masked"]["targets"].append(targets_np)

        # -------------------------------------------------------------
        # Condition 3: Center Masked (Zero out center 200 bp, keep flanks)
        # -------------------------------------------------------------
        left_center_masked = left_seq.clone()
        right_center_masked = right_seq.clone()

        # Zero out central window
        left_center_masked[:, :, start_idx:end_idx] = 0.0
        right_center_masked[:, :, start_idx:end_idx] = 0.0

        preds_center_masked = model(left_center_masked, right_center_masked).cpu().numpy()
        outputs_dict["center_masked"]["preds"].append(preds_center_masked)
        outputs_dict["center_masked"]["targets"].append(targets_np)

    # -------------------------------------------------------------
    # Compute and Aggregate Metrics
    # -------------------------------------------------------------
    results = {}
    
    for cond_name, data in outputs_dict.items():
        all_preds = np.concatenate(data["preds"], axis=0)
        all_targets = np.concatenate(data["targets"], axis=0)
        
        metrics = compute_metrics(all_preds, all_targets, target_names)
        results[cond_name] = metrics

    return results


# =====================================================================
# 2. MAIN EXECUTION & SUMMARY REPORT
# =====================================================================

def main():
    # File Paths (Set to your 1000 bp dataset outputs)
    MAPPING_CSV = "/home/ada_h/hic_mesc_project/HiC_LegNet_preprocessing_1000bp/hic_anchor_mapping.csv"
    FASTA_FILE  = "/home/ada_h/hic_mesc_project/HiC_LegNet_preprocessing_1000bp/hic_anchor_sequences.fasta"
    MODEL_PATH  = "/home/ada_h/hic_mesc_project/model_results/checkpoints_1000bp_attention_pooling_dilatation/best_paired_legnet.pt"

    TARGET_NAMES = ["NT", "minusATP", "minusRad", "minusATPRAD"]
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load 1000 bp DataLoaders
    _, _, test_loader = get_hic_dataloaders(
        mapping_csv=MAPPING_CSV,
        fasta_file=FASTA_FILE,
        batch_size=64,
        num_workers=2,
        augment_train_rc=False
    )

    # Instantiate and load trained model
    model = PairedLegNet(
        in_channels=4,
        block_channels=[64, 128, 256],
        num_targets=4,
        fusion_type="symmetric"
    ).to(device)

    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Model checkpoint not found at {MODEL_PATH}")

    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    print(f"Loaded weights from: {MODEL_PATH}")

    print("\n==================================================")
    print("RUNNING SEQUENCE MASKING ABLATION (CORE 200 BP)")
    print("==================================================")

    criterion = nn.MSELoss()
    results = evaluate_with_masking(model, test_loader, criterion, device, TARGET_NAMES, core_win=200)

    # Compile Results Table
    summary_rows = []
    for cond_name, metrics in results.items():
        row = {
            "Condition": cond_name,
            "Overall_Pearson_R": metrics["overall_pearson"],
            "Overall_MSE": metrics["overall_mse"],
        }
        for target in TARGET_NAMES:
            row[f"R_{target}"] = metrics[f"pearson_{target}"]
        summary_rows.append(row)

    df_res = pd.DataFrame(summary_rows)
    print("\n", df_res.to_string(index=False))

    # Diagnostic Interpretation
    r_intact = results["intact"]["overall_pearson"]
    r_flanks_masked = results["flanks_masked"]["overall_pearson"]
    r_center_masked = results["center_masked"]["overall_pearson"]

    print("\n==================================================")
    print("DIAGNOSTIC VERDICT")
    print("==================================================")
    print(f"1. Intact 1000 bp Pearson R:            {r_intact:.4f}")
    print(f"2. Only Center 200 bp Pearson R:         {r_flanks_masked:.4f}")
    print(f"3. Only Flanks (Center Masked) Pearson R:{r_center_masked:.4f}")
    
    diff_core = abs(r_intact - r_flanks_masked)
    if diff_core < 0.02:
        print("\n-> CONCLUSION: Flanking regions contribute NO extra predictive value.")
        print("   The central 200 bp sequence around the ATAC summit contains 100% of the learned signal.")
    else:
        print("\n-> CONCLUSION: Flanking sequence provides functional information to the model.")

if __name__ == "__main__":
    main()