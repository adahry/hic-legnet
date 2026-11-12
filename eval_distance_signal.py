import os
import torch
import torch.nn as nn
import numpy as np
import pandas as pd

from model import PairedLegNetWithContext  # Adjust import based on your model file
from data_loader import get_scaled_hic_dataloaders
from train import compute_metrics

@torch.no_grad()
def evaluate_condition(model, dataloader, scaler, device, target_names, mode="intact"):
    """
    Evaluates the model under different ablation modes:
    - 'intact':          Original sequences + original distance
    - 'distance_zeroed': Original sequences + mean dataset log_distance
    - 'sequence_zeroed': Zeroed sequence tensors (0.0) + original distance
    """
    model.eval()
    all_preds_scaled = []
    all_targets_scaled = []

    # Pre-calculate mean log_distance for distance masking baseline
    if mode == "distance_zeroed":
        all_dists = [dist.numpy() for _, _, dist, _ in dataloader]
        mean_log_dist = float(np.mean(np.concatenate(all_dists, axis=0)))

    for left_seq, right_seq, log_dist, targets in dataloader:
        left_seq = left_seq.to(device)
        right_seq = right_seq.to(device)
        log_dist = log_dist.to(device)
        targets = targets.to(device)

        if mode == "distance_zeroed":
            # Override distance with global mean distance tensor
            eval_dist = torch.full_like(log_dist, fill_value=mean_log_dist)
            eval_left, eval_right = left_seq, right_seq
        elif mode == "sequence_zeroed":
            # Override sequences with zeros, keep true distance
            eval_left = torch.zeros_like(left_seq)
            eval_right = torch.zeros_like(right_seq)
            eval_dist = log_dist
        else:
            # Intact baseline
            eval_left, eval_right, eval_dist = left_seq, right_seq, log_dist

        predictions = model(eval_left, eval_right, eval_dist)

        all_preds_scaled.append(predictions.cpu().numpy())
        all_targets_scaled.append(targets.cpu().numpy())

    preds_scaled = np.concatenate(all_preds_scaled, axis=0)
    targets_scaled = np.concatenate(all_targets_scaled, axis=0)

    # Inverse-transform predictions and targets back to raw scale
    preds_raw = scaler.inverse_transform(preds_scaled)
    targets_raw = scaler.inverse_transform(targets_scaled)

    metrics = compute_metrics(preds_raw, targets_raw, target_names)
    return metrics


def main():
    MAPPING_CSV      = "/home/ada_h/hic_mesc_project/HiC_LegNet_preprocessing_200bp/hic_anchor_mapping.csv"
    MAPPING_LONG_CSV = "/home/ada_h/hic_mesc_project/HiC_LegNet_preprocessing_200bp/hic_anchor_mapping_long.csv"
    FASTA_FILE       = "/home/ada_h/hic_mesc_project/HiC_LegNet_preprocessing_200bp/hic_anchor_sequences.fasta"
    CHECKPOINT_PATH  = "/home/ada_h/hic_mesc_project/model_results/checkpoints_200bp_new_gc_adjusted_target_scaled_distance/best_paired_legnet.pt"
    
    TARGET_NAMES = ["NT", "minusATP", "minusRad", "minusATPRAD"]
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Load Data
    _, _, test_loader, scaler = get_scaled_hic_dataloaders(
        mapping_csv=MAPPING_CSV,
        mapping_long_csv=MAPPING_LONG_CSV,
        fasta_file=FASTA_FILE,
        batch_size=64,
        num_workers=4,
        augment_train_rc=False
    )

    # 2. Load Model
    model = PairedLegNetWithContext(
        in_channels=4,
        block_channels=[64, 128, 256],
        num_targets=4
    ).to(DEVICE)
    
    model.load_state_dict(torch.load(CHECKPOINT_PATH, map_location=DEVICE))
    print(f"Loaded weights from {CHECKPOINT_PATH}")

    # 3. Run Ablation Suite
    modes = ["intact", "distance_zeroed", "sequence_zeroed"]
    results = []

    print("\n==================================================")
    print("RUNNING DISTANCE & SEQUENCE ABLATION DIAGNOSTICS")
    print("==================================================")

    for mode in modes:
        metrics = evaluate_condition(model, test_loader, scaler, DEVICE, TARGET_NAMES, mode=mode)
        row = {
            "Condition": mode,
            "Overall_Pearson_R": metrics["overall_pearson"],
            "Overall_MSE": metrics["overall_mse"],
            "R_NT": metrics["pearson_NT"],
            "R_minusATP": metrics["pearson_minusATP"],
            "R_minusRad": metrics["pearson_minusRad"],
            "R_minusATPRAD": metrics["pearson_minusATPRAD"]
        }
        results.append(row)

    # 4. Print Summary Table
    df_results = pd.DataFrame(results)
    print("\n", df_results.to_string(index=False))

    print("\n==================================================")
    print("DIAGNOSTIC VERDICT SUMMARY")
    print("==================================================")
    r_intact = df_results.loc[df_results["Condition"] == "intact", "Overall_Pearson_R"].values[0]
    r_no_dist = df_results.loc[df_results["Condition"] == "distance_zeroed", "Overall_Pearson_R"].values[0]
    r_no_seq = df_results.loc[df_results["Condition"] == "sequence_zeroed", "Overall_Pearson_R"].values[0]

    print(f"1. Intact (Seq + Distance) Pearson R:  {r_intact:.4f}")
    print(f"2. Distance Zeroed (Seq Only) Pearson R: {r_no_dist:.4f}")
    print(f"3. Sequence Zeroed (Dist Only) Pearson R: {r_no_seq:.4f}")


if __name__ == "__main__":
    main()