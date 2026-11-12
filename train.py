import os
import time
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
import numpy as np
import pandas as pd

from model import PairedLegNet, PairedLegNetWithGC, PairedLegNetWithContext
from data_loader import get_scaled_hic_dataloaders

# =====================================================================
# 1. METRICS CALCULATOR (PEARSON R & MSE)
# =====================================================================

def compute_metrics(predictions, targets, target_names=None):
    """
    Computes overall and per-target Mean Squared Error (MSE) 
    and Pearson Correlation Coefficients (R).
    
    predictions: (N, 4) numpy array
    targets:     (N, 4) numpy array
    """
    if target_names is None:
        target_names = ["NT", "minusATP", "minusRad", "minusATPRAD"]

    num_targets = targets.shape[1]
    mse_per_target = np.mean((predictions - targets) ** 2, axis=0)
    overall_mse = float(np.mean(mse_per_target))

    pearson_per_target = []
    for i in range(num_targets):
        pred_i = predictions[:, i]
        true_i = targets[:, i]
        
        # Guard against zero-variance edge cases
        if np.std(pred_i) == 0 or np.std(true_i) == 0:
            r = 0.0
        else:
            r = np.corrcoef(pred_i, true_i)[0, 1]
        pearson_per_target.append(float(r))

    overall_pearson = float(np.mean(pearson_per_target))

    metrics_dict = {
        "overall_mse": overall_mse,
        "overall_pearson": overall_pearson,
    }

    for name, mse_val, r_val in zip(target_names, mse_per_target, pearson_per_target):
        metrics_dict[f"mse_{name}"] = float(mse_val)
        metrics_dict[f"pearson_{name}"] = float(r_val)

    return metrics_dict


# =====================================================================
# 2. EARLY STOPPING CLASS
# =====================================================================

class EarlyStopping:
    """
    Stops training if validation loss (or Pearson R) does not improve 
    after a specified patience period. Saves the best model checkpoint.
    """
    def __init__(self, patience=10, delta=1e-4, mode="max", save_path="best_model.pt"):
        """
        mode: 'max' for Pearson R, 'min' for MSE/Loss.
        """
        self.patience = patience
        self.delta = delta
        self.mode = mode
        self.save_path = save_path
        self.counter = 0
        self.best_score = None
        self.early_stop = False

    def __call__(self, score, model):
        if self.mode == "max":
            is_better = self.best_score is None or score > (self.best_score + self.delta)
        else:
            is_better = self.best_score is None or score < (self.best_score - self.delta)

        if is_better:
            self.best_score = score
            self.save_checkpoint(model)
            self.counter = 0
        else:
            self.counter += 1
            print(f"   [EarlyStopping] No improvement for {self.counter}/{self.patience} epochs.")
            if self.counter >= self.patience:
                self.early_stop = True

    def save_checkpoint(self, model):
        torch.save(model.state_dict(), self.save_path)
        print(f"   [Checkpoint] Best model saved to {self.save_path} (Score: {self.best_score:.4f})")


# =====================================================================
# 3. TRAIN & EVALUATE FUNCTIONS
# =====================================================================

def train_one_epoch(model, dataloader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0

    # In train_one_epoch:
    for left_seq, right_seq, log_dist, targets in dataloader:
        left_seq, right_seq = left_seq.to(device), right_seq.to(device)
        log_dist, targets = log_dist.to(device), targets.to(device)

        optimizer.zero_grad()
        predictions = model(left_seq, right_seq, log_dist)
        loss = criterion(predictions, targets)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        running_loss += loss.item() * left_seq.size(0)

    epoch_loss = running_loss / len(dataloader.dataset)
    return epoch_loss


@torch.no_grad()
def evaluate(model, dataloader, criterion, device, target_names):
    model.eval()
    running_loss = 0.0
    all_preds = []
    all_targets = []

    for left_seq, right_seq, log_dist, targets in dataloader:
        left_seq = left_seq.to(device)
        right_seq = right_seq.to(device)
        log_dist = log_dist.to(device)
        targets = targets.to(device)

        predictions = model(left_seq, right_seq, log_dist)
        loss = criterion(predictions, targets)

        running_loss += loss.item() * left_seq.size(0)
        all_preds.append(predictions.cpu().numpy())
        all_targets.append(targets.cpu().numpy())

    total_loss = running_loss / len(dataloader.dataset)
    all_preds = np.concatenate(all_preds, axis=0)
    all_targets = np.concatenate(all_targets, axis=0)

    metrics = compute_metrics(all_preds, all_targets, target_names)
    metrics["val_loss"] = total_loss
    return metrics, all_preds, all_targets

@torch.no_grad()
def evaluate_scaled(model, dataloader, criterion, scaler, device, target_names):
    model.eval()
    running_loss = 0.0
    all_preds_scaled = []
    all_targets_scaled = []

    for left_seq, right_seq, log_dist, targets in dataloader:
        left_seq = left_seq.to(device)
        right_seq = right_seq.to(device)
        log_dist = log_dist.to(device)
        targets = targets.to(device)

        predictions = model(left_seq, right_seq, log_dist)
        loss = criterion(predictions, targets)

        running_loss += loss.item() * left_seq.size(0)
        all_preds_scaled.append(predictions.cpu().numpy())
        all_targets_scaled.append(targets.cpu().numpy())

    total_loss = running_loss / len(dataloader.dataset)
    
    # 1. Concatenate scaled predictions
    preds_scaled = np.concatenate(all_preds_scaled, axis=0)
    targets_scaled = np.concatenate(all_targets_scaled, axis=0)

    # 2. Inverse-transform back to raw scale for true evaluation metrics
    preds_raw = scaler.inverse_transform(preds_scaled)
    targets_raw = scaler.inverse_transform(targets_scaled)

    # 3. Compute Pearson R on raw scale (or scaled scale—Pearson is scale-invariant!)
    metrics = compute_metrics(preds_raw, targets_raw, target_names)
    metrics["val_loss"] = total_loss # Loss in Z-score normalized space
    
    return metrics

# =====================================================================
# 4. MAIN TRAINING EXECUTION
# =====================================================================

def main():
    # Pipeline configurations
    MAPPING_CSV = "/home/ada_h/hic_mesc_project/HiC_LegNet_preprocessing_200bp/hic_anchor_mapping.csv"
    MAPPING_CSV_LONG = "/home/ada_h/hic_mesc_project/HiC_LegNet_preprocessing_200bp/hic_anchor_mapping_long.csv"
    FASTA_FILE  = "/home/ada_h/hic_mesc_project/HiC_LegNet_preprocessing_200bp/hic_anchor_sequences.fasta"
    CHECKPOINT_DIR = "/home/ada_h/hic_mesc_project/model_results/checkpoints_200bp_new_gc_adjusted_target_scaled_distance"
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)

    BEST_MODEL_PATH = os.path.join(CHECKPOINT_DIR, "best_paired_legnet.pt")
    TARGET_NAMES = ["NT", "minusATP", "minusRad", "minusATPRAD"]

    # Hyperparameters
    BATCH_SIZE = 64
    EPOCHS = 60
    LEARNING_RATE = 1e-3
    WEIGHT_DECAY = 1e-2
    PATIENCE = 12
    NUM_WORKERS = 4

    # Setup hardware device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using compute device: {device}")

    # 1. Prepare DataLoaders
    train_loader, val_loader, test_loader, scaler = get_scaled_hic_dataloaders(
        mapping_csv=MAPPING_CSV,
        mapping_long_csv=MAPPING_CSV_LONG,
        fasta_file=FASTA_FILE,
        batch_size=BATCH_SIZE,
        num_workers=NUM_WORKERS,
        augment_train_rc=True
    )

    # 2. Instantiate Model
    model = PairedLegNetWithContext(
        in_channels=4, 
        block_channels=[64, 128, 256], 
        num_targets=4
    ).to(device)

    # 3. Loss, Optimizer, Scheduler & Early Stopping
    criterion = nn.MSELoss()
    optimizer = AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-6)
    
    # We track Pearson R on Validation for Early Stopping (mode='max')
    early_stopping = EarlyStopping(patience=PATIENCE, mode="max", save_path=BEST_MODEL_PATH)

    print("\n==================================================")
    print("STARTING TRAINING LOOP")
    print("==================================================")

    for epoch in range(1, EPOCHS + 1):
        start_time = time.time()

        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_metrics = evaluate_scaled(model, val_loader, criterion, scaler, device, TARGET_NAMES)
        
        scheduler.step()
        elapsed = time.time() - start_time

        current_lr = optimizer.param_groups[0]["lr"]

        print(
            f"Epoch {epoch:02d}/{EPOCHS:02d} [{elapsed:.1f}s] | "
            f"Train MSE: {train_loss:.4f} | "
            f"Val MSE: {val_metrics['val_loss']:.4f} | "
            f"Val Pearson R: {val_metrics['overall_pearson']:.4f} | "
            f"LR: {current_lr:.2e}"
        )

        # Monitor individual targets
        r_str = " | ".join([f"{name}: {val_metrics[f'pearson_{name}']:.3f}" for name in TARGET_NAMES])
        print(f"   Per-Target Pearson R -> {r_str}")

        # Check early stopping condition against overall validation Pearson R
        early_stopping(val_metrics["overall_pearson"], model)
        if early_stopping.early_stop:
            print("\nEarly stopping triggered. Training stopped.")
            break

    # =====================================================================
    # 5. FINAL TEST EVALUATION
    # =====================================================================
    print("\n==================================================")
    print("EVALUATING BEST MODEL ON HELD-OUT TEST SET")
    print("==================================================")

    # Load top performing weights
    model.load_state_dict(torch.load(BEST_MODEL_PATH))
    test_metrics, test_preds, test_targets = evaluate(model, test_loader, criterion, device, TARGET_NAMES)

    print(f"\nTest MSE (Overall):       {test_metrics['overall_mse']:.4f}")
    print(f"Test Pearson R (Overall): {test_metrics['overall_pearson']:.4f}\n")

    print("Detailed Test Breakdown:")
    results_summary = []
    for name in TARGET_NAMES:
        mse_v = test_metrics[f"mse_{name}"]
        r_v = test_metrics[f"pearson_{name}"]
        print(f"  - Target '{name}': MSE = {mse_v:.4f} | Pearson R = {r_v:.4f}")
        results_summary.append({"Target": name, "MSE": mse_v, "Pearson_R": r_v})

    # Save test results table
    res_df = pd.DataFrame(results_summary)
    res_df.to_csv(os.path.join(CHECKPOINT_DIR, "test_metrics_summary.csv"), index=False)
    print(f"\nSaved test metrics to {CHECKPOINT_DIR}/test_metrics_summary.csv")


if __name__ == "__main__":
    main()