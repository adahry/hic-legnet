import os
import json
import time
import argparse
import inspect
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score


from model import PairedLegNet, PairedLegNetWithGC, PairedLegNetWithContext
from data_loader import get_scaled_hic_dataloaders


# =====================================================================
# 1. METRICS CALCULATOR (PEARSON R & MSE)
# =====================================================================

def compute_metrics_regression(predictions, targets, target_names=None):
    """
    Computes overall and per-target Mean Squared Error (MSE)
    and Pearson Correlation Coefficients (R).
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


def compute_metrics(predictions, targets, target_names=None):
    if target_names is None:
        target_names = ["C1", "C2", "C3", "C4", "C5"]

    labels = list(range(len(target_names)))

    if predictions.ndim == 2:
        pred_classes = np.argmax(predictions, axis=1)
    else:
        pred_classes = predictions.astype(int)

    targets = targets.reshape(-1).astype(int)

    overall_acc = float(accuracy_score(targets, pred_classes))
    macro_f1 = float(f1_score(targets, pred_classes, labels=labels, average="macro", zero_division=0))

    f1_per_class = f1_score(targets, pred_classes, labels=labels, average=None, zero_division=0)
    prec_per_class = precision_score(targets, pred_classes, labels=labels, average=None, zero_division=0)
    rec_per_class = recall_score(targets, pred_classes, labels=labels, average=None, zero_division=0)

    metrics_dict = {
        "overall_accuracy": overall_acc,
        "overall_macro_f1": macro_f1,
    }

    for name, f1_val, p_val, r_val in zip(target_names, f1_per_class, prec_per_class, rec_per_class):
        metrics_dict[f"f1_{name}"] = float(f1_val)
        metrics_dict[f"precision_{name}"] = float(p_val)
        metrics_dict[f"recall_{name}"] = float(r_val)

    return metrics_dict
# =====================================================================
# 2. EARLY STOPPING CLASS
# =====================================================================

class EarlyStopping:
    """
    Stops training if validation score does not improve after patience epochs.
    """
    def __init__(self, patience=10, delta=1e-4, mode="max", save_path="best_model.pt"):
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
# 3. MODEL BUILDER & FORWARD ROUTER
# =====================================================================

def build_model(args, device):
    """
    Dynamically instantiates the requested model variant and passes optional
    architectural flags (pool_type, use_dilation, use_distance) if supported
    by the class constructor.
    """
    model_registry = {
        "base": PairedLegNet,
        "gc": PairedLegNetWithGC,
        "context": PairedLegNetWithContext,
    }
    model_cls = model_registry[args.model]

    # Base arguments shared across models
    candidate_kwargs = {
        "in_channels": 4,
        "block_channels": args.channels,
        "num_targets": 5,
        "dropout": args.dropout,
        "pool_type": args.pool,           # 'attn' or 'avg'
        "use_dilation": args.dilated,     # True or False
        "use_distance": not args.no_dist, # True or False
    }

    # Filter kwargs to only those accepted by model_cls.__init__
    sig = inspect.signature(model_cls.__init__)
    valid_kwargs = {
        k: v for k, v in candidate_kwargs.items()
        if k in sig.parameters
    }

    model = model_cls(**valid_kwargs).to(device)
    print(f"Instantiated {model_cls.__name__} with args: {valid_kwargs}")
    return model


def forward_batch(model, left_seq, right_seq, log_dist, use_distance=True):
    sig = inspect.signature(model.forward)
    if "log_distance" in sig.parameters:
        dist_input = log_dist if use_distance else torch.zeros_like(log_dist)
        return model(left_seq, right_seq, dist_input)
    else:
        return model(left_seq, right_seq)


# =====================================================================
# 4. TRAIN & EVALUATE FUNCTIONS
# =====================================================================

def train_one_epoch(model, dataloader, criterion, optimizer, device, use_distance=True):
    model.train()
    running_loss = 0.0

    for left_seq, right_seq, log_dist, targets in dataloader:
        left_seq = left_seq.to(device)
        right_seq = right_seq.to(device)
        log_dist = log_dist.to(device)
        targets = targets.to(device)

        optimizer.zero_grad()
        predictions = forward_batch(model, left_seq, right_seq, log_dist, use_distance=use_distance)
        loss = criterion(predictions, targets)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        running_loss += loss.item() * left_seq.size(0)

    return running_loss / len(dataloader.dataset)


@torch.no_grad()
def evaluate_scaled(model, dataloader, criterion,  device, target_names, use_distance=True, return_preds=False):
    model.eval()
    running_loss = 0.0
    all_preds_scaled = []
    all_targets_scaled = []

    for left_seq, right_seq, log_dist, targets in dataloader:
        left_seq = left_seq.to(device)
        right_seq = right_seq.to(device)
        log_dist = log_dist.to(device)
        targets = targets.to(device)

        predictions = forward_batch(model, left_seq, right_seq, log_dist, use_distance=use_distance)
        loss = criterion(predictions, targets)

        running_loss += loss.item() * left_seq.size(0)
        all_preds_scaled.append(predictions.cpu().numpy())
        all_targets_scaled.append(targets.cpu().numpy())

    total_loss = running_loss / len(dataloader.dataset)

    preds_raw = np.concatenate(all_preds_scaled, axis=0)
    targets_raw = np.concatenate(all_targets_scaled, axis=0)

    
    metrics = compute_metrics(preds_raw, targets_raw, target_names)
    metrics["loss_scaled"] = total_loss

    if return_preds:
        return metrics, preds_raw, targets_raw
    return metrics


# =====================================================================
# 5. CLI ARGUMENT PARSER & MAIN EXECUTION
# =====================================================================

def parse_args():
    parser = argparse.ArgumentParser(description="Parameterized Siamese LegNet Training Pipeline")

    # Data & Path Arguments
    parser.add_argument("--base_dir", type=str, default="/home/ada_h/hic_mesc_project",
                        help="Root project directory")
    parser.add_argument("--window", type=str, default="200bp", choices=["200bp", "500bp", "1000bp"],
                        help="Sequence window size folder")
    parser.add_argument("--subset", type=str, default="full",
                        help="Dataset subset tag: 'full' or e.g. '100kb_200kb'")
    parser.add_argument("--run_name", type=str, default=None,
                        help="Optional custom name for checkpoint directory")

    # Model Architecture Arguments
    parser.add_argument("--model", type=str, default="base", choices=["base", "gc", "context"],
                        help="Model class: 'base' (seq-only), 'gc' (seq+GC), 'context' (seq+distance)")
    parser.add_argument("--channels", type=int, nargs="+", default=[64, 128, 256],
                        help="Channel progression across LegNet blocks")
    parser.add_argument("--pool", type=str, default="attn", choices=["attn", "avg"],
                        help="Pooling mechanism ('attn' or 'avg')")
    parser.add_argument("--dilated", action="store_true",
                        help="Enable dilated convolutions if supported by model")
    parser.add_argument("--no_dist", action="store_true",
                        help="Disable/zero distance input even when using 'context' model")
    parser.add_argument("--dropout", type=float, default=0.2,
                        help="Dropout probability (increase to 0.3 for smaller distance subsets)")
    parser.add_argument("--loss", type=str, default="cross_entropy", choices=["mse", "huber", "cross_entropy"],
                        help="Loss function: 'mse' (MSELoss) or 'huber' (SmoothL1Loss)")
    parser.add_argument("--huber_beta", type=float, default=1.0,
                        help="Beta threshold for SmoothL1Loss (in Z-score units)")
    # Training Hyperparameters
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-2)
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--no_rc_aug", action="store_true",
                        help="Disable reverse-complement augmentation during training")
    parser.add_argument("--seed", type=int, default=42)

    return parser.parse_args()


def main():
    args = parse_args()

    # Set random seeds for reproducibility
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    # Resolve dataset paths dynamically based on --window and --subset
    data_dir = os.path.join(args.base_dir, f"HiC_LegNet_preprocessing_{args.window}")
    if args.subset == "full":
        mapping_csv = os.path.join(data_dir, "hic_anchor_mapping_and_loops_classification.csv")
        mapping_long_csv = os.path.join(data_dir, "hic_anchor_mapping_long.csv")
    else:
        mapping_csv = os.path.join(data_dir, f"hic_anchor_mapping_{args.subset}_with_zscore_and_loops_classification.csv")
        mapping_long_csv = os.path.join(data_dir, f"hic_anchor_mapping_long_{args.subset}.csv")

    fasta_file = os.path.join(data_dir, "hic_anchor_sequences.fasta")

    # Auto-generate descriptive run name if not explicitly provided
    if args.run_name is None:
        dist_tag = "nodist" if (args.model != "context" or args.no_dist) else "withdist"
        dil_tag = "_dil" if args.dilated else ""
        loss_tag = f"_{args.loss}" if args.loss != "mse" else ""
        args.run_name = f"checkpoints_{args.window}_{args.subset}_{args.model}_{args.pool}{dil_tag}_{dist_tag}{loss_tag}"
    checkpoint_dir = os.path.join(args.base_dir, "model_results", args.run_name)
    os.makedirs(checkpoint_dir, exist_ok=True)

    # Save exact run configuration for reproducibility
    with open(os.path.join(checkpoint_dir, "run_config.json"), "w") as f:
        json.dump(vars(args), f, indent=4)

    best_model_path = os.path.join(checkpoint_dir, "best_paired_legnet.pt")
    #target_names = ["NT", "minusATP", "minusRad", "minusATPRAD"]
    target_names = ["C1", "C2", "C3", "C4", "C5"]
    use_distance = (args.model == "context") and (not args.no_dist)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using compute device: {device}")
    print(f"Dataset CSV:          {mapping_csv}")
    print(f"Checkpoint Dir:       {checkpoint_dir}")
    print(f"Use Distance Input:   {use_distance}\n")

    # 1. Prepare DataLoaders
    train_loader, val_loader, test_loader, class_weights = get_scaled_hic_dataloaders(
        mapping_csv=mapping_csv,
        mapping_long_csv=mapping_long_csv,
        fasta_file=fasta_file,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        augment_train_rc=not args.no_rc_aug
    )

    # 2. Instantiate Model
    model = build_model(args, device)

    # 3. Loss, Optimizer, Scheduler & Early Stopping
    if args.loss == "huber":
        criterion = nn.SmoothL1Loss(beta=args.huber_beta)
    elif args.loss == 'cross_entropy':
        class_weights_tensor = torch.tensor(class_weights, dtype=torch.float32).to(device)
        criterion = nn.CrossEntropyLoss(weight=class_weights_tensor)
    elif args.loss == 'mse':
        criterion = nn.MSELoss()
    else:
        raise ValueError(f"Unsupported loss function: {args.loss}")
    
    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
    early_stopping = EarlyStopping(patience=args.patience, mode="max", save_path=best_model_path)

    print("\n==================================================")
    print(f"STARTING TRAINING LOOP: {args.run_name}")
    print("==================================================")

    history = []

    for epoch in range(1, args.epochs + 1):
        start_time = time.time()

        train_loss = train_one_epoch(
            model, train_loader, criterion, optimizer, device, use_distance=use_distance
        )
        val_metrics = evaluate_scaled(
            model, val_loader, criterion, device, target_names, use_distance=use_distance
        )

        scheduler.step()
        elapsed = time.time() - start_time
        current_lr = optimizer.param_groups[0]["lr"]

        print(
            f"Epoch {epoch:02d}/{args.epochs:02d} [{elapsed:.1f}s] | "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Loss (scaled): {val_metrics['loss_scaled']:.4f} | "
            f"Val F1 Score: {val_metrics['overall_macro_f1']:.4f} | "
            f"LR: {current_lr:.2e}"
        )

        r_str = " | ".join([f"{name}: {val_metrics[f'f1_{name}']:.3f}" for name in target_names])
        print(f"   Per-Target F1 Score -> {r_str}")

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss_scaled": val_metrics["loss_scaled"],
            "val_overall_macro_f1": val_metrics["overall_macro_f1"],
            **{f"val_f1_{n}": val_metrics[f"f1_{n}"] for n in target_names}
        })

        early_stopping(val_metrics["overall_macro_f1"], model)
        if early_stopping.early_stop:
            print("\nEarly stopping triggered. Training stopped.")
            break

    # Save training curve history
    pd.DataFrame(history).to_csv(os.path.join(checkpoint_dir, "training_history.csv"), index=False)

    # =====================================================================
    # 6. FINAL TEST EVALUATION
    # =====================================================================
    print("\n==================================================")
    print("EVALUATING BEST MODEL ON HELD-OUT TEST SET")
    print("==================================================")

    model.load_state_dict(torch.load(best_model_path, map_location=device))
    test_metrics, test_preds, test_targets = evaluate_scaled(
        model, test_loader, criterion, device, target_names,
        use_distance=use_distance, return_preds=True
    )

    print(f"\nTest Accuracy (Overall, raw scale): {test_metrics['overall_accuracy']:.4f}")
    print(f"Test F1 Score (Overall):      {test_metrics['overall_macro_f1']:.4f}\n")

    print("Detailed Test Breakdown:")
    results_summary = []
    for name in target_names:
        p_v = test_metrics[f"precision_{name}"]
        r_v = test_metrics[f"recall_{name}"]
        f1_v = test_metrics[f"f1_{name}"]
        print(f"  - Target '{name}': Precision = {p_v:.4f} | Recall = {r_v:.4f} | F1 Score = {f1_v:.4f}")
        results_summary.append({"Target": name, "Precision": p_v, "Recall": r_v, "F1_Score": f1_v})

    res_df = pd.DataFrame(results_summary)
    res_df.to_csv(os.path.join(checkpoint_dir, "test_metrics_summary.csv"), index=False)
    print(f"\nSaved test metrics to {checkpoint_dir}/test_metrics_summary.csv")


if __name__ == "__main__":
    main()