import os
import json
import time
import argparse
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

from ankita_model import SiameseAkita10kbMultiTask
from track_training import ExperimentTracker


class MultiRes10kbLoopDataset(Dataset):
    def __init__(self, df, dna_dict, atac_dict, reg_targets=None, augment_rc=False, augment_swap=False):
        self.left_keys = df["left_key"].values
        self.right_keys = df["right_key"].values
        self.log_dist = df["log_distance"].values.astype(np.float32)
        self.labels = df["label_idx"].values.astype(np.int64)
        self.reg_targets = reg_targets.astype(np.float32) if reg_targets is not None else None
        self.dna_dict = dna_dict
        self.atac_dict = atac_dict
        self.augment_rc = augment_rc
        self.augment_swap = augment_swap

    def __len__(self):
        return len(self.labels)

    @staticmethod
    def _build_1bp_tensor(dna, atac, do_rc=False):
        # dna: (4, 10000) uint8, atac: (1, 200) float32
        if do_rc:
            dna = dna[:, ::-1].copy()
            dna[[0, 1, 2, 3]] = dna[[3, 2, 1, 0]]
            atac = atac[:, ::-1].copy()

        # Upsample 50bp ATAC (1, 200) -> 1bp (1, 10000) and stack with 1bp DNA (4, 10000)
        atac_1bp = np.repeat(atac, 50, axis=1)
        return np.vstack([dna.astype(np.float32), atac_1bp])  # (5, 10000)

    def __getitem__(self, idx):
        l_key = self.left_keys[idx]
        r_key = self.right_keys[idx]

        # Use torch.rand so DataLoader workers draw independent random numbers
        do_rc_l = self.augment_rc and (torch.rand(1).item() < 0.5)
        do_rc_r = self.augment_rc and (torch.rand(1).item() < 0.5)

        l_arr = self._build_1bp_tensor(self.dna_dict[l_key], self.atac_dict[l_key], do_rc=do_rc_l)
        r_arr = self._build_1bp_tensor(self.dna_dict[r_key], self.atac_dict[r_key], do_rc=do_rc_r)

        if self.augment_swap and (torch.rand(1).item() < 0.5):
            l_arr, r_arr = r_arr, l_arr

        y_reg = self.reg_targets[idx] if self.reg_targets is not None else np.zeros(1, dtype=np.float32)
        return (
            torch.from_numpy(l_arr),
            torch.from_numpy(r_arr),
            torch.tensor(self.log_dist[idx], dtype=torch.float32),
            torch.tensor(self.labels[idx], dtype=torch.long),
            torch.from_numpy(y_reg),
        )


def compute_cls_metrics(logits, targets, target_names=("C1", "C2", "C3", "C4", "C5")):
    preds = np.argmax(logits, axis=1)
    labels = list(range(len(target_names)))
    acc = float(accuracy_score(targets, preds))
    macro_f1 = float(f1_score(targets, preds, labels=labels, average="macro", zero_division=0))
    f1s = f1_score(targets, preds, labels=labels, average=None, zero_division=0)
    precs = precision_score(targets, preds, labels=labels, average=None, zero_division=0)
    recs = recall_score(targets, preds, labels=labels, average=None, zero_division=0)

    out = {"acc": acc, "macro_f1": macro_f1}
    for name, f, p, r in zip(target_names, f1s, precs, recs):
        out[f"f1_{name}"] = float(f)
        out[f"prec_{name}"] = float(p)
        out[f"rec_{name}"] = float(r)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base_dir", type=str, default="/home/ada_h/hic_mesc_project")
    parser.add_argument("--csv_path", type=str, default="/home/ada_h/hic_mesc_project/data/ipf_new_atac_loops.csv")
    parser.add_argument("--npz_path", type=str, default="/home/ada_h/hic_mesc_project/1bp_dna_50bp_atac_10kb_anchors.npz")
    parser.add_argument("--exp_name", type=str, default="exp_akita_10kb_1bp_final")
    parser.add_argument("--hidden_dim", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.35)
    parser.add_argument("--reg_weight", type=float, default=0.15, help="Weight of secondary differential regression loss")
    parser.add_argument("--label_smoothing", type=float, default=0.05)
    parser.add_argument("--micro_batch_size", type=int, default=128)
    parser.add_argument("--grad_accum", type=int, default=1)
    parser.add_argument("--no_bf16", action="store_true", help="Disable bfloat16 mixed precision")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--warmup_epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-2)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = (device.type == "cuda") and (not args.no_bf16)

    print(
        f"Training config -> Device: {device} | BF16: {use_bf16} | "
        f"Micro BS: {args.micro_batch_size} x Accum: {args.grad_accum} "
        f"(Eff BS: {args.micro_batch_size * args.grad_accum}) | LR: {args.lr} | Drop: {args.dropout}"
    )

    # 1. Load loop table exported from R
    df = pd.read_csv(args.csv_path)

    if "split" not in df.columns:
        df["split"] = "train"
        df.loc[df["Left_Chr"].astype(str).isin(["chr8", "8"]), "split"] = "val"
        df.loc[df["Left_Chr"].astype(str).isin(["chr9", "9"]), "split"] = "test"

    df["left_key"] = df["Left_Chr"].astype(str) + ":" + df["Left_Start"].astype(str) + "-" + df["Left_End"].astype(str)
    df["right_key"] = df["Right_Chr"].astype(str) + ":" + df["Right_Start"].astype(str) + "-" + df["Right_End"].astype(str)

    # Compute log10 genomic distance between anchor centers
    left_mid = 0.5 * (df["Left_Start"] + df["Left_End"])
    right_mid = 0.5 * (df["Right_Start"] + df["Right_End"])
    df["log_distance"] = np.log10(np.maximum(np.abs(right_mid - left_mid), 1.0))

    # Map Cluster ("C1".."C5" or 1..5) -> 0..4
    df["label_idx"] = df["Cluster"].astype(str).str.replace("C", "", regex=False).astype(int) - 1

    # 2. Compute distance-free differential perturbation targets relative to NT
    nt_cols     = [c for c in ["NT2", "NT5", "NT6"] if c in df.columns]
    atp_cols    = [c for c in ["minusATP2", "minusATP5", "minusATP6"] if c in df.columns]
    rad_cols    = [c for c in ["minusRad5", "minusRad6"] if c in df.columns]
    atprad_cols = [c for c in ["minusATPRAD5", "minusATPRAD6"] if c in df.columns]

    if nt_cols and atp_cols and rad_cols and atprad_cols and args.reg_weight > 0:
        eps = 1e-6
        mean_nt     = df[nt_cols].mean(axis=1)
        mean_atp    = df[atp_cols].mean(axis=1)
        mean_rad    = df[rad_cols].mean(axis=1)
        mean_atprad = df[atprad_cols].mean(axis=1)

        if (mean_nt < 0).any() or (mean_atp < 0).any():
            df["diff_minusATP"]    = mean_atp - mean_nt
            df["diff_minusRad"]    = mean_rad - mean_nt
            df["diff_minusATPRAD"] = mean_atprad - mean_nt
        else:
            df["diff_minusATP"]    = np.log2((mean_atp + eps) / (mean_nt + eps))
            df["diff_minusRad"]    = np.log2((mean_rad + eps) / (mean_nt + eps))
            df["diff_minusATPRAD"] = np.log2((mean_atprad + eps) / (mean_nt + eps))

        candidate_reg_cols = ["diff_minusATP", "diff_minusRad", "diff_minusATPRAD"]
        has_reg = True
    else:
        candidate_reg_cols = []
        has_reg = False

    print(f"Auxiliary differential regression targets: {candidate_reg_cols if has_reg else 'None (classification only)'}")

    # 3. Load 1bp DNA (4, 10000) uint8 and 50bp ATAC (1, 200) float32 anchor dictionaries into RAM
    print(f"Loading 1bp DNA + 50bp ATAC 10 kb anchors from {args.npz_path}...")
    raw_npz = np.load(args.npz_path, allow_pickle=True)
    keys = raw_npz["keys"]
    dna_dict = dict(zip(keys, raw_npz["dna"]))
    atac_dict = dict(zip(keys, raw_npz["atac"]))

    valid_mask = df["left_key"].isin(dna_dict) & df["right_key"].isin(dna_dict)
    if not valid_mask.all():
        print(f"Warning: Dropping {(~valid_mask).sum()} loops missing anchor tensors.")
        df = df[valid_mask].reset_index(drop=True)

    train_df = df[df["split"] == "train"].reset_index(drop=True)
    val_df = df[df["split"] == "val"].reset_index(drop=True)
    test_df = df[df["split"] == "test"].reset_index(drop=True)
    print(f"Split sizes -> Train: {len(train_df)} | Val: {len(val_df)} | Test: {len(test_df)}")

    dist_scaler = StandardScaler()
    train_df["log_distance"] = dist_scaler.fit_transform(train_df[["log_distance"]])
    val_df["log_distance"] = dist_scaler.transform(val_df[["log_distance"]])
    test_df["log_distance"] = dist_scaler.transform(test_df[["log_distance"]])

    if has_reg:
        reg_scaler = StandardScaler()
        y_reg_tr = reg_scaler.fit_transform(train_df[candidate_reg_cols].fillna(0.0).values)
        y_reg_va = reg_scaler.transform(val_df[candidate_reg_cols].fillna(0.0).values)
        y_reg_te = reg_scaler.transform(test_df[candidate_reg_cols].fillna(0.0).values)
        num_reg_targets = len(candidate_reg_cols)
    else:
        y_reg_tr = y_reg_va = y_reg_te = None
        num_reg_targets = 0

    train_ds = MultiRes10kbLoopDataset(
        train_df, dna_dict, atac_dict, y_reg_tr, augment_rc=True, augment_swap=True
    )
    val_ds = MultiRes10kbLoopDataset(
        val_df, dna_dict, atac_dict, y_reg_va, augment_rc=False, augment_swap=False
    )
    test_ds = MultiRes10kbLoopDataset(
        test_df, dna_dict, atac_dict, y_reg_te, augment_rc=False, augment_swap=False
    )

    train_loader = DataLoader(
        train_ds, batch_size=args.micro_batch_size, shuffle=True,
        num_workers=4, pin_memory=True, persistent_workers=True
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.micro_batch_size, shuffle=False,
        num_workers=4, pin_memory=True, persistent_workers=True
    )
    test_loader = DataLoader(
        test_ds, batch_size=args.micro_batch_size, shuffle=False,
        num_workers=4, pin_memory=True
    )

    # Smoothed inverse-sqrt class weights (prevents minority-class oscillation on held-out chr)
    counts = np.bincount(train_df["label_idx"].values, minlength=5).astype(np.float32)
    raw_w = counts.sum() / (5.0 * counts)
    class_weights = torch.tensor(raw_w ** 0.5, dtype=torch.float32, device=device)

    model = SiameseAkita10kbMultiTask(
        in_channels=5,
        hidden_dim=args.hidden_dim,
        num_classes=5,
        num_reg_targets=num_reg_targets,
        dropout=args.dropout,
    ).to(device)

    cls_criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=args.label_smoothing)
    reg_criterion = nn.SmoothL1Loss(beta=1.0)
    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    if args.warmup_epochs > 0:
        warmup = LinearLR(optimizer, start_factor=0.1, end_factor=1.0, total_iters=args.warmup_epochs)
        cosine = CosineAnnealingLR(optimizer, T_max=max(1, args.epochs - args.warmup_epochs), eta_min=1e-6)
        scheduler = SequentialLR(optimizer, schedulers=[warmup, cosine], milestones=[args.warmup_epochs])
    else:
        scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)

    out_dir = os.path.join(args.base_dir, "model_results", args.exp_name)
    tracker = ExperimentTracker(
        out_dir=out_dir,
        args=args,
        dist_scaler=dist_scaler,
        reg_cols=candidate_reg_cols if has_reg else [],
    )
    wait = 0

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        # --- Training with BF16 + Gradient Accumulation ---
        model.train()
        tr_loss = 0.0
        tr_logits, tr_y = [], []
        optimizer.zero_grad(set_to_none=True)

        num_batches = len(train_loader)
        for step, (l_x, r_x, dist, y_cls, y_reg) in enumerate(train_loader, start=1):
            l_x = l_x.to(device, non_blocking=True)
            r_x = r_x.to(device, non_blocking=True)
            dist = dist.to(device, non_blocking=True)
            y_cls = y_cls.to(device, non_blocking=True)
            y_reg = y_reg.to(device, non_blocking=True)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                logits, reg_preds = model(l_x, r_x, dist)
                raw_loss = cls_criterion(logits, y_cls)
                if has_reg and reg_preds is not None:
                    raw_loss = raw_loss + args.reg_weight * reg_criterion(reg_preds, y_reg)

            accum_denom = (
                args.grad_accum
                if step <= (num_batches // args.grad_accum) * args.grad_accum
                else (num_batches % args.grad_accum)
            )
            (raw_loss / accum_denom).backward()

            if (step % args.grad_accum == 0) or (step == num_batches):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

            tr_loss += raw_loss.item() * l_x.size(0)
            tr_logits.append(logits.detach().float().cpu().numpy())
            tr_y.append(y_cls.cpu().numpy())

        tr_loss /= len(train_ds)
        tr_metrics = compute_cls_metrics(np.concatenate(tr_logits), np.concatenate(tr_y))
        scheduler.step()

        # --- Validation ---
        model.eval()
        val_loss = 0.0
        all_logits, all_y = [], []
        with torch.no_grad():
            for l_x, r_x, dist, y_cls, y_reg in val_loader:
                l_x = l_x.to(device, non_blocking=True)
                r_x = r_x.to(device, non_blocking=True)
                dist = dist.to(device, non_blocking=True)
                y_cls = y_cls.to(device, non_blocking=True)
                y_reg = y_reg.to(device, non_blocking=True)

                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    logits, reg_preds = model(l_x, r_x, dist)
                    loss = cls_criterion(logits, y_cls)
                    if has_reg and reg_preds is not None:
                        loss = loss + args.reg_weight * reg_criterion(reg_preds, y_reg)

                val_loss += loss.item() * l_x.size(0)
                all_logits.append(logits.float().cpu().numpy())
                all_y.append(y_cls.cpu().numpy())

        val_loss /= len(val_ds)
        metrics = compute_cls_metrics(np.concatenate(all_logits), np.concatenate(all_y))
        metrics["val_loss"] = val_loss
        metrics["train_acc"] = tr_metrics["acc"]
        metrics["train_macro_f1"] = tr_metrics["macro_f1"]

        dt = time.time() - t0
        peak_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3) if device.type == "cuda" else 0.0
        per_cls_str = " ".join([f"{c}:{metrics[f'f1_{c}']:.2f}" for c in ["C1", "C2", "C3", "C4", "C5"]])
        print(
            f"Epoch {epoch:02d}/{args.epochs:02d} [{dt:.1f}s | {peak_gb:.1f}GB] | "
            f"Loss: {tr_loss:.4f} / {val_loss:.4f} | "
            f"Acc: {tr_metrics['acc']:.4f} / {metrics['acc']:.4f} | "
            f"Macro F1: {tr_metrics['macro_f1']:.4f} / {metrics['macro_f1']:.4f} | {per_cls_str}"
        )

        improved = tracker.log_epoch(epoch, tr_loss, metrics, model)
        if improved:
            wait = 0
        else:
            wait += 1
            if wait >= args.patience:
                print("Early stopping triggered.")
                break

    tracker.save_learning_curves()

    # Final Test Evaluation
    model.load_state_dict(torch.load(tracker.best_ckpt_path, map_location=device))
    model.eval()
    test_logits, test_y = [], []
    with torch.no_grad():
        for l_x, r_x, dist, y_cls, _ in test_loader:
            l_x = l_x.to(device, non_blocking=True)
            r_x = r_x.to(device, non_blocking=True)
            dist = dist.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                logits, _ = model(l_x, r_x, dist)
            test_logits.append(logits.float().cpu().numpy())
            test_y.append(y_cls.numpy())

    test_logits_arr = np.concatenate(test_logits)
    test_y_arr = np.concatenate(test_y)
    test_metrics = compute_cls_metrics(test_logits_arr, test_y_arr)
    tracker.generate_test_report(test_df, test_logits_arr, test_y_arr, test_metrics)
    print("\n=== HELD-OUT TEST RESULTS (AKITA 10KB 1BP DNA + 50BP ATAC + DIST) ===")
    print(f"Test Accuracy: {test_metrics['acc']:.4f} | Test Macro F1: {test_metrics['macro_f1']:.4f}")
    for c in ["C1", "C2", "C3", "C4", "C5"]:
        print(f"  {c}: Prec={test_metrics[f'prec_{c}']:.4f} | Rec={test_metrics[f'rec_{c}']:.4f} | F1={test_metrics[f'f1_{c}']:.4f}")


if __name__ == "__main__":
    main()