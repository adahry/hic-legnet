import os
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # Safe for headless servers/clusters
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report


class ExperimentTracker:
    def __init__(self, out_dir, args, dist_scaler=None, reg_cols=None, target_names=("C1", "C2", "C3", "C4", "C5")):
        self.out_dir = out_dir
        os.makedirs(self.out_dir, exist_ok=True)
        self.target_names = list(target_names)
        self.history = []
        self.best_f1 = -1.0
        self.best_epoch = -1
        self.best_ckpt_path = os.path.join(self.out_dir, "best_akita_10kb.pt")

        # Save complete reproducibility config (including distance scaler parameters for future inference)
        config = vars(args).copy()
        config["target_names"] = self.target_names
        config["reg_targets"] = reg_cols if reg_cols is not None else []
        if dist_scaler is not None:
            config["dist_scaler_mean"] = float(dist_scaler.mean_[0])
            config["dist_scaler_scale"] = float(dist_scaler.scale_[0])

        with open(os.path.join(self.out_dir, "config.json"), "w") as f:
            json.dump(config, f, indent=2)

    def log_epoch(self, epoch, train_loss, val_metrics, model):
        """Records epoch metrics and saves best model weights whenever Val Macro F1 improves."""
        row = {"epoch": epoch, "train_loss": float(train_loss)}
        row.update({k: float(v) for k, v in val_metrics.items()})
        self.history.append(row)

        improved = val_metrics["macro_f1"] > self.best_f1 + 1e-4
        if improved:
            self.best_f1 = float(val_metrics["macro_f1"])
            self.best_epoch = int(epoch)
            torch_save(model.state_dict(), self.best_ckpt_path)
        return improved

    def save_learning_curves(self):
        """Saves history.csv and plots Train vs. Val Loss, Macro F1, and Accuracy curves."""
        hist_df = pd.DataFrame(self.history)
        hist_df.to_csv(os.path.join(self.out_dir, "history.csv"), index=False)

        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        # Left panel: Train Loss vs. Val Loss
        axes[0].plot(hist_df["epoch"], hist_df["train_loss"], marker="o", linewidth=2, color="#1f77b4", label="Train Loss")
        if "val_loss" in hist_df.columns:
            axes[0].plot(hist_df["epoch"], hist_df["val_loss"], marker="s", linewidth=2, color="#d62728", label="Val Loss")
        if self.best_epoch > 0:
            axes[0].axvline(self.best_epoch, color="gray", linestyle="--", alpha=0.7, label=f"Best Epoch ({self.best_epoch})")
        axes[0].set_title("Loss Curves (Train vs. Val)")
        axes[0].set_xlabel("Epoch")
        axes[0].set_ylabel("Loss")
        axes[0].grid(True, alpha=0.3)
        axes[0].legend()

        # Right panel: Train vs. Val Macro F1 & Accuracy
        if "train_macro_f1" in hist_df.columns:
            axes[1].plot(hist_df["epoch"], hist_df["train_macro_f1"], marker="o", linestyle="--", linewidth=1.8, color="#2ca02c", alpha=0.75, label="Train Macro F1")
        axes[1].plot(hist_df["epoch"], hist_df["macro_f1"], marker="o", linewidth=2.2, color="#2ca02c", label="Val Macro F1")

        if "train_acc" in hist_df.columns:
            axes[1].plot(hist_df["epoch"], hist_df["train_acc"], marker="s", linestyle="--", linewidth=1.8, color="#ff7f0e", alpha=0.75, label="Train Accuracy")
        axes[1].plot(hist_df["epoch"], hist_df["acc"], marker="s", linewidth=2.2, color="#ff7f0e", label="Val Accuracy")

        if self.best_epoch > 0:
            axes[1].axvline(self.best_epoch, color="gray", linestyle="--", alpha=0.7, label=f"Best Val F1 = {self.best_f1:.4f}")
        axes[1].set_title("Classification Performance (Train vs. Val)")
        axes[1].set_xlabel("Epoch")
        axes[1].set_ylabel("Score")
        axes[1].set_ylim(0, 1.0)
        axes[1].grid(True, alpha=0.3)
        axes[1].legend()

        plt.tight_layout()
        plt.savefig(os.path.join(self.out_dir, "learning_curves.png"), dpi=200)
        plt.close(fig)

    def generate_test_report(self, test_df, test_logits, test_targets, test_metrics):
        """Saves test predictions, confusion matrix plots, and class separability diagnostics."""
        probs = _softmax(test_logits)
        preds = np.argmax(probs, axis=1)
        n_classes = len(self.target_names)

        # 1. Save per-loop predictions CSV
        pred_df = test_df.copy()
        pred_df["true_cluster"] = [self.target_names[i] for i in test_targets]
        pred_df["pred_cluster"] = [self.target_names[i] for i in preds]
        pred_df["correct"] = (preds == test_targets)
        for idx, name in enumerate(self.target_names):
            pred_df[f"prob_{name}"] = probs[:, idx]
        pred_df.to_csv(os.path.join(self.out_dir, "test_predictions.csv"), index=False)

        # 2. Save metrics JSON
        summary = {
            "best_epoch": self.best_epoch,
            "best_val_macro_f1": self.best_f1,
            "test_metrics": test_metrics,
        }
        with open(os.path.join(self.out_dir, "test_metrics.json"), "w") as f:
            json.dump(summary, f, indent=2)

        # 3. Compute and plot Confusion Matrix (Counts + Row-Normalized %)
        cm = confusion_matrix(test_targets, preds, labels=list(range(n_classes)))
        cm_norm = cm.astype(float) / np.maximum(cm.sum(axis=1, keepdims=True), 1)

        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        for ax, mat, title, fmt in [
            (axes[0], cm, "Confusion Matrix (Loop Counts)", "d"),
            (axes[1], cm_norm * 100.0, "Row-Normalized Confusion (% of True Class)", ".1f"),
        ]:
            im = ax.imshow(mat, interpolation="nearest", cmap="Blues", vmin=0, vmax=(100.0 if "%" in title else None))
            ax.figure.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            ax.set(
                xticks=np.arange(n_classes),
                yticks=np.arange(n_classes),
                xticklabels=self.target_names,
                yticklabels=self.target_names,
                title=title,
                ylabel="True Cluster",
                xlabel="Predicted Cluster",
            )
            thresh = mat.max() / 2.0
            for i in range(n_classes):
                for j in range(n_classes):
                    val_str = f"{mat[i, j]:{fmt}}" + ("%" if "%" in title else "")
                    ax.text(
                        j, i, val_str,
                        ha="center", va="center",
                        color="white" if mat[i, j] > thresh else "black",
                        fontsize=10,
                    )

        plt.tight_layout()
        plt.savefig(os.path.join(self.out_dir, "confusion_matrix.png"), dpi=200)
        plt.close(fig)

        # 4. Build Class Separability & Mixing Characterization Report
        lines = []
        lines.append("=== CLASS SEPARABILITY & MIXING CHARACTERISTIC (HELD-OUT TEST) ===")
        lines.append(f"Best Val Epoch: {self.best_epoch} (Val Macro F1: {self.best_f1:.4f})")
        lines.append(f"Test Accuracy : {test_metrics['acc']:.4f} | Test Macro F1: {test_metrics['macro_f1']:.4f}\n")

        # Rank classes from easiest to distinguish (highest F1) to hardest (lowest F1)
        ranked = sorted(
            [(name, test_metrics[f"f1_{name}"], test_metrics[f"prec_{name}"], test_metrics[f"rec_{name}"], idx)
             for idx, name in enumerate(self.target_names)],
            key=lambda x: x[1],
            reverse=True,
        )

        lines.append("1. Ranking from Easiest to Hardest to Distinguish:")
        for rank, (name, f1_val, prec_val, rec_val, idx) in enumerate(ranked, start=1):
            support = int(cm[idx].sum())
            status = "WELL-SEPARATED" if f1_val >= 0.65 else ("MODERATE" if f1_val >= 0.45 else "HEAVILY MIXED")
            lines.append(
                f"   #{rank} {name} [{status:<14}] | F1={f1_val:.4f} (Prec={prec_val:.4f}, Rec={rec_val:.4f}, n={support})"
            )

        lines.append("\n2. Where Each Class Gets Mixed (Top Misclassification Partners):")
        for idx, name in enumerate(self.target_names):
            row_counts = cm[idx].copy()
            total = max(row_counts.sum(), 1)
            correct_pct = 100.0 * row_counts[idx] / total
            row_counts[idx] = -1  # exclude diagonal
            order = np.argsort(row_counts)[::-1]
            top1_idx, top2_idx = order[0], order[1]
            top1_pct = 100.0 * cm[idx, top1_idx] / total
            top2_pct = 100.0 * cm[idx, top2_idx] / total
            lines.append(
                f"   {name}: {correct_pct:5.1f}% correct | "
                f"Most confused with {self.target_names[top1_idx]} ({top1_pct:4.1f}%, {cm[idx, top1_idx]} loops) "
                f"& {self.target_names[top2_idx]} ({top2_pct:4.1f}%, {cm[idx, top2_idx]} loops)"
            )

        lines.append("\n3. Symmetric Pairwise Overlap (Bidirectional Confusion):")
        pairs = []
        for i in range(n_classes):
            for j in range(i + 1, n_classes):
                avg_err = 0.5 * (cm_norm[i, j] + cm_norm[j, i]) * 100.0
                pairs.append((avg_err, self.target_names[i], self.target_names[j], cm_norm[i, j] * 100.0, cm_norm[j, i] * 100.0))
        pairs.sort(reverse=True)
        for avg_err, c_a, c_b, a_to_b, b_to_a in pairs[:5]:
            lines.append(
                f"   {c_a} <-> {c_b}: avg bidirectional confusion = {avg_err:4.1f}% "
                f"({c_a}->{c_b}: {a_to_b:4.1f}%, {c_b}->{c_a}: {b_to_a:4.1f}%)"
            )

        report_text = "\n".join(lines)
        with open(os.path.join(self.out_dir, "class_separability_report.txt"), "w") as f:
            f.write(report_text + "\n")

        print("\n" + report_text)


def torch_save(state_dict, path):
    import torch
    torch.save(state_dict, path)


def _softmax(logits):
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=1, keepdims=True)