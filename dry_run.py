import csv
import gc
import logging
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, Dataset


# --- 1. Adjusted 1 bp Model (11 Dilated Blocks -> 16.3 kb Receptive Field) ---
class AkitaDilatedBlock(nn.Module):
    def __init__(self, channels: int, kernel_size: int = 5, dilation: int = 1, dropout: float = 0.25):
        super().__init__()
        padding = (kernel_size - 1) * dilation // 2
        self.net = nn.Sequential(
            nn.BatchNorm1d(channels),
            nn.GELU(),
            nn.Conv1d(channels, channels, kernel_size=kernel_size, padding=padding, dilation=dilation, bias=False),
            nn.BatchNorm1d(channels),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(channels, channels, kernel_size=1, bias=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class AkitaAnchorEncoder1bp(nn.Module):
    """
    1 bp resolution encoder for 10 kb anchors -> shape (B, 5, 10000).
    Dilations 1..1024 with kernel_size=5 give a 16,383 bp receptive field.
    """
    def __init__(
        self,
        in_channels: int = 5,
        hidden_dim: int = 128,
        dropout: float = 0.25,
        dilations: tuple[int, ...] = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024),
    ):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(in_channels, hidden_dim, kernel_size=7, padding=3, bias=False),
            nn.BatchNorm1d(hidden_dim),
            nn.GELU(),
        )
        self.tower = nn.Sequential(
            *[AkitaDilatedBlock(hidden_dim, kernel_size=5, dilation=d, dropout=dropout) for d in dilations]
        )
        self.attn_proj = nn.Conv1d(hidden_dim, 1, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.tower(self.stem(x))
        weights = torch.softmax(self.attn_proj(h), dim=-1)
        attn_pool = (h * weights).sum(dim=-1)
        max_pool = h.amax(dim=-1)
        return torch.cat([attn_pool, max_pool], dim=-1)


class SiameseAkita10kbMultiTask1bp(nn.Module):
    def __init__(
        self,
        in_channels: int = 5,
        hidden_dim: int = 128,
        num_classes: int = 5,
        num_reg_targets: int = 3,
        dropout: float = 0.25,
        dilations: tuple[int, ...] = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024),
    ):
        super().__init__()
        self.encoder = AkitaAnchorEncoder1bp(
            in_channels=in_channels, hidden_dim=hidden_dim, dropout=dropout, dilations=dilations
        )
        emb_dim = hidden_dim * 2

        self.context_mlp = nn.Sequential(
            nn.Linear(5, 32),
            nn.LayerNorm(32),
            nn.GELU(),
        )

        fusion_dim = emb_dim * 2 + 32
        self.shared_trunk = nn.Sequential(
            nn.Linear(fusion_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        self.cls_head = nn.Linear(hidden_dim, num_classes)
        self.reg_head = nn.Linear(hidden_dim, num_reg_targets) if num_reg_targets > 0 else None

    def forward(self, left_x: torch.Tensor, right_x: torch.Tensor, log_distance: torch.Tensor):
        f_l = self.encoder(left_x)
        f_r = self.encoder(right_x)

        gc_l = left_x[:, 1:3, :].sum(dim=1).mean(dim=-1, keepdim=True)
        gc_r = right_x[:, 1:3, :].sum(dim=1).mean(dim=-1, keepdim=True)
        atac_l = left_x[:, 4, :].mean(dim=-1, keepdim=True)
        atac_r = right_x[:, 4, :].mean(dim=-1, keepdim=True)

        if log_distance.ndim == 1:
            log_distance = log_distance.unsqueeze(-1)

        ctx = torch.cat([
            gc_l + gc_r,
            torch.abs(gc_l - gc_r),
            atac_l + atac_r,
            torch.abs(atac_l - atac_r),
            log_distance,
        ], dim=-1)

        ctx_emb = self.context_mlp(ctx)
        fused = torch.cat([f_l + f_r, torch.abs(f_l - f_r), ctx_emb], dim=-1)
        h = self.shared_trunk(fused)

        cls_logits = self.cls_head(h)
        reg_preds = self.reg_head(h) if self.reg_head is not None else None
        return cls_logits, reg_preds


# --- 2. Synthetic Dataset Mirroring Binned10kbLoopDataset ---
class Synthetic1bpLoopDataset(Dataset):
    def __init__(self, num_samples: int = 512, seq_len: int = 10000, augment_rc: bool = True):
        self.num_samples = num_samples
        self.seq_len = seq_len
        self.augment_rc = augment_rc
        # Pre-allocate a small pool of anchors in host RAM just like anchor_dict
        self.pool = np.random.randn(64, 5, seq_len).astype(np.float32)
        self.log_dist = np.random.randn(num_samples).astype(np.float32)
        self.labels = np.random.randint(0, 5, size=num_samples, dtype=np.int64)
        self.reg_targets = np.random.randn(num_samples, 3).astype(np.float32)

    def __len__(self):
        return self.num_samples

    @staticmethod
    def _rc_binned(arr: np.ndarray) -> np.ndarray:
        rev = arr[:, ::-1].copy()
        rev[[0, 1, 2, 3]] = rev[[3, 2, 1, 0]]
        return rev

    def __getitem__(self, idx: int):
        l_arr = self.pool[idx % 64]
        r_arr = self.pool[(idx + 7) % 64]

        if self.augment_rc and np.random.rand() < 0.5:
            l_arr = self._rc_binned(l_arr)
        if self.augment_rc and np.random.rand() < 0.5:
            r_arr = self._rc_binned(r_arr)

        return (
            torch.from_numpy(l_arr),
            torch.from_numpy(r_arr),
            torch.tensor(self.log_dist[idx], dtype=torch.float32),
            torch.tensor(self.labels[idx], dtype=torch.long),
            torch.from_numpy(self.reg_targets[idx]),
        )


# --- 3. Logging Setup ---
def setup_logger(log_dir: str = "dry_run_logs") -> tuple[logging.Logger, Path, Path]:
    out_dir = Path(log_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    log_path = out_dir / f"train_1bp_dry_run_{timestamp}.log"
    csv_path = out_dir / f"train_1bp_dry_run_{timestamp}.csv"

    logger = logging.getLogger(f"train_1bp_profiler_{timestamp}")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    formatter = logging.Formatter("%(asctime)s | %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    fh = logging.FileHandler(log_path, encoding="utf-8")
    fh.setFormatter(formatter)
    sh = logging.StreamHandler()
    sh.setFormatter(formatter)

    logger.addHandler(fh)
    logger.addHandler(sh)
    return logger, log_path, csv_path


# --- 4. Training-Loop Benchmark ---
def benchmark_training_config(
    seq_len: int,
    micro_batch_size: int,
    grad_accum_steps: int = 1,
    hidden_dim: int = 128,
    dropout: float = 0.25,
    reg_weight: float = 0.15,
    label_smoothing: float = 0.05,
    lr: float = 1e-3,
    use_bf16: bool = True,
    est_train_loops: int = 20000,
) -> dict:
    device = torch.device("cuda")
    torch.cuda.empty_cache()
    gc.collect()
    torch.cuda.reset_peak_memory_stats(device)

    dilations = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024)
    model = SiameseAkita10kbMultiTask1bp(
        in_channels=5,
        hidden_dim=hidden_dim,
        num_classes=5,
        num_reg_targets=3,
        dropout=dropout,
        dilations=dilations,
    ).to(device)

    class_weights = torch.tensor([1.0, 1.2, 0.9, 1.1, 1.3], dtype=torch.float32, device=device)
    cls_criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=label_smoothing)
    reg_criterion = nn.SmoothL1Loss(beta=1.0)

    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    scheduler = CosineAnnealingLR(optimizer, T_max=50, eta_min=1e-6)

    # Create enough samples for 1 warmup optimizer step + 3 timed optimizer steps
    total_steps = 4
    batches_needed = total_steps * grad_accum_steps
    ds = Synthetic1bpLoopDataset(num_samples=batches_needed * micro_batch_size, seq_len=seq_len, augment_rc=True)
    loader = DataLoader(ds, batch_size=micro_batch_size, shuffle=True, num_workers=4, pin_memory=True)

    try:
        model.train()
        loader_iter = iter(loader)
        step_times_ms = []

        for step_idx in range(total_steps):
            torch.cuda.synchronize(device)
            t0 = time.perf_counter()

            optimizer.zero_grad(set_to_none=True)
            for _ in range(grad_accum_steps):
                l_x, r_x, dist, y_cls, y_reg = next(loader_iter)
                l_x = l_x.to(device, non_blocking=True)
                r_x = r_x.to(device, non_blocking=True)
                dist = dist.to(device, non_blocking=True)
                y_cls = y_cls.to(device, non_blocking=True)
                y_reg = y_reg.to(device, non_blocking=True)

                with torch.amp.autocast("cuda", enabled=use_bf16, dtype=torch.bfloat16):
                    logits, reg_preds = model(l_x, r_x, dist)
                    loss = cls_criterion(logits, y_cls) + reg_weight * reg_criterion(reg_preds, y_reg)
                    loss = loss / grad_accum_steps

                loss.backward()

            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            torch.cuda.synchronize(device)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            if step_idx > 0:  # exclude step 0 warmup
                step_times_ms.append(dt_ms)

        avg_step_ms = float(np.mean(step_times_ms))
        eff_bs = micro_batch_size * grad_accum_steps
        samples_per_sec = eff_bs / (avg_step_ms / 1000.0)
        est_epoch_sec = est_train_loops / samples_per_sec

        peak_alloc_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
        peak_reserved_gb = torch.cuda.max_memory_reserved(device) / (1024 ** 3)
        status = "OK"

    except torch.OutOfMemoryError:
        avg_step_ms = None
        samples_per_sec = None
        est_epoch_sec = None
        peak_alloc_gb = None
        peak_reserved_gb = None
        status = "OOM"

    finally:
        del model, optimizer, scheduler, loader, ds
        torch.cuda.empty_cache()
        gc.collect()

    return {
        "status": status,
        "eff_bs": micro_batch_size * grad_accum_steps,
        "peak_alloc_gb": peak_alloc_gb,
        "peak_reserved_gb": peak_reserved_gb,
        "step_ms": avg_step_ms,
        "samples_per_sec": samples_per_sec,
        "est_epoch_sec": est_epoch_sec,
    }


if __name__ == "__main__":
    logger, log_path, csv_path = setup_logger("dry_run_logs")

    total_vram = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    gpu_name = torch.cuda.get_device_name(0)
    EST_TRAIN_LOOPS = 20000  # Adjust to your actual train_df row count

    logger.info(f"GPU: {gpu_name} | Total VRAM: {total_vram:.2f} GB | Est. Train Loops: {EST_TRAIN_LOOPS}")
    logger.info(f"Logs saved to: {log_path} and {csv_path}")
    logger.info("-" * 108)

    configs = [
        {"name": "1bp BF16 | micro=32, accum=1",  "bs": 32,  "accum": 1, "h": 128, "bf16": True},
        {"name": "1bp BF16 | micro=64, accum=1",  "bs": 64,  "accum": 1, "h": 128, "bf16": True},
        {"name": "1bp BF16 | micro=64, accum=2",  "bs": 64,  "accum": 2, "h": 128, "bf16": True},
        {"name": "1bp BF16 | micro=128, accum=1", "bs": 128, "accum": 1, "h": 128, "bf16": True},
        {"name": "1bp FP32 | micro=32, accum=1",  "bs": 32,  "accum": 1, "h": 128, "bf16": False},
        {"name": "1bp BF16 (h=256) | m=32, a=4",  "bs": 32,  "accum": 4, "h": 256, "bf16": True},
    ]

    header = (
        f"{'Configuration':<30} | {'Eff BS':<6} | {'Status':<6} | {'Peak Alloc':<10} | "
        f"{'Peak Rsrvd':<10} | {'Opt Step':<9} | {'Throughput':<12} | {'Est Epoch'}"
    )
    logger.info(header)
    logger.info("-" * 108)

    csv_fields = [
        "name", "micro_bs", "grad_accum", "eff_bs", "hidden_dim", "precision",
        "status", "peak_alloc_gb", "peak_reserved_gb", "step_ms", "samples_per_sec", "est_epoch_sec",
    ]

    with open(csv_path, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=csv_fields)
        writer.writeheader()

        for cfg in configs:
            res = benchmark_training_config(
                seq_len=10000,
                micro_batch_size=cfg["bs"],
                grad_accum_steps=cfg["accum"],
                hidden_dim=cfg["h"],
                use_bf16=cfg["bf16"],
                est_train_loops=EST_TRAIN_LOOPS,
            )

            alloc_s = f"{res['peak_alloc_gb']:.2f} GB" if res["status"] == "OK" else "-"
            rsrvd_s = f"{res['peak_reserved_gb']:.2f} GB" if res["status"] == "OK" else "-"
            step_s = f"{res['step_ms']:.1f} ms" if res["status"] == "OK" else "-"
            tput_s = f"{res['samples_per_sec']:.1f} smp/s" if res["status"] == "OK" else "-"
            ep_s = f"{res['est_epoch_sec']:.1f} s" if res["status"] == "OK" else "-"

            logger.info(
                f"{cfg['name']:<30} | {res['eff_bs']:<6} | {res['status']:<6} | {alloc_s:<10} | "
                f"{rsrvd_s:<10} | {step_s:<9} | {tput_s:<12} | {ep_s}"
            )

            writer.writerow({
                "name": cfg["name"],
                "micro_bs": cfg["bs"],
                "grad_accum": cfg["accum"],
                "eff_bs": res["eff_bs"],
                "hidden_dim": cfg["h"],
                "precision": "BF16" if cfg["bf16"] else "FP32",
                "status": res["status"],
                "peak_alloc_gb": round(res["peak_alloc_gb"], 4) if res["peak_alloc_gb"] is not None else "",
                "peak_reserved_gb": round(res["peak_reserved_gb"], 4) if res["peak_reserved_gb"] is not None else "",
                "step_ms": round(res["step_ms"], 2) if res["step_ms"] is not None else "",
                "samples_per_sec": round(res["samples_per_sec"], 2) if res["samples_per_sec"] is not None else "",
                "est_epoch_sec": round(res["est_epoch_sec"], 2) if res["est_epoch_sec"] is not None else "",
            })
            f.flush()

    logger.info("-" * 108)
    logger.info("Done.")