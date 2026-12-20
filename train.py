"""Config-driven, Colab-disconnect-safe training script for RepText-CLIP."""

from __future__ import annotations

import argparse
import copy
import math
import os
import random
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader, IterableDataset
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from data.scene_text import HFParquetSTRDataset, HFSTRDataset, HFStreamingSTRDataset
from data.synthetic_ocr import GPUAugmentor, SyntheticOCRDataset, ocr_collate_fn
from losses.text_clip_loss import TextCLIPCTCLoss
from models.text_clip import CharTokenizer, TextCLIPModel
from utils.metrics import compute_ocr_metrics


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_git_commit() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip()
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def atomic_torch_save(payload: dict[str, Any], path: Path) -> None:
    """Write checkpoint atomically so mid-write Colab disconnects cannot corrupt it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp_path)
    os.replace(tmp_path, path)


def resolve_amp(precision: str, device: torch.device) -> tuple[bool, torch.dtype, bool]:
    """Return ``(use_amp, amp_dtype, use_grad_scaler)`` compatible with the active device."""
    prec = precision.lower().strip()
    if device.type != "cuda" or prec == "fp32":
        return False, torch.float32, False

    if prec == "bf16":
        if torch.cuda.is_bf16_supported():
            return True, torch.bfloat16, False
        print("[AMP] bf16 not supported on this GPU; falling back to fp16 + GradScaler.")
        return True, torch.float16, True

    if prec == "fp16":
        return True, torch.float16, True

    raise ValueError(f"Unsupported precision {precision!r}. Choose from 'bf16', 'fp16', 'fp32'.")


def build_optimizer(
    model: nn.Module,
    criterion: nn.Module,
    lr: float,
    weight_decay: float,
    betas: tuple[float, float] = (0.9, 0.98),
) -> torch.optim.AdamW:
    decay_params: list[nn.Parameter] = []
    no_decay_params: list[nn.Parameter] = []

    for module in (model, criterion):
        for name, param in module.named_parameters():
            if not param.requires_grad:
                continue
            if (
                param.ndim <= 1
                or name.endswith(".bias")
                or "norm" in name.lower()
                or "pos_embed" in name.lower()
                or "logit_scale" in name.lower()
                or "token_embed" in name.lower()
            ):
                no_decay_params.append(param)
            else:
                decay_params.append(param)

    param_groups = [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(param_groups, lr=lr, betas=betas)


def build_scheduler(
    optimizer: torch.optim.Optimizer,
    total_steps: int,
    warmup_steps: int,
    min_lr_ratio: float = 0.05,
) -> torch.optim.lr_scheduler.LambdaLR:
    total_steps = max(1, int(total_steps))
    warmup_steps = max(0, min(int(warmup_steps), total_steps - 1))

    def lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        progress = min(max(progress, 0.0), 1.0)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def compute_lambda_clip(epoch: int, total_epochs: int, lcfg: dict[str, Any]) -> float:
    """Compute scheduled ``lambda_clip`` weight for the given epoch."""
    start = float(lcfg.get("lambda_clip", 1.0))
    end = float(lcfg.get("lambda_clip_end", 0.0))
    schedule = str(lcfg.get("clip_schedule", "constant")).lower().strip()
    hold_epochs = int(lcfg.get("clip_hold_epochs", 0))
    decay_end_fraction = float(lcfg.get("clip_decay_end_fraction", 1.0))

    if schedule == "constant" or start == 0.0:
        return start

    decay_end_epoch = max(hold_epochs + 1, int(round(total_epochs * decay_end_fraction)))
    if epoch < hold_epochs:
        return start
    if epoch >= decay_end_epoch:
        return end

    progress = float(epoch - hold_epochs) / float(max(1, decay_end_epoch - hold_epochs))
    progress = min(max(progress, 0.0), 1.0)
    if schedule == "cosine":
        return end + 0.5 * (start - end) * (1.0 + math.cos(math.pi * progress))
    if schedule == "linear":
        return start + (end - start) * progress

    raise ValueError(
        f"Unsupported clip_schedule {schedule!r}. Choose from 'constant', 'cosine', 'linear'."
    )


def load_config(config_path: str) -> dict[str, Any]:
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict):
        raise ValueError(f"Expected dict in YAML config {config_path}, got {type(cfg).__name__}")
    return cfg


def apply_cli_overrides(cfg: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    cfg = copy.deepcopy(cfg)
    if args.batch_size is not None:
        cfg["training"]["batch_size"] = args.batch_size
    if args.grad_accum_steps is not None:
        cfg["training"]["grad_accum_steps"] = args.grad_accum_steps
    if args.num_workers is not None:
        cfg["data"]["num_workers"] = args.num_workers
    if args.epochs is not None:
        cfg["training"]["epochs"] = args.epochs
    if args.lr is not None:
        cfg["training"]["lr"] = args.lr
    if args.lambda_clip is not None:
        cfg["loss"]["lambda_clip"] = args.lambda_clip
    if args.lambda_clip_end is not None:
        cfg["loss"]["lambda_clip_end"] = args.lambda_clip_end
    if args.clip_schedule is not None:
        cfg["loss"]["clip_schedule"] = args.clip_schedule
    if args.clip_decay_end_fraction is not None:
        cfg["loss"]["clip_decay_end_fraction"] = args.clip_decay_end_fraction
    if args.lambda_ctc is not None:
        cfg["loss"]["lambda_ctc"] = args.lambda_ctc
    if args.data_fraction is not None:
        cfg["data"]["data_fraction"] = args.data_fraction
    if args.monitor_metric is not None:
        cfg["training"]["monitor_metric"] = args.monitor_metric
    if args.precision is not None:
        cfg["training"]["precision"] = args.precision
    return cfg


def build_model_from_cfg(cfg: dict[str, Any], tokenizer: CharTokenizer) -> TextCLIPModel:
    mcfg = cfg["model"]
    dcfg = cfg["data"]
    return TextCLIPModel(
        vocab_size=tokenizer.vocab_size,
        embed_dim=mcfg.get("embed_dim", 256),
        backbone_channels=mcfg.get("backbone_channels", [64, 128, 256, 384, 384]),
        backbone_blocks=mcfg.get("backbone_blocks", [2, 3, 3, 2, 1]),
        backbone_strides=mcfg.get("backbone_strides", [[2, 2], [2, 2], [2, 1], [2, 1], [2, 1]]),
        text_d_model=mcfg.get("text_d_model", 256),
        text_nhead=mcfg.get("text_nhead", 4),
        text_num_layers=mcfg.get("text_num_layers", 3),
        text_ffn_dim=mcfg.get("text_ffn_dim", 512),
        text_max_len=max(mcfg.get("text_max_len", 36), dcfg.get("max_text_len", 32)),
        text_dropout=mcfg.get("text_dropout", 0.1),
        clip_num_heads=mcfg.get("clip_num_heads", 4),
        clip_max_seq_len=mcfg.get("clip_max_seq_len", 64),
        clip_dropout=mcfg.get("clip_dropout", 0.1),
        pad_id=tokenizer.pad_id,
        eos_id=tokenizer.eos_id,
        deploy=False,
    )


def build_datasets(
    cfg: dict[str, Any],
    tokenizer: CharTokenizer,
) -> tuple[Any, Any, str]:
    """Construct ``(train_dataset, val_dataset, source_name)`` from config."""
    dcfg = cfg["data"]
    source = str(dcfg.get("source", "synthetic")).lower().strip()
    common = {
        "tokenizer": tokenizer,
        "img_height": int(dcfg.get("img_height", 32)),
        "img_width": int(dcfg.get("img_width", 128)),
        "max_text_len": int(dcfg.get("max_text_len", 32)),
    }
    num_hard_negatives = int(dcfg.get("num_hard_negatives", 2))
    augment_on_gpu = bool(dcfg.get("augment_on_gpu", True))
    max_word_len = int(dcfg.get("max_word_len", 18))

    if source == "synthetic":
        realistic_scene = bool(dcfg.get("realistic_scene", False))
        train_ds = SyntheticOCRDataset(
            num_samples=int(dcfg.get("train_samples_per_epoch", 102400)),
            min_word_len=int(dcfg.get("min_word_len", 2)),
            max_word_len=max_word_len,
            num_hard_negatives=num_hard_negatives,
            font_dirs=dcfg.get("font_dirs"),
            word_list_path=dcfg.get("word_list_path"),
            augment_on_cpu=not augment_on_gpu,
            realistic_scene=realistic_scene,
            seed=None,
            **common,
        )
        val_ds = SyntheticOCRDataset(
            num_samples=int(dcfg.get("val_samples", 4096)),
            min_word_len=int(dcfg.get("min_word_len", 2)),
            max_word_len=max_word_len,
            num_hard_negatives=num_hard_negatives,
            font_dirs=dcfg.get("font_dirs"),
            word_list_path=dcfg.get("word_list_path"),
            augment_on_cpu=False,
            realistic_scene=realistic_scene,
            seed=int(dcfg.get("val_seed", 1337)),
            **common,
        )
        return train_ds, val_ds, source

    if source == "hf_real":
        train_repos = list(dcfg["train_repos"])
        val_repos = dcfg.get("val_repos")
        holdout = float(dcfg.get("val_holdout_fraction", 0.10))
        subset_seed = int(dcfg.get("val_seed", 42))
        data_fraction = float(dcfg.get("data_fraction", 1.0))
        repeat_factor = int(dcfg.get("repeat_factor", 4))

        train_ds = HFSTRDataset(
            repo_specs=train_repos,
            max_word_len=max_word_len,
            num_hard_negatives=num_hard_negatives,
            data_fraction=data_fraction,
            val_holdout_fraction=(0.0 if val_repos else holdout),
            split_mode=("all" if val_repos else "train"),
            subset_seed=subset_seed,
            repeat_factor=repeat_factor,
            seed=None,
            **common,
        )
        if val_repos:
            val_ds = HFSTRDataset(
                repo_specs=list(val_repos),
                max_word_len=max_word_len,
                num_hard_negatives=num_hard_negatives,
                val_holdout_fraction=0.0,
                split_mode="all",
                repeat_factor=1,
                seed=int(dcfg.get("val_seed", 1337)),
                **common,
            )
        else:
            val_ds = HFSTRDataset(
                repo_specs=train_repos,
                max_word_len=max_word_len,
                num_hard_negatives=num_hard_negatives,
                val_holdout_fraction=holdout,
                split_mode="val",
                subset_seed=subset_seed,
                repeat_factor=1,
                seed=int(dcfg.get("val_seed", 1337)),
                **common,
            )
        return train_ds, val_ds, source

    if source == "hf_parquet":
        train_ds = HFParquetSTRDataset(
            repo_candidates=list(dcfg["train_repos"]),
            samples_per_epoch=int(dcfg.get("train_samples_per_epoch", 204800)),
            max_shards=int(dcfg.get("max_shards", 4)),
            max_word_len=max_word_len,
            num_hard_negatives=num_hard_negatives,
            synthetic_mix_ratio=float(dcfg.get("synthetic_mix_ratio", 0.20)),
            realistic_scene_synth=bool(dcfg.get("realistic_scene", True)),
            seed=int(cfg["training"].get("seed", 42)),
            **common,
        )
        val_ds = HFSTRDataset(
            repo_specs=list(dcfg["val_repos"]),
            max_word_len=max_word_len,
            num_hard_negatives=num_hard_negatives,
            val_holdout_fraction=0.0,
            split_mode="all",
            repeat_factor=1,
            seed=int(dcfg.get("val_seed", 1337)),
            **common,
        )
        return train_ds, val_ds, source

    if source == "hf_stream":
        train_ds = HFStreamingSTRDataset(
            repo_candidates=list(dcfg["train_repos"]),
            samples_per_epoch=int(dcfg.get("train_samples_per_epoch", 204800)),
            max_word_len=max_word_len,
            num_hard_negatives=num_hard_negatives,
            shuffle_buffer=int(dcfg.get("shuffle_buffer", 10000)),
            synthetic_mix_ratio=float(dcfg.get("synthetic_mix_ratio", 0.20)),
            realistic_scene_synth=bool(dcfg.get("realistic_scene", True)),
            seed=int(cfg["training"].get("seed", 42)),
            **common,
        )
        val_ds = HFSTRDataset(
            repo_specs=list(dcfg["val_repos"]),
            max_word_len=max_word_len,
            num_hard_negatives=num_hard_negatives,
            val_holdout_fraction=0.0,
            split_mode="all",
            repeat_factor=1,
            seed=int(dcfg.get("val_seed", 1337)),
            **common,
        )
        return train_ds, val_ds, source

    raise ValueError(
        f"Unsupported data.source={source!r}. Choose from 'synthetic', 'hf_real', 'hf_parquet', 'hf_stream'."
    )


def train_one_epoch(
    model: TextCLIPModel,
    criterion: TextCLIPCTCLoss,
    augmentor: GPUAugmentor,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LambdaLR,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    use_amp: bool,
    amp_dtype: torch.dtype,
    grad_accum_steps: int,
    grad_clip_norm: float,
    epoch: int,
    global_step: int,
    total_batches: int | None = None,
) -> tuple[dict[str, float], int]:
    model.train()
    criterion.train()
    augmentor.train()

    optimizer.zero_grad(set_to_none=True)
    use_clip = criterion.lambda_clip > 0.0

    total_loss_sum = 0.0
    clip_loss_sum = 0.0
    ctc_loss_sum = 0.0
    logit_scale_last = 0.0
    num_batches = 0
    num_samples = 0
    pending_accum = 0
    start_time = time.perf_counter()

    def _optimizer_step() -> None:
        nonlocal global_step
        if scaler.is_enabled():
            scaler.unscale_(optimizer)
        if grad_clip_norm > 0:
            torch.nn.utils.clip_grad_norm_(
                list(model.parameters()) + list(criterion.parameters()),
                max_norm=grad_clip_norm,
            )
        if scaler.is_enabled():
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        scheduler.step()
        global_step += 1

    pbar = tqdm(loader, desc=f"Epoch {epoch:03d} [train]", total=total_batches, leave=False)
    for batch in pbar:
        images = batch["images"].to(device, non_blocking=True)
        images = augmentor(images)

        text_tokens = batch["text_tokens"].to(device, non_blocking=True) if use_clip else None
        hard_neg_tokens = (
            batch["hard_neg_tokens"].to(device, non_blocking=True)
            if use_clip and batch["hard_neg_tokens"].shape[1] > 0
            else None
        )
        ctc_targets = batch["ctc_targets"].to(device, non_blocking=True)
        ctc_target_lengths = batch["ctc_target_lengths"].to(device, non_blocking=True)
        texts = batch["texts"]

        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            outputs = model(
                images=images,
                text_tokens=text_tokens,
                hard_neg_tokens=hard_neg_tokens,
            )
            losses = criterion(
                outputs=outputs,
                ctc_targets=ctc_targets,
                ctc_target_lengths=ctc_target_lengths,
                texts=texts,
            )
            loss_scaled = losses["loss"] / float(grad_accum_steps)

        if scaler.is_enabled():
            scaler.scale(loss_scaled).backward()
        else:
            loss_scaled.backward()

        pending_accum += 1
        if pending_accum >= grad_accum_steps:
            _optimizer_step()
            pending_accum = 0

        bsz = images.shape[0]
        total_loss_sum += float(losses["loss"].detach().item())
        clip_loss_sum += float(losses["loss_clip"].item())
        ctc_loss_sum += float(losses["loss_ctc"].item())
        logit_scale_last = float(losses["logit_scale"].item())
        num_batches += 1
        num_samples += bsz

        pbar.set_postfix(
            loss=f"{total_loss_sum / num_batches:.3f}",
            clip=f"{clip_loss_sum / num_batches:.3f}",
            ctc=f"{ctc_loss_sum / num_batches:.3f}",
            lr=f"{optimizer.param_groups[0]['lr']:.2e}",
        )

    if pending_accum > 0:
        _optimizer_step()

    elapsed = max(1e-6, time.perf_counter() - start_time)
    metrics = {
        "loss": total_loss_sum / max(1, num_batches),
        "loss_clip": clip_loss_sum / max(1, num_batches),
        "loss_ctc": ctc_loss_sum / max(1, num_batches),
        "logit_scale": logit_scale_last,
        "lr": float(optimizer.param_groups[0]["lr"]),
        "samples_per_sec": float(num_samples) / elapsed,
    }
    return metrics, global_step


@torch.no_grad()
def evaluate(
    model: TextCLIPModel,
    criterion: TextCLIPCTCLoss,
    augmentor: GPUAugmentor,
    tokenizer: CharTokenizer,
    loader: DataLoader,
    device: torch.device,
    use_amp: bool,
    amp_dtype: torch.dtype,
    epoch: int,
) -> tuple[dict[str, float], list[tuple[str, str]]]:
    model.eval()
    criterion.eval()
    augmentor.eval()

    use_clip = criterion.lambda_clip > 0.0
    total_loss_sum = 0.0
    clip_loss_sum = 0.0
    ctc_loss_sum = 0.0
    num_batches = 0

    all_preds: list[str] = []
    all_targets: list[str] = []

    pbar = tqdm(loader, desc=f"Epoch {epoch:03d} [val]  ", leave=False)
    for batch in pbar:
        images = batch["images"].to(device, non_blocking=True)
        images = augmentor(images)

        text_tokens = batch["text_tokens"].to(device, non_blocking=True) if use_clip else None
        hard_neg_tokens = (
            batch["hard_neg_tokens"].to(device, non_blocking=True)
            if use_clip and batch["hard_neg_tokens"].shape[1] > 0
            else None
        )
        ctc_targets = batch["ctc_targets"].to(device, non_blocking=True)
        ctc_target_lengths = batch["ctc_target_lengths"].to(device, non_blocking=True)
        texts = batch["texts"]

        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            outputs = model(
                images=images,
                text_tokens=text_tokens,
                hard_neg_tokens=hard_neg_tokens,
            )
            losses = criterion(
                outputs=outputs,
                ctc_targets=ctc_targets,
                ctc_target_lengths=ctc_target_lengths,
                texts=texts,
            )

        total_loss_sum += float(losses["loss"].item())
        clip_loss_sum += float(losses["loss_clip"].item())
        ctc_loss_sum += float(losses["loss_ctc"].item())
        num_batches += 1

        preds = tokenizer.batch_decode_ctc_greedy(outputs["ctc_logits"])
        all_preds.extend(preds)
        all_targets.extend(texts)

    ocr_metrics = compute_ocr_metrics(all_preds, all_targets)
    metrics = {
        "loss": total_loss_sum / max(1, num_batches),
        "loss_clip": clip_loss_sum / max(1, num_batches),
        "loss_ctc": ctc_loss_sum / max(1, num_batches),
        "word_acc": ocr_metrics["word_acc"],
        "word_acc_ci": ocr_metrics["word_acc_ci"],
        "alnum36_acc": ocr_metrics["alnum36_acc"],
        "cer": ocr_metrics["cer"],
    }
    samples = list(zip(all_targets[:5], all_preds[:5]))
    return metrics, samples


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train RepText-CLIP OCR model.")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config file.")
    parser.add_argument(
        "--save_dir",
        type=str,
        required=True,
        help="Directory for checkpoints and TensorBoard logs (e.g. Google Drive path).",
    )
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Path to checkpoint (last.pt) to resume full training state.",
    )
    parser.add_argument(
        "--init_from",
        type=str,
        default=None,
        help="Path to checkpoint to load model weights only (for Stage-1 CLIP -> Stage-2 CTC).",
    )
    # Optional CLI overrides for switching seamlessly between A100 and L4.
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--grad_accum_steps", type=int, default=None)
    parser.add_argument("--num_workers", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--lambda_clip", type=float, default=None)
    parser.add_argument("--lambda_clip_end", type=float, default=None)
    parser.add_argument(
        "--clip_schedule",
        type=str,
        default=None,
        choices=["constant", "cosine", "linear"],
    )
    parser.add_argument("--clip_decay_end_fraction", type=float, default=None)
    parser.add_argument("--lambda_ctc", type=float, default=None)
    parser.add_argument("--data_fraction", type=float, default=None)
    parser.add_argument(
        "--monitor_metric",
        type=str,
        default=None,
        choices=["word_acc", "alnum36_acc", "loss_clip"],
    )
    parser.add_argument("--precision", type=str, default=None, choices=["bf16", "fp16", "fp32"])
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.resume and args.init_from:
        raise ValueError("Pass only one of --resume or --init_from, not both.")

    cfg = apply_cli_overrides(load_config(args.config), args)
    tcfg = cfg["training"]
    dcfg = cfg["data"]
    lcfg = cfg["loss"]

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    tb_dir = save_dir / "runs"
    tb_dir.mkdir(parents=True, exist_ok=True)

    # Persist resolved config for reproducibility.
    with open(save_dir / "resolved_config.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)

    seed = int(tcfg.get("seed", 42))
    set_seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp, amp_dtype, use_scaler = resolve_amp(tcfg.get("precision", "bf16"), device)
    git_commit = get_git_commit()

    print("=" * 72)
    print(f"RepText-CLIP Training | device={device} | amp={use_amp} ({amp_dtype}) | scaler={use_scaler}")
    print(f"Save dir: {save_dir} | git commit: {git_commit}")
    print(
        f"Batch: {tcfg['batch_size']} x grad_accum={tcfg.get('grad_accum_steps', 1)} "
        f"(effective {tcfg['batch_size'] * tcfg.get('grad_accum_steps', 1)})"
    )
    clip_schedule = str(lcfg.get("clip_schedule", "constant")).lower().strip()
    if clip_schedule != "constant":
        print(
            f"Loss weights: lambda_clip={lcfg['lambda_clip']} -> {lcfg.get('lambda_clip_end', 0.0)} "
            f"({clip_schedule}, end_frac={lcfg.get('clip_decay_end_fraction', 1.0)}, "
            f"hold={lcfg.get('clip_hold_epochs', 0)}), lambda_ctc={lcfg['lambda_ctc']}"
        )
    else:
        print(f"Loss weights: lambda_clip={lcfg['lambda_clip']}, lambda_ctc={lcfg['lambda_ctc']}")
    print("=" * 72)

    tokenizer = CharTokenizer()
    model = build_model_from_cfg(cfg, tokenizer).to(device)
    criterion = TextCLIPCTCLoss(
        blank_id=tokenizer.blank_id,
        lambda_clip=lcfg.get("lambda_clip", 1.0),
        lambda_ctc=lcfg.get("lambda_ctc", 1.0),
        init_temperature=lcfg.get("init_temperature", 0.07),
        max_logit_scale=lcfg.get("max_logit_scale", 100.0),
        label_smoothing=lcfg.get("label_smoothing", 0.0),
    ).to(device)

    augment_on_gpu = bool(dcfg.get("augment_on_gpu", True))
    augmentor = GPUAugmentor().to(device) if augment_on_gpu else nn.Identity().to(device)

    train_dataset, val_dataset, data_source = build_datasets(cfg, tokenizer)
    is_iterable = isinstance(train_dataset, IterableDataset)

    num_workers = int(dcfg.get("num_workers", 2))
    pin_memory = device.type == "cuda"
    batch_size = int(tcfg["batch_size"])
    grad_accum_steps = max(1, int(tcfg.get("grad_accum_steps", 1)))

    print(
        f"Data source: {data_source} | train_len={len(train_dataset):,} "
        f"| val_len={len(val_dataset):,} | iterable={is_iterable}"
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=(not is_iterable),
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=True,
        collate_fn=ocr_collate_fn,
        persistent_workers=(num_workers > 0 and not is_iterable),
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=min(batch_size, 512),
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
        collate_fn=ocr_collate_fn,
        persistent_workers=(num_workers > 0),
    )

    epochs = int(tcfg.get("epochs", 50))
    num_batches_per_epoch = max(1, len(train_dataset) // batch_size)
    steps_per_epoch = max(1, math.ceil(num_batches_per_epoch / float(grad_accum_steps)))
    total_steps = epochs * steps_per_epoch
    warmup_epochs = float(tcfg.get("warmup_epochs", 2.0))
    warmup_steps = int(warmup_epochs * steps_per_epoch)

    optimizer = build_optimizer(
        model=model,
        criterion=criterion,
        lr=float(tcfg.get("lr", 1e-3)),
        weight_decay=float(tcfg.get("weight_decay", 0.01)),
        betas=tuple(tcfg.get("betas", [0.9, 0.98])),
    )
    scheduler = build_scheduler(
        optimizer=optimizer,
        total_steps=total_steps,
        warmup_steps=warmup_steps,
        min_lr_ratio=float(tcfg.get("min_lr_ratio", 0.05)),
    )
    scaler = torch.amp.GradScaler(device="cuda", enabled=use_scaler)

    # Metric selection: explicit config override, else alnum36_acc for real/stream, word_acc for synthetic.
    if criterion.lambda_ctc <= 0.0:
        monitor_name = "loss_clip"
    else:
        default_monitor = "alnum36_acc" if data_source != "synthetic" else "word_acc"
        monitor_name = str(tcfg.get("monitor_metric", default_monitor))
    monitor_higher_better = monitor_name != "loss_clip"
    best_metric = -float("inf") if monitor_higher_better else float("inf")
    start_epoch = 0
    global_step = 0

    if args.init_from:
        print(f"[Init] Loading model weights only from {args.init_from}")
        ckpt = torch.load(args.init_from, map_location=device, weights_only=False)
        state = ckpt.get("model_state_dict", ckpt)
        missing, unexpected = model.load_state_dict(state, strict=False)
        print(f"[Init] missing_keys={len(missing)}, unexpected_keys={len(unexpected)}")

    if args.resume:
        print(f"[Resume] Loading full training state from {args.resume}")
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        if "criterion_state_dict" in ckpt:
            criterion.load_state_dict(ckpt["criterion_state_dict"])
        if "optimizer_state_dict" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if "scheduler_state_dict" in ckpt:
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        if use_scaler and "scaler_state_dict" in ckpt and ckpt["scaler_state_dict"] is not None:
            scaler.load_state_dict(ckpt["scaler_state_dict"])
        start_epoch = int(ckpt.get("epoch", -1)) + 1
        global_step = int(ckpt.get("global_step", 0))
        if ckpt.get("monitor_name", monitor_name) == monitor_name and "best_metric" in ckpt:
            best_metric = float(ckpt["best_metric"])
        print(
            f"[Resume] Continuing from epoch {start_epoch}/{epochs} | "
            f"global_step={global_step} | best_{monitor_name}={best_metric:.4f}"
        )

    writer = SummaryWriter(log_dir=str(tb_dir))
    grad_clip_norm = float(tcfg.get("grad_clip_norm", 1.0))

    try:
        for epoch in range(start_epoch, epochs):
            if hasattr(train_dataset, "set_epoch"):
                train_dataset.set_epoch(epoch)
            cur_lambda_clip = compute_lambda_clip(epoch, epochs, lcfg)
            criterion.lambda_clip = cur_lambda_clip

            train_metrics, global_step = train_one_epoch(
                model=model,
                criterion=criterion,
                augmentor=augmentor,
                loader=train_loader,
                optimizer=optimizer,
                scheduler=scheduler,
                scaler=scaler,
                device=device,
                use_amp=use_amp,
                amp_dtype=amp_dtype,
                grad_accum_steps=grad_accum_steps,
                grad_clip_norm=grad_clip_norm,
                epoch=epoch,
                global_step=global_step,
                total_batches=num_batches_per_epoch,
            )

            val_metrics, val_samples = evaluate(
                model=model,
                criterion=criterion,
                augmentor=augmentor,
                tokenizer=tokenizer,
                loader=val_loader,
                device=device,
                use_amp=use_amp,
                amp_dtype=amp_dtype,
                epoch=epoch,
            )

            # Console logging.
            print(
                f"Epoch {epoch:03d}/{epochs - 1:03d} | "
                f"Train L={train_metrics['loss']:.4f} "
                f"(CLIP={train_metrics['loss_clip']:.4f}, CTC={train_metrics['loss_ctc']:.4f}) | "
                f"Val L={val_metrics['loss']:.4f} "
                f"(CLIP={val_metrics['loss_clip']:.4f}, CTC={val_metrics['loss_ctc']:.4f}) | "
                f"Acc={val_metrics['word_acc'] * 100:.2f}% "
                f"(CI={val_metrics['word_acc_ci'] * 100:.2f}%, "
                f"Alnum36={val_metrics['alnum36_acc'] * 100:.2f}%) | "
                f"CER={val_metrics['cer'] * 100:.2f}% | "
                f"scale={train_metrics['logit_scale']:.2f} | "
                f"lam_clip={cur_lambda_clip:.3f} | "
                f"lr={train_metrics['lr']:.2e} | "
                f"{train_metrics['samples_per_sec']:.0f} img/s"
            )
            if val_samples and criterion.lambda_ctc > 0.0:
                preview = " | ".join(f"'{tgt}' -> '{pred}'" for tgt, pred in val_samples)
                print(f"  Samples: {preview}")

            # TensorBoard logging.
            writer.add_scalar("train/loss", train_metrics["loss"], epoch)
            writer.add_scalar("train/loss_clip", train_metrics["loss_clip"], epoch)
            writer.add_scalar("train/loss_ctc", train_metrics["loss_ctc"], epoch)
            writer.add_scalar("train/logit_scale", train_metrics["logit_scale"], epoch)
            writer.add_scalar("train/lambda_clip", cur_lambda_clip, epoch)
            writer.add_scalar("train/lr", train_metrics["lr"], epoch)
            writer.add_scalar("train/samples_per_sec", train_metrics["samples_per_sec"], epoch)

            writer.add_scalar("val/loss", val_metrics["loss"], epoch)
            writer.add_scalar("val/loss_clip", val_metrics["loss_clip"], epoch)
            writer.add_scalar("val/loss_ctc", val_metrics["loss_ctc"], epoch)
            writer.add_scalar("val/word_acc", val_metrics["word_acc"], epoch)
            writer.add_scalar("val/word_acc_ci", val_metrics["word_acc_ci"], epoch)
            writer.add_scalar("val/alnum36_acc", val_metrics["alnum36_acc"], epoch)
            writer.add_scalar("val/cer", val_metrics["cer"], epoch)
            writer.flush()

            current_metric = val_metrics[monitor_name]
            is_best = (
                current_metric > best_metric if monitor_higher_better else current_metric < best_metric
            )
            if is_best:
                best_metric = current_metric

            ckpt_payload = {
                "epoch": epoch,
                "global_step": global_step,
                "model_state_dict": model.state_dict(),
                "criterion_state_dict": criterion.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "scaler_state_dict": scaler.state_dict() if use_scaler else None,
                "best_metric": best_metric,
                "monitor_name": monitor_name,
                "val_metrics": val_metrics,
                "train_metrics": train_metrics,
                "config": cfg,
                "git_commit": git_commit,
            }
            atomic_torch_save(ckpt_payload, save_dir / "last.pt")
            if is_best:
                atomic_torch_save(ckpt_payload, save_dir / "best.pt")
                print(f"  [Saved best.pt] {monitor_name}={best_metric:.4f}")
    finally:
        writer.close()

    print(f"Training complete. Best {monitor_name}={best_metric:.4f}. Checkpoints in {save_dir}")


if __name__ == "__main__":
    main()
