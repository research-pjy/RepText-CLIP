"""Head-to-head OCR evaluation, stress testing, real STR benchmarks, and deploy export.

Features:
  1. Loads one or more training checkpoints, verifies strict IEEE float32
     re-parameterization equivalence (max_diff < 1e-4, TF32 disabled during check),
     and optionally exports fused FP16 deploy checkpoints.
  2. Evaluates all checkpoints on identical, deterministically seeded suites:
       - val_clean (synthetic validation split, seed=1337)
       - degradation stress tests (heavy blur, low-res, noise/low contrast,
         strong affine, occlusion, combined hard)
       - confusable spelling & repeated-character stress suite
       - optional real scene-text benchmarks via HuggingFace datasets
         (IIIT5K, SVT, IC13, IC15) with lazy import
  3. Prints aligned comparison tables, deltas, and disagreement examples, and
     optionally saves full results as JSON.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import sys
import time
from pathlib import Path
from typing import Any, Callable

# Ensure repo root is importable without setting PYTHONPATH=.
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from data.synthetic_ocr import (
    ASCII_ALPHANUM,
    SyntheticOCRDataset,
    discover_system_fonts,
    render_text_crop,
)
from models.text_clip import CharTokenizer, TextCLIPModel
from utils.metrics import compute_ocr_metrics

DEFAULT_REAL_BENCHMARKS: list[tuple[str, list[str]]] = [
    ("IIIT5K", ["MiXaiLL76/IIIT5K_OCR", "Bekhouche/IIIT5K_STR", "tysirai/IIIT5K-STR"]),
    ("SVT", ["Bekhouche/SVT_STR", "tysirai/SVT-STR"]),
    ("IC13", ["Bekhouche/IC13_STR", "tysirai/IC13-STR"]),
    ("IC15", ["Bekhouche/IC15_STR", "tysirai/IC15-STR"]),
    ("CUTE80", ["Bekhouche/CUTE_STR", "tysirai/CUTE80-STR"]),
]

REPEAT_SEED_WORDS: list[str] = [
    "Balloon", "Bookkeeper", "Coffee", "Committee", "Success", "Address",
    "Mississippi", "Parallel", "Millennium", "Battery", "Scanner", "Letter",
    "001122", "AABBCC", "ll11II", "OO00DD", "SS5588", "mmrrnn", "990009",
    "zz22ZZ", "ppqqbb", "wwwvvv", "CCOO00", "334455",
]

CONFUSABLE_POOL = "0OQD1lI5S8B2Z6Gaeo"
CONFUSABLE_BIGRAMS: list[str] = ["rn", "m", "cl", "d", "vv", "w", "Il", "1l", "O0", "8B", "5S"]

_ALNUM_RE = re.compile(r"[^a-z0-9]")


def _atomic_torch_save(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp_path)
    os.replace(tmp_path, path)


def _parse_named_spec(spec: str, fallback_from_parent: bool = True) -> tuple[str, str]:
    if "=" in spec:
        name, val = spec.split("=", 1)
        return name.strip(), val.strip()
    p = Path(spec)
    name = p.parent.name if fallback_from_parent and p.parent.name else p.stem
    return name, spec.strip()


def _normalize(x: torch.Tensor) -> torch.Tensor:
    return (x - 0.5) / 0.5


def _alnum36(text: str) -> str:
    return _ALNUM_RE.sub("", text.lower())


def _compute_alnum36_acc(preds: list[str], targets: list[str]) -> float:
    if not targets:
        return 0.0
    hits = sum(1 for p, t in zip(preds, targets) if _alnum36(p) == _alnum36(t))
    return hits / float(len(targets))


def _make_gaussian_kernel_5x5(device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    k1d = torch.tensor([1.0, 4.0, 6.0, 4.0, 1.0], device=device, dtype=dtype)
    k2d = torch.outer(k1d, k1d)
    k2d = k2d / k2d.sum()
    return k2d.view(1, 1, 5, 5).repeat(3, 1, 1, 1)


def _gaussian_blur(x: torch.Tensor, passes: int = 1) -> torch.Tensor:
    kernel = _make_gaussian_kernel_5x5(x.device, x.dtype)
    out = x
    for _ in range(passes):
        out = F.conv2d(F.pad(out, (2, 2, 2, 2), mode="replicate"), kernel, groups=3)
    return out


def _apply_affine(
    x: torch.Tensor,
    max_angle_deg: float,
    max_shear: float,
    scale_range: tuple[float, float],
    gen: torch.Generator,
    shift_x: float = 0.04,
    shift_y: float = 0.08,
) -> torch.Tensor:
    bsz, _, height, width = x.shape
    device = x.device
    dtype = x.dtype

    def _u(lo: float, hi: float) -> torch.Tensor:
        r = torch.rand(bsz, generator=gen, device=device, dtype=torch.float32)
        return lo + (hi - lo) * r

    angles = _u(-max_angle_deg, max_angle_deg) * (math.pi / 180.0)
    scales = _u(scale_range[0], scale_range[1])
    shears = _u(-max_shear, max_shear)
    tx = _u(-shift_x, shift_x)
    ty = _u(-shift_y, shift_y)

    cos_a = torch.cos(angles) / scales
    sin_a = torch.sin(angles) / scales
    aspect_hw = float(height) / float(width)
    aspect_wh = float(width) / float(height)

    theta = torch.zeros((bsz, 2, 3), device=device, dtype=torch.float32)
    theta[:, 0, 0] = cos_a
    theta[:, 0, 1] = (-sin_a + shears) * aspect_hw
    theta[:, 0, 2] = tx
    theta[:, 1, 0] = sin_a * aspect_wh
    theta[:, 1, 1] = cos_a
    theta[:, 1, 2] = ty

    grid = F.affine_grid(theta, size=x.size(), align_corners=False).to(dtype=dtype)
    return F.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=False)


def _apply_occlusion(x: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    out = x.clone()
    bsz, _, height, width = out.shape
    means = out.mean(dim=(2, 3), keepdim=True)
    for i in range(bsz):
        num_patches = 1 + int(torch.randint(0, 2, (1,), generator=gen, device=x.device).item())
        for _ in range(num_patches):
            pw = int(
                width
                * (0.09 + 0.08 * float(torch.rand(1, generator=gen, device=x.device).item()))
            )
            ph = int(
                height
                * (0.45 + 0.35 * float(torch.rand(1, generator=gen, device=x.device).item()))
            )
            pw = max(2, min(pw, width - 2))
            ph = max(2, min(ph, height - 2))
            x0 = int(torch.randint(0, max(1, width - pw), (1,), generator=gen, device=x.device).item())
            y0 = int(torch.randint(0, max(1, height - ph), (1,), generator=gen, device=x.device).item())
            out[i, :, y0 : y0 + ph, x0 : x0 + pw] = means[i]
    return out


def _apply_contrast(x: torch.Tensor, factor: float) -> torch.Tensor:
    return ((x - 0.5) * factor + 0.5).clamp(0.0, 1.0)


def _apply_noise(x: torch.Tensor, std: float, gen: torch.Generator) -> torch.Tensor:
    noise = torch.randn(x.shape, generator=gen, device=x.device, dtype=x.dtype) * std
    return (x + noise).clamp(0.0, 1.0)


def build_degradations() -> dict[str, Callable[[torch.Tensor, torch.Generator], torch.Tensor]]:
    return {
        "stress_heavy_blur": lambda x, g: _gaussian_blur(x, passes=2).clamp(0.0, 1.0),
        "stress_low_res": lambda x, g: F.interpolate(
            F.interpolate(x, size=(12, 48), mode="bilinear", align_corners=False),
            size=(x.shape[2], x.shape[3]),
            mode="bilinear",
            align_corners=False,
        ).clamp(0.0, 1.0),
        "stress_noise_low_contrast": lambda x, g: _apply_noise(_apply_contrast(x, 0.45), 0.14, g),
        "stress_strong_geom": lambda x, g: _apply_affine(
            x, max_angle_deg=11.0, max_shear=0.22, scale_range=(0.85, 1.10), gen=g
        ).clamp(0.0, 1.0),
        "stress_occlusion": lambda x, g: _apply_occlusion(x, g),
        "stress_combined_hard": lambda x, g: _apply_noise(
            _apply_contrast(
                _gaussian_blur(
                    _apply_affine(
                        x, max_angle_deg=8.0, max_shear=0.14, scale_range=(0.90, 1.06), gen=g
                    ),
                    passes=1,
                ),
                0.60,
            ),
            0.08,
            g,
        ),
    }


def _sample_confusable_text(rng: random.Random) -> str:
    bucket = rng.random()
    if bucket < 0.40:
        # Confusable-heavy tokens (0/O/Q/D, 1/l/I, 5/S, 8/B, rn/m, cl/d, vv/w).
        target_len = rng.randint(4, 14)
        pieces: list[str] = []
        cur = 0
        while cur < target_len:
            if rng.random() < 0.35 and cur + 2 <= target_len:
                p = rng.choice(CONFUSABLE_BIGRAMS)
            else:
                p = rng.choice(CONFUSABLE_POOL)
            pieces.append(p)
            cur += len(p)
        return "".join(pieces)[:18]
    if bucket < 0.70:
        # Repeated-character strings (stresses CTC blank transitions).
        if rng.random() < 0.5:
            return rng.choice(REPEAT_SEED_WORDS)
        target_len = rng.randint(6, 14)
        pieces = []
        cur = 0
        while cur < target_len:
            ch = rng.choice(ASCII_ALPHANUM)
            rep = rng.choice([2, 2, 2, 3])
            pieces.append(ch * rep)
            cur += rep
        return "".join(pieces)[:18]
    # Long mixed-case alphanumeric strings (stresses full T=32 horizontal alignment).
    length = rng.randint(12, 18)
    return "".join(rng.choice(ASCII_ALPHANUM) for _ in range(length))


class ConfusableOCRDataset(Dataset):
    """Deterministic spelling, confusable-char, and repeated-char OCR stress dataset."""

    def __init__(
        self,
        num_samples: int,
        img_height: int = 32,
        img_width: int = 128,
        seed: int = 2026,
    ) -> None:
        super().__init__()
        self.num_samples = int(num_samples)
        self.img_height = int(img_height)
        self.img_width = int(img_width)
        self.seed = int(seed)
        self.fonts = discover_system_fonts()

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> dict[str, Any]:
        rng = random.Random(self.seed + idx * 1000003)
        text = _sample_confusable_text(rng)
        img = render_text_crop(
            text=text,
            width=self.img_width,
            height=self.img_height,
            fonts=self.fonts,
            rng=rng,
            augment_on_cpu=False,
        )
        arr = np.asarray(img, dtype=np.float32) * (1.0 / 255.0)
        image_tensor = torch.from_numpy(arr).permute(2, 0, 1).contiguous()
        return {"image": image_tensor, "text": text}


def _simple_collate(batch: list[dict[str, Any]]) -> tuple[torch.Tensor, list[str]]:
    images = torch.stack([b["image"] for b in batch], dim=0)
    texts = [b["text"] for b in batch]
    return images, texts


def _synthetic_collate(batch: list[dict[str, Any]]) -> tuple[torch.Tensor, list[str]]:
    images = torch.stack([b["image"] for b in batch], dim=0)
    texts = [b["text"] for b in batch]
    return images, texts


def load_and_deploy_checkpoint(
    name: str,
    ckpt_path: str,
    tokenizer: CharTokenizer,
    device: torch.device,
    export_dir: Path | None = None,
) -> tuple[TextCLIPModel, dict[str, Any]]:
    path = Path(ckpt_path)
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}")

    ckpt = torch.load(path, map_location=device, weights_only=False)
    cfg = ckpt.get("config", {}) if isinstance(ckpt, dict) else {}
    mcfg = cfg.get("model", {}) if isinstance(cfg, dict) else {}
    dcfg = cfg.get("data", {}) if isinstance(cfg, dict) else {}
    already_deploy = bool(ckpt.get("deploy", False)) if isinstance(ckpt, dict) else False

    model = TextCLIPModel(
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
        deploy=already_deploy,
    ).to(device)

    state_dict = ckpt.get("model_state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
    model.load_state_dict(state_dict, strict=True)
    model.eval().float()

    max_diff = 0.0
    if not already_deploy:
        prev_cudnn_tf32 = torch.backends.cudnn.allow_tf32
        prev_matmul_tf32 = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
        try:
            gen = torch.Generator(device=device).manual_seed(0)
            probe = torch.randn(
                8,
                3,
                int(dcfg.get("img_height", 32)),
                int(dcfg.get("img_width", 128)),
                generator=gen,
                device=device,
                dtype=torch.float32,
            )
            with torch.no_grad():
                pre_logits = model(probe)["ctc_logits"].clone()
            model.switch_to_deploy()
            assert model.text_encoder is None, f"[{name}] text_encoder was not deleted!"
            assert model.head_clip is None, f"[{name}] head_clip was not deleted!"
            with torch.no_grad():
                post_logits = model(probe)["ctc_logits"]
            max_diff = float((pre_logits - post_logits).abs().max().item())
            assert max_diff < 1e-4, f"[{name}] fusion max_diff={max_diff:.3e} >= 1e-4"
        finally:
            torch.backends.cudnn.allow_tf32 = prev_cudnn_tf32
            torch.backends.cuda.matmul.allow_tf32 = prev_matmul_tf32

    deploy_params = sum(p.numel() for p in model.parameters())
    fp16_mb = (deploy_params * 2) / (1024.0 ** 2)
    epoch = ckpt.get("epoch", None) if isinstance(ckpt, dict) else None

    print(
        f"[Loaded] {name:<14s} | epoch={epoch} | deploy_params={deploy_params:,} "
        f"| fp16={fp16_mb:.2f} MB | fusion_max_diff={max_diff:.2e}"
    )

    exported_path: str | None = None
    if export_dir is not None:
        out_path = export_dir / f"deploy_{name}_fp16.pt"
        fp16_state = {
            k: (v.detach().half().cpu() if v.is_floating_point() else v.detach().cpu())
            for k, v in model.state_dict().items()
        }
        _atomic_torch_save(
            {
                "model_state_dict": fp16_state,
                "deploy": True,
                "model_cfg": mcfg,
                "vocab_size": tokenizer.vocab_size,
                "source_checkpoint": str(path),
                "source_epoch": epoch,
            },
            out_path,
        )
        exported_path = str(out_path)
        print(f"  [Exported] {out_path}")

    meta = {
        "path": str(path),
        "epoch": epoch,
        "deploy_params": deploy_params,
        "fp16_mb": round(fp16_mb, 3),
        "fusion_max_diff": max_diff,
        "exported_path": exported_path,
    }
    return model, meta


@torch.no_grad()
def evaluate_loader(
    model: TextCLIPModel,
    tokenizer: CharTokenizer,
    loader: DataLoader,
    device: torch.device,
    transform_fn: Callable[[torch.Tensor, torch.Generator], torch.Tensor] | None = None,
    seed: int = 0,
    collect_alnum36: bool = False,
) -> tuple[dict[str, float], list[str], list[str]]:
    model.eval()
    all_preds: list[str] = []
    all_targets: list[str] = []

    for batch_idx, (images, texts) in enumerate(loader):
        images = images.to(device, non_blocking=True)
        if transform_fn is not None:
            gen = torch.Generator(device=device).manual_seed(seed + batch_idx * 10007)
            images = transform_fn(images, gen)
        images = _normalize(images)
        logits = model(images)["ctc_logits"]
        preds = tokenizer.batch_decode_ctc_greedy(logits)
        all_preds.extend(preds)
        all_targets.extend(texts)

    metrics = compute_ocr_metrics(all_preds, all_targets)
    metrics["num_samples"] = float(len(all_targets))
    if collect_alnum36:
        metrics["alnum36_acc"] = _compute_alnum36_acc(all_preds, all_targets)
    return metrics, all_preds, all_targets


def _pick_columns(column_names: list[str]) -> tuple[str | None, str | None]:
    img_candidates = ("image", "img", "pixel_values")
    txt_candidates = ("text", "label", "ground_truth", "word", "gt", "annotation")
    img_col = next((c for c in img_candidates if c in column_names), None)
    txt_col = next((c for c in txt_candidates if c in column_names), None)
    return img_col, txt_col


def _extract_label(raw_label: Any) -> str | None:
    if isinstance(raw_label, str):
        s = raw_label.strip()
        return s if s else None
    if isinstance(raw_label, dict):
        for k in ("text", "word", "label"):
            v = raw_label.get(k)
            if isinstance(v, str) and v.strip():
                return v.strip()
    return None


@torch.no_grad()
def evaluate_hf_dataset(
    models: dict[str, TextCLIPModel],
    tokenizer: CharTokenizer,
    bench_name: str,
    repo_candidates: list[str],
    device: torch.device,
    batch_size: int = 256,
    img_width: int = 128,
    img_height: int = 32,
) -> dict[str, dict[str, float]] | None:
    try:
        from datasets import load_dataset
    except ImportError:
        print(
            "[Real STR] Package 'datasets' is not installed. "
            "Run: pip install -q datasets"
        )
        return None

    ds = None
    used_repo = None
    last_err: Exception | None = None
    for spec in repo_candidates:
        if ":" in spec:
            repo_id, explicit_split = spec.split(":", 1)
        else:
            repo_id, explicit_split = spec, None
        try:
            loaded = load_dataset(repo_id)
            if explicit_split and explicit_split in loaded:
                split_name = explicit_split
            elif "test" in loaded:
                split_name = "test"
            elif "validation" in loaded:
                split_name = "validation"
            elif "val" in loaded:
                split_name = "val"
            else:
                split_name = next(iter(loaded.keys()))
            ds = loaded[split_name]
            used_repo = f"{repo_id}:{split_name}"
            break
        except Exception as exc:  # pragma: no cover - network/HF dependent
            last_err = exc

    if ds is None:
        print(f"[Real STR] SKIP {bench_name}: could not load candidates {repo_candidates} ({last_err})")
        return None

    img_col, txt_col = _pick_columns(list(ds.column_names))
    if img_col is None or txt_col is None:
        print(
            f"[Real STR] SKIP {bench_name} ({used_repo}): could not detect image/text columns "
            f"from {ds.column_names}"
        )
        return None

    tensors: list[torch.Tensor] = []
    targets: list[str] = []
    for row in ds:
        label = _extract_label(row[txt_col])
        img = row[img_col]
        if label is None or img is None:
            continue
        if not isinstance(img, Image.Image):
            try:
                img = Image.fromarray(np.asarray(img))
            except Exception:
                continue
        img = img.convert("RGB").resize((img_width, img_height), resample=Image.BILINEAR)
        arr = np.asarray(img, dtype=np.float32) * (1.0 / 255.0)
        tensors.append(torch.from_numpy(arr).permute(2, 0, 1))
        targets.append(label)

    if not targets:
        print(f"[Real STR] SKIP {bench_name} ({used_repo}): zero valid (image, label) rows.")
        return None

    all_images = torch.stack(tensors, dim=0)
    print(f"[Real STR] Evaluating {bench_name} ({used_repo}, N={len(targets)}) ...")

    results: dict[str, dict[str, float]] = {}
    for m_name, model in models.items():
        preds: list[str] = []
        for start in range(0, all_images.shape[0], batch_size):
            batch = all_images[start : start + batch_size].to(device, non_blocking=True)
            batch = _normalize(batch)
            logits = model(batch)["ctc_logits"]
            preds.extend(tokenizer.batch_decode_ctc_greedy(logits))
        metrics = compute_ocr_metrics(preds, targets)
        metrics["alnum36_acc"] = _compute_alnum36_acc(preds, targets)
        metrics["num_samples"] = float(len(targets))
        results[m_name] = metrics

    return results


def _print_comparison_table(
    all_results: dict[str, dict[str, dict[str, float]]],
    model_names: list[str],
    suite_order: list[str],
    show_alnum: bool = False,
) -> None:
    if not suite_order:
        return
    metric_label = "Alnum36" if show_alnum else "WordAcc"
    metric_key = "alnum36_acc" if show_alnum else "word_acc"

    header = f"{'Benchmark':<26s}"
    for mn in model_names:
        header += f" | {mn + ' ' + metric_label:>18s} {'CER':>7s}"
    if len(model_names) >= 2:
        header += f" | {'Delta(' + model_names[0] + '-' + model_names[1] + ')':>18s}"
    print("\n" + header)
    print("-" * len(header))

    for suite in suite_order:
        if suite not in all_results:
            continue
        row = f"{suite:<26s}"
        vals: list[float] = []
        for mn in model_names:
            m = all_results[suite][mn]
            acc = m.get(metric_key, m["word_acc"]) * 100.0
            cer = m["cer"] * 100.0
            vals.append(acc)
            row += f" | {acc:17.2f}% {cer:6.2f}%"
        if len(vals) >= 2:
            delta = vals[0] - vals[1]
            row += f" | {delta:+17.2f}pp"
        print(row)


def _print_disagreements(
    suite_name: str,
    name_a: str,
    name_b: str,
    preds_a: list[str],
    preds_b: list[str],
    targets: list[str],
    limit: int = 5,
) -> None:
    a_wins: list[tuple[str, str, str]] = []
    b_wins: list[tuple[str, str, str]] = []
    for pa, pb, gt in zip(preds_a, preds_b, targets):
        if pa == gt and pb != gt and len(a_wins) < limit:
            a_wins.append((gt, pa, pb))
        elif pb == gt and pa != gt and len(b_wins) < limit:
            b_wins.append((gt, pa, pb))
        if len(a_wins) >= limit and len(b_wins) >= limit:
            break

    if not a_wins and not b_wins:
        return
    print(f"\n[Disagreements on {suite_name}]")
    if a_wins:
        print(f"  {name_a} RIGHT, {name_b} WRONG:")
        for gt, pa, pb in a_wins:
            print(f"    GT='{gt}' | {name_a}='{pa}' | {name_b}='{pb}'")
    if b_wins:
        print(f"  {name_b} RIGHT, {name_a} WRONG:")
        for gt, pa, pb in b_wins:
            print(f"    GT='{gt}' | {name_a}='{pa}' | {name_b}='{pb}'")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate, stress-test, benchmark, and export RepText-CLIP checkpoints."
    )
    parser.add_argument(
        "--checkpoints",
        nargs="+",
        required=True,
        help="One or more 'name=path/to/best.pt' pairs (or bare paths).",
    )
    parser.add_argument(
        "--export_dir",
        type=str,
        default=None,
        help="Optional directory to save fused deploy_<name>_fp16.pt checkpoints.",
    )
    parser.add_argument(
        "--save_json",
        type=str,
        default=None,
        help="Optional path to save full structured results JSON.",
    )
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--val_samples", type=int, default=4096)
    parser.add_argument("--stress_samples", type=int, default=2048)
    parser.add_argument(
        "--real_benchmarks",
        action="store_true",
        help="Evaluate on standard real STR benchmarks (IIIT5K, SVT, IC13, IC15) via HF datasets.",
    )
    parser.add_argument(
        "--hf_datasets",
        nargs="*",
        default=None,
        help="Optional custom HuggingFace datasets formatted as 'name=repo_id[:split]'.",
    )
    parser.add_argument(
        "--skip_stress",
        action="store_true",
        help="Skip synthetic degradation and confusable stress suites.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if args.device == "auto"
        else torch.device(args.device)
    )
    export_dir = Path(args.export_dir) if args.export_dir else None
    tokenizer = CharTokenizer()

    print("=" * 78)
    print(f"RepText-CLIP Head-to-Head Eval & Deploy Export | device={device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    print("=" * 78)

    t0 = time.perf_counter()
    models: dict[str, TextCLIPModel] = {}
    metas: dict[str, dict[str, Any]] = {}
    for spec in args.checkpoints:
        name, path = _parse_named_spec(spec)
        model, meta = load_and_deploy_checkpoint(
            name=name,
            ckpt_path=path,
            tokenizer=tokenizer,
            device=device,
            export_dir=export_dir,
        )
        models[name] = model
        metas[name] = meta

    model_names = list(models.keys())
    all_results: dict[str, dict[str, dict[str, float]]] = {}
    saved_preds: dict[str, dict[str, tuple[list[str], list[str]]]] = {}

    pin_memory = device.type == "cuda"

    # Suite A: Clean synthetic validation (matches training val_seed=1337).
    val_ds = SyntheticOCRDataset(
        num_samples=args.val_samples,
        tokenizer=tokenizer,
        num_hard_negatives=0,
        augment_on_cpu=False,
        seed=1337,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
        collate_fn=_synthetic_collate,
    )
    all_results["val_clean"] = {}
    for mn, model in models.items():
        metrics, _, _ = evaluate_loader(model, tokenizer, val_loader, device)
        all_results["val_clean"][mn] = metrics

    synth_order = ["val_clean"]

    # Suites B & C: Degradation stress tests and confusable spelling suite.
    if not args.skip_stress:
        stress_ds = SyntheticOCRDataset(
            num_samples=args.stress_samples,
            tokenizer=tokenizer,
            num_hard_negatives=0,
            augment_on_cpu=False,
            seed=9999,
        )
        stress_loader = DataLoader(
            stress_ds,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=pin_memory,
            collate_fn=_synthetic_collate,
        )
        degradations = build_degradations()
        for deg_name, deg_fn in degradations.items():
            all_results[deg_name] = {}
            saved_preds[deg_name] = {}
            for mn, model in models.items():
                metrics, preds, targets = evaluate_loader(
                    model, tokenizer, stress_loader, device, transform_fn=deg_fn, seed=9999
                )
                all_results[deg_name][mn] = metrics
                saved_preds[deg_name][mn] = (preds, targets)
            synth_order.append(deg_name)

        conf_ds = ConfusableOCRDataset(num_samples=args.stress_samples, seed=2026)
        conf_loader = DataLoader(
            conf_ds,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=pin_memory,
            collate_fn=_simple_collate,
        )
        all_results["confusable_clean"] = {}
        all_results["confusable_degraded"] = {}
        saved_preds["confusable_degraded"] = {}
        comb_fn = degradations["stress_combined_hard"]

        for mn, model in models.items():
            m_clean, _, _ = evaluate_loader(model, tokenizer, conf_loader, device)
            all_results["confusable_clean"][mn] = m_clean

            m_deg, preds_deg, targets_deg = evaluate_loader(
                model, tokenizer, conf_loader, device, transform_fn=comb_fn, seed=2026
            )
            all_results["confusable_degraded"][mn] = m_deg
            saved_preds["confusable_degraded"][mn] = (preds_deg, targets_deg)

        synth_order.extend(["confusable_clean", "confusable_degraded"])

    print("\n=== Synthetic Validation & Stress Suites (Exact-Match Word Acc / CER) ===")
    _print_comparison_table(all_results, model_names, synth_order, show_alnum=False)

    # Disagreement inspection for top 2 models.
    if len(model_names) >= 2 and not args.skip_stress:
        a, b = model_names[0], model_names[1]
        for s_name in ("confusable_degraded", "stress_combined_hard"):
            if s_name in saved_preds:
                pa, ta = saved_preds[s_name][a]
                pb, _ = saved_preds[s_name][b]
                _print_disagreements(s_name, a, b, pa, pb, ta, limit=5)

    # Suite D: Real Scene-Text Benchmarks (optional HF datasets).
    real_order: list[str] = []
    hf_specs: list[tuple[str, list[str]]] = []
    if args.real_benchmarks:
        hf_specs.extend(DEFAULT_REAL_BENCHMARKS)
    if args.hf_datasets:
        for spec in args.hf_datasets:
            b_name, repo = _parse_named_spec(spec, fallback_from_parent=False)
            hf_specs.append((b_name, [repo]))

    if hf_specs:
        print("\n=== Real Scene-Text Benchmarks (HuggingFace Datasets) ===")
        for b_name, candidates in hf_specs:
            res = evaluate_hf_dataset(
                models=models,
                tokenizer=tokenizer,
                bench_name=b_name,
                repo_candidates=candidates,
                device=device,
                batch_size=args.batch_size,
            )
            if res is not None:
                all_results[b_name] = res
                real_order.append(b_name)
        if real_order:
            _print_comparison_table(all_results, model_names, real_order, show_alnum=True)

    # Save structured JSON if requested.
    if args.save_json:
        out_json = Path(args.save_json)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        deltas: dict[str, dict[str, float]] = {}
        if len(model_names) >= 2:
            a, b = model_names[0], model_names[1]
            for suite, res in all_results.items():
                deltas[suite] = {
                    "word_acc_pp": round((res[a]["word_acc"] - res[b]["word_acc"]) * 100.0, 4),
                    "cer_pp": round((res[a]["cer"] - res[b]["cer"]) * 100.0, 4),
                }
                if "alnum36_acc" in res[a] and "alnum36_acc" in res[b]:
                    deltas[suite]["alnum36_acc_pp"] = round(
                        (res[a]["alnum36_acc"] - res[b]["alnum36_acc"]) * 100.0, 4
                    )

        payload = {
            "device": str(device),
            "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
            "models": metas,
            "results": all_results,
            "deltas": deltas,
            "delta_pair": f"{model_names[0]} - {model_names[1]}" if len(model_names) >= 2 else None,
        }
        out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"\n[Saved JSON] {out_json}")

    print(f"\nEvaluation complete in {time.perf_counter() - t0:.1f}s.")


if __name__ == "__main__":
    main()
