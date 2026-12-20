"""Verification and deployment benchmark script for RepText-CLIP.

Checks:
  1. Forward shapes and backward gradients across all trainable modules.
  2. Component parameter breakdown (train vs deploy).
  3. Structural re-parameterization equivalence (max_diff < 1e-4 in float32 eval()).
  4. Clean removal of TinyCharTextEncoder and PositionAwareCLIPHead at deploy.
  5. Model size (FP32 / FP16 MB) and inference latency/throughput on B=1 and B=32.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

# Ensure repo root is importable without setting PYTHONPATH=.
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch
import yaml

from data.synthetic_ocr import generate_hard_negatives
from losses.text_clip_loss import TextCLIPCTCLoss
from models.text_clip import CharTokenizer, TextCLIPModel


def count_params(module: torch.nn.Module | None) -> int:
    if module is None:
        return 0
    return sum(p.numel() for p in module.parameters())


def benchmark_latency(
    model: torch.nn.Module,
    batch_size: int,
    device: torch.device,
    img_h: int = 32,
    img_w: int = 128,
    warmup: int = 20,
    iters: int = 100,
    use_fp16: bool = False,
) -> tuple[float, float]:
    """Return ``(latency_ms_per_batch, images_per_sec)``."""
    x = torch.randn(batch_size, 3, img_h, img_w, device=device)
    amp_enabled = use_fp16 and device.type == "cuda"

    with torch.no_grad():
        for _ in range(warmup):
            with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=amp_enabled):
                _ = model(x)
        if device.type == "cuda":
            torch.cuda.synchronize()

        t0 = time.perf_counter()
        for _ in range(iters):
            with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=amp_enabled):
                _ = model(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0

    latency_ms = (elapsed / float(iters)) * 1000.0
    imgs_per_sec = (batch_size * iters) / max(1e-9, elapsed)
    return latency_ms, imgs_per_sec


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Verify RepText-CLIP gradients, fusion, and speed.")
    parser.add_argument("--config", type=str, default=None, help="Optional YAML config file.")
    parser.add_argument("--batch_size", type=int, default=8, help="Dummy batch size for checks.")
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Device to run on ('auto', 'cuda', or 'cpu').",
    )
    parser.add_argument(
        "--export_deploy",
        type=str,
        default=None,
        help="Optional output path to save fused deploy state_dict (.pt).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    torch.manual_seed(42)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(42)

    mcfg = {}
    img_h, img_w, max_text_len = 32, 128, 32
    if args.config:
        with open(args.config, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        mcfg = cfg.get("model", {})
        dcfg = cfg.get("data", {})
        img_h = int(dcfg.get("img_height", 32))
        img_w = int(dcfg.get("img_width", 128))
        max_text_len = int(dcfg.get("max_text_len", 32))

    print("=" * 72)
    print(f"RepText-CLIP Verification & Benchmark | device={device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    print("=" * 72)

    tokenizer = CharTokenizer()
    model = TextCLIPModel(
        vocab_size=tokenizer.vocab_size,
        embed_dim=mcfg.get("embed_dim", 256),
        backbone_channels=mcfg.get("backbone_channels", (64, 128, 256, 384, 384)),
        backbone_blocks=mcfg.get("backbone_blocks", (2, 3, 3, 2, 1)),
        backbone_strides=mcfg.get("backbone_strides", ((2, 2), (2, 2), (2, 1), (2, 1), (2, 1))),
        text_d_model=mcfg.get("text_d_model", 256),
        text_nhead=mcfg.get("text_nhead", 4),
        text_num_layers=mcfg.get("text_num_layers", 3),
        text_ffn_dim=mcfg.get("text_ffn_dim", 512),
        text_max_len=max(mcfg.get("text_max_len", 36), max_text_len),
        text_dropout=mcfg.get("text_dropout", 0.1),
        clip_num_heads=mcfg.get("clip_num_heads", 4),
        clip_max_seq_len=mcfg.get("clip_max_seq_len", 64),
        clip_dropout=mcfg.get("clip_dropout", 0.1),
        pad_id=tokenizer.pad_id,
        eos_id=tokenizer.eos_id,
        deploy=False,
    ).to(device)

    criterion = TextCLIPCTCLoss(blank_id=tokenizer.blank_id, lambda_clip=1.0, lambda_ctc=1.0).to(device)

    # 1. Pre-deploy parameter counts.
    p_backbone_train = count_params(model.backbone)
    p_text_enc = count_params(model.text_encoder)
    p_head_clip = count_params(model.head_clip)
    p_head_ctc = count_params(model.head_ctc)
    p_total_train = count_params(model)

    print("\n[1] Pre-Deploy Parameter Breakdown")
    print(f"  Backbone (multi-branch): {p_backbone_train:>10,}")
    print(f"  TinyCharTextEncoder:     {p_text_enc:>10,}")
    print(f"  PositionAwareCLIPHead:   {p_head_clip:>10,}")
    print(f"  CTC Head:                {p_head_ctc:>10,}")
    print(f"  Total (train):           {p_total_train:>10,}")

    # 2. Dummy batch forward + backward gradient check.
    bsz = max(2, int(args.batch_size))
    sample_pool = ["Bankai", "RepText", "AB-4920", "O0Il1", "Vision", "v2.4.1", "OCR", "Tensor"]
    texts = [sample_pool[i % len(sample_pool)] for i in range(bsz)]

    images = torch.randn(bsz, 3, img_h, img_w, device=device)
    text_tokens = torch.tensor(
        [tokenizer.encode_clip(t, max_len=max_text_len) for t in texts],
        dtype=torch.long,
        device=device,
    )
    hard_neg_tokens = torch.tensor(
        [
            [tokenizer.encode_clip(neg, max_len=max_text_len) for neg in generate_hard_negatives(t, 2)]
            for t in texts
        ],
        dtype=torch.long,
        device=device,
    )
    ctc_list = [torch.tensor(tokenizer.encode_ctc(t), dtype=torch.long) for t in texts]
    ctc_targets = torch.cat(ctc_list, dim=0).to(device)
    ctc_target_lengths = torch.tensor([t.numel() for t in ctc_list], dtype=torch.long, device=device)

    model.train()
    outputs = model(images, text_tokens=text_tokens, hard_neg_tokens=hard_neg_tokens, return_features=True)
    losses = criterion(outputs, ctc_targets=ctc_targets, ctc_target_lengths=ctc_target_lengths, texts=texts)
    losses["loss"].backward()

    print("\n[2] Forward Shapes & Backward Gradient Check")
    print(f"  seq_feat:         {tuple(outputs['seq_feat'].shape)}")
    print(f"  pooled_feat:      {tuple(outputs['pooled_feat'].shape)}")
    print(f"  ctc_logits:       {tuple(outputs['ctc_logits'].shape)}")
    print(f"  image_embeds:     {tuple(outputs['image_embeds'].shape)}")
    print(f"  text_embeds:      {tuple(outputs['text_embeds'].shape)}")
    print(f"  hard_neg_embeds:  {tuple(outputs['hard_neg_embeds'].shape)}")
    print(
        f"  Loss: total={losses['loss'].item():.4f}, "
        f"clip={losses['loss_clip'].item():.4f}, ctc={losses['loss_ctc'].item():.4f}"
    )

    missing_or_bad: list[str] = []
    for prefix, mod in (
        ("model", model),
        ("criterion", criterion),
    ):
        for name, param in mod.named_parameters():
            if not param.requires_grad:
                continue
            if param.grad is None or not torch.isfinite(param.grad).all():
                missing_or_bad.append(f"{prefix}.{name}")

    if missing_or_bad:
        raise RuntimeError(f"Missing or non-finite gradients in: {missing_or_bad[:10]}")
    print("  OK: All trainable parameters received finite gradients.")

    # 3. Fusion equivalence check in strict IEEE float32 eval() mode (disable TF32 on A100/L4).
    prev_cudnn_tf32 = torch.backends.cudnn.allow_tf32
    prev_matmul_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False

    model.zero_grad(set_to_none=True)
    model.eval().float()
    test_images = torch.randn(4, 3, img_h, img_w, device=device, dtype=torch.float32)

    # Randomize BN running stats slightly so fusion exercises non-trivial mean/var/gamma/beta.
    with torch.no_grad():
        for m in model.modules():
            if isinstance(m, torch.nn.BatchNorm2d):
                m.running_mean.uniform_(-0.5, 0.5)
                m.running_var.uniform_(0.5, 2.0)
                m.weight.uniform_(0.5, 1.5)
                m.bias.uniform_(-0.2, 0.2)

    with torch.no_grad():
        pre_out = model(test_images)["ctc_logits"].clone()

    model.switch_to_deploy()

    assert model.text_encoder is None, "text_encoder was not deleted!"
    assert model.head_clip is None, "head_clip was not deleted!"
    leaked_keys = [
        k for k in model.state_dict().keys() if "text_encoder" in k or "head_clip" in k
    ]
    assert not leaked_keys, f"Pruned module keys remained in state_dict: {leaked_keys[:5]}"

    with torch.no_grad():
        post_out = model(test_images)["ctc_logits"]
        max_diff = (pre_out - post_out).abs().max().item()
        mean_diff = (pre_out - post_out).abs().mean().item()

    torch.backends.cudnn.allow_tf32 = prev_cudnn_tf32
    torch.backends.cuda.matmul.allow_tf32 = prev_matmul_tf32

    print("\n[3] Structural Re-parameterization & Pruning Check")
    print(f"  max_diff:  {max_diff:.3e} (threshold < 1e-4)")
    print(f"  mean_diff: {mean_diff:.3e}")
    assert max_diff < 1e-4, f"Fusion equivalence failed: max_diff={max_diff:.3e} >= 1e-4"
    print("  OK: Fusion exactness verified and Text-CLIP modules deleted.")

    # 4. Deployment size & latency benchmark.
    p_backbone_deploy = count_params(model.backbone)
    p_total_deploy = count_params(model)
    reduction_pct = 100.0 * (1.0 - float(p_total_deploy) / float(p_total_train))
    size_fp32_mb = (p_total_deploy * 4) / (1024.0 ** 2)
    size_fp16_mb = (p_total_deploy * 2) / (1024.0 ** 2)

    print("\n[4] Post-Deploy Footprint")
    print(f"  Backbone (fused 3x3):    {p_backbone_deploy:>10,}")
    print(f"  CTC Head:                {count_params(model.head_ctc):>10,}")
    print(f"  Total (deploy):          {p_total_deploy:>10,}  ({reduction_pct:.1f}% smaller than train)")
    print(f"  FP32 weights size:       {size_fp32_mb:.2f} MB")
    print(f"  FP16/BF16 weights size:  {size_fp16_mb:.2f} MB")

    print("\n[5] Inference Latency Benchmark (deploy mode)")
    for bsz_bench in (1, 32):
        ms_fp32, ips_fp32 = benchmark_latency(
            model, bsz_bench, device, img_h=img_h, img_w=img_w, use_fp16=False
        )
        line = f"  B={bsz_bench:<2d} | FP32: {ms_fp32:6.2f} ms ({ips_fp32:8.1f} img/s)"
        if device.type == "cuda":
            ms_fp16, ips_fp16 = benchmark_latency(
                model, bsz_bench, device, img_h=img_h, img_w=img_w, use_fp16=True
            )
            line += f" | FP16: {ms_fp16:6.2f} ms ({ips_fp16:8.1f} img/s)"
        print(line)

    if args.export_deploy:
        out_path = Path(args.export_deploy)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "vocab_size": tokenizer.vocab_size,
                "deploy": True,
            },
            out_path,
        )
        print(f"\nExported fused deploy checkpoint to {out_path}")

    print("\nALL VERIFICATION CHECKS PASSED.")


if __name__ == "__main__":
    main()
