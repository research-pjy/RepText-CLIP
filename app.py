"""Interactive Gradio OCR demo for deployed RepText-CLIP checkpoints.

Supports both fused deploy checkpoints (``deploy_*_fp16.pt``) and unfused
training checkpoints (``best.pt``, automatically calling ``.switch_to_deploy()``).

Example (Google Colab):
    !pip install -q gradio
    !python app.py \
      --checkpoint /content/drive/MyDrive/Projects/RepText-CLIP/deploy/deploy_mjsynth_annealed_fp16.pt \
      --share
"""

from __future__ import annotations

import argparse
import os
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageFilter

from data.synthetic_ocr import discover_system_fonts, render_text_crop
from models.text_clip import CharTokenizer, TextCLIPModel


def _auto_trim_border(img: Image.Image, tolerance: float = 18.0, margin: int = 2) -> Image.Image:
    """Trim near-uniform outer border padding based on the corner median color."""
    arr = np.asarray(img, dtype=np.float32)
    h, w, _ = arr.shape
    if h < 10 or w < 12:
        return img

    corners = np.array(
        [arr[0, 0], arr[0, w - 1], arr[h - 1, 0], arr[h - 1, w - 1]],
        dtype=np.float32,
    )
    bg = np.median(corners, axis=0)
    diff = np.abs(arr - bg[None, None, :]).max(axis=2)
    mask = diff > tolerance
    if not mask.any():
        return img

    ys, xs = np.where(mask)
    y0 = max(0, int(ys.min()) - margin)
    y1 = min(h, int(ys.max()) + 1 + margin)
    x0 = max(0, int(xs.min()) - margin)
    x1 = min(w, int(xs.max()) + 1 + margin)
    if (x1 - x0) < 8 or (y1 - y0) < 6:
        return img
    return img.crop((x0, y0, x1, y1))


class RepTextOCR:
    """Lightweight inference wrapper around a deployed RepText-CLIP model."""

    def __init__(
        self,
        checkpoint_path: str,
        device: str = "auto",
        img_width: int = 128,
        img_height: int = 32,
    ) -> None:
        self.checkpoint_path = Path(checkpoint_path)
        if not self.checkpoint_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {self.checkpoint_path}")

        self.device = (
            torch.device("cuda" if torch.cuda.is_available() else "cpu")
            if device == "auto"
            else torch.device(device)
        )
        self.img_width = int(img_width)
        self.img_height = int(img_height)
        self.tokenizer = CharTokenizer()
        self.fonts = discover_system_fonts()

        ckpt = torch.load(self.checkpoint_path, map_location="cpu", weights_only=False)
        if isinstance(ckpt, dict):
            mcfg = ckpt.get("model_cfg") or ckpt.get("config", {}).get("model", {})
            dcfg = ckpt.get("config", {}).get("data", {})
            already_deploy = bool(ckpt.get("deploy", False))
            state_dict = ckpt.get("model_state_dict", ckpt)
            self.source_epoch = ckpt.get("source_epoch", ckpt.get("epoch", None))
        else:
            mcfg = {}
            dcfg = {}
            already_deploy = False
            state_dict = ckpt
            self.source_epoch = None

        self.model = TextCLIPModel(
            vocab_size=self.tokenizer.vocab_size,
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
            pad_id=self.tokenizer.pad_id,
            eos_id=self.tokenizer.eos_id,
            deploy=already_deploy,
        )

        # Load weights in float32 for universal CPU/CUDA single-image compatibility.
        fp32_state = {
            k: (v.float() if torch.is_tensor(v) and v.is_floating_point() else v)
            for k, v in state_dict.items()
        }
        self.model.load_state_dict(fp32_state, strict=True)
        self.model.eval()
        if not already_deploy:
            self.model.switch_to_deploy()
        self.model.to(self.device)

        self.deploy_params = sum(p.numel() for p in self.model.parameters())
        self.fp16_mb = (self.deploy_params * 2) / (1024.0 ** 2)

        # Warm up once on GPU so reported interactive latencies are accurate.
        if self.device.type == "cuda":
            dummy = torch.zeros(1, 3, self.img_height, self.img_width, device=self.device)
            with torch.no_grad():
                _ = self.model(dummy)
            torch.cuda.synchronize()

    @torch.no_grad()
    def predict(self, pil_img: Image.Image, auto_trim: bool = False) -> dict[str, Any]:
        rgb = pil_img.convert("RGB")
        if auto_trim:
            rgb = _auto_trim_border(rgb)

        resized = rgb.resize((self.img_width, self.img_height), resample=Image.BILINEAR)
        arr = np.asarray(resized, dtype=np.float32) * (1.0 / 255.0)
        tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(self.device)
        tensor = (tensor - 0.5) / 0.5

        if self.device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        logits = self.model(tensor)["ctc_logits"]  # [1, T, V]
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        latency_ms = (time.perf_counter() - t0) * 1000.0

        probs = F.softmax(logits.float(), dim=-1)[0]  # [T, V]
        conf_vals, pred_ids = probs.max(dim=-1)
        pred_ids_list = pred_ids.cpu().tolist()
        conf_vals_list = conf_vals.cpu().tolist()

        # Greedy CTC decode with mean confidence over emitted non-special characters.
        chars: list[str] = []
        emitted_confs: list[float] = []
        prev_idx: int | None = None
        special_ids = self.tokenizer._special_ids
        for idx, prob in zip(pred_ids_list, conf_vals_list):
            if idx != prev_idx and idx not in special_ids and 0 <= idx < self.tokenizer.vocab_size:
                chars.append(self.tokenizer.itos[idx])
                emitted_confs.append(float(prob))
            prev_idx = idx

        pred_text = "".join(chars)
        mean_conf = (sum(emitted_confs) / len(emitted_confs) * 100.0) if emitted_confs else 0.0
        # Upscale preprocessed 32x128 strip so it renders crisply in the UI.
        preview = resized.resize((self.img_width * 3, self.img_height * 3), resample=Image.NEAREST)

        return {
            "text": pred_text,
            "confidence": mean_conf,
            "latency_ms": latency_ms,
            "preprocessed_img": preview,
        }

    def render_synthetic(
        self,
        text: str,
        realistic_scene: bool = True,
        angle_deg: float = 0.0,
        blur_radius: float = 0.0,
        noise_std: float = 0.0,
        seed: int = 42,
    ) -> Image.Image:
        rng = random.Random(int(seed))
        img = render_text_crop(
            text=text,
            width=self.img_width,
            height=self.img_height,
            fonts=self.fonts,
            rng=rng,
            augment_on_cpu=False,
            realistic_scene=bool(realistic_scene),
        )
        if abs(angle_deg) > 0.05:
            bg = tuple(int(v) for v in np.asarray(img, dtype=np.float32).mean(axis=(0, 1)))
            img = img.rotate(float(angle_deg), resample=Image.BILINEAR, expand=False, fillcolor=bg)
        if blur_radius > 0.05:
            img = img.filter(ImageFilter.GaussianBlur(radius=float(blur_radius)))
        if noise_std > 0.1:
            np_rng = np.random.default_rng(int(seed) + 999)
            arr = np.asarray(img, dtype=np.float32)
            arr = arr + np_rng.normal(0.0, float(noise_std), size=arr.shape).astype(np.float32)
            img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB")
        return img


def build_demo(ocr: RepTextOCR, model_label: str):
    import gradio as gr

    device_label = (
        f"{torch.cuda.get_device_name(0)} (CUDA)"
        if ocr.device.type == "cuda"
        else "CPU"
    )
    header_md = (
        f"# RepText-CLIP — Ultra-Light General OCR Demo\n"
        f"**Model:** `{model_label}` &nbsp;|&nbsp; "
        f"**Deploy Params:** `{ocr.deploy_params:,}` (fused `3x3` Conv2d only, Text-CLIP pruned) &nbsp;|&nbsp; "
        f"**FP16 Size:** `{ocr.fp16_mb:.2f} MB` &nbsp;|&nbsp; "
        f"**Device:** `{device_label}`"
    )

    def _run_upload(img: Image.Image | None, auto_trim: bool):
        if img is None:
            return "", "Upload or paste a cropped word image.", None
        res = ocr.predict(img, auto_trim=auto_trim)
        stats = f"Confidence: {res['confidence']:.1f}%  |  Latency: {res['latency_ms']:.2f} ms"
        return res["text"], stats, res["preprocessed_img"]

    def _run_sandbox(
        text: str,
        realistic_scene: bool,
        angle_deg: float,
        blur_radius: float,
        noise_std: float,
        seed: float,
    ):
        clean_text = (text or "").strip()
        if not clean_text:
            return None, "", "Enter some text to render."
        rendered = ocr.render_synthetic(
            text=clean_text,
            realistic_scene=realistic_scene,
            angle_deg=angle_deg,
            blur_radius=blur_radius,
            noise_std=noise_std,
            seed=int(seed),
        )
        res = ocr.predict(rendered, auto_trim=False)
        match = "EXACT MATCH" if res["text"] == clean_text else "MISMATCH"
        stats = (
            f"{match}  |  Confidence: {res['confidence']:.1f}%  |  "
            f"Latency: {res['latency_ms']:.2f} ms"
        )
        preview = rendered.resize((ocr.img_width * 3, ocr.img_height * 3), resample=Image.NEAREST)
        return preview, res["text"], stats

    with gr.Blocks(title="RepText-CLIP OCR Demo") as demo:
        gr.Markdown(header_md)
        gr.Markdown(
            "Tip: RepText-CLIP is a **word/line-crop recognizer** (`32×128` input). "
            "Upload tightly cropped text regions for best accuracy."
        )

        with gr.Tabs():
            with gr.Tab("Upload / Paste Word Crop"):
                with gr.Row():
                    with gr.Column():
                        img_input = gr.Image(type="pil", label="Upload or Paste Word Crop")
                        trim_chk = gr.Checkbox(
                            value=False,
                            label="Auto-trim uniform border margins",
                        )
                        run_btn = gr.Button("Recognize Text", variant="primary")
                    with gr.Column():
                        pred_out = gr.Textbox(label="Predicted Text", lines=1)
                        stats_out = gr.Textbox(label="Confidence & Latency", lines=1)
                        strip_out = gr.Image(
                            type="pil",
                            label="Preprocessed 32×128 Strip (3× zoom)",
                        )

                run_btn.click(
                    fn=_run_upload,
                    inputs=[img_input, trim_chk],
                    outputs=[pred_out, stats_out, strip_out],
                )
                img_input.change(
                    fn=_run_upload,
                    inputs=[img_input, trim_chk],
                    outputs=[pred_out, stats_out, strip_out],
                )

            with gr.Tab("Live Synthetic Stress Sandbox"):
                with gr.Row():
                    with gr.Column():
                        sb_text = gr.Textbox(value="Bankai", label="Text to Render")
                        sb_scene = gr.Checkbox(
                            value=True,
                            label="Realistic Scene Style (textures, gradients, outlines, perspective)",
                        )
                        sb_angle = gr.Slider(-15, 15, value=0, step=0.5, label="Rotation (deg)")
                        sb_blur = gr.Slider(0.0, 2.0, value=0.0, step=0.1, label="Gaussian Blur")
                        sb_noise = gr.Slider(0.0, 20.0, value=0.0, step=0.5, label="Noise Std")
                        sb_seed = gr.Slider(0, 9999, value=42, step=1, label="Seed")
                        sb_btn = gr.Button("Render & Recognize", variant="primary")
                    with gr.Column():
                        sb_img = gr.Image(type="pil", label="Rendered 32×128 Crop (3× zoom)")
                        sb_pred = gr.Textbox(label="Predicted Text", lines=1)
                        sb_stats = gr.Textbox(label="Result & Latency", lines=1)

                sb_btn.click(
                    fn=_run_sandbox,
                    inputs=[sb_text, sb_scene, sb_angle, sb_blur, sb_noise, sb_seed],
                    outputs=[sb_img, sb_pred, sb_stats],
                )

    return demo


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Launch Gradio demo for RepText-CLIP OCR.")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=os.environ.get("REPTEXT_CHECKPOINT"),
        help="Path to deploy_*_fp16.pt or training best.pt (or set REPTEXT_CHECKPOINT env var).",
    )
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument(
        "--share",
        action="store_true",
        help="Create a public temporary .gradio.live URL (recommended on Google Colab).",
    )
    parser.add_argument("--port", type=int, default=7860)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.checkpoint:
        raise ValueError(
            "Provide --checkpoint <path/to/deploy_*.pt or best.pt> "
            "or set the REPTEXT_CHECKPOINT environment variable."
        )

    ocr = RepTextOCR(checkpoint_path=args.checkpoint, device=args.device)
    model_label = Path(args.checkpoint).name
    print(
        f"Loaded {model_label} | deploy_params={ocr.deploy_params:,} "
        f"| fp16={ocr.fp16_mb:.2f} MB | device={ocr.device}"
    )

    demo = build_demo(ocr, model_label=model_label)
    demo.launch(server_name="0.0.0.0", server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
