"""Combined Hard-Negative Text-CLIP InfoNCE + CTC Sequence Loss."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class TextCLIPCTCLoss(nn.Module):
    """Joint loss combining duplicate-safe Hard-Negative InfoNCE and float32 CTCLoss.

    Setting ``lambda_clip=0.0`` runs pure CTC ablation.
    Setting ``lambda_ctc=0.0`` runs Stage-1 Text-CLIP pre-training only.
    """

    def __init__(
        self,
        blank_id: int = 0,
        lambda_clip: float = 1.0,
        lambda_ctc: float = 1.0,
        init_temperature: float = 0.07,
        max_logit_scale: float = 100.0,
        label_smoothing: float = 0.0,
    ) -> None:
        super().__init__()
        self.blank_id = int(blank_id)
        self.lambda_clip = float(lambda_clip)
        self.lambda_ctc = float(lambda_ctc)
        self.max_logit_scale = float(max_logit_scale)
        self.label_smoothing = float(label_smoothing)

        init_scale = math.log(1.0 / float(init_temperature))
        self.logit_scale = nn.Parameter(torch.tensor(init_scale, dtype=torch.float32))
        self.ctc_loss = nn.CTCLoss(blank=self.blank_id, reduction="mean", zero_infinity=True)

    def _compute_clip_loss(
        self,
        image_embeds: torch.Tensor,
        text_embeds: torch.Tensor,
        hard_neg_embeds: torch.Tensor | None,
        texts: list[str] | None,
        scale: torch.Tensor,
    ) -> torch.Tensor:
        img = F.normalize(image_embeds.float(), p=2, dim=-1)
        txt = F.normalize(text_embeds.float(), p=2, dim=-1)
        bsz = img.shape[0]
        device = img.device

        sim_i2t = scale * (img @ txt.T)  # [B, B]
        sim_t2i = sim_i2t.T.contiguous()  # [B, B]

        # Mask off-diagonal exact-string duplicates so identical words are not false negatives.
        if texts is not None and len(texts) == bsz:
            dup_mask = torch.zeros((bsz, bsz), dtype=torch.bool, device=device)
            text_to_indices: dict[str, list[int]] = {}
            for idx, word in enumerate(texts):
                text_to_indices.setdefault(word, []).append(idx)
            for idxs in text_to_indices.values():
                if len(idxs) > 1:
                    for i in idxs:
                        for j in idxs:
                            if i != j:
                                dup_mask[i, j] = True
            if dup_mask.any():
                sim_i2t = sim_i2t.masked_fill(dup_mask, -1e4)
                sim_t2i = sim_t2i.masked_fill(dup_mask, -1e4)

        if hard_neg_embeds is not None and hard_neg_embeds.numel() > 0 and hard_neg_embeds.shape[1] > 0:
            neg = F.normalize(hard_neg_embeds.float(), p=2, dim=-1)
            sim_hard = scale * torch.einsum("bd,bkd->bk", img, neg)  # [B, K]
            logits_i2t = torch.cat([sim_i2t, sim_hard], dim=1)  # [B, B + K]
        else:
            logits_i2t = sim_i2t

        targets = torch.arange(bsz, device=device, dtype=torch.long)
        loss_i2t = F.cross_entropy(logits_i2t, targets, label_smoothing=self.label_smoothing)
        loss_t2i = F.cross_entropy(sim_t2i, targets, label_smoothing=self.label_smoothing)
        return 0.5 * (loss_i2t + loss_t2i)

    def _compute_ctc_loss(
        self,
        ctc_logits: torch.Tensor,
        ctc_targets: torch.Tensor,
        ctc_target_lengths: torch.Tensor,
    ) -> torch.Tensor:
        # Always compute CTCLoss in float32 to prevent bf16/fp16 NaNs.
        bsz, seq_len, _ = ctc_logits.shape
        log_probs = F.log_softmax(ctc_logits.float(), dim=-1).transpose(0, 1)  # [T, B, V]
        input_lengths = torch.full(
            (bsz,), fill_value=seq_len, dtype=torch.long, device=ctc_logits.device
        )
        return self.ctc_loss(
            log_probs,
            ctc_targets.to(device=ctc_logits.device, dtype=torch.long),
            input_lengths,
            ctc_target_lengths.to(device=ctc_logits.device, dtype=torch.long),
        )

    def forward(
        self,
        outputs: dict[str, torch.Tensor],
        ctc_targets: torch.Tensor | None = None,
        ctc_target_lengths: torch.Tensor | None = None,
        texts: list[str] | None = None,
    ) -> dict[str, torch.Tensor]:
        ref_tensor = outputs["ctc_logits"]
        total_loss = torch.zeros((), dtype=torch.float32, device=ref_tensor.device)
        loss_clip = torch.zeros((), dtype=torch.float32, device=ref_tensor.device)
        loss_ctc = torch.zeros((), dtype=torch.float32, device=ref_tensor.device)

        scale = self.logit_scale.float().exp().clamp(max=self.max_logit_scale)

        if self.lambda_clip > 0.0:
            if "image_embeds" not in outputs or "text_embeds" not in outputs:
                raise ValueError(
                    "lambda_clip > 0 requires 'image_embeds' and 'text_embeds' in model outputs."
                )
            loss_clip = self._compute_clip_loss(
                image_embeds=outputs["image_embeds"],
                text_embeds=outputs["text_embeds"],
                hard_neg_embeds=outputs.get("hard_neg_embeds"),
                texts=texts,
                scale=scale,
            )
            total_loss = total_loss + self.lambda_clip * loss_clip

        if self.lambda_ctc > 0.0:
            if ctc_targets is None or ctc_target_lengths is None:
                raise ValueError("lambda_ctc > 0 requires ctc_targets and ctc_target_lengths.")
            loss_ctc = self._compute_ctc_loss(
                ctc_logits=outputs["ctc_logits"],
                ctc_targets=ctc_targets,
                ctc_target_lengths=ctc_target_lengths,
            )
            total_loss = total_loss + self.lambda_ctc * loss_ctc

        return {
            "loss": total_loss,
            "loss_clip": loss_clip.detach(),
            "loss_ctc": loss_ctc.detach(),
            "logit_scale": scale.detach(),
        }
