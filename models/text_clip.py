"""Character-level Text-CLIP components and dual-head OCR wrapper."""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.vision_backbone import RepOCRBackbone


class CharTokenizer:
    """Fast printable-ASCII character tokenizer for Text-CLIP and CTC OCR.

    Special tokens:
      0: ``<BLANK>`` (CTC blank)
      1: ``<PAD>``
      2: ``<BOS>``
      3: ``<EOS>``
      4: ``<UNK>``
    Printable ASCII: ``chr(32)`` .. ``chr(126)`` (95 chars) -> total vocab = 100.
    """

    BLANK_TOKEN = "<BLANK>"
    PAD_TOKEN = "<PAD>"
    BOS_TOKEN = "<BOS>"
    EOS_TOKEN = "<EOS>"
    UNK_TOKEN = "<UNK>"

    def __init__(self) -> None:
        specials = [
            self.BLANK_TOKEN,
            self.PAD_TOKEN,
            self.BOS_TOKEN,
            self.EOS_TOKEN,
            self.UNK_TOKEN,
        ]
        ascii_chars = [chr(code) for code in range(32, 127)]
        self.itos: list[str] = specials + ascii_chars
        self.stoi: dict[str, int] = {tok: idx for idx, tok in enumerate(self.itos)}
        self._special_ids = set(range(len(specials)))

    @property
    def blank_id(self) -> int:
        return 0

    @property
    def pad_id(self) -> int:
        return 1

    @property
    def bos_id(self) -> int:
        return 2

    @property
    def eos_id(self) -> int:
        return 3

    @property
    def unk_id(self) -> int:
        return 4

    @property
    def vocab_size(self) -> int:
        return len(self.itos)

    def encode_ctc(self, text: str) -> list[int]:
        """Encode string into raw character token IDs for CTC targets."""
        return [self.stoi.get(ch, self.unk_id) for ch in text]

    def encode_clip(self, text: str, max_len: int = 32) -> list[int]:
        """Encode string as ``[BOS, ...chars..., EOS, PAD...]`` of fixed length."""
        if max_len < 2:
            raise ValueError(f"max_len must be >= 2, got {max_len}")
        char_ids = self.encode_ctc(text)[: max_len - 2]
        seq = [self.bos_id] + char_ids + [self.eos_id]
        if len(seq) < max_len:
            seq.extend([self.pad_id] * (max_len - len(seq)))
        return seq

    def decode_ctc_greedy(self, indices: Iterable[int]) -> str:
        """Greedy CTC decode: collapse repeats and remove BLANK/special tokens."""
        chars: list[str] = []
        prev_idx: int | None = None
        for idx in indices:
            idx_int = int(idx)
            if idx_int != prev_idx:
                if idx_int not in self._special_ids and 0 <= idx_int < len(self.itos):
                    chars.append(self.itos[idx_int])
            prev_idx = idx_int
        return "".join(chars)

    def batch_decode_ctc_greedy(self, logits: torch.Tensor) -> list[str]:
        """Decode ``[B, T, V]`` CTC logits into a list of predicted strings."""
        pred_ids = logits.argmax(dim=-1).detach().cpu().tolist()
        return [self.decode_ctc_greedy(seq) for seq in pred_ids]


class TinyCharTextEncoder(nn.Module):
    """Lightweight character-level Transformer encoder (~1.68M params).

    Maps character token IDs ``[B, L]`` to L2-normalized ``embed_dim`` vectors.
    Deleted completely when calling :meth:`TextCLIPModel.switch_to_deploy`.
    """

    def __init__(
        self,
        vocab_size: int = 100,
        d_model: int = 256,
        nhead: int = 4,
        num_layers: int = 3,
        dim_feedforward: int = 512,
        embed_dim: int = 256,
        max_len: int = 36,
        dropout: float = 0.1,
        pad_id: int = 1,
        eos_id: int = 3,
    ) -> None:
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.d_model = int(d_model)
        self.embed_dim = int(embed_dim)
        self.max_len = int(max_len)
        self.pad_id = int(pad_id)
        self.eos_id = int(eos_id)

        self.token_embed = nn.Embedding(self.vocab_size, self.d_model, padding_idx=self.pad_id)
        self.pos_embed = nn.Parameter(torch.randn(1, self.max_len, self.d_model) * 0.02)
        self.embed_dropout = nn.Dropout(dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
            enable_nested_tensor=False,
        )
        self.norm = nn.LayerNorm(self.d_model)
        self.proj = nn.Linear(self.d_model, self.embed_dim)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        bsz, seq_len = token_ids.shape
        if seq_len > self.max_len:
            raise ValueError(
                f"Input sequence length ({seq_len}) exceeds max_len ({self.max_len})."
            )

        pos = self.pos_embed[:, :seq_len, :]
        x = self.embed_dropout(self.token_embed(token_ids) + pos)
        pad_mask = token_ids == self.pad_id
        x = self.transformer(x, src_key_padding_mask=pad_mask)
        x = self.norm(x)

        # Pool at the first <EOS> position; fall back to the last non-pad token.
        eos_mask = token_ids == self.eos_id
        has_eos = eos_mask.any(dim=1)
        eos_idx = eos_mask.to(torch.int64).argmax(dim=1)

        non_pad_mask = (~pad_mask).to(torch.int64)
        positions = torch.arange(seq_len, device=token_ids.device).unsqueeze(0).expand(bsz, seq_len)
        last_non_pad_idx = (positions * non_pad_mask).argmax(dim=1)
        pool_idx = torch.where(has_eos, eos_idx, last_non_pad_idx)

        pooled = x[torch.arange(bsz, device=token_ids.device), pool_idx]
        emb = self.proj(pooled)
        return F.normalize(emb, p=2, dim=-1)


class PositionAwareCLIPHead(nn.Module):
    """Order-sensitive attentive pooling projection head for contrastive alignment.

    Unlike mean pooling (which is permutation-invariant and blurs swapped
    spelling hard negatives like ``"Bankai"`` vs ``"Banaki"``), adding 1D
    positional embeddings before attentive pooling preserves left-to-right
    character order at zero deployment cost because this head is pruned by
    :meth:`TextCLIPModel.switch_to_deploy`.
    """

    def __init__(
        self,
        in_dim: int,
        embed_dim: int = 256,
        max_seq_len: int = 64,
        num_heads: int = 4,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.in_dim = int(in_dim)
        self.embed_dim = int(embed_dim)
        self.max_seq_len = int(max_seq_len)

        self.pos_embed = nn.Parameter(torch.randn(1, self.max_seq_len, self.in_dim) * 0.02)
        self.query = nn.Parameter(torch.randn(1, 1, self.in_dim) * 0.02)
        self.attn = nn.MultiheadAttention(
            embed_dim=self.in_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.norm = nn.LayerNorm(self.in_dim)
        self.proj = nn.Sequential(
            nn.Linear(self.in_dim, self.in_dim),
            nn.GELU(),
            nn.Linear(self.in_dim, self.embed_dim),
        )

    def forward(self, seq_feat: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, _ = seq_feat.shape
        if seq_len <= self.max_seq_len:
            pos = self.pos_embed[:, :seq_len, :]
        else:
            pos = F.interpolate(
                self.pos_embed.transpose(1, 2),
                size=seq_len,
                mode="linear",
                align_corners=False,
            ).transpose(1, 2)

        kv = seq_feat + pos
        q = self.query.expand(bsz, -1, -1)
        attn_out, _ = self.attn(q, kv, kv, need_weights=False)
        h = self.norm(q + attn_out).squeeze(1)
        emb = self.proj(h)
        return F.normalize(emb, p=2, dim=-1)


class TextCLIPModel(nn.Module):
    """Dual-head RepText-CLIP OCR model.

    Training: ``RepOCRBackbone`` + ``head_ctc`` + ``head_clip`` + ``TinyCharTextEncoder``.
    Deploy:   fused ``RepOCRBackbone`` + ``head_ctc`` only.
    """

    def __init__(
        self,
        vocab_size: int = 100,
        embed_dim: int = 256,
        backbone_channels: Sequence[int] = (64, 128, 256, 384, 384),
        backbone_blocks: Sequence[int] = (2, 3, 3, 2, 1),
        backbone_strides: Sequence[tuple[int, int] | int] = (
            (2, 2),
            (2, 2),
            (2, 1),
            (2, 1),
            (2, 1),
        ),
        text_d_model: int = 256,
        text_nhead: int = 4,
        text_num_layers: int = 3,
        text_ffn_dim: int = 512,
        text_max_len: int = 36,
        text_dropout: float = 0.1,
        clip_num_heads: int = 4,
        clip_max_seq_len: int = 64,
        clip_dropout: float = 0.1,
        pad_id: int = 1,
        eos_id: int = 3,
        deploy: bool = False,
    ) -> None:
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.embed_dim = int(embed_dim)
        self.deploy = bool(deploy)

        self.backbone = RepOCRBackbone(
            in_channels=3,
            stage_channels=backbone_channels,
            stage_blocks=backbone_blocks,
            stage_strides=backbone_strides,
            deploy=self.deploy,
        )
        self.head_ctc = nn.Linear(self.backbone.out_channels, self.vocab_size)

        if self.deploy:
            self.text_encoder: TinyCharTextEncoder | None = None
            self.head_clip: PositionAwareCLIPHead | None = None
        else:
            self.text_encoder = TinyCharTextEncoder(
                vocab_size=self.vocab_size,
                d_model=text_d_model,
                nhead=text_nhead,
                num_layers=text_num_layers,
                dim_feedforward=text_ffn_dim,
                embed_dim=self.embed_dim,
                max_len=text_max_len,
                dropout=text_dropout,
                pad_id=pad_id,
                eos_id=eos_id,
            )
            self.head_clip = PositionAwareCLIPHead(
                in_dim=self.backbone.out_channels,
                embed_dim=self.embed_dim,
                max_seq_len=clip_max_seq_len,
                num_heads=clip_num_heads,
                dropout=clip_dropout,
            )

    def forward(
        self,
        images: torch.Tensor,
        text_tokens: torch.Tensor | None = None,
        hard_neg_tokens: torch.Tensor | None = None,
        return_features: bool = False,
    ) -> dict[str, torch.Tensor]:
        seq_feat, pooled_feat = self.backbone(images)
        ctc_logits = self.head_ctc(seq_feat)
        outputs: dict[str, torch.Tensor] = {"ctc_logits": ctc_logits}

        if return_features:
            outputs["seq_feat"] = seq_feat
            outputs["pooled_feat"] = pooled_feat

        if not self.deploy and self.head_clip is not None:
            outputs["image_embeds"] = self.head_clip(seq_feat)

        if not self.deploy and self.text_encoder is not None:
            if text_tokens is not None:
                outputs["text_embeds"] = self.text_encoder(text_tokens)
            if hard_neg_tokens is not None and hard_neg_tokens.numel() > 0:
                if hard_neg_tokens.ndim != 3:
                    raise ValueError(
                        f"Expected hard_neg_tokens with shape [B, K, L], got {tuple(hard_neg_tokens.shape)}"
                    )
                bsz, num_neg, seq_len = hard_neg_tokens.shape
                if num_neg > 0:
                    flat_neg = hard_neg_tokens.reshape(bsz * num_neg, seq_len)
                    neg_embeds = self.text_encoder(flat_neg).reshape(bsz, num_neg, -1)
                    outputs["hard_neg_embeds"] = neg_embeds

        return outputs

    def switch_to_deploy(self) -> None:
        """Fuse backbone convolutions and remove Text-CLIP modules completely."""
        if self.deploy:
            return
        self.backbone.switch_to_deploy()
        # Setting registered submodules to None removes them from self._modules and state_dict().
        self.text_encoder = None
        self.head_clip = None
        self.deploy = True
