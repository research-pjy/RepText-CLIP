"""HuggingFace real scene-text and streaming MJSynth/SynthText datasets.

Uses lazy imports for ``datasets`` so synthetic-only workflows never require it.
"""

from __future__ import annotations

import itertools
import random
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import torch
from PIL import Image, ImageFile
from torch.utils.data import Dataset, IterableDataset

# MJSynth contains a small number of truncated JPEGs.
ImageFile.LOAD_TRUNCATED_IMAGES = True

from data.synthetic_ocr import (
    discover_system_fonts,
    generate_hard_negatives,
    render_text_crop,
    sample_random_text,
)
from models.text_clip import CharTokenizer

_IMG_CANDIDATES = ("image", "img", "pixel_values")
_TXT_CANDIDATES = ("text", "label", "ground_truth", "word", "gt", "annotation")


def _require_datasets():
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise ImportError(
            "HuggingFace 'datasets' package is required for hf_real / hf_stream training. "
            "Install it with: pip install -q datasets"
        ) from exc
    return load_dataset


def _parse_repo_spec(spec: str) -> tuple[str, str | None]:
    if ":" in spec:
        repo_id, split = spec.split(":", 1)
        return repo_id.strip(), split.strip()
    return spec.strip(), None


def _detect_columns(column_names: list[str]) -> tuple[str | None, str | None]:
    img_col = next((c for c in _IMG_CANDIDATES if c in column_names), None)
    txt_col = next((c for c in _TXT_CANDIDATES if c in column_names), None)
    return img_col, txt_col


def _extract_text(raw: Any, max_word_len: int) -> str | None:
    text: str | None = None
    if isinstance(raw, str):
        text = raw.strip()
    elif isinstance(raw, dict):
        for key in ("text", "word", "label"):
            val = raw.get(key)
            if isinstance(val, str) and val.strip():
                text = val.strip()
                break
    if not text:
        return None
    if len(text) > max_word_len:
        return None
    # Keep printable ASCII only to align cleanly with CharTokenizer.
    if not all(32 <= ord(ch) <= 126 for ch in text):
        return None
    return text


def _pil_to_tensor(img: Any, width: int, height: int) -> torch.Tensor | None:
    if img is None:
        return None
    if not isinstance(img, Image.Image):
        try:
            img = Image.fromarray(np.asarray(img))
        except Exception:
            return None
    img = img.convert("RGB").resize((width, height), resample=Image.BILINEAR)
    arr = np.asarray(img, dtype=np.float32) * (1.0 / 255.0)
    return torch.from_numpy(arr).permute(2, 0, 1).contiguous()


def _build_sample(
    image_tensor: torch.Tensor,
    text: str,
    tokenizer: CharTokenizer,
    max_text_len: int,
    num_hard_negatives: int,
    rng: random.Random,
) -> dict[str, Any]:
    text_tokens = torch.tensor(
        tokenizer.encode_clip(text, max_len=max_text_len),
        dtype=torch.long,
    )
    if num_hard_negatives > 0:
        neg_words = generate_hard_negatives(text, num_negatives=num_hard_negatives, rng=rng)
        hard_neg_tokens = torch.tensor(
            [tokenizer.encode_clip(w, max_len=max_text_len) for w in neg_words],
            dtype=torch.long,
        )
    else:
        hard_neg_tokens = torch.empty((0, max_text_len), dtype=torch.long)

    ctc_target = torch.tensor(tokenizer.encode_ctc(text), dtype=torch.long)
    return {
        "image": image_tensor,
        "text_tokens": text_tokens,
        "hard_neg_tokens": hard_neg_tokens,
        "ctc_target": ctc_target,
        "text": text,
    }


class HFSTRDataset(Dataset):
    """Map-style HuggingFace Scene-Text Recognition dataset with leak-free holdout.

    Designed for real STR training pools (e.g. ``IIIT5K:train``, ``SVT:train``,
    ``IC13:train``, ``IC15:train``) and leak-free real validation splits.
    """

    def __init__(
        self,
        repo_specs: list[str],
        tokenizer: CharTokenizer,
        img_height: int = 32,
        img_width: int = 128,
        max_text_len: int = 32,
        max_word_len: int = 24,
        num_hard_negatives: int = 2,
        data_fraction: float = 1.0,
        val_holdout_fraction: float = 0.0,
        split_mode: str = "all",
        subset_seed: int = 42,
        repeat_factor: int = 1,
        allow_skip: bool = True,
        seed: int | None = None,
    ) -> None:
        super().__init__()
        load_dataset = _require_datasets()

        self.tokenizer = tokenizer
        self.img_height = int(img_height)
        self.img_width = int(img_width)
        self.max_text_len = int(max_text_len)
        self.max_word_len = int(max_word_len)
        self.num_hard_negatives = int(num_hard_negatives)
        self.repeat_factor = max(1, int(repeat_factor))
        self.seed = seed

        records: list[tuple[Any, str]] = []
        for spec in repo_specs:
            repo_id, explicit_split = _parse_repo_spec(spec)
            try:
                loaded = load_dataset(repo_id)
                if explicit_split and explicit_split in loaded:
                    split_name = explicit_split
                elif "train" in loaded:
                    split_name = "train"
                else:
                    split_name = next(iter(loaded.keys()))
                ds = loaded[split_name]
            except Exception as exc:
                if allow_skip:
                    print(f"[HFSTRDataset] SKIP {spec}: {exc}")
                    continue
                raise

            img_col, txt_col = _detect_columns(list(ds.column_names))
            if img_col is None or txt_col is None:
                msg = f"[HFSTRDataset] Could not detect image/text columns in {spec}: {ds.column_names}"
                if allow_skip:
                    print(msg)
                    continue
                raise ValueError(msg)

            count_before = len(records)
            for row in ds:
                text = _extract_text(row[txt_col], self.max_word_len)
                img = row[img_col]
                if text is None or img is None:
                    continue
                records.append((img, text))
            print(f"[HFSTRDataset] Loaded {len(records) - count_before:,} rows from {repo_id}:{split_name}")

        if not records:
            raise RuntimeError(f"HFSTRDataset loaded 0 valid samples from {repo_specs}")

        indices = list(range(len(records)))
        if val_holdout_fraction > 0.0:
            rng = random.Random(subset_seed)
            rng.shuffle(indices)
            val_count = max(1, int(round(len(indices) * float(val_holdout_fraction))))
            val_indices = indices[:val_count]
            train_indices = indices[val_count:]
            if split_mode == "val":
                indices = val_indices
            elif split_mode == "train":
                indices = train_indices
            elif split_mode != "all":
                raise ValueError(f"Unsupported split_mode={split_mode!r}; use 'all', 'train', or 'val'.")

        if split_mode == "train" and data_fraction < 1.0:
            if data_fraction <= 0.0:
                raise ValueError(f"data_fraction must be in (0, 1], got {data_fraction}")
            keep = max(1, int(round(len(indices) * float(data_fraction))))
            indices = indices[:keep]

        self.samples: list[tuple[Any, str]] = [records[i] for i in indices]
        print(
            f"[HFSTRDataset] Final split_mode={split_mode!r} | unique={len(self.samples):,} "
            f"| repeat={self.repeat_factor} | effective_len={len(self):,}"
        )

    def __len__(self) -> int:
        return len(self.samples) * self.repeat_factor

    def __getitem__(self, idx: int) -> dict[str, Any]:
        real_idx = idx % len(self.samples)
        img, text = self.samples[real_idx]
        image_tensor = _pil_to_tensor(img, self.img_width, self.img_height)
        if image_tensor is None:
            image_tensor = torch.zeros((3, self.img_height, self.img_width), dtype=torch.float32)

        rng = (
            random.Random(self.seed + idx * 1000003)
            if self.seed is not None
            else random.Random()
        )
        return _build_sample(
            image_tensor=image_tensor,
            text=text,
            tokenizer=self.tokenizer,
            max_text_len=self.max_text_len,
            num_hard_negatives=self.num_hard_negatives,
            rng=rng,
        )


class HFStreamingSTRDataset(IterableDataset):
    """Streaming Parquet dataset for MJSynth / SynthText with realistic synthetic mixing.

    Uses ``ds.shard`` across DataLoader workers (falling back to ``itertools.islice``)
    and mixes in on-the-fly realistic synthetic crops for punctuation, mixed case,
    numbers, and confusable strings.
    """

    def __init__(
        self,
        repo_candidates: list[str],
        tokenizer: CharTokenizer,
        samples_per_epoch: int,
        img_height: int = 32,
        img_width: int = 128,
        max_text_len: int = 32,
        max_word_len: int = 24,
        num_hard_negatives: int = 2,
        shuffle_buffer: int = 10000,
        synthetic_mix_ratio: float = 0.20,
        realistic_scene_synth: bool = True,
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.repo_candidates = list(repo_candidates)
        self.tokenizer = tokenizer
        self.samples_per_epoch = int(samples_per_epoch)
        self.img_height = int(img_height)
        self.img_width = int(img_width)
        self.max_text_len = int(max_text_len)
        self.max_word_len = int(max_word_len)
        self.num_hard_negatives = int(num_hard_negatives)
        self.shuffle_buffer = int(shuffle_buffer)
        self.synthetic_mix_ratio = float(synthetic_mix_ratio)
        self.realistic_scene_synth = bool(realistic_scene_synth)
        self.seed = int(seed)
        self.epoch = 0
        self.fonts = discover_system_fonts()

        # Verify early that at least one streaming repo is accessible.
        load_dataset = _require_datasets()
        selected: tuple[str, str] | None = None
        last_err: Exception | None = None
        for spec in self.repo_candidates:
            repo_id, explicit_split = _parse_repo_spec(spec)
            split_name = explicit_split or "train"
            try:
                probe = load_dataset(repo_id, split=split_name, streaming=True)
                first = next(iter(probe))
                img_col, txt_col = _detect_columns(list(first.keys()))
                if img_col is None or txt_col is None:
                    raise ValueError(f"Unsupported columns: {list(first.keys())}")
                selected = (repo_id, split_name)
                self._img_col = img_col
                self._txt_col = txt_col
                print(
                    f"[HFStreamingSTRDataset] Selected stream {repo_id}:{split_name} "
                    f"(img_col={img_col!r}, txt_col={txt_col!r}, mix_synth={self.synthetic_mix_ratio:.2f})"
                )
                break
            except Exception as exc:
                print(f"[HFStreamingSTRDataset] Candidate {spec} unavailable: {exc}")
                last_err = exc

        if selected is None:
            raise RuntimeError(
                f"No streaming STR dataset available from {self.repo_candidates} ({last_err})"
            )
        self._repo_id, self._split_name = selected

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return self.samples_per_epoch

    def _open_worker_stream(self, worker_id: int, num_workers: int, stream_seed: int):
        load_dataset = _require_datasets()
        ds = load_dataset(self._repo_id, split=self._split_name, streaming=True)
        n_shards = int(getattr(ds, "n_shards", 1) or 1)
        if num_workers > 1 and n_shards >= num_workers:
            try:
                ds = ds.shard(num_shards=num_workers, index=worker_id)
                sharded_via_hf = True
            except Exception:
                sharded_via_hf = False
        else:
            sharded_via_hf = False

        if self.shuffle_buffer > 0:
            ds = ds.shuffle(seed=stream_seed, buffer_size=self.shuffle_buffer)

        iterator = iter(ds)
        if num_workers > 1 and not sharded_via_hf:
            iterator = itertools.islice(iterator, worker_id, None, num_workers)
        return iterator

    def __iter__(self) -> Iterator[dict[str, Any]]:
        worker_info = torch.utils.data.get_worker_info()
        if worker_info is None:
            worker_id, num_workers = 0, 1
        else:
            worker_id, num_workers = worker_info.id, worker_info.num_workers

        base = self.samples_per_epoch // num_workers
        remainder = self.samples_per_epoch % num_workers
        target_count = base + (1 if worker_id < remainder else 0)

        pass_idx = 0
        rng = random.Random(self.seed + self.epoch * 1009 + worker_id * 97)
        stream_iter = self._open_worker_stream(
            worker_id, num_workers, self.seed + self.epoch * 1009 + worker_id * 97
        )

        yielded = 0
        yielded_this_pass = 0
        while yielded < target_count:
            if self.synthetic_mix_ratio > 0.0 and rng.random() < self.synthetic_mix_ratio:
                text = sample_random_text(rng=rng, min_len=2, max_len=min(18, self.max_word_len))
                pil_img = render_text_crop(
                    text=text,
                    width=self.img_width,
                    height=self.img_height,
                    fonts=self.fonts,
                    rng=rng,
                    augment_on_cpu=False,
                    realistic_scene=self.realistic_scene_synth,
                )
                arr = np.asarray(pil_img, dtype=np.float32) * (1.0 / 255.0)
                image_tensor = torch.from_numpy(arr).permute(2, 0, 1).contiguous()
                yield _build_sample(
                    image_tensor=image_tensor,
                    text=text,
                    tokenizer=self.tokenizer,
                    max_text_len=self.max_text_len,
                    num_hard_negatives=self.num_hard_negatives,
                    rng=rng,
                )
                yielded += 1
                continue

            try:
                row = next(stream_iter)
            except StopIteration:
                if yielded_this_pass == 0:
                    # Guard against infinite reopen loop on empty/under-sharded streams.
                    break
                pass_idx += 1
                yielded_this_pass = 0
                stream_iter = self._open_worker_stream(
                    worker_id,
                    num_workers,
                    self.seed + self.epoch * 1009 + worker_id * 97 + pass_idx * 10007,
                )
                continue
            except Exception:
                # Skip corrupt/truncated image records without crashing the worker.
                continue

            text = _extract_text(row.get(self._txt_col), self.max_word_len)
            if text is None:
                continue
            image_tensor = _pil_to_tensor(row.get(self._img_col), self.img_width, self.img_height)
            if image_tensor is None:
                continue

            yield _build_sample(
                image_tensor=image_tensor,
                text=text,
                tokenizer=self.tokenizer,
                max_text_len=self.max_text_len,
                num_hard_negatives=self.num_hard_negatives,
                rng=rng,
            )
            yielded += 1
            yielded_this_pass += 1


class HFParquetSTRDataset(Dataset):
    """Map-style memory-mapped Parquet STR dataset cached on local SSD.

    Downloads only ``max_shards`` Parquet files once via ``hf_hub_download``
    (e.g. 4 shards ≈ 2 GB ≈ 1.44M MJSynth images), loads them with Arrow
    memory-mapping (minimal RAM), and supports full multi-worker PyTorch loading.
    """

    def __init__(
        self,
        repo_candidates: list[str],
        tokenizer: CharTokenizer,
        samples_per_epoch: int,
        max_shards: int = 4,
        img_height: int = 32,
        img_width: int = 128,
        max_text_len: int = 32,
        max_word_len: int = 24,
        num_hard_negatives: int = 2,
        synthetic_mix_ratio: float = 0.20,
        realistic_scene_synth: bool = True,
        seed: int = 42,
    ) -> None:
        super().__init__()
        load_dataset = _require_datasets()
        try:
            from huggingface_hub import HfApi, hf_hub_download
        except ImportError as exc:
            raise ImportError(
                "huggingface_hub is required for hf_parquet training. "
                "Install it with: pip install -q datasets huggingface_hub"
            ) from exc

        self.tokenizer = tokenizer
        self.samples_per_epoch = int(samples_per_epoch)
        self.max_shards = max(1, int(max_shards))
        self.img_height = int(img_height)
        self.img_width = int(img_width)
        self.max_text_len = int(max_text_len)
        self.max_word_len = int(max_word_len)
        self.num_hard_negatives = int(num_hard_negatives)
        self.synthetic_mix_ratio = float(synthetic_mix_ratio)
        self.realistic_scene_synth = bool(realistic_scene_synth)
        self.seed = int(seed)
        self.fonts = discover_system_fonts()

        api = HfApi()
        arrow_ds = None
        selected_desc = ""
        last_err: Exception | None = None

        for spec in repo_candidates:
            repo_id, explicit_split = _parse_repo_spec(spec)
            split_name = (explicit_split or "train").lower()
            try:
                all_files = api.list_repo_files(repo_id=repo_id, repo_type="dataset")
                parquet_files = sorted(f for f in all_files if f.lower().endswith(".parquet"))
                if not parquet_files:
                    raise ValueError(f"No .parquet files found in {repo_id}")

                split_files = [f for f in parquet_files if split_name in Path(f).name.lower()]
                candidates = split_files if split_files else parquet_files
                chosen = candidates[: self.max_shards]

                print(
                    f"[HFParquetSTRDataset] Downloading/caching {len(chosen)}/{len(candidates)} "
                    f"shard(s) from {repo_id} ({split_name}) ..."
                )
                local_files = [
                    hf_hub_download(repo_id=repo_id, filename=fn, repo_type="dataset")
                    for fn in chosen
                ]
                arrow_ds = load_dataset("parquet", data_files=local_files, split="train")
                selected_desc = f"{repo_id}:{split_name} ({len(local_files)} shards)"
                break
            except Exception as exc:
                print(f"[HFParquetSTRDataset] Candidate {spec} unavailable: {exc}")
                last_err = exc

        if arrow_ds is None:
            raise RuntimeError(
                f"Failed to load any Parquet STR dataset from {repo_candidates} ({last_err})"
            )

        img_col, txt_col = _detect_columns(list(arrow_ds.column_names))
        if img_col is None or txt_col is None:
            raise ValueError(
                f"[HFParquetSTRDataset] Could not detect image/text columns from {arrow_ds.column_names}"
            )

        self.arrow_ds = arrow_ds
        self._img_col = img_col
        self._txt_col = txt_col
        self._num_rows = len(arrow_ds)
        print(
            f"[HFParquetSTRDataset] Ready: {selected_desc} | total_rows={self._num_rows:,} "
            f"| samples_per_epoch={self.samples_per_epoch:,} | img_col={img_col!r} "
            f"| txt_col={txt_col!r} | mix_synth={self.synthetic_mix_ratio:.2f}"
        )

    def __len__(self) -> int:
        return self.samples_per_epoch

    def _make_synth_sample(self, rng: random.Random) -> dict[str, Any]:
        text = sample_random_text(rng=rng, min_len=2, max_len=min(18, self.max_word_len))
        pil_img = render_text_crop(
            text=text,
            width=self.img_width,
            height=self.img_height,
            fonts=self.fonts,
            rng=rng,
            augment_on_cpu=False,
            realistic_scene=self.realistic_scene_synth,
        )
        arr = np.asarray(pil_img, dtype=np.float32) * (1.0 / 255.0)
        image_tensor = torch.from_numpy(arr).permute(2, 0, 1).contiguous()
        return _build_sample(
            image_tensor=image_tensor,
            text=text,
            tokenizer=self.tokenizer,
            max_text_len=self.max_text_len,
            num_hard_negatives=self.num_hard_negatives,
            rng=rng,
        )

    def __getitem__(self, idx: int) -> dict[str, Any]:
        rng = random.Random()
        if self.synthetic_mix_ratio > 0.0 and rng.random() < self.synthetic_mix_ratio:
            return self._make_synth_sample(rng)

        for _ in range(10):
            row_idx = rng.randrange(self._num_rows)
            try:
                row = self.arrow_ds[row_idx]
            except Exception:
                continue
            text = _extract_text(row.get(self._txt_col), self.max_word_len)
            if text is None:
                continue
            image_tensor = _pil_to_tensor(row.get(self._img_col), self.img_width, self.img_height)
            if image_tensor is None:
                continue
            return _build_sample(
                image_tensor=image_tensor,
                text=text,
                tokenizer=self.tokenizer,
                max_text_len=self.max_text_len,
                num_hard_negatives=self.num_hard_negatives,
                rng=rng,
            )

        return self._make_synth_sample(rng)
