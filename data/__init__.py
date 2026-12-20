"""Data loading and synthetic/real scene-text OCR dataset utilities."""

from data.scene_text import HFParquetSTRDataset, HFSTRDataset, HFStreamingSTRDataset
from data.synthetic_ocr import (
    GPUAugmentor,
    SyntheticOCRDataset,
    discover_system_fonts,
    generate_hard_negatives,
    ocr_collate_fn,
    render_text_crop,
    sample_random_text,
)

__all__ = [
    "GPUAugmentor",
    "HFParquetSTRDataset",
    "HFSTRDataset",
    "HFStreamingSTRDataset",
    "SyntheticOCRDataset",
    "discover_system_fonts",
    "generate_hard_negatives",
    "ocr_collate_fn",
    "render_text_crop",
    "sample_random_text",
]
