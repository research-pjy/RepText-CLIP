"""Data loading and synthetic OCR generation utilities."""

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
    "SyntheticOCRDataset",
    "discover_system_fonts",
    "generate_hard_negatives",
    "ocr_collate_fn",
    "render_text_crop",
    "sample_random_text",
]
