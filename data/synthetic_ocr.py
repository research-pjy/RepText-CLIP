"""On-the-fly synthetic OCR dataset, hard-negative generator, and GPU augmentor."""

from __future__ import annotations

import functools
import math
import os
import random
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from torch.utils.data import Dataset

from models.text_clip import CharTokenizer

# Visually confusable single-character substitutions for OCR hard negatives.
CONFUSABLE_MAP: dict[str, str] = {
    "0": "OQD",
    "O": "0QD",
    "Q": "O0",
    "D": "O0",
    "1": "lI|",
    "l": "1I",
    "I": "l1",
    "5": "S",
    "S": "5",
    "8": "B",
    "B": "8R",
    "2": "Z",
    "Z": "2",
    "6": "G",
    "G": "6C",
    "a": "eo",
    "e": "aco",
    "o": "ae0",
    "c": "eo",
    "n": "mh",
    "m": "nh",
    "h": "nb",
    "u": "v",
    "v": "uw",
    "w": "v",
    "b": "dp",
    "d": "bp",
    "p": "qb",
    "q": "pg",
    "i": "jl1",
    "j": "i",
    "r": "n",
    "t": "f",
    "f": "t",
    "k": "x",
    "C": "GO",
    "E": "F",
    "F": "E",
    "K": "X",
    "P": "R",
    "R": "PB",
    "U": "V",
    "V": "UY",
    "M": "WN",
    "N": "MH",
    "W": "MV",
}

MULTI_CHAR_CONFUSABLES: list[tuple[str, str]] = [
    ("rn", "m"),
    ("m", "rn"),
    ("cl", "d"),
    ("d", "cl"),
    ("vv", "w"),
    ("w", "vv"),
]

# Built-in curated vocabulary spanning mixed case, signs, tech, and everyday OCR words.
SEED_WORDS: list[str] = [
    "Bankai", "RepText", "Vision", "Encoder", "Model", "Tensor", "PyTorch",
    "Neural", "Matrix", "Vector", "Signal", "Camera", "Street", "Avenue",
    "Station", "Bridge", "Harbor", "Market", "Bakery", "Coffee", "Cinema",
    "Library", "Museum", "School", "College", "Hospital", "Airport", "Hotel",
    "Invoice", "Receipt", "Balance", "Account", "Payment", "Transit", "Express",
    "Caution", "Warning", "Danger", "Notice", "Private", "Public", "Welcome",
    "Archive", "Chapter", "Section", "Journal", "Science", "Quantum", "Photon",
    "Battery", "Charger", "Display", "Monitor", "Speaker", "Network", "Server",
    "Compile", "Runtime", "Package", "License", "Summary", "Version", "Release",
    "Context", "Profile", "Feature", "Channel", "Cluster", "Dataset", "Sample",
    "Project", "Control", "Digital", "Analog", "Optical", "Texture", "Pattern",
    "Product", "Quality", "Service", "Support", "Address", "Country", "October",
    "January", "Tuesday", "Morning", "Evening", "Weather", "Horizon", "Compass",
    "Anchor", "Beacon", "Castle", "Desert", "Forest", "Glacier", "Island",
    "Jungle", "Lantern", "Meadow", "Oracle", "Planet", "Quartz", "River",
    "Silver", "Timber", "Valley", "Winter", "Yellow", "Zenith", "Alpha", "Sigma",
    "Delta", "Omega", "Prime", "Rapid", "Clear", "Light", "Ultra", "Super",
    "Check", "Entry", "North", "South", "Green", "Black", "White", "Coral",
]

SYLLABLES: list[str] = [
    "ba", "be", "bi", "bo", "bu", "ca", "ce", "ci", "co", "da", "de", "di", "do",
    "fa", "fe", "fi", "fo", "ga", "ge", "go", "ha", "he", "hi", "ho", "ka", "ke",
    "ki", "ko", "la", "le", "li", "lo", "ma", "me", "mi", "mo", "na", "ne", "ni",
    "no", "pa", "pe", "pi", "po", "ra", "re", "ri", "ro", "sa", "se", "si", "so",
    "ta", "te", "ti", "to", "va", "ve", "vi", "za", "al", "an", "ar", "el", "en",
    "er", "in", "on", "or", "un", "ex", "st", "tr", "ch", "sh", "ph", "th", "ng",
]

ASCII_ALPHANUM = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
PUNCT_CHARS = "-._:/#@$%&+()!?"

EXCLUDED_FONT_KEYWORDS = (
    "emoji",
    "symbol",
    "dingbat",
    "webdings",
    "wingdings",
    "noto color",
    "marlett",
    "math",
    "braille",
    "signwriting",
)

_FONT_WARNING_EMITTED = False


def discover_system_fonts(extra_dirs: list[str] | None = None) -> list[str]:
    """Recursively discover usable ``.ttf`` / ``.otf`` fonts on the system."""
    global _FONT_WARNING_EMITTED

    search_dirs: list[str] = [
        "/usr/share/fonts",
        "/usr/local/share/fonts",
    ]
    if os.name == "nt":
        win_fonts = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"
        search_dirs.append(str(win_fonts))
    if extra_dirs:
        search_dirs.extend(extra_dirs)

    fonts: list[str] = []
    seen: set[str] = set()
    for directory in search_dirs:
        dir_path = Path(directory)
        if not dir_path.exists():
            continue
        for path in dir_path.rglob("*"):
            if not path.is_file():
                continue
            if path.suffix.lower() not in {".ttf", ".otf"}:
                continue
            name_lower = path.name.lower()
            if any(kw in name_lower for kw in EXCLUDED_FONT_KEYWORDS):
                continue
            resolved = str(path)
            if resolved not in seen:
                seen.add(resolved)
                fonts.append(resolved)

    fonts.sort()
    if not fonts and not _FONT_WARNING_EMITTED:
        warnings.warn(
            "No system .ttf/.otf fonts found! Falling back to PIL default font. "
            "On Colab, run: !apt-get install -y fonts-dejavu fonts-liberation fonts-freefont-ttf",
            RuntimeWarning,
            stacklevel=2,
        )
        _FONT_WARNING_EMITTED = True
    return fonts


@functools.lru_cache(maxsize=512)
def _load_font(font_path: str | None, font_size: int) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    if font_path is not None:
        try:
            return ImageFont.truetype(font_path, font_size)
        except OSError:
            pass
    try:
        return ImageFont.load_default(size=font_size)
    except TypeError:
        return ImageFont.load_default()


def _perturb_adjacent_swap(word: str, rng: random.Random) -> str | None:
    candidates = [i for i in range(len(word) - 1) if word[i] != word[i + 1]]
    if not candidates:
        return None
    idx = rng.choice(candidates)
    return word[:idx] + word[idx + 1] + word[idx] + word[idx + 2 :]


def _perturb_confusable(word: str, rng: random.Random) -> str | None:
    # Try multi-character confusables (rn<->m, cl<->d) occasionally.
    if rng.random() < 0.25:
        options = [(src, dst) for src, dst in MULTI_CHAR_CONFUSABLES if src in word]
        if options:
            src, dst = rng.choice(options)
            pos = word.find(src)
            if pos >= 0:
                return word[:pos] + dst + word[pos + len(src) :]

    candidates = [i for i, ch in enumerate(word) if ch in CONFUSABLE_MAP]
    if not candidates:
        return None
    idx = rng.choice(candidates)
    replacement = rng.choice(CONFUSABLE_MAP[word[idx]])
    return word[:idx] + replacement + word[idx + 1 :]


def _perturb_delete(word: str, rng: random.Random) -> str | None:
    if len(word) < 3:
        return None
    idx = rng.randrange(len(word))
    return word[:idx] + word[idx + 1 :]


def _perturb_insert_or_dup(word: str, rng: random.Random) -> str:
    idx = rng.randrange(len(word) + 1)
    if len(word) > 0 and rng.random() < 0.6:
        ch = word[min(idx, len(word) - 1)]
    else:
        ch = rng.choice(ASCII_ALPHANUM)
    return word[:idx] + ch + word[idx:]


def _perturb_random_sub(word: str, rng: random.Random) -> str:
    idx = rng.randrange(len(word))
    orig = word[idx]
    pool = ASCII_ALPHANUM
    ch = rng.choice(pool)
    while ch == orig:
        ch = rng.choice(pool)
    return word[:idx] + ch + word[idx + 1 :]


def generate_hard_negatives(
    word: str,
    num_negatives: int = 2,
    rng: random.Random | None = None,
) -> list[str]:
    """Generate realistic, distinct spelling perturbations for contrastive hard negatives.

    Includes adjacent character swaps (``"Bankai" -> "Banaki"``), visually
    confusable substitutions (``O/0``, ``I/l``, ``rn/m``), deletions, and
    duplications/insertions.
    """
    if num_negatives <= 0:
        return []
    if rng is None:
        rng = random.Random()
    if not word:
        return [rng.choice(ASCII_ALPHANUM) for _ in range(num_negatives)]

    strategies = [
        _perturb_adjacent_swap,
        _perturb_confusable,
        _perturb_delete,
        _perturb_insert_or_dup,
    ]

    negatives: list[str] = []
    seen: set[str] = {word}
    attempts = 0
    max_attempts = max(16, num_negatives * 12)

    while len(negatives) < num_negatives and attempts < max_attempts:
        attempts += 1
        fn = rng.choice(strategies)
        candidate = fn(word, rng)
        if candidate and candidate not in seen:
            seen.add(candidate)
            negatives.append(candidate)

    # Guaranteed fallback for very short strings (e.g. 1-2 chars).
    fallback_attempts = 0
    while len(negatives) < num_negatives and fallback_attempts < 64:
        fallback_attempts += 1
        candidate = _perturb_random_sub(word, rng) if rng.random() < 0.7 else _perturb_insert_or_dup(word, rng)
        if candidate and candidate not in seen:
            seen.add(candidate)
            negatives.append(candidate)

    while len(negatives) < num_negatives:
        negatives.append(word + rng.choice(ASCII_ALPHANUM))

    return negatives


def _apply_random_case(text: str, rng: random.Random) -> str:
    mode = rng.random()
    if mode < 0.40:
        return text.capitalize()
    if mode < 0.65:
        return text.lower()
    if mode < 0.85:
        return text.upper()
    return text


def sample_random_text(
    rng: random.Random,
    min_len: int = 2,
    max_len: int = 18,
    word_list: list[str] | None = None,
) -> str:
    """Sample diverse OCR strings: words, pseudo-words, codes, prices, and short phrases."""
    bucket = rng.random()
    words = word_list if word_list else SEED_WORDS

    if bucket < 0.30:
        # Curated or user-supplied words with mixed casing.
        text = _apply_random_case(rng.choice(words), rng)
    elif bucket < 0.55:
        # Pronounceable pseudo-words to avoid memorizing a closed vocabulary.
        num_syl = rng.randint(2, 5)
        text = "".join(rng.choice(SYLLABLES) for _ in range(num_syl))
        text = _apply_random_case(text, rng)
    elif bucket < 0.75:
        # Alphanumeric serial codes / identifiers / confusable-heavy strings.
        style = rng.random()
        if style < 0.40:
            prefix = "".join(rng.choice("ABCDEFGHIJKLMNOPQRSTUVWXYZ") for _ in range(rng.randint(1, 3)))
            sep = rng.choice(["-", "_", "", "/", ":"])
            digits = "".join(rng.choice("0123456789") for _ in range(rng.randint(2, 6)))
            text = f"{prefix}{sep}{digits}"
        elif style < 0.65:
            # Confusable-rich random token (O/0/I/l/1/B/8/S/5).
            pool = "Oo0Il1Bb8Ss5Zz2Gg6rnmdcl" + ASCII_ALPHANUM
            length = rng.randint(max(min_len, 4), min(max_len, 12))
            text = "".join(rng.choice(pool) for _ in range(length))
        elif style < 0.85:
            # Prices, versions, dates, percentages.
            fmt = rng.choice(["price", "version", "date", "pct"])
            if fmt == "price":
                sym = rng.choice(["$", "€", "£", ""])
                text = f"{sym}{rng.randint(1, 999)}.{rng.randint(0, 99):02d}"
            elif fmt == "version":
                text = f"v{rng.randint(0, 9)}.{rng.randint(0, 29)}.{rng.randint(0, 9)}"
            elif fmt == "date":
                text = f"{rng.randint(2015, 2027)}-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}"
            else:
                text = f"{rng.randint(1, 100)}.{rng.randint(0, 9)}%"
        else:
            length = rng.randint(min_len, min(max_len, 10))
            pool = ASCII_ALPHANUM + PUNCT_CHARS
            text = "".join(rng.choice(pool) for _ in range(length))
    else:
        # Short two-word phrase with space.
        w1 = _apply_random_case(rng.choice(words), rng)
        w2 = _apply_random_case(rng.choice(words), rng)
        if len(w1) + 1 + len(w2) <= max_len:
            text = f"{w1} {w2}"
        else:
            text = w1

    text = text.strip()
    if len(text) > max_len:
        text = text[:max_len].strip()
    if len(text) < min_len:
        text = (text + "".join(rng.choice(ASCII_ALPHANUM) for _ in range(min_len))).strip()[:max_len]
    return text


def _luminance(rgb: tuple[int, int, int]) -> float:
    return 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]


def _sample_contrast_colors(
    rng: random.Random,
    min_diff: float = 65.0,
) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    dark_on_light = rng.random() < 0.72
    for _ in range(12):
        if dark_on_light:
            bg = (rng.randint(175, 255), rng.randint(175, 255), rng.randint(175, 255))
            fg = (rng.randint(0, 90), rng.randint(0, 90), rng.randint(0, 90))
        else:
            bg = (rng.randint(0, 90), rng.randint(0, 90), rng.randint(0, 90))
            fg = (rng.randint(175, 255), rng.randint(175, 255), rng.randint(175, 255))
        if abs(_luminance(bg) - _luminance(fg)) >= min_diff:
            return bg, fg
    return ((245, 245, 245), (20, 20, 20)) if dark_on_light else ((25, 25, 25), (240, 240, 240))


def _fit_font(
    text: str,
    font_path: str | None,
    canvas_w: int,
    canvas_h: int,
    rng: random.Random,
) -> tuple[ImageFont.ImageFont | ImageFont.FreeTypeFont, tuple[int, int, int, int]]:
    target_h = int(canvas_h * rng.uniform(0.58, 0.86))
    font_size = max(10, min(canvas_h, target_h))
    dummy_img = Image.new("RGB", (1, 1))
    dummy_draw = ImageDraw.Draw(dummy_img)

    font = _load_font(font_path, font_size)
    bbox = dummy_draw.textbbox((0, 0), text, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]

    max_w = canvas_w - 6
    max_h = canvas_h - 4
    while (tw > max_w or th > max_h) and font_size > 9:
        font_size = max(9, font_size - 2)
        font = _load_font(font_path, font_size)
        bbox = dummy_draw.textbbox((0, 0), text, font=font)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        if not isinstance(font, ImageFont.FreeTypeFont):
            break

    return font, bbox


def _make_scene_background(
    width: int,
    height: int,
    rng: random.Random,
) -> tuple[Image.Image, tuple[int, int, int]]:
    """Generate a realistic scene-text background (gradient, texture, stripes, or vivid solid)."""
    mode = rng.random()
    c1 = np.array([rng.randint(0, 255), rng.randint(0, 255), rng.randint(0, 255)], dtype=np.float32)
    if mode < 0.35:
        # Linear or diagonal 2-color gradient.
        delta = np.array(
            [rng.randint(-90, 90), rng.randint(-90, 90), rng.randint(-90, 90)],
            dtype=np.float32,
        )
        c2 = np.clip(c1 + delta, 0.0, 255.0)
        xs = np.linspace(0.0, 1.0, width, dtype=np.float32)[None, :]
        ys = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None]
        angle = rng.uniform(0.0, math.pi)
        t = np.cos(angle) * xs + np.sin(angle) * ys
        t = (t - t.min()) / max(1e-5, float(t.max() - t.min()))
        arr = c1[None, None, :] * (1.0 - t[:, :, None]) + c2[None, None, :] * t[:, :, None]
        img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB")
        mean_rgb = tuple(int(v) for v in arr.mean(axis=(0, 1)))
    elif mode < 0.65:
        # Smooth low-frequency noise texture with subtle color tint.
        np_rng = np.random.default_rng(rng.randrange(1 << 30))
        gh, gw = max(2, height // 4), max(4, width // 4)
        noise = np_rng.normal(0.0, rng.uniform(18.0, 42.0), size=(gh, gw, 3)).astype(np.float32)
        small = np.clip(c1[None, None, :] + noise, 0.0, 255.0).astype(np.uint8)
        img = Image.fromarray(small, mode="RGB").resize((width, height), resample=Image.BILINEAR)
        mean_rgb = tuple(int(v) for v in np.asarray(img, dtype=np.float32).mean(axis=(0, 1)))
    elif mode < 0.85:
        # Signage background with horizontal/vertical stripe bands.
        img = Image.new("RGB", (width, height), color=tuple(int(v) for v in c1))
        draw = ImageDraw.Draw(img)
        band_delta = rng.randint(-65, 65)
        band_color = tuple(int(max(0, min(255, v + band_delta))) for v in c1)
        if rng.random() < 0.6:
            bh = rng.randint(2, max(3, height // 3))
            draw.rectangle([0, 0, width, bh], fill=band_color)
            if rng.random() < 0.5:
                draw.rectangle([0, height - bh, width, height], fill=band_color)
        else:
            step = rng.randint(6, 18)
            for sx in range(0, width, step * 2):
                draw.rectangle([sx, 0, min(width, sx + step), height], fill=band_color)
        mean_rgb = tuple(int(v) for v in np.asarray(img, dtype=np.float32).mean(axis=(0, 1)))
    else:
        # Solid vivid background color.
        mean_rgb = tuple(int(v) for v in c1)
        img = Image.new("RGB", (width, height), color=mean_rgb)
    return img, mean_rgb


def _sample_foreground_for_bg(
    bg_rgb: tuple[int, int, int],
    rng: random.Random,
    min_diff: float = 45.0,
) -> tuple[int, int, int]:
    bg_lum = _luminance(bg_rgb)
    prefer_light = bg_lum < 128.0
    for _ in range(16):
        if prefer_light:
            fg = (rng.randint(170, 255), rng.randint(170, 255), rng.randint(170, 255))
        else:
            fg = (rng.randint(0, 95), rng.randint(0, 95), rng.randint(0, 95))
        if abs(_luminance(fg) - bg_lum) >= min_diff:
            return fg
    return (245, 245, 245) if prefer_light else (18, 18, 18)


def _perspective_coeffs(
    src_pts: list[tuple[float, float]],
    dst_pts: list[tuple[float, float]],
) -> list[float]:
    """Solve 8-parameter PIL PERSPECTIVE transform coefficients via NumPy."""
    matrix = []
    for (dx, dy), (sx, sy) in zip(dst_pts, src_pts):
        matrix.append([dx, dy, 1.0, 0.0, 0.0, 0.0, -sx * dx, -sx * dy])
        matrix.append([0.0, 0.0, 0.0, dx, dy, 1.0, -sy * dx, -sy * dy])
    a = np.asarray(matrix, dtype=np.float64)
    b = np.asarray([coord for pt in src_pts for coord in pt], dtype=np.float64)
    coeffs = np.linalg.solve(a, b)
    return coeffs.tolist()


def _apply_perspective_warp(
    img: Image.Image,
    rng: random.Random,
    fill_color: tuple[int, int, int],
) -> Image.Image:
    w, h = img.size
    dx = w * 0.06
    dy = h * 0.14
    src = [(0.0, 0.0), (float(w), 0.0), (float(w), float(h)), (0.0, float(h))]
    dst = [
        (rng.uniform(0.0, dx), rng.uniform(0.0, dy)),
        (w - rng.uniform(0.0, dx), rng.uniform(0.0, dy)),
        (w - rng.uniform(0.0, dx), h - rng.uniform(0.0, dy)),
        (rng.uniform(0.0, dx), h - rng.uniform(0.0, dy)),
    ]
    try:
        coeffs = _perspective_coeffs(src, dst)
        return img.transform(
            (w, h),
            Image.PERSPECTIVE,
            coeffs,
            resample=Image.BILINEAR,
            fillcolor=fill_color,
        )
    except np.linalg.LinAlgError:
        return img


def render_text_crop(
    text: str,
    width: int = 128,
    height: int = 32,
    fonts: list[str] | None = None,
    rng: random.Random | None = None,
    augment_on_cpu: bool = False,
    realistic_scene: bool = False,
) -> Image.Image:
    """Render ``text`` onto a ``(width, height)`` RGB PIL image.

    When ``realistic_scene=True``, adds textured/gradient backgrounds, signage
    borders/stripes, outlines or drop shadows, tight bounding-box crops resized
    to ``(width, height)``, and subtle perspective warps.
    """
    if rng is None:
        rng = random.Random()

    font_path = rng.choice(fonts) if fonts else None

    if realistic_scene:
        tight_crop = rng.random() < 0.55
        if tight_crop:
            font_size = rng.randint(18, 30)
            font = _load_font(font_path, font_size)
            dummy_draw = ImageDraw.Draw(Image.new("RGB", (1, 1)))
            bbox = dummy_draw.textbbox((0, 0), text, font=font)
            tw, th = max(4, bbox[2] - bbox[0]), max(4, bbox[3] - bbox[1])
            pad_x = rng.randint(2, 6)
            pad_y = rng.randint(1, 5)
            cw = max(8, tw + 2 * pad_x)
            ch = max(8, th + 2 * pad_y)
            x = pad_x - bbox[0]
            y = pad_y - bbox[1]
        else:
            cw, ch = width, height
            font, bbox = _fit_font(text, font_path, cw, ch, rng)
            tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
            slack_x = max(0, cw - tw - 4)
            slack_y = max(0, ch - th - 2)
            x = 2 + (rng.randint(0, slack_x) if slack_x > 0 else 0) - bbox[0]
            y = 1 + (rng.randint(0, slack_y) if slack_y > 0 else 0) - bbox[1]

        img, bg_color = _make_scene_background(cw, ch, rng)
        fg_color = _sample_foreground_for_bg(bg_color, rng, min_diff=45.0)
        draw = ImageDraw.Draw(img)

        style_roll = rng.random()
        if style_roll < 0.30:
            # Contrasting outline stroke.
            stroke_w = rng.randint(1, 2)
            stroke_col = (15, 15, 15) if _luminance(fg_color) > 128 else (240, 240, 240)
            try:
                draw.text(
                    (x, y),
                    text,
                    fill=fg_color,
                    font=font,
                    stroke_width=stroke_w,
                    stroke_fill=stroke_col,
                )
            except TypeError:
                draw.text((x, y), text, fill=fg_color, font=font)
        elif style_roll < 0.55:
            # Offset drop shadow.
            dx_s = rng.choice([-1, 1, 2])
            dy_s = rng.choice([1, 2])
            shadow_col = tuple(max(0, min(255, int(c * 0.35))) for c in bg_color)
            draw.text((x + dx_s, y + dy_s), text, fill=shadow_col, font=font)
            draw.text((x, y), text, fill=fg_color, font=font)
        else:
            draw.text((x, y), text, fill=fg_color, font=font)

        if rng.random() < 0.35:
            img = _apply_perspective_warp(img, rng, fill_color=bg_color)

        if img.size != (width, height):
            img = img.resize((width, height), resample=Image.BILINEAR)
    else:
        bg_color, fg_color = _sample_contrast_colors(rng)
        img = Image.new("RGB", (width, height), color=bg_color)
        draw = ImageDraw.Draw(img)

        font, bbox = _fit_font(text, font_path, width, height, rng)
        tw = bbox[2] - bbox[0]
        th = bbox[3] - bbox[1]

        slack_x = max(0, width - tw - 4)
        slack_y = max(0, height - th - 2)
        x = 2 + (rng.randint(0, slack_x) if slack_x > 0 else 0) - bbox[0]
        y = 1 + (rng.randint(0, slack_y) if slack_y > 0 else 0) - bbox[1]
        draw.text((x, y), text, fill=fg_color, font=font)

    if augment_on_cpu:
        if rng.random() < 0.65:
            angle = rng.uniform(-5.5, 5.5)
            img = img.rotate(angle, resample=Image.BILINEAR, expand=False, fillcolor=bg_color)
        if rng.random() < 0.45:
            # Subtle affine shear/shift jitter.
            shear = rng.uniform(-0.10, 0.10)
            tx = rng.uniform(-3.0, 3.0)
            ty = rng.uniform(-1.5, 1.5)
            img = img.transform(
                (width, height),
                Image.AFFINE,
                (1.0, shear, tx, 0.0, 1.0, ty),
                resample=Image.BILINEAR,
                fillcolor=bg_color,
            )
        if rng.random() < 0.35:
            img = img.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.3, 1.1)))
        arr = np.asarray(img, dtype=np.float32)
        if rng.random() < 0.6:
            contrast = rng.uniform(0.7, 1.3)
            brightness = rng.uniform(-22.0, 22.0)
            arr = (arr - 127.5) * contrast + 127.5 + brightness
        if rng.random() < 0.5:
            sigma = rng.uniform(2.0, 10.0)
            noise = np.random.normal(0.0, sigma, size=arr.shape).astype(np.float32)
            arr = arr + noise
        img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB")

    return img


class GPUAugmentor(nn.Module):
    """Fast batched GPU image augmentations + normalization for OCR strips.

    Expects float tensor ``[B, 3, H, W]`` in ``[0, 1]`` and outputs normalized
    tensor in ``[-1, 1]``. In ``eval()`` mode, only normalizes.
    """

    def __init__(
        self,
        max_angle_deg: float = 5.5,
        max_shear: float = 0.12,
        scale_range: tuple[float, float] = (0.90, 1.08),
        shift_x: float = 0.04,
        shift_y: float = 0.08,
        blur_prob: float = 0.35,
        noise_prob: float = 0.50,
        max_noise_std: float = 0.05,
        color_jitter_prob: float = 0.70,
        invert_prob: float = 0.08,
    ) -> None:
        super().__init__()
        self.max_angle_deg = float(max_angle_deg)
        self.max_shear = float(max_shear)
        self.scale_range = (float(scale_range[0]), float(scale_range[1]))
        self.shift_x = float(shift_x)
        self.shift_y = float(shift_y)
        self.blur_prob = float(blur_prob)
        self.noise_prob = float(noise_prob)
        self.max_noise_std = float(max_noise_std)
        self.color_jitter_prob = float(color_jitter_prob)
        self.invert_prob = float(invert_prob)

        # Fixed 3x3 Gaussian kernel for batched depthwise blur.
        k1d = torch.tensor([1.0, 2.0, 1.0], dtype=torch.float32)
        k2d = torch.outer(k1d, k1d)
        k2d = k2d / k2d.sum()
        self.register_buffer("blur_kernel", k2d.view(1, 1, 3, 3).repeat(3, 1, 1, 1))

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training:
            return (x - 0.5) / 0.5

        bsz, _, height, width = x.shape
        device = x.device
        dtype = x.dtype

        # 1. Aspect-aware batched affine jitter (rotation, scale, shear, shift).
        angles = (torch.rand(bsz, device=device, dtype=torch.float32) * 2.0 - 1.0) * math.radians(
            self.max_angle_deg
        )
        scales = torch.empty(bsz, device=device, dtype=torch.float32).uniform_(*self.scale_range)
        shears = (torch.rand(bsz, device=device, dtype=torch.float32) * 2.0 - 1.0) * self.max_shear
        tx = (torch.rand(bsz, device=device, dtype=torch.float32) * 2.0 - 1.0) * self.shift_x
        ty = (torch.rand(bsz, device=device, dtype=torch.float32) * 2.0 - 1.0) * self.shift_y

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
        x = F.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=False)

        # 2. Random Gaussian blur on a subset of the batch.
        if self.blur_prob > 0:
            blur_mask = (torch.rand(bsz, device=device) < self.blur_prob).view(bsz, 1, 1, 1)
            kernel = self.blur_kernel.to(device=device, dtype=dtype)
            blurred = F.conv2d(F.pad(x, (1, 1, 1, 1), mode="replicate"), kernel, groups=3)
            x = torch.where(blur_mask, blurred, x)

        # 3. Random contrast & brightness jitter.
        if self.color_jitter_prob > 0:
            jit_mask = (torch.rand(bsz, device=device) < self.color_jitter_prob).view(bsz, 1, 1, 1)
            contrast = torch.empty(bsz, 1, 1, 1, device=device, dtype=dtype).uniform_(0.65, 1.35)
            brightness = torch.empty(bsz, 1, 1, 1, device=device, dtype=dtype).uniform_(-0.15, 0.15)
            jittered = (x - 0.5) * contrast + 0.5 + brightness
            x = torch.where(jit_mask, jittered, x)

        # 4. Random polarity inversion (simulates light-on-dark signage).
        if self.invert_prob > 0:
            inv_mask = (torch.rand(bsz, device=device) < self.invert_prob).view(bsz, 1, 1, 1)
            x = torch.where(inv_mask, 1.0 - x, x)

        # 5. Additive Gaussian noise.
        if self.noise_prob > 0:
            noise_mask = (torch.rand(bsz, device=device) < self.noise_prob).view(bsz, 1, 1, 1)
            std = torch.rand(bsz, 1, 1, 1, device=device, dtype=dtype) * self.max_noise_std
            noisy = x + torch.randn_like(x) * std
            x = torch.where(noise_mask, noisy, x)

        x = x.clamp_(0.0, 1.0)
        return (x - 0.5) / 0.5


class SyntheticOCRDataset(Dataset):
    """On-the-fly synthetic OCR dataset with hard-negative spelling tokens.

    Set ``seed`` to an integer (e.g. for validation) to make every sample
    deterministic across epochs, worker counts, and GPU types.
    """

    def __init__(
        self,
        num_samples: int,
        tokenizer: CharTokenizer,
        img_height: int = 32,
        img_width: int = 128,
        max_text_len: int = 32,
        min_word_len: int = 2,
        max_word_len: int = 18,
        num_hard_negatives: int = 2,
        font_dirs: list[str] | None = None,
        word_list_path: str | None = None,
        augment_on_cpu: bool = False,
        realistic_scene: bool = False,
        seed: int | None = None,
    ) -> None:
        super().__init__()
        self.num_samples = int(num_samples)
        self.tokenizer = tokenizer
        self.img_height = int(img_height)
        self.img_width = int(img_width)
        self.max_text_len = int(max_text_len)
        self.min_word_len = int(min_word_len)
        self.max_word_len = int(max_word_len)
        self.num_hard_negatives = int(num_hard_negatives)
        self.augment_on_cpu = bool(augment_on_cpu)
        self.realistic_scene = bool(realistic_scene)
        self.seed = seed

        self.fonts = discover_system_fonts(font_dirs)
        self.word_list: list[str] | None = None
        if word_list_path:
            path = Path(word_list_path)
            if path.exists():
                loaded = [line.strip() for line in path.read_text(encoding="utf-8").splitlines()]
                self.word_list = [w for w in loaded if self.min_word_len <= len(w) <= self.max_word_len]
                if not self.word_list:
                    self.word_list = None

    def __len__(self) -> int:
        return self.num_samples

    def _get_rng(self, idx: int) -> random.Random:
        if self.seed is not None:
            return random.Random(self.seed + idx * 1000003)
        return random.Random()

    def __getitem__(self, idx: int) -> dict[str, Any]:
        rng = self._get_rng(idx)
        text = sample_random_text(
            rng=rng,
            min_len=self.min_word_len,
            max_len=self.max_word_len,
            word_list=self.word_list,
        )
        img = render_text_crop(
            text=text,
            width=self.img_width,
            height=self.img_height,
            fonts=self.fonts,
            rng=rng,
            augment_on_cpu=self.augment_on_cpu,
            realistic_scene=self.realistic_scene,
        )

        # Convert PIL RGB uint8 [H, W, 3] -> float32 tensor [3, H, W] in [0, 1].
        arr = np.asarray(img, dtype=np.float32) * (1.0 / 255.0)
        image_tensor = torch.from_numpy(arr).permute(2, 0, 1).contiguous()

        text_tokens = torch.tensor(
            self.tokenizer.encode_clip(text, max_len=self.max_text_len),
            dtype=torch.long,
        )

        if self.num_hard_negatives > 0:
            neg_words = generate_hard_negatives(text, num_negatives=self.num_hard_negatives, rng=rng)
            hard_neg_tokens = torch.tensor(
                [self.tokenizer.encode_clip(w, max_len=self.max_text_len) for w in neg_words],
                dtype=torch.long,
            )
        else:
            hard_neg_tokens = torch.empty((0, self.max_text_len), dtype=torch.long)

        ctc_target = torch.tensor(self.tokenizer.encode_ctc(text), dtype=torch.long)

        return {
            "image": image_tensor,
            "text_tokens": text_tokens,
            "hard_neg_tokens": hard_neg_tokens,
            "ctc_target": ctc_target,
            "text": text,
        }


def ocr_collate_fn(batch: list[dict[str, Any]]) -> dict[str, Any]:
    """Collate variable-length CTC targets alongside fixed-size image and CLIP tensors."""
    images = torch.stack([item["image"] for item in batch], dim=0)
    text_tokens = torch.stack([item["text_tokens"] for item in batch], dim=0)
    hard_neg_tokens = torch.stack([item["hard_neg_tokens"] for item in batch], dim=0)

    ctc_targets_list = [item["ctc_target"] for item in batch]
    ctc_target_lengths = torch.tensor([t.numel() for t in ctc_targets_list], dtype=torch.long)
    ctc_targets = torch.cat(ctc_targets_list, dim=0)
    texts = [item["text"] for item in batch]

    return {
        "images": images,
        "text_tokens": text_tokens,
        "hard_neg_tokens": hard_neg_tokens,
        "ctc_targets": ctc_targets,
        "ctc_target_lengths": ctc_target_lengths,
        "texts": texts,
    }
