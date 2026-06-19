"""
image_loader.py — Load images from semicolon-separated paths using PIL.
"""
import logging
from pathlib import Path
from typing import List, Tuple

from PIL import Image

logger = logging.getLogger(__name__)

# Max dimension to resize large images before sending to API (saves tokens)
MAX_DIMENSION = 1024


def get_image_id(image_path: str) -> str:
    """Return the image ID — filename without extension."""
    return Path(image_path).stem


def _resize_if_needed(img: Image.Image) -> Image.Image:
    """Resize image so neither dimension exceeds MAX_DIMENSION, preserving aspect ratio."""
    w, h = img.size
    if max(w, h) > MAX_DIMENSION:
        ratio = MAX_DIMENSION / max(w, h)
        new_size = (int(w * ratio), int(h * ratio))
        img = img.resize(new_size, Image.LANCZOS)
    return img


def load_images(
    image_paths_str: str,
    base_dir: str,
) -> Tuple[List[Image.Image], List[str]]:
    """
    Load and return (images, image_ids) for a semicolon-separated path string.

    Parameters
    ----------
    image_paths_str : str
        Semicolon-separated relative image paths as stored in the CSV.
    base_dir : str
        Root directory from which relative paths are resolved.

    Returns
    -------
    images : list of PIL.Image.Image
    image_ids : list of str  (filename stems, e.g. 'img_1')
    """
    base = Path(base_dir)
    raw_paths = [p.strip() for p in image_paths_str.split(";") if p.strip()]

    images: List[Image.Image] = []
    image_ids: List[str] = []

    for rel_path in raw_paths:
        full_path = base / rel_path
        image_id = get_image_id(rel_path)

        if not full_path.exists():
            logger.warning(f"Image not found, skipping: {full_path}")
            continue

        try:
            img = Image.open(full_path).convert("RGB")
            img = _resize_if_needed(img)
            images.append(img)
            image_ids.append(image_id)
            logger.debug(f"Loaded {image_id}: {img.size}")
        except Exception as exc:
            logger.error(f"Failed to load {full_path}: {exc}")

    if not images:
        logger.warning(f"No images loaded for paths: {image_paths_str}")

    return images, image_ids
