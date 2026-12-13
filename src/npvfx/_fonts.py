"""Font loading shared by the text-drawing modules."""
from __future__ import annotations

from PIL import ImageFont


def load_font(path: str | None, size: int) -> ImageFont.FreeTypeFont:
    """Load a TrueType/OpenType font from `path`, or Pillow's built-in default font when `path` is None."""
    if path:
        return ImageFont.truetype(str(path), size)
    return ImageFont.load_default(size)
