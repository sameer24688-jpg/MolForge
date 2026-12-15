"""Build the bundled transparent MolForge logo assets from the source artwork.

The source PNG already carries an alpha channel, but it has a faint haze of
almost-transparent pixels, no fully opaque pixels, and wide empty margins. This
script cleans the alpha channel and writes three trimmed, downsized PNGs:

* ``molforge_logo.png``   - the full stacked logo (mark, wordmark, tagline)
* ``molforge_lockup.png`` - mark and wordmark side by side; the sidebar logo
* ``molforge_mark.png``   - the mark alone on a square; the browser-tab icon
* ``molforge_watermark.png`` - large, very faint artwork for the page background
* ``molforge.ico``        - multi-resolution Windows icon for the exe and the
  portable launcher shortcut

The lockup and the mark are cut out of the stacked artwork by its empty rows:
the last band of rows is the tagline, the one above it the wordmark, and
everything above that the mark.

Usage::

    python scripts/make_logo_asset.py --source path/to/logo.png
"""

from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "src" / "rdkitai" / "assets"
SOURCE = OUT_DIR / "molforge_logo.png"
TARGET = OUT_DIR / "molforge_logo.png"

HAZE_BELOW = 12      # alpha under this is background noise -> fully transparent
SOLID_FROM = 245     # alpha from this up is solid artwork -> fully opaque
PADDING = 8          # transparent margin kept around the trimmed artwork (px)
HEIGHT = 384         # full logo height
LOCKUP_HEIGHT = 176  # the sidebar shows the lockup at 44 CSS px (4x)
WORDMARK_RATIO = 0.56  # wordmark height as a share of the lockup height
GAP_RATIO = 0.16       # space between mark and wordmark, same basis
MARK_SIZE = 256      # square icon edge
WATERMARK_HEIGHT = 720
WATERMARK_OPACITY = 0.075
ICON_SIZES = [(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)]


def _clean_alpha(value: int) -> int:
    if value < HAZE_BELOW:
        return 0
    if value >= SOLID_FROM:
        return 255
    return value


def _load(source: Path) -> Image.Image:
    image = Image.open(source).convert("RGBA")
    image.putalpha(image.getchannel("A").point(_clean_alpha))
    return image


def _trim(image: Image.Image, padding: int = 0) -> Image.Image:
    box = image.getchannel("A").getbbox()
    if box is None:
        raise ValueError("the artwork has no visible pixels")
    left, top, right, bottom = box
    return image.crop((
        max(0, left - padding), max(0, top - padding),
        min(image.width, right + padding), min(image.height, bottom + padding),
    ))


def _fit_height(image: Image.Image, height: int) -> Image.Image:
    # Resize in premultiplied alpha so transparent pixels do not bleed a dark
    # fringe into the edges of the artwork.
    width = max(1, round(image.width * height / image.height))
    return image.convert("RGBa").resize((width, height), Image.LANCZOS).convert("RGBA")


def _row_bands(image: Image.Image) -> list[tuple[int, int]]:
    """Runs of consecutive rows that contain artwork, as ``(top, bottom)``."""
    alpha = image.getchannel("A")
    bands: list[tuple[int, int]] = []
    start: int | None = None
    for y in range(alpha.height):
        filled = alpha.crop((0, y, alpha.width, y + 1)).getbbox() is not None
        if filled and start is None:
            start = y
        elif not filled and start is not None:
            bands.append((start, y))
            start = None
    if start is not None:
        bands.append((start, alpha.height))
    return bands


def _split(image: Image.Image) -> tuple[Image.Image, Image.Image]:
    """Cut the stacked artwork into ``(mark, wordmark)``."""
    bands = _row_bands(image)
    if len(bands) < 3:
        raise ValueError(
            f"expected mark, wordmark and tagline rows, found {len(bands)} band(s)"
        )
    mark_top, mark_bottom = bands[0][0], bands[-3][1]
    word_top, word_bottom = bands[-2]
    mark = _trim(image.crop((0, mark_top, image.width, mark_bottom)))
    wordmark = _trim(image.crop((0, word_top, image.width, word_bottom)))
    return mark, wordmark


def build_full(image: Image.Image, target: Path, height: int = HEIGHT) -> Path:
    _fit_height(_trim(image, PADDING), height).save(target, format="PNG", optimize=True)
    return target


def build_lockup(image: Image.Image, target: Path, height: int = LOCKUP_HEIGHT) -> Path:
    mark, wordmark = _split(image)
    mark = _fit_height(mark, height)
    wordmark = _fit_height(wordmark, round(height * WORDMARK_RATIO))
    gap = round(height * GAP_RATIO)
    canvas = Image.new("RGBA", (mark.width + gap + wordmark.width, height), (0, 0, 0, 0))
    canvas.paste(mark, (0, 0))
    canvas.paste(wordmark, (mark.width + gap, (height - wordmark.height) // 2))
    canvas.save(target, format="PNG", optimize=True)
    return target


def build_mark(image: Image.Image, target: Path, size: int = MARK_SIZE) -> Path:
    mark, _wordmark = _split(image)
    edge = max(mark.size) + 2 * PADDING
    canvas = Image.new("RGBA", (edge, edge), (0, 0, 0, 0))
    canvas.paste(mark, ((edge - mark.width) // 2, (edge - mark.height) // 2))
    _fit_height(canvas, size).save(target, format="PNG", optimize=True)
    return target


def build_watermark(image: Image.Image, target: Path) -> Path:
    """Write a large RGBA logo whose transparency is baked into the pixels."""
    watermark = _fit_height(_trim(image, PADDING), WATERMARK_HEIGHT)
    watermark.putalpha(
        watermark.getchannel("A").point(lambda alpha: round(alpha * WATERMARK_OPACITY))
    )
    watermark.save(target, format="PNG", optimize=True)
    return target


def build_icon(image: Image.Image, target: Path, size: int = MARK_SIZE) -> Path:
    """Write a multi-resolution Windows .ico from the mark.

    Used as the executable icon (PyInstaller ``EXE(icon=...)``) and as the icon
    of the portable launcher shortcut, since a ``.bat`` cannot carry its own.
    """
    mark, _wordmark = _split(image)
    edge = max(mark.size) + 2 * PADDING
    canvas = Image.new("RGBA", (edge, edge), (0, 0, 0, 0))
    canvas.paste(mark, ((edge - mark.width) // 2, (edge - mark.height) // 2))
    _fit_height(canvas, size).save(target, format="ICO", sizes=ICON_SIZES)
    return target


def build(source: Path = SOURCE, target: Path = TARGET, height: int = HEIGHT) -> Path:
    """Write only the full stacked logo (kept for existing callers)."""
    target.parent.mkdir(parents=True, exist_ok=True)
    return build_full(_load(source), target, height)


def build_all(source: Path = SOURCE, out_dir: Path = OUT_DIR) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    image = _load(source)
    return [
        build_full(image, out_dir / "molforge_logo.png"),
        build_lockup(image, out_dir / "molforge_lockup.png"),
        build_mark(image, out_dir / "molforge_mark.png"),
        build_watermark(image, out_dir / "molforge_watermark.png"),
        build_icon(image, out_dir / "molforge.ico"),
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = parser.parse_args()
    for out in build_all(args.source, args.out_dir):
        with Image.open(out) as written:
            print(f"wrote {out} {written.size} {written.mode} {out.stat().st_size} bytes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
