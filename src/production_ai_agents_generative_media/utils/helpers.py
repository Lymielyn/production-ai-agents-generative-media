import time
from pathlib import Path
import csv
import json
import gc

from rich.console import Console
from PIL import Image, ImageDraw, ImageFont, ImageOps

from production_ai_agents_generative_media.schemas.model import (
    StorybookPage,
    PageText,
)

ASSETS = Path(__file__).resolve().parent.parent / "assets"  # data and media of this module
PAGES_CSV = ASSETS / "pages.csv"
PAGE_SIZE = (1024, 1124)
SLOT = (40, 40, 944, 544)
FONTS = ASSETS / "fonts"

# Job logs aren't a terminal: soft_wrap keeps each log line on one line.
console = Console(soft_wrap=True, markup=False)

def log(message: str) -> None:
    """Print one timestamped line; in a Job it shows up in `nebius ai job logs`."""
    console.print(f"{time.strftime('%H:%M:%S')} {message}")

def load_pages(n: int, path: Path = PAGES_CSV) -> list[StorybookPage]:
    """The first n page from the CSV."""
    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return [StorybookPage.model_validate(row) for row in rows[:n]]

def read_card(folder: Path) -> PageText:
    """The page text that step 1 saved in a page's folder."""
    raw_text = (folder / "page.json").read_text(encoding="utf-8")
    data = json.loads(raw_text)

    if "page" not in data and "page_number" in data:
        storybook_page = StorybookPage.model_validate(data)
        return PageText(
            page=storybook_page,
            page_text=storybook_page.page_text.strip(),
            image_prompt=storybook_page.prompt.strip(),
        )

    return PageText.model_validate(data)

def free_gpu() -> None:
    """Release the memory of a model you've deleted, before the next model loads."""
    import torch  # GPU-only package: imported where it's needed

    gc.collect()
    torch.cuda.empty_cache()


def gpu_name() -> str | None:
    """The CUDA device name when a GPU is present, otherwise None."""
    try:
        import torch

        return torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except ImportError:
        return None

def render_page(illustration: Image.Image, page: PageText) -> Image.Image:
    """A 1024x1224 card-like: the illustration on top, then the page's number and the page text."""
    x, y, width, height = SLOT
    image = Image.new("RGB", PAGE_SIZE, "#fffaf2")
    image.paste(ImageOps.fit(illustration.convert("RGB"), (width, height)), (x, y))
    draw = ImageDraw.Draw(image)
    body = ImageFont.truetype(str(FONTS / "Inter-Regular.ttf"), 38)

    lines, line = [], ""  # wrap the wish to 880 px
    for word in page.page_text.split():
        if draw.textlength(f"{line} {word}", font=body) > 880:
            lines.append(line)
            line = word
        else:
            line = f"{line} {word}".strip()
    lines.append(line)
    draw.multiline_text(
        (512, 764), "\n".join(lines), font=body, fill="#2c3e50",
        anchor="ma", align="center", spacing=14,
    )
    return image

def render_card(illustration: Image.Image, page: PageText) -> Image.Image:
    """A 1024x1224 card: the illustration on top, then the kid's name and the wish."""
    x, y, width, height = SLOT
    image = Image.new("RGB", PAGE_SIZE, "#fffaf2")
    image.paste(ImageOps.fit(illustration.convert("RGB"), (width, height)), (x, y))
    draw = ImageDraw.Draw(image)
    body = ImageFont.truetype(str(FONTS / "Inter-Regular.ttf"), 38)

    lines, line = [], ""  # wrap the wish to 880 px
    for word in page.page_text.split():
        if draw.textlength(f"{line} {word}", font=body) > 880:
            lines.append(line)
            line = word
        else:
            line = f"{line} {word}".strip()
    lines.append(line)
    draw.multiline_text(
        (512, 764), "\n".join(lines), font=body, fill="#2c3e50",
        anchor="ma", align="center", spacing=14,
    )
    return image