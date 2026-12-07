from pathlib import Path
import csv
from enum import StrEnum
from datetime import datetime, timezone
import time
import json

from pydantic import BaseModel, Field
from PIL import Image, ImageDraw, ImageFont, ImageOps
from collections.abc import Sequence

from batch_inference import StepMetrics, Billing, log, progress, load_model, load_image_model, draw_illustration, free_gpu, gpu_name

ASSETS = Path(__file__).resolve().parent.parent / "assets"  # data and media of this module
PAGES_CSV = ASSETS / "pages.csv"
PAGE_SIZE = (1024, 1124)
SLOT = (40, 40, 944, 544)
FONTS = ASSETS / "fonts"

class Step(StrEnum):
    """The pipeline's steps, in the order run() does them."""

    TEXT = "text"
    ILLUSTRATION = "illustration"
    CARD = "card"

class StorybookPage(BaseModel):
    """One row of pages.csv. The page number, page text and illustration prompt are already written."""

    page_number: str
    page_text: str
    prompt: str = Field(min_length=1)

class PageText(BaseModel):
    """Everything the later steps need for one page; saved as pages/<page_number>/page.json."""

    page: StorybookPage
    page_text: str
    image_prompt: str

class RunMetrics(BaseModel):
    """Whole-run timings written to <out>/metrics_batch.json.

    gpu is the CUDA device name. region, platform, preset and billing are the Job's
    choices, passed in on the command line: a Job does not return them to the container,
    and it does not return the hourly price.
    """

    n: int
    pages_csv: str
    gpu: str | None = None
    region: str | None = None
    platform: str | None = None
    preset: str | None = None
    billing: Billing | None = None
    started_at: str
    finished_at: str
    runtime_s: float
    steps: dict[Step, StepMetrics]

def load_pages(n: int, path: Path = PAGES_CSV) -> list[StorybookPage]:
    """The first n page from the CSV."""
    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return [StorybookPage.model_validate(row) for row in rows[:n]]


def write_text(page: StorybookPage) -> PageText:
    """Copy the page text, illustration prompt from the page's row into page.json."""
    return PageText(
        page=page,
        page_text=page.page_text.strip(),
        image_prompt=page.prompt.strip(),
    )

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


def render_page(illustration: Image.Image, page: PageText) -> Image.Image:
    """A 1024x1224 card-like: the illustration on top, then the page's number and the page text."""
    x, y, width, height = SLOT
    image = Image.new("RGB", PAGE_SIZE, "#fffaf2")
    image.paste(ImageOps.fit(illustration.convert("RGB"), (width, height)), (x, y))
    draw = ImageDraw.Draw(image)
    title = ImageFont.truetype(str(FONTS / "Inter-Bold.ttf"), 64)
    body = ImageFont.truetype(str(FONTS / "Inter-Regular.ttf"), 38)
    # headline = f"{page.page_text}!"
    # draw.text((512, 674), headline, font=title, fill="#b30000", anchor="mm")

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
    title = ImageFont.truetype(str(FONTS / "Inter-Bold.ttf"), 64)
    body = ImageFont.truetype(str(FONTS / "Inter-Regular.ttf"), 38)
    # headline = f"Merry Christmas, {card.kid.name}!"
    # draw.text((512, 674), headline, font=title, fill="#b30000", anchor="mm")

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

def run(
    n: int = 10,
    out: Path = Path("runs/punch-kun"),
    steps: Sequence[Step] = tuple(Step),
    pages_csv: Path = PAGES_CSV,
    region: str | None = None,
    platform: str | None = None,
    preset: str | None = None,
    billing: Billing | None = None,
) -> Path:
    """Make cards for the first n pages in pages_csv, one step at a time.

    Writes <out>/metrics_batch.json and returns the folder that holds cards/<page_number>/.
    """
    started_at = datetime.now(timezone.utc).isoformat()
    run_start = time.perf_counter()
    out = Path(out)
    pages = load_pages(n, pages_csv)
    cards = out / "cards"
    folders = [cards / page.page_number for page in pages]
    for folder in folders:
        folder.mkdir(parents=True, exist_ok=True)
    steps_metrics: dict[Step, StepMetrics] = {Step(s): StepMetrics() for s in steps}
    log(f"{len(pages)} pages from {pages_csv}, steps: {', '.join(steps)}, out: {cards}")

    if Step.TEXT in steps:
        stats = steps_metrics[Step.TEXT]
        for i, (page, folder) in enumerate(zip(pages, folders), 1):
            with progress(Step.TEXT, i, len(pages), page.page_number, stats):
                card = write_text(page)
                (folder / "page.json").write_text(page.model_dump_json(indent=2))

    if Step.ILLUSTRATION in steps:
        stats = steps_metrics[Step.ILLUSTRATION]
        pipe = load_model(Step.ILLUSTRATION, load_image_model, stats)
        for i, folder in enumerate(folders, 1):
            with progress(Step.ILLUSTRATION, i, len(folders), folder.name, stats):
                illustration = draw_illustration(pipe, read_card(folder).image_prompt)
                illustration.save(folder / "illustration.png")
        del pipe
        free_gpu()

    if Step.CARD in steps:
        stats = steps_metrics[Step.CARD]
        for i, folder in enumerate(folders, 1):
            with progress(Step.CARD, i, len(folders), folder.name, stats):
                with Image.open(folder / "illustration.png") as illustration:
                    render_card(illustration, read_card(folder)).save(folder / "page.png")

    metrics = RunMetrics(
        n=len(pages),
        pages_csv=str(pages_csv),
        gpu=gpu_name(),
        region=region,
        platform=platform,
        preset=preset,
        billing=billing,
        started_at=started_at,
        finished_at=datetime.now(timezone.utc).isoformat(),
        runtime_s=round(time.perf_counter() - run_start, 3),
        steps=steps_metrics,
    )
    metrics_path = out / "metrics_batch.json"
    metrics_path.write_text(metrics.model_dump_json(indent=2) + "\n")
    log(f"finished: {cards} (metrics: {metrics_path})")
    return cards
