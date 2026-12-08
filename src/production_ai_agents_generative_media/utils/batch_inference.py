from pathlib import Path
from datetime import datetime, timezone
import time
from contextlib import contextmanager
from collections.abc import Sequence, Callable, Iterator
from typing import Any, TYPE_CHECKING
from PIL import Image

from production_ai_agents_generative_media.schemas.model import (
    StorybookPage,
    PageText,
    Step,
    RunMetrics,
    StepMetrics,
    Billing
)
from production_ai_agents_generative_media.schemas.sana_model import SANA, load_pipeline
from utils.helpers import (
    log, 
    load_pages, 
    read_card, 
    free_gpu, 
    gpu_name, 
    PAGES_CSV,
    render_card
)

if TYPE_CHECKING:
    from diffusers import SanaPipeline

# --- 1. text: gifts, wish, mood and the spoken greeting ----------------

def write_text(page: StorybookPage) -> PageText:
    """Copy the page text, illustration prompt from the page's row into page.json."""
    return PageText(
        page=page,
        page_text=page.page_text.strip(),
        image_prompt=page.prompt.strip(),
    )

# --- 2. illustration: Sana ---------------------------------------------

def load_image_model() -> SanaPipeline:
    """Sana on the GPU, pinned to one Hub commit (models.SANA)."""
    return load_pipeline(SANA)

def draw_illustration(pipe: SanaPipeline, prompt: str) -> Image.Image:
    """One illustration with the lesson's Sana settings and seed."""
    import torch  # GPU-only package: imported where it's needed

    generator = torch.Generator(device="cuda").manual_seed(SANA.seed)
    return pipe(prompt=prompt, **SANA.params, generator=generator).images[0]


# --- the batch run ------------------------------------------------------

@contextmanager
def progress(step: Step, i: int, total: int, kid_id: str, stats: StepMetrics) -> Iterator[None]:
    """Record the step's latency for this kid and log one line for `nebius ai job logs`."""
    start = time.perf_counter()
    yield
    elapsed = time.perf_counter() - start
    stats.latency_s[kid_id] = round(elapsed, 3)
    log(f"{step} {i}/{total} {kid_id} {elapsed:.1f} s")


def load_model(step: Step, loader: Callable[[], Any], stats: StepMetrics) -> Any:
    """Load a step's model once, record load_s, and log how long it took."""
    start = time.perf_counter()
    model = loader()
    elapsed = time.perf_counter() - start
    stats.load_s = round(elapsed, 3)
    log(f"{step} model loaded in {elapsed:.1f} s")
    return model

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
                page = write_text(page)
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
