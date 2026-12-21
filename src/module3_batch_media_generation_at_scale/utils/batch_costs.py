"""Lesson 3.3. Time the Spot Jobs, review their pictures, and price each PASS."""

from __future__ import annotations

import hashlib
import io
import json
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, NotRequired, TypedDict

from PIL import Image
from pydantic import BaseModel
from pydantic_ai import Agent

from utils.batch_jobs import (
    IMAGE_SIZE,
    PNG_END,
    Order,
    SpotBatch,
    cli,
    read_object,
    wait_for_jobs,
)
from utils.module2 import (
    INSTRUCTIONS,
    TRACES,
    VISION_MODEL,
    LLMPrice,
    check_judge_account,
    live_judge,
    review_once,
)
from utils.stop_resume import job_info, save_json

if TYPE_CHECKING:
    from IPython.display import Markdown


type PictureVerdict = Literal["PASS", "RETRY", "WEAK", "UNPARSEABLE", "MISSING", "INVALID"]
type AnimalOrder = Order | dict[str, Any]


class PictureReview(BaseModel):
    """An animal order's draft, validation result and judge usage for one Job attempt."""

    id: str
    name: str
    job_id: str
    key: str
    verdict: PictureVerdict = "MISSING"
    tokens_in: int = 0
    tokens_out: int = 0
    image_sha256: str | None = None
    reasons: list[str] | None = None
    fix: str | None = None


class JobTiming(TypedDict):
    """The Job's timestamps as recorded in its timing receipt."""

    id: str
    state: str
    created: str
    finished: str | None
    observed: str
    failed_at_startup: NotRequired[bool]


class ScoredJob(JobTiming):
    """One Job attempt, including interrupted attempts and their surviving pictures."""

    elapsed_s: float
    startup_and_load_s: float | None
    drawing_s: float | None
    pictures: list[dict[str, Any]]


class SetupSummary(BaseModel):
    """Time, review results and estimated spend for a single grouping of the zoo orders."""

    jobs: int
    requested: int
    reviewed: int
    accepted: int
    verdicts: dict[PictureVerdict, int]
    pass_rate: float | None
    gpu_hours: float
    wall_min: float
    tokens_in: int
    tokens_out: int
    startup_and_load_min: float | None
    drawing_min: float | None
    gpu_usd: float
    judge_usd: float
    total_usd: float
    usd_per_accepted: float | None


def _animal_id(animal: AnimalOrder) -> str:
    return str(animal.get("order_id") or animal["id"])


def _animal_name(animal: AnimalOrder) -> str:
    return str(animal.get("animal_name") or animal["name"])


def _animal_wish(animal: AnimalOrder) -> str:
    return str(animal.get("favourite_thing") or animal.get("wishlist") or _animal_name(animal))


def _animal_scene(animal: AnimalOrder) -> str:
    species = animal.get("species")
    wish = _animal_wish(animal)
    fallback = f"{species} enjoying {wish}" if species else wish
    return str(animal.get("illustration_concept") or animal.get("prompt") or fallback)


def split_animals(animals: list[AnimalOrder], size: int) -> list[list[AnimalOrder]]:
    """Split the ordered list of zoo animals into shards of at most size records."""
    return [animals[start : start + size] for start in range(0, len(animals), size)]


# Backwards-compatible alias for any external callers still importing split_kids.
split_kids = split_animals


def picture_brief(animal: AnimalOrder) -> str:
    name = _animal_name(animal)
    species = animal.get("species")
    wish = _animal_wish(animal)
    scene = _animal_scene(animal)
    subject = f"{name} ({species})" if species else name
    style_line = f"\nStyle guide: {animal['style_guide']}" if animal.get("style_guide") else ""
    return (
        f"Zoo illustration for {subject}. Scene: {scene}{style_line}\n"
        f"Must show: {wish}\n"
        "Must not show: lettering, watermarks, signatures, logos or brand names."
    )


def write_json(path: Path, data: object) -> None:
    """Replace a local JSON file only after the new contents have been written."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2) + "\n")
    temporary.replace(path)


def run_jobs(
    batch: SpotBatch, groups: list[list[AnimalOrder]], label: str, parallel: int
) -> dict[str, JobTiming]:
    """Submit each animal group once. Use the same concurrency limit for every group size."""
    if parallel < 1:
        raise ValueError("Use at least one parallel Job.")
    jobs = {}
    for start in range(0, len(groups), parallel):
        wave = {}
        for index, animals in enumerate(groups[start : start + parallel], start=start + 1):
            name = f"{label}-{index:02d}"
            wave[name] = batch.submit(name, animals)
        states = wait_for_jobs(wave)
        for name, job_id in wave.items():
            job = job_info(job_id)
            receipt = batch.folder / f"{name}-timing.json"
            # Some interrupted Jobs have no finish timestamp. Record the first observed
            # terminal state; it bounds this Job's elapsed time on the high side.
            if not receipt.exists():
                write_json(
                    receipt,
                    {
                        "id": job_id,
                        "state": states[name],
                        "created": job["metadata"]["created_at"],
                        "finished": job["status"].get("finished_at"),
                        "observed": datetime.now(UTC).isoformat(),
                    },
                )
            jobs[name] = json.loads(receipt.read_text())
    return jobs


def retry_one_missing(
    batch: SpotBatch,
    groups: list[list[AnimalOrder]],
    jobs: dict[str, JobTiming],
    label: str,
) -> tuple[list[list[AnimalOrder]], dict[str, JobTiming]]:
    """Retry at most one missing picture in the one-animal setup; larger shards get no retry."""
    for index, animals in enumerate(groups, 1):
        name = f"{label}-{index:02d}"
        if jobs[name]["state"] == "COMPLETED":
            continue
        animal = animals[0]
        animal_id = _animal_id(animal)
        animal_name = _animal_name(animal)
        try:
            batch.image(name, animal_id).close()
        except (OSError, ValueError):
            print(f"Retrying {animal_name}, whose Job stopped before saving a usable picture.")
            return [animals], run_jobs(batch, [animals], f"{label}-retry", parallel=1)
    return [], {}


def validate_png(data: bytes) -> None:
    """Decode all pixels and verify the worker's expected PNG dimensions and end marker."""
    with Image.open(io.BytesIO(data)) as image:
        if image.format != "PNG" or image.size != IMAGE_SIZE or not data.endswith(PNG_END):
            width, height = IMAGE_SIZE
            raise ValueError(f"expected a {width} × {height} PNG from the Module 1 worker")
        image.load()


async def review_picture(
    batch: SpotBatch,
    name: str,
    job_id: str,
    animal: AnimalOrder,
    judge: Agent,
    *,
    brief: str | None = None,
) -> dict[str, Any]:
    """Review a saved PNG against the supplied brief, or the zoo brief."""
    if brief is not None and not brief.strip():
        raise ValueError("Give the judge a non-empty brief.")
    animal_id = _animal_id(animal)
    animal_name = _animal_name(animal)
    key = f"{batch.prefix}/{name}/cards/{animal_id}/illustration.png"
    review = PictureReview(id=animal_id, name=animal_name, job_id=job_id, key=key)
    data = read_object(batch.s3, batch.bucket, key)
    if data is None:
        return review.model_dump(exclude_none=True)
    try:
        validate_png(data)
    except (OSError, ValueError) as error:
        review.verdict, review.reasons = "INVALID", [str(error)]
        return review.model_dump(exclude_none=True)

    review.image_sha256 = hashlib.sha256(data).hexdigest()
    if brief is None:
        brief = picture_brief(animal)
    identity = hashlib.sha256(
        data + brief.encode() + VISION_MODEL.encode() + INSTRUCTIONS.encode()
    ).hexdigest()
    folder = batch.folder / "reviews" / name / animal_id
    result_file = folder / f"{identity}.json"
    if result_file.exists():
        return {**review.model_dump(exclude_none=True), **json.loads(result_file.read_text())}

    folder.mkdir(parents=True, exist_ok=True)
    png = folder / "illustration.png"
    png.write_bytes(data)
    trace = TRACES / job_id / animal_id / f"{identity}.jsonl"
    verdict = await review_once(judge, brief, data, trace)
    result = {**review.model_dump(exclude_none=True), **verdict}
    write_json(result_file, result)
    return result


def terminal_timing(timing: JobTiming) -> JobTiming:
    """A failed create operation can timestamp a Spot loss before the worker starts."""
    if timing["finished"] or timing["state"] != "FAILED":
        return timing
    operations = json.loads(
        cli("ai", "job", "operation", "list", "--resource-id", timing["id"], "--format", "json")
    )
    for op in operations.get("operations", []):
        error = op.get("status") or {}
        if (
            op.get("description", "").lower() == "create job"
            and op.get("finished_at")
            and "startup was interrupted" in error.get("message", "").lower()
        ):
            return {**timing, "finished": op["finished_at"], "failed_at_startup": True}
    return timing


async def score_setup(
    batch: SpotBatch,
    groups: list[list[AnimalOrder]],
    label: str,
    jobs: dict[str, JobTiming],
    judge: Agent,
) -> list[ScoredJob]:
    """Keep incomplete Jobs in the spend and judge every usable PNG they produced."""
    runs = []
    for index, animals in enumerate(groups, start=1):
        name = f"{label}-{index:02d}"
        timing = terminal_timing(jobs[name])
        end = datetime.fromisoformat(timing["finished"] or timing["observed"])
        created = datetime.fromisoformat(timing["created"])
        seconds = (end - created).total_seconds()
        raw = read_object(batch.s3, batch.bucket, f"{batch.prefix}/{name}/metrics_batch.json")
        startup = draw = None
        if raw is not None:
            metrics = json.loads(raw)
            images = metrics["steps"]["illustration"]
            startup = (datetime.fromisoformat(metrics["started_at"]) - created).total_seconds()
            startup += images["load_s"]
            draw = sum(images["latency_s"].values())
        elif timing.get("failed_at_startup"):
            startup, draw = seconds, 0.0
        records = []
        for animal in animals:
            records.append(await review_picture(batch, name, timing["id"], animal, judge))
        runs.append(
            {
                **timing,
                "elapsed_s": seconds,
                "startup_and_load_s": startup,
                "drawing_s": draw,
                "pictures": records,
            }
        )
    return runs


def summarize(runs: list[ScoredJob], spot_rate: float, token_price: LLMPrice) -> SetupSummary:
    """Price every attempt in a setup and divide the total cost by its accepted pictures."""
    pictures = [picture for run in runs for picture in run["pictures"]]
    verdicts = Counter(p["verdict"] for p in pictures)
    accepted = verdicts["PASS"]
    reviewed = sum(p["verdict"] not in {"MISSING", "INVALID"} for p in pictures)
    tokens_in = sum(p["tokens_in"] for p in pictures)
    tokens_out = sum(p["tokens_out"] for p in pictures)
    elapsed = sum(run["elapsed_s"] for run in runs)
    first_submit = min(datetime.fromisoformat(run["created"]) for run in runs)
    last_finish = max(datetime.fromisoformat(run["finished"] or run["observed"]) for run in runs)
    gpu_cost = elapsed * spot_rate / 3600
    judge_cost = token_price.cost(tokens_in, tokens_out)
    total = gpu_cost + judge_cost

    def minutes(field: Literal["startup_and_load_s", "drawing_s"]) -> float | None:
        """Total measured minutes, or None if a Job stopped before writing its metrics."""
        if any(run[field] is None for run in runs):
            return None
        return sum(run[field] for run in runs) / 60

    return SetupSummary(
        jobs=len(runs),
        requested=len({p["id"] for p in pictures}),
        reviewed=reviewed,
        accepted=accepted,
        verdicts=dict(verdicts),
        pass_rate=accepted / reviewed if reviewed else None,
        gpu_hours=elapsed / 3600,
        wall_min=(last_finish - first_submit).total_seconds() / 60,
        tokens_in=tokens_in,
        tokens_out=tokens_out,
        startup_and_load_min=minutes("startup_and_load_s"),
        drawing_min=minutes("drawing_s"),
        gpu_usd=gpu_cost,
        judge_usd=judge_cost,
        total_usd=total,
        usd_per_accepted=total / accepted if accepted else None,
    )


def save_comparison(
    batch: SpotBatch,
    runs: dict[str, list[ScoredJob]],
    spot_rate: float,
    price: LLMPrice,
) -> dict[str, Any]:
    """Save the per-Job evidence and per-setup totals under the run's summary.json."""
    report = {
        "run_id": batch.run_id,
        "judge_model": VISION_MODEL,
        "price_catalog": "https://tokenfactory.nebius.com/api/public/models_info",
        "rubric": "Lesson 2.4 must-show / must-not-show checklist",
        "spot_usd_per_hour": spot_rate,
        "judge_usd_per_million": price.model_dump(),
        "runs": runs,
        "summary": {
            label: summarize(setup, spot_rate, price).model_dump() for label, setup in runs.items()
        },
    }
    save_json(batch, "summary.json", report)
    return report


def show_examples(
    animals: list[AnimalOrder],
    batch: SpotBatch | None = None,
    *,
    folder: Path | None = None,
) -> None:
    """Show examples from the first five-animal Job."""
    import matplotlib.pyplot as plt

    _, axes = plt.subplots(1, len(animals), figsize=(6, 3), layout="constrained", squeeze=False)
    assets = Path(__file__).resolve().parent.parent / "assets" / "batch-costs"
    for ax, animal in zip(axes[0], animals, strict=True):
        animal_id = _animal_id(animal)
        ax.set_title(f"{_animal_name(animal)} wants {_animal_wish(animal)}", fontsize=11)
        ax.axis("off")
        try:
            if batch:
                picture = batch.image("five-01", animal_id)
            elif folder is None or folder.resolve() == assets:
                picture = Image.open(assets / f"{animal_id}.jpg")
            else:
                picture = Image.open(
                    folder / "reviews" / "five-01" / animal_id / "illustration.png"
                )
        except (OSError, ValueError):
            ax.text(0.5, 0.5, "Picture unavailable", ha="center")
        else:
            with picture:
                ax.imshow(picture)
    plt.show()


async def record_comparison(
    batch: SpotBatch,
    groups: dict[str, list[list[AnimalOrder]]],
    *,
    spot_rate: float,
    price: LLMPrice,
    parallel: int,
) -> dict[str, Any]:
    """Run the three grouping strategies, judge their outputs and save a comparable report."""
    batch.check_summary("3.3")
    await check_judge_account()
    judge = live_judge()
    jobs = {}
    retry_groups: list[list[AnimalOrder]] = []
    retry_jobs: dict[str, JobTiming] = {}
    for label in ("five", "one", "all"):
        jobs[label] = run_jobs(batch, groups[label], label, parallel=parallel)
        if label == "one":
            retry_groups, retry_jobs = retry_one_missing(batch, groups[label], jobs[label], label)

    runs = {}
    for label in jobs:
        runs[label] = await score_setup(batch, groups[label], label, jobs[label], judge)
    runs["one"].extend(await score_setup(batch, retry_groups, "one-retry", retry_jobs, judge))
    return save_comparison(batch, runs, spot_rate, price)


def deadline_table(report: dict[str, Any], deadline_minutes: float) -> Markdown:
    """Compare generation time to the handoff deadline for distinct, verified drafts."""
    from IPython.display import Markdown

    lines = [
        f"| Animals per Job | Jobs used | Drafts ready | Generation time | Within {deadline_minutes} min? |",
        "|---:|---:|---:|---:|---|",
    ]
    for size, label in ((1, "one"), (5, "five"), (25, "all")):
        row = report["summary"][label]
        ready = len(
            {
                picture["id"]
                for job in report["runs"][label]
                for picture in job["pictures"]
                if picture.get("image_sha256")
            }
        )
        requested = row["requested"]
        on_time = ready == requested and row["wall_min"] <= deadline_minutes
        lines.append(
            f"| {size} | {row['jobs']} | {ready}/{requested} | "
            f"{row['wall_min']:.1f} min | {'Yes' if on_time else 'No'} |"
        )
    return Markdown("\n".join(lines))


def comparison_table(report: dict[str, Any]) -> Markdown:
    """Render the timings, verdicts and price per accepted picture side by side."""
    from IPython.display import Markdown

    fields = [
        ("Spot Jobs", "jobs", "d"),
        ("Pictures reviewed", "reviewed", "d"),
        ("Accepted pictures", "accepted", "d"),
        ("Judge pass rate", "pass_rate", ".0%"),
        ("Minutes until the last Job finished", "wall_min", ".1f"),
        ("Startup + model load, minutes", "startup_and_load_min", ".1f"),
        ("Drawing, minutes", "drawing_min", ".1f"),
        ("Estimated GPU cost, USD", "gpu_usd", ".4f"),
        ("Judge cost at list price, USD", "judge_usd", ".4f"),
        ("Total, USD", "total_usd", ".4f"),
        ("**USD per accepted picture**", "usd_per_accepted", ".4f"),
    ]
    lines = ["| | 1 animal / Job | 5 animals / Job | 25 animals / Job |", "|---|---:|---:|---:|"]
    for title, key, spec in fields:
        row = [title]
        for label in ("one", "five", "all"):
            value = report["summary"][label][key]
            row.append(format(value, spec) if value is not None else "—")
        lines.append("| " + " | ".join(row) + " |")
    return Markdown("\n".join(lines))