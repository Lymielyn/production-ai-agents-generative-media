from enum import StrEnum
import statistics

from pydantic import BaseModel, Field, computed_field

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

class Step(StrEnum):
    """The pipeline's steps, in the order run() does them."""

    TEXT = "text"
    ILLUSTRATION = "illustration"
    CARD = "card"

class StepMetrics(BaseModel):
    """Timings for one pipeline step across the batch."""

    load_s: float | None = None
    latency_s: dict[str, float] = Field(default_factory=dict)

    @computed_field
    @property
    def median_s(self) -> float | None:
        return round(statistics.median(self.latency_s.values()), 3) if self.latency_s else None

    @computed_field
    @property
    def total_s(self) -> float:
        return round((self.load_s or 0.0) + sum(self.latency_s.values()), 3)

class Billing(StrEnum):
    """How the Job is billed. The worker cannot see this; the Job command passes it."""

    REGULAR = "regular"
    PREEMPTIBLE = "preemptible"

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