from pydantic import BaseModel, ConfigDict

from diffusers import SanaPipeline

class ImageSpec(BaseModel):
    model_config = ConfigDict(frozen=True)

    model: str
    model_revision: str | None = None
    variant: str = "fp16"
    width: int = 512
    height: int = 512
    num_inference_steps: int = 20
    guidance_scale: float = 4.5
    negative_prompt: str = ""
    seed: int = 7
    gpu: str = "L40S"

    @property
    def size(self) -> str:
        return f"{self.width}x{self.height}"

    @property
    def params(self) -> dict[str, int | float | str]:
        return {
            "width": self.width,
            "height": self.height,
            "num_inference_steps": self.num_inference_steps,
            "guidance_scale": self.guidance_scale,
            "negative_prompt": self.negative_prompt,
        }

    def with_overrides(self, **overrides: object) -> ImageSpec:
        return self.model_copy(update=overrides)

SANA = ImageSpec(
    model="Efficient-Large-Model/Sana_1600M_1024px_diffusers",
    model_revision="ac0da2ff55fbe434795be0dce883042e4d49e2fc",
)

def load_pipeline(spec: ImageSpec = SANA) -> SanaPipeline:
    """Load Sana onto the GPU. Used by image.py (lesson 02) and batch_inference.py (lesson 04)."""
    import torch  # GPU-only packages: imported where they're needed

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; select a GPU runtime with CUDA-enabled PyTorch")
    pipe = SanaPipeline.from_pretrained(
        spec.model,
        revision=spec.model_revision,
        variant=spec.variant,
        torch_dtype=torch.float16,
    ).to("cuda")
    # Sana recipe: fp16 transformer, bf16 text encoder and VAE to prevent black images.
    pipe.text_encoder.to(torch.bfloat16)
    pipe.vae.to(torch.bfloat16)
    pipe.set_progress_bar_config(disable=True)
    return pipe