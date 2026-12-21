
FROM pytorch/pytorch:2.13.0-cuda13.0-cudnn9-runtime

ENV PYTHONUNBUFFERED=1 \
    HF_HOME=/cache/huggingface \
    UV_PROJECT_ENVIRONMENT=/app/.venv \
    UV_NO_DEV=1 \
    PATH="/app/.venv/bin:$PATH"

WORKDIR /app

# System dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    espeak-ng \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*

# Install uv
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

# Copy dependency definitions
COPY pyproject.toml uv.lock ./

# Install locked dependencies
RUN uv sync --frozen --no-dev

# Directories
RUN mkdir -p /cache /data /inputs

# Copy worker script
COPY src/module3_batch_media_generation_at_scale/utils/zoo_animal_batch_inference.py /app/

# Worker entrypoint
ENTRYPOINT ["python", "/app/zoo_animal_batch_inference.py"]

CMD ["--n", "1", "--out", "/data/run"]
