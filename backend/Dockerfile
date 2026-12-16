# syntax=docker/dockerfile:1
FROM ghcr.io/astral-sh/uv:0.13.14 AS uv
FROM pytorch/pytorch:2.11.0-cuda12.8-cudnn9-runtime@sha256:eee11b3b3872a8c838e35ef48f08b2d5def2080902c7f666831310ca1a0ef2be

COPY --from=uv /uv /usr/local/bin/uv
WORKDIR /app
ENV PATH="/app/.venv/bin:${PATH}" \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_PYTHON_DOWNLOADS=never

COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --no-install-project --no-cache --python /usr/bin/python3.12 \
    && python -c "import torch, torchvision; assert torch.__version__ == '2.11.0+cu128'; assert torchvision.__version__ == '0.26.0+cu128'; assert torch.version.cuda == '12.8'"

COPY NOTICE-networks.md ./
COPY config/ config/
COPY face_search/ face_search/
EXPOSE 8100
CMD ["python", "-m", "uvicorn", "face_search.main:app", "--host", "0.0.0.0", "--port", "8100", "--workers", "1", "--no-access-log", "--ws-max-size", "1048576", "--ws-max-queue", "1"]
