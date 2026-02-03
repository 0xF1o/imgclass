FROM python:3.12-slim-trixie
COPY --from=ghcr.io/astral-sh/uv:latest /uv /bin/
WORKDIR /app
ENV UV_NO_DEV=1
COPY pyproject.toml uv.lock .python-version ./
RUN uv sync --locked
ENV HF_HOME=/app/.cache/huggingface
ENV TRANSFORMERS_CACHE=/app/.cache/huggingface/hub
RUN uv run python - <<'PY'
from transformers import CLIPModel, CLIPProcessor

model_id = "openai/clip-vit-base-patch16"
CLIPModel.from_pretrained(model_id)
CLIPProcessor.from_pretrained(model_id)
print("Model downloaded")
PY

COPY main.py .
EXPOSE 8000

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=40s --retries=3 CMD curl -f http://localhost:8000/docs || exit 1

CMD ["uv", "run", "fastapi", "run", "main.py", "--host", "0.0.0.0", "--port", "8000"]
