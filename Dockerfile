FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    PATH="/opt/venv/bin:$PATH"

# Same uv version as on the lead's machine (uv --version).
RUN pip install --no-cache-dir uv==0.12.21

WORKDIR /app

# 1) Dependencies only: this layer is reused while pyproject.toml and uv.lock do not change.
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --no-install-project

# 2) The package itself (README.md is named in pyproject.toml).
COPY README.md ./
COPY src ./src
RUN uv sync --locked --no-dev

# Run as a normal user, not root.
RUN useradd --create-home appuser
USER appuser

EXPOSE 7860

# Model name and checkpoint come from THYROVISION_MODEL and THYROVISION_CHECKPOINT.
# The checkpoint is a mounted volume, never inside the image.
CMD ["python", "-m", "thyrovision.app"]