# Multi-stage, pinned, non-root image for the inspection API (spec M7.2). CPU by default;
# build with --build-arg TORCH_INDEX=https://download.pytorch.org/whl/cu124 for the GPU profile.
FROM python:3.12-slim-bookworm AS build
ARG TORCH_INDEX=https://download.pytorch.org/whl/cpu
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /src
COPY pyproject.toml README.md ./
COPY src ./src
RUN python -m venv /opt/venv \
 && /opt/venv/bin/pip install --index-url ${TORCH_INDEX} "torch==2.5.1" "torchvision==0.20.1" \
 && /opt/venv/bin/pip install ".[serve,export]"

FROM python:3.12-slim-bookworm AS runtime
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 curl \
 && rm -rf /var/lib/apt/lists/* \
 && useradd --create-home --uid 10001 vi
COPY --from=build /opt/venv /opt/venv
COPY configs /app/configs
ENV PATH=/opt/venv/bin:$PATH PYTHONUNBUFFERED=1 VI_EVENTS_DB=/data/events.db \
    VI_THRESHOLDS=/app/configs/thresholds.yaml
WORKDIR /app
RUN mkdir -p /data /models && chown vi:vi /data /models
USER vi
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=3s --start-period=30s --retries=3 \
  CMD curl -fsS http://localhost:8000/health || exit 1
CMD ["uvicorn", "visioninspect.serving.app:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
