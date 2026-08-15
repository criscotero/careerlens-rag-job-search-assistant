# Multi-stage build.
#
# The runtime image carries no build toolchain, no dev dependencies, no test
# suite, and no corpus. It does carry the ONNX embedding model, baked in at
# build time so the container starts without reaching the network -- a container
# that downloads a model on first request has a cold-start problem and an
# outbound-network dependency it does not need.
#
# The index is NOT baked in. It is derived from a corpus that changes
# independently of the code, so it is mounted as a volume; baking it would tie
# an index rebuild to an image rebuild.

# --------------------------------------------------------------------------- #
# Builder
# --------------------------------------------------------------------------- #
FROM python:3.12-slim-bookworm AS builder

COPY --from=ghcr.io/astral-sh/uv:0.5.11 /uv /usr/local/bin/uv

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    # Build the virtualenv at the path it will occupy in the runtime image.
    # Console scripts embed an absolute shebang, so a venv built at /build and
    # copied to /app leaves every entry point pointing at an interpreter that
    # no longer exists -- the container died with the famously unhelpful
    # `exec /app/.venv/bin/uvicorn: no such file or directory`.
    UV_PROJECT_ENVIRONMENT=/app/.venv

WORKDIR /build

# Dependencies first, in their own layer: they change far less often than the
# source, so editing a Python file does not re-resolve the whole tree.
#
# README.md is copied here rather than with the rest of the metadata later:
# `pyproject.toml` declares `readme = "README.md"`, so hatchling refuses to
# build the package without it. Omitting it failed the build outright.
COPY pyproject.toml uv.lock README.md ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-install-project --no-dev

COPY src/ ./src/
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev

# --------------------------------------------------------------------------- #
# Model warm-up
# --------------------------------------------------------------------------- #
# Download the ONNX embedding model into the image. Done in a separate stage so
# a failure here is attributable, and so the download is cached independently of
# the dependency layer.
FROM builder AS model-cache

ENV PATH="/app/.venv/bin:$PATH"
RUN python -c "\
from chromadb.utils import embedding_functions as ef; \
f = ef.ONNXMiniLM_L6_V2(); \
v = f(['warm up the model cache']); \
assert len(v[0]) == 384, 'unexpected embedding dimension'; \
print('embedding model cached, dim', len(v[0]))"

# --------------------------------------------------------------------------- #
# Runtime
# --------------------------------------------------------------------------- #
FROM python:3.12-slim-bookworm AS runtime

# curl is the healthcheck's only requirement; nothing else is installed.
RUN apt-get update \
    && apt-get install -y --no-install-recommends curl \
    && rm -rf /var/lib/apt/lists/*

# Non-root. The application writes nothing outside the mounted index volume.
RUN groupadd --system --gid 1001 careerlens \
    && useradd --system --uid 1001 --gid careerlens --create-home careerlens

WORKDIR /app

COPY --from=builder --chown=careerlens:careerlens /app/.venv /app/.venv
COPY --from=model-cache --chown=careerlens:careerlens /root/.cache/chroma /home/careerlens/.cache/chroma
COPY --chown=careerlens:careerlens src/ /app/src/
COPY --chown=careerlens:careerlens configs/ /app/configs/
COPY --chown=careerlens:careerlens evals/ /app/evals/
COPY --chown=careerlens:careerlens data/samples/ /app/data/samples/
COPY --chown=careerlens:careerlens scripts/ /app/scripts/
COPY --chown=careerlens:careerlens pyproject.toml README.md /app/

# Cap the thread pools. onnxruntime and BLAS size theirs from the CPU count in
# /proc, which is the *host* count -- a container limited to 2 CPUs then
# oversubscribes. This is a standard precaution rather than a measured win: on
# the machine available here the end-to-end effect was inside the run-to-run
# noise (see docs/operations.md). Raise these if the container gets more CPU.
ENV OMP_NUM_THREADS=2 \
    OPENBLAS_NUM_THREADS=2 \
    MKL_NUM_THREADS=2

ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONPATH="/app/src" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    # Structured logs in a container; the console formatter is for humans.
    CAREERLENS_OBSERVABILITY__LOG_FORMAT=json \
    CAREERLENS_INDEX_DIR=/data/chroma \
    HOME=/home/careerlens

# The index lives on a volume: it is derived from a corpus that changes
# independently of the code.
RUN mkdir -p /data/chroma && chown -R careerlens:careerlens /data
VOLUME ["/data"]

USER careerlens
EXPOSE 8000

# Readiness, not liveness: a container whose index is missing should be pulled
# from the load balancer, not restarted.
HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
    CMD curl -fsS http://localhost:8000/ready || exit 1

# Exec form, so uvicorn receives SIGTERM directly and can drain in-flight
# requests instead of being killed by a shell wrapper.
CMD ["uvicorn", "careerlens.api.app:app", \
     "--host", "0.0.0.0", \
     "--port", "8000", \
     "--timeout-graceful-shutdown", "20", \
     "--no-access-log"]
