# ---------------------------------------------------------------------------
# Stage 1: builder — install Python dependencies
# ---------------------------------------------------------------------------
# Using python:3.11-slim (Debian-based) because:
#   - "slim" omits build tools, docs, and test packages (~200MB vs 900MB full)
#   - 3.11 has better typing support and performance than 3.9/3.10
#   - Matches the dev environment
FROM python:3.11-slim AS builder

WORKDIR /build

# Install build tools needed to compile C extensions (sklearn-crfsuite wraps
# a C++ CRF library; pyarrow requires a C compiler on some architectures)
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    g++ \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements first so Docker can cache this layer.
# If only application code changes (not requirements.txt), Docker reuses
# the cached pip install layer — much faster rebuilds.
COPY requirements.txt .

# Install to a prefix directory so we can copy only the installed packages
# into the final stage (avoids shipping build tools in the runtime image)
RUN pip install --no-cache-dir --prefix=/install -r requirements.txt


# ---------------------------------------------------------------------------
# Stage 2: runtime image
# ---------------------------------------------------------------------------
FROM python:3.11-slim

WORKDIR /app

# Copy installed packages from builder
COPY --from=builder /install /usr/local

# Copy application source code
# We copy everything at once; add a .dockerignore to exclude mlruns/, models/,
# __pycache__/, .venv/, etc.
COPY . .

# The model file is expected at this path inside the container.
# Mount it via docker-compose volume or bake it in with COPY if you prefer.
ENV MODEL_PATH=/app/models/crf_model.joblib

# MLflow tracking URI — writes runs to /app/mlruns inside the container.
# Override with -e MLFLOW_TRACKING_URI=http://mlflow:5000 in docker-compose.
ENV MLFLOW_TRACKING_URI=./mlruns

# The API listens on this port; docker-compose maps it to the host
EXPOSE 8000

# Entrypoint: start the FastAPI app using uvicorn
# --factory tells uvicorn that serving.app:create_app is a factory function
# (not a module-level `app` variable)
CMD ["uvicorn", "serving.app:create_app", "--factory", \
     "--host", "0.0.0.0", "--port", "8000"]
