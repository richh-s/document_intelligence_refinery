FROM python:3.11-slim

WORKDIR /app

# System libraries needed by OpenCV / layout models
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Install the package (the build needs the sources present)
COPY pyproject.toml README.md ./
COPY src/ ./src/
RUN pip install --no-cache-dir .

COPY scripts/ ./scripts/
COPY config/ ./config/
COPY .refinery/ ./.refinery/

# Secrets are provided at runtime, never baked into the image:
#   docker run -e OPENROUTER_API_KEY=... <image>
ENV PYTHONPATH=/app/src

CMD ["python", "scripts/demo_full_pipeline.py"]
