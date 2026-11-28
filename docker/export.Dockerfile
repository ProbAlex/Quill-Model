# Build environment for src/export.py on a machine without compilers (CPU only).
# Everything it writes (llama.cpp build, venv, models) lives in a bind-mounted folder,
# so the image itself stays small and holds no data.
#
#   docker build -t quill-export:local -f docker/export.Dockerfile docker
#   docker run --rm -u "$(id -u):$(id -g)" -v "$W:$W" -w "$W" -e QUILL_EXPORT_DIR="$W" \
#       -e HF_HOME="$W/hf-cache" -e HOME="$W/home" quill-export:local \
#       python3 Quill-Model/src/export.py tools
FROM python:3.12-slim-bookworm
RUN apt-get update \
 && apt-get install -y --no-install-recommends build-essential cmake git ca-certificates \
 && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir "huggingface_hub>=1.0" pyyaml
