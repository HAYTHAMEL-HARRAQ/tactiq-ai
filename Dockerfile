# TACTIQ AI: dashboard + API + worker in one image.
#   docker compose up --build        (see docker-compose.yml)

# 1. the React dashboard
FROM node:22-slim AS web
WORKDIR /web
COPY web/package.json web/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY web/ ./
RUN npm run build

# 2. the Python app
FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
# the SoccerNet-trained pitch models ("No Bells, Just Whistles", GPL-2.0; see
# src/tactiq/vision/nbjw/NOTICE.md): 2 x 265 MB from the project's release, checked by sha256.
# This layer comes before the code, so it is downloaded once and then cached.
COPY scripts/fetch_nbjw.py /tmp/fetch_nbjw.py
RUN python /tmp/fetch_nbjw.py /app/models/nbjw
# the stock YOLO11s people detector for broadcast footage (Ultralytics, AGPL-3.0), checked by sha256
COPY scripts/fetch_yolo.py /tmp/fetch_yolo.py
RUN python /tmp/fetch_yolo.py /app/models
# CPU PyTorch keeps the image around 2 GB instead of 8; for a GPU, use an NVIDIA CUDA base image
# and drop the extra index
ARG TORCH_INDEX=https://download.pytorch.org/whl/cpu
COPY pyproject.toml README.md LICENSE ./
COPY src/ src/
RUN pip install --no-cache-dir --extra-index-url ${TORCH_INDEX} ".[vision,llm,postgres]"
COPY --from=web /web/dist /app/web/dist
COPY models/ /app/models/
ENV TACTIQ_DATA=/data TACTIQ_WEB=/app/web/dist PYTHONUNBUFFERED=1
VOLUME /data
EXPOSE 8000
CMD ["uvicorn", "tactiq.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
