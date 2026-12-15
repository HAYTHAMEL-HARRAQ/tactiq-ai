# TACTIQ AI on a Hugging Face Docker Space (free cpu-basic: 2 vCPU, 16 GB RAM).
# One container: the dashboard, the API and an in-process worker with SQLite.

# 1. the React dashboard
FROM node:22-slim AS web
WORKDIR /web
COPY web/package.json web/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY web/ ./
RUN npm run build

# 2. the Python app, run as the uid 1000 user that Spaces expect
FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user PATH=/home/user/.local/bin:$PATH
WORKDIR $HOME/app
COPY --chown=user pyproject.toml README.md LICENSE ./
COPY --chown=user src/ src/
# CPU-only PyTorch keeps the image small
RUN pip install --no-cache-dir --user --extra-index-url https://download.pytorch.org/whl/cpu ".[vision,llm]"
COPY --chown=user --from=web /web/dist web/dist
COPY --chown=user models/ models/
ENV TACTIQ_DATA=/home/user/app/data \
    TACTIQ_WEB=/home/user/app/web/dist \
    TACTIQ_WEIGHTS=models/bestfootball.pt \
    TACTIQ_WORKER=inline \
    TACTIQ_MAX_SECONDS=60 \
    TACTIQ_TARGET_FPS=12.5 \
    TACTIQ_MAX_UPLOAD_MB=200 \
    YOLO_CONFIG_DIR=/home/user/app/data/ultralytics \
    MPLCONFIGDIR=/home/user/app/data/mpl \
    PYTHONUNBUFFERED=1
EXPOSE 7860
CMD ["uvicorn", "tactiq.api.app:app", "--host", "0.0.0.0", "--port", "7860"]
