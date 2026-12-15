# TACTIQ AI API for a small free server (Render's free plan: 512 MB of memory, 0.1 CPU).
# Your model runs through ONNX Runtime instead of PyTorch, and the video is scaled to 960 pixels wide: the peak is about 400 MB.
# The dashboard is built in too, so the server's own address also works as a website;
# the Vercel site talks to the same API.

FROM node:22-slim AS web
WORKDIR /web
COPY web/package.json web/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY web/ ./
RUN npm run build

FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*
RUN useradd -m -u 1000 app
USER app
ENV HOME=/home/app PATH=/home/app/.local/bin:$PATH
WORKDIR /home/app/srv
COPY --chown=app pyproject.toml README.md LICENSE ./
COPY --chown=app src/ src/
RUN pip install --no-cache-dir --user ".[onnx,llm]"
COPY --chown=app --from=web /web/dist web/dist
COPY --chown=app models/bestfootball-960.onnx models/bestfootball-960.onnx
ENV TACTIQ_DATA=/home/app/srv/data \
    TACTIQ_WEB=/home/app/srv/web/dist \
    TACTIQ_WEIGHTS=models/bestfootball-960.onnx \
    TACTIQ_WORKER=inline \
    TACTIQ_THREADS=1 \
    TACTIQ_MAX_SECONDS=15 \
    TACTIQ_TARGET_FPS=5 \
    TACTIQ_MAX_UPLOAD_MB=100 \
    TACTIQ_MAX_WIDTH=960 \
    MPLCONFIGDIR=/home/app/srv/data/mpl \
    MALLOC_ARENA_MAX=2 \
    PYTHONUNBUFFERED=1
EXPOSE 10000
CMD ["sh", "-c", "exec uvicorn tactiq.api.app:app --host 0.0.0.0 --port ${PORT:-10000}"]
