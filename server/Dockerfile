# MetricTrace-Gym: Server Dockerfile (kept in sync with root Dockerfile)
# Build from the repository root: docker build -f server/Dockerfile -t metrictrace-gym .
FROM python:3.11-slim

LABEL maintainer="MetricTrace-Gym"
LABEL description="OpenEnv-compliant ESG sustainability auditing RL environment"
LABEL version="1.1.0"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app

WORKDIR /app

RUN apt-get update && \
    apt-get install -y --no-install-recommends curl && \
    rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

COPY . /app/

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

EXPOSE 8000

CMD ["uvicorn", "server.app:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
