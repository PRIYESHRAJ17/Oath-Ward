# syntax=docker/dockerfile:1.7
# OathWard — 100% Air-Gapped Clinical Privacy & Surveillance Gateway (Production Multi-Stage)
FROM python:3.13-slim AS builder

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app
COPY requirements-oathward.txt .
RUN pip install --upgrade pip && \
    pip wheel --wheel-dir /wheels -r requirements-oathward.txt

FROM python:3.13-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    OATHWARD_AIRGAP=1 \
    BACKEND_HOST=0.0.0.0 \
    BACKEND_PORT=8000

RUN groupadd -r oathward && useradd -r -g oathward -m -s /sbin/nologin oathward
WORKDIR /app

COPY --from=builder /wheels /wheels
RUN pip install --no-index --find-links=/wheels /wheels/*.whl && rm -rf /wheels

COPY --chown=oathward:oathward api_server.py main.py oathward_verify.py raksha.toml ./
COPY --chown=oathward:oathward config ./config
COPY --chown=oathward:oathward src ./src
COPY --chown=oathward:oathward benchmarks ./benchmarks

USER oathward
EXPOSE 8000 2575 4242 8080

HEALTHCHECK --interval=30s --timeout=5s --start-period=5s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/v2/health', timeout=3)"

CMD ["python", "api_server.py"]
