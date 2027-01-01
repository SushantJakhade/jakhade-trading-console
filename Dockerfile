# ── Stage 1: builder ─────────────────────────────────
FROM python:3.11-slim AS builder

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONDONTWRITEBYTECODE=1

WORKDIR /build
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential gcc \
    && rm -rf /var/lib/apt/lists/*

# constraints.txt pins every runtime dependency (resolved for Linux, Python
# 3.11), so each build installs exactly the versions that were tested.
COPY requirements.txt constraints.txt ./
RUN pip install --prefix=/install -r requirements.txt -c constraints.txt

# ── Stage 2: runtime ─────────────────────────────────
FROM python:3.11-slim AS runtime

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    FLASK_ENV=production \
    HOST=0.0.0.0 \
    TZ=Asia/Kolkata \
    JTC_DATA_DIR=/app/data \
    XDG_CACHE_HOME=/app/data/.cache \
    MPLCONFIGDIR=/tmp/matplotlib

# Non-root user
RUN groupadd --system --gid 1000 jtc \
    && useradd  --system --uid 1000 --gid jtc --create-home --shell /usr/sbin/nologin jtc

# Runtime deps only (libgomp for numpy/pandas)
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl tini libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY --from=builder /install /usr/local
COPY . .

# Runtime state (database, accounts, engine state, caches, backups, logs)
# lives on a volume; the code directory stays read-only.
RUN mkdir -p /app/data \
    && chown -R jtc:jtc /app/data
VOLUME ["/app/data"]

USER jtc

EXPOSE 5050

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD curl -fsS http://localhost:5050/api/health || exit 1

ENTRYPOINT ["tini", "--"]
CMD ["gunicorn", "-c", "gunicorn.conf.py", "dashboard:app"]
