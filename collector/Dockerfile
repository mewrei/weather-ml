FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 HOME=/tmp
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libeccodes0 && rm -rf /var/lib/apt/lists/*
COPY requirements.lock.txt /app/requirements.lock.txt
RUN pip install --no-cache-dir -r /app/requirements.lock.txt
COPY collector.py gap_backfill.py discover_storms.py goes_align.py hrit_ingest.py acars_remote_append.py /app/
RUN useradd -u 1000 -m -s /usr/sbin/nologin collector
USER 1000:1000
HEALTHCHECK --interval=60s --timeout=10s --start-period=120s --retries=3 \
  CMD ["python", "/app/collector.py", "healthcheck"]
CMD ["python", "/app/collector.py", "live"]
