FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libeccodes0 && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir s3fs xarray h5netcdf h5py numpy paho-mqtt cfgrib eccodes
COPY collector.py gap_backfill.py discover_storms.py goes_align.py /app/
RUN useradd -u 1000 -m -s /usr/sbin/nologin collector
USER 1000:1000
HEALTHCHECK --interval=60s --timeout=10s --start-period=120s --retries=3 \
  CMD ["python", "/app/collector.py", "healthcheck"]
CMD ["python", "/app/collector.py", "live"]
