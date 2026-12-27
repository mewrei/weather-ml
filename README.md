# weather-ML: local hyperlocal weather nowcasting

A privacy-first, locally trained pipeline that forecasts short-term radar
reflectivity and precipitation rate (+30 and +60 minutes) for one local site.
It is anchored to a personal weather station, regional surface observations,
GOES ABI satellite imagery and MRMS radar, and every forecast is scored against
the **persistence** baseline ("the next hour looks like right now").

> **Not for Life-Safety Use:** This is an experimental personal research project,
> not a certified weather forecasting or alerting system. Its outputs may be
> wrong, delayed, or miss severe weather—including tornadoes, hail, damaging
> winds, and flash flooding—entirely. Never rely on this software for
> life-safety, property-protection, or emergency decisions, and never treat it
> as a substitute for official National Weather Service (NWS) / NOAA watches,
> warnings, or emergency alerts.

## Intent

The goal is to learn whether a small model, trained on commodity hardware at
home, can beat persistence at 30-60 minute lead times, and to measure that
honestly rather than by training loss alone. The longer-term motivation is
resilience: predicting rain and storms from data that can be collected and
processed locally, including satellite imagery received directly by a local
GOES ground station, when internet-delivered forecasts are unavailable.

Design principles visible in the code:

- **Local first.** Collection, storage, training and inference all run on
  hardware you control. No cloud ML services are involved.
- **Persistence is the yardstick.** Training metrics and live scores always
  report the persistence baseline next to the model.
- **Anomalies are logged individually.** Large errors, false alarms and missed
  storms are recorded one by one, because averages hide how a model fails.
- **Honest status.** In early runs on mostly dry days, persistence still beats
  both models. The pipeline is built to show that plainly.

## Architecture

```text
  Public data sources                    Local sources
  -------------------                    -------------
  NOAA GOES-16/19 ABI (AWS S3)           Personal weather station
  NOAA MRMS radar (AWS S3)                 -> ambientWeather2mqtt -> MQTT broker
  NEXRAD Level II (AWS S3, pre-MRMS)     Self-hosted LibreWXR (storm cells,
  IEM ASOS/AWOS surface obs                alerts, lightning, radar frame index)
              |                                     |
              +------------------+------------------+
                                 v
              +--------------------------------------+
              | collector/  (Docker Compose)         |
              |  weather-live: 10-min cycle          |
              |  weather-backfill: historical events |
              |  weather-mrms-backfill: radar labels |
              +--------------------------------------+
                                 | writes
                                 v
              +--------------------------------------+
              | data root (NAS share / local disk)   |
              |  historical/<event>/...              |
              |  live/YYYY/MM/DD/...                 |
              +--------------------------------------+
                                 | read over SMB/NFS/local path
                                 v
   GPU host (e.g. RTX 3080)      +--------------------------------------+
   daily 05:00  ---------------> | trainer/src/run_daily_training.ps1   |
                                 |  LM Studio unload (free VRAM)        |
                                 |  grid_nexrad.py                      |
                                 |  train_weather.py                    |
                                 |    Stage 1 LightGBM (tabular)        |
                                 |    Stage 2 PyTorch U-Net (spatial)   |
                                 |  LM Studio reload                    |
                                 +--------------------------------------+
                                 | checkpoints/
                                 v
   hourly at :15  -------------> +--------------------------------------+
                                 | trainer/src/run_hourly_inference.ps1 |
                                 |  infer_live.py (CPU only)            |
                                 |  forecast -> score -> anomalies      |
                                 |  -> rollup JSON                      |
                                 +--------------------------------------+
```

## What it does

### 1. Collector (`collector/`)

A Python container with three modes:

| Mode | Service | What it collects |
|------|---------|------------------|
| `live` | `weather-live` | Every 10 minutes (`LIVE_INTERVAL_SEC`, default 600): GOES-19 ABI CONUS scans at 10-minute cadence, cropped to the configured domain and saved as 7-band `.npz` (C02, C07, C08, C09, C13, C14, C15, the bands a GOES HRIT downlink carries); MRMS composite reflectivity, precipitation rate, precipitation flag and MESH for each 10-minute slot (catching up to 3 hours back); IEM ASOS/AWOS observations for the configured stations (with 5-minute temperature/dewpoint filled from the METAR remark T-group); LibreWXR snapshots. A background thread subscribes to the local station's MQTT topics and appends one JSON record per reading to `local_station.jsonl`. |
| `backfill` | `weather-backfill` | For each event in `events.json`: GOES-16 or GOES-19 ABI crops plus ASOS surface data. Writes `metadata.json`; exits non-zero if anything is incomplete so `restart: on-failure` retries gaps. |
| `mrms-backfill` | `weather-mrms-backfill` | Radar labels for each event: MRMS crops on 10-minute slots. Events that start before the MRMS archive begins (2020-10-14) get raw NEXRAD Level II volume scans for `WEATHER_ML_NEXRAD_SITE` instead. |

`gap_backfill.py` repairs gaps in the live dataset after an outage: it fills
missing GOES and MRMS slots and recreates missing ASOS snapshots for a window
given on the command line, without overwriting existing files.

`acars_wx_logger.py` logs weather observations decoded from aircraft datalink
messages (ACARS and VDL Mode 2: AMDAR profiles, position reports with
temperature and wind, airline weather reports, METAR/TAF/PIREP text) to
`live/YYYY/MM/DD/acars_wx.jsonl`. It runs as a systemd service on the SDR host,
reads the ACARS hub's SQLite database read-only, and appends locally or through
SSH. It only records the data; the models do not use it yet. See
[docs/acars-wx-logger.md](docs/acars-wx-logger.md).

Data layout written under the data root:

```text
<data root>/
  events.json
  historical/<event>/
    goes/*.npz
    mrms/*.npz                 # or nexrad/<SITE>...* Level II volumes for pre-MRMS events
    surface_asos.csv
    metadata.json, mrms_metadata.json | nexrad_metadata.json
  live/YYYY/MM/DD/
    goes/*.npz
    mrms/YYYYMMDD_HHMM.npz
    librewxr/*.json
    surface_asos_HHMM.csv, surface_asos_daily.csv
    local_station.jsonl
    acars_wx.jsonl             # ACARS/VDL2 weather observations (optional logger)
```

There is no database: everything is flat files (compressed NumPy archives,
CSV and JSON Lines).

### 2. Trainer (`trainer/src/train_weather.py`)

- **Discovery.** Finds historical events (`historical/<event>`) and live days
  (`live/YYYY/MM/DD`) and indexes GOES and radar frames onto 10-minute slots.
  Pre-MRMS events use the Level II grids produced by `grid_nexrad.py`.
- **Samples.** A sample is a GOES sequence at t-30, t-20, t-10 and t0 paired
  with radar at t0, t+30 and t+60.
- **Split.** Holds out the latest ~20% of events/days (by start time) for
  validation; falls back to a chronological 80/20 split with a one-hour gap.
- **Stage 1: LightGBM.** One regressor per target: site-box maximum
  reflectivity at +30/+60 min and site-box maximum precipitation rate at
  +30/+60 min. Features: GOES band statistics over the site box and boxes to
  the west, southwest, south and northwest; split-window / water-vapour band
  differences; 30-minute cloud-top trends; ASOS surface values and trends; local
  station readings and trends; hour and day-of-year encodings; and the radar
  value at t0 (the persistence feature). Up to 600 trees, early stopping on
  validation. Reports MAE, RMSE, CSI at 20 and 35 dBZ, and the persistence and
  training-mean baselines.
- **Stage 2: PyTorch U-Net.** Input is the 4 GOES frames x 7 bands (28
  channels), resized to 232x368 and normalised with training-set statistics.
  A 4-level U-Net (base width 32, GroupNorm, SiLU) outputs three maps:
  reflectivity at +30, reflectivity at +60 and precipitation rate at +30.
  Loss is a masked, echo-weighted MSE on the reflectivity channels plus 0.5 x
  masked L1 on log-scaled precipitation. AdamW, cosine schedule, bf16 autocast
  on CUDA, 12 epochs by default, batch size 8. The checkpoint with the best
  validation +30 min reflectivity RMSE is kept as `best.pt`. Also writes a
  validation sample figure.
- **Outputs.** `checkpoints/stage1_lgbm/`, `checkpoints/stage2_unet/`,
  `checkpoints/runs/<run_id>/` (last 5 kept) and `checkpoints/latest_summary.json`.
- `--smoke-test` runs a small subset with fewer trees and 2 epochs.

### 3. NEXRAD gridding (`trainer/src/grid_nexrad.py`)

Reads raw Level II volume scans for historical events that predate MRMS and
bins the column-maximum reflectivity onto the MRMS 0.01-degree grid (within
300 km of the radar), one scan per 10-minute slot. Idempotent.

### 4. Live inference and scoring (`trainer/src/infer_live.py`)

Runs on CPU (`CUDA_VISIBLE_DEVICES=""` before torch is imported) so it never
competes with a local LLM on the GPU. Each run:

1. **Forecast** the latest live GOES sequence with both stages, once per unique
   t0 slot. Records go to `logs/inference_forecasts.jsonl`; Stage 2 grids are
   cached in `cache/live_preds/` (kept 48 h).
2. **Score** every forecast whose t+30 / t+60 MRMS frame now exists: model vs
   actual vs persistence, for Stage 1 at the site, Stage 2 at the site and
   Stage 2 over the full grid. Appended to `logs/inference_scores.jsonl`.
3. **Anomalies** to `logs/inference_anomalies.jsonl` (deduplicated): stale GOES
   or MRMS, missing GOES sequence, model errors, non-finite or out-of-range
   predictions, large forecast error (> 15 dBZ), severe false alarms and missed
   storms.
4. **Rollup** to `logs/inference_latest_rollup.json` with 24-hour and all-time
   aggregates, including MAE skill vs persistence.

Feature extraction and the U-Net architecture are imported from
`train_weather.py`, so inference cannot drift from training.

### 5. Scheduling and GPU handoff (`trainer/src/*.ps1`, `trainer/tasks/`)

- `run_daily_training.ps1` (daily 05:00): takes a lock file, checks the data
  root, records which LM Studio models are loaded and unloads them to free
  VRAM, runs `grid_nexrad.py` and `train_weather.py`, then reloads the recorded
  models in a `finally` block (falling back to
  `WEATHER_ML_LMSTUDIO_FALLBACK_MODEL`). Logs GPU memory throughout and prunes
  daily logs older than 14 days.
- `run_hourly_inference.ps1` (hourly at :15): skips if training holds the lock,
  checks the data root, and runs `infer_live.py` on CPU.
- `tasks/register_tasks.ps1` registers both as Windows scheduled tasks.

## Repository structure

```text
.
|-- README.md
|-- AGENTS.md
|-- .env.example                 # pointer to the component .env.example files
|-- .gitignore
|-- .githooks/
|   `-- pre-commit               # runs scripts/privacy_check.py --staged
|-- docs/
|   `-- acars-wx-logger.md       # ACARS/VDL2 weather logger design, schema, setup
|-- scripts/
|   |-- test_acars_wx_logger.py  # synthetic tests for the ACARS/VDL2 weather logger
|   `-- privacy_check.py         # cross-platform privacy & sanitization audit
|-- collector/
|   |-- collector.py             # live | backfill | mrms-backfill
|   |-- acars_wx_logger.py       # ACARS/VDL2 weather observations -> live/YYYY/MM/DD/acars_wx.jsonl
|   |-- systemd/                 # unit template for the ACARS/VDL2 weather logger
|   |-- gap_backfill.py          # repair live-data gaps for a time window
|   |-- Dockerfile
|   |-- docker-compose.yml
|   |-- events.example.json      # template copied to git-ignored events.json
|   `-- .env.example
`-- trainer/
    |-- requirements.lock.txt    # exact package versions from the training host
    |-- .env.example
    |-- src/
    |   |-- wm_config.py         # loads .env; paths, site, domain, grid, radar site
    |   |-- train_weather.py     # Stage 1 LightGBM + Stage 2 U-Net
    |   |-- infer_live.py        # hourly forecast, scoring, anomalies, rollup
    |   |-- grid_nexrad.py       # Level II -> MRMS grid
    |   |-- verify_env.py        # environment and sample-data check
    |   |-- load_env.ps1         # .env loader shared by the wrappers
    |   |-- run_daily_training.ps1
    |   `-- run_hourly_inference.ps1
    `-- tasks/
        `-- register_tasks.ps1   # Windows scheduled task registration
```

## Configuration and secrets

Deployment-specific values are **not** in the code. Copy the example files and
fill them in:

- `collector/.env.example` -> `collector/.env`: domain bounds, site
  coordinates, ASOS station list, NEXRAD site, LibreWXR URL, MQTT broker and
  credentials, host data directory.
- `collector/events.example.json` -> `collector/events.json`: historical event
  catalog for `backfill` and `mrms-backfill` (bind-mounted read-only into the
  backfill containers).
- `trainer/.env.example` -> `trainer/.env` (or `.env` at the repo root):
  working directory, data root and fallback, site coordinates and box size,
  domain bounds, optional grid overrides, NEXRAD site, Python path, LM Studio
  fallback model.

`.env` files and `collector/events.json` are git-ignored. Never commit
credentials, coordinates, local storm catalogs, internal addresses or hostnames.
Enable the pre-commit privacy hook locally with:

```bash
git config core.hooksPath .githooks
python scripts/privacy_check.py
```

## Quick start

### Collector (Docker host with access to the data share)

```bash
cd collector
cp .env.example .env                 # fill in domain, stations, MQTT, etc.
cp events.example.json events.json   # fill in your historical event windows
docker compose build
docker compose up -d weather-live
# one-shot historical backfills (gated behind the 'backfill' Compose profile)
docker compose run --rm weather-backfill
docker compose run --rm weather-mrms-backfill
# repair a gap in live data (UTC)
docker compose run --rm weather-live \
  python /app/gap_backfill.py --start 2026-01-01T08:00 --end 2026-01-01T15:00
```

### Trainer (Windows GPU host, or any machine with the dependencies)

```powershell
cd trainer
py -3.12 -m venv .venv          # or: uv venv --python 3.12 .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.lock.txt
copy .env.example .env          # fill in site, domain and data root
.\.venv\Scripts\python.exe src\verify_env.py
.\.venv\Scripts\python.exe src\train_weather.py --smoke-test
.\src\run_daily_training.ps1
.\.venv\Scripts\python.exe src\infer_live.py
```

PyTorch in the lock file is the CUDA 12.6 build (`+cu126`); install it from the
PyTorch CUDA wheel index if pip cannot find it.

Register the schedules (optional):

```powershell
powershell -ExecutionPolicy Bypass -File trainer\tasks\register_tasks.ps1
```

## Roadmap

Ideas for improving on persistence, in rough priority order:

- More convective-storm diversity in the historical catalog, with separate
  evaluation on stormy and dry windows.
- Echo-weighted or detection-oriented losses to raise CSI at 20 and 35 dBZ.
- Optical-flow / advection baselines, a stronger comparison than plain
  persistence when storms are moving.
- Motion and trend features for the Stage 1 model.
- Offline GOES HRIT ingest so inference can run without internet access.

## License

Licensed under the [Apache License, Version 2.0](LICENSE). See `LICENSE` for
the full terms, including the "AS IS" warranty disclaimer and limitation of
liability.
