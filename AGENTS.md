# AGENTS.md

Instructions for AI coding agents (Claude Code, Cursor, Codex, etc.) working in this repository.

## Layout and component boundaries

- `collector/` runs in Docker on the collection host. `collector.py` has three modes:
  `live`, `backfill`, `mrms-backfill`. `gap_backfill.py` repairs live-data gaps.
  It writes flat files to the data root (`historical/`, `live/YYYY/MM/DD/`).
- `trainer/` runs on the GPU host. `trainer/src/wm_config.py` loads `.env` and owns all
  paths, site coordinates, domain bounds, grid geometry and the NEXRAD site ID.
- `trainer/src/train_weather.py` trains Stage 1 (LightGBM) and Stage 2 (PyTorch U-Net).
- `trainer/src/infer_live.py` imports feature code and `build_unet()` from
  `train_weather.py`. Keep that shared path intact so inference matches training.
- `trainer/src/grid_nexrad.py` grids Level II scans for pre-MRMS events.
- `trainer/src/run_daily_training.ps1` and `run_hourly_inference.ps1` are the scheduled
  wrappers; both dot-source `load_env.ps1`.
- The collector and trainer communicate only through the data-root file layout. If you
  change file names or formats on one side, update the other side and the README.

## Privacy and sanitization (hard rules)

This repository is meant to be public. Never commit:

- Coordinates or domain bounds of the deployment site, station IDs, radar site IDs tied
  to the deployment, or town/county names that locate it.
- Internal or public IP addresses, MAC addresses, internal hostnames, usernames, or
  absolute paths containing a username.
- API keys, tokens, passwords, MQTT credentials, webhook URLs, or `.env` files.
- Datasets, collected data, logs, checkpoints or model weights.

Put deployment values in `.env` (git-ignored) and add the variable with a placeholder to
the relevant `.env.example`. Use generic names in code and docs: `site`, `data root`,
`gpu-trainer`, `nas`, `mqtt-broker`, `KXXX`, `YOUR_STATION_LAT`.

Before finishing, audit the tree:

```bash
python scripts/privacy_check.py
python scripts/test_privacy_check.py
# Deploy regression hosts may lack git; privacy git cases then skip unless
# WEATHER_ML_REQUIRE_GIT_TESTS=1 is set (CI).
git grep -n -I -E '172\.20\.|192\.168\.|\b10\.[0-9]+\.[0-9]+\.[0-9]+' -- .
git grep -n -I -E '([0-9a-fA-F]{2}:){5}[0-9a-fA-F]{2}' -- .
git grep -n -I -i -E 'password|token|secret|api_key|bearer ' -- .
```

Review every hit; placeholders such as `YOUR_MQTT_PASSWORD` in `.env.example` are fine.
Coordinate-bearing synthetic fixtures must use invented positions far from any
deployment site and mark those lines with `privacy-check: synthetic`.
An optional git-ignored `.privacy-denylist` at the repo root can list extra
local literals or `re:` patterns; never commit that file or its real values.
Enable the pre-commit hook with `git config core.hooksPath .githooks`.

## Checks

```bash
# syntax
python -m py_compile scripts/privacy_check.py collector/collector.py collector/gap_backfill.py trainer/src/*.py

# collector config: import fails clearly if required settings are missing
cd collector && cp .env.example .env   # fill placeholders with numeric test values first
python -c "import collector"
docker compose config >/dev/null

# trainer
cd trainer
python src/verify_env.py
python src/train_weather.py --smoke-test
python src/infer_live.py --backfill-score-recent
```

There is no automated test suite yet. For behavior changes, run the smoke test and one
inference pass against a copy of the data, and compare `latest_summary.json` and
`inference_latest_rollup.json` before and after.

## Conventions

- Python 3.12. Keep dependencies pinned in `trainer/requirements.lock.txt` when they change.
- Keep writes atomic (temp file + `os.replace`), as the existing code does.
- Keep live inference on CPU; do not let it use the GPU that serves the local LLM.
- Always report the persistence baseline next to model metrics.
- Do not rename feature columns or output keys casually: saved Stage 1 models and
  `feature_columns.json` depend on them.
- Update `README.md` when behavior, configuration or the data layout changes.

## Commit hygiene

- Small, focused commits with imperative messages.
- Run the privacy audit and `git status` before committing; confirm no ignored data,
  logs, checkpoints or `.env` files are staged (`git status --ignored`).
- Do not commit generated output, and do not add remotes or push unless asked.
