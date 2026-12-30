"""Test bootstrap: supply obviously synthetic site/domain settings so `wm_config` imports without a real .env."""
import os
import tempfile

_TEST_ROOT = tempfile.mkdtemp(prefix="wm_test_root_")

for _k, _v in {
    "WEATHER_ML_ENV_FILE": os.path.join(_TEST_ROOT, ".nonexistent_test.env"),
    "WEATHER_ML_DATA_ROOT": tempfile.gettempdir(),
    "WEATHER_ML_ROOT": _TEST_ROOT,
    "WEATHER_ML_SITE_LAT": "1.5",
    "WEATHER_ML_SITE_LON": "1.5",
    "WEATHER_ML_LAT_MIN": "0.0",
    "WEATHER_ML_LAT_MAX": "3.0",
    "WEATHER_ML_LON_MIN": "0.0",
    "WEATHER_ML_LON_MAX": "3.0",
}.items():
    os.environ.setdefault(_k, _v)
