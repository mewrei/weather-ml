#!/usr/bin/env python
"""Best-effort failure notifications and dead-man's-switch heartbeats for weather-ML trainer & inference.

Uses only the Python 3.12 standard library (with optional paho-mqtt fast path if installed) and loads .env
without requiring site/grid variables, so wrapper failures (missing .env, unreachable data share, crashed
training, or orphaned train.lock recovery) can still record heartbeats and send alerts.

Supported transports (configured via environment / .env):
  - Local atomic heartbeat JSON: <WEATHER_ML_ROOT>/logs/heartbeat_<component>.json (always written)
  - HTTP ntfy or JSON webhook:   WEATHER_ML_NOTIFY_URL (+ optional WEATHER_ML_NOTIFY_TOKEN, WEATHER_ML_NOTIFY_FORMAT)
  - MQTT v3.1.1 publish:         WEATHER_ML_MQTT_HOST (or MQTT_HOST) + WEATHER_ML_ALERT_TOPIC / WEATHER_ML_HEARTBEAT_TOPIC
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import socket
import ssl
import struct
import sys
import tempfile
import time
from pathlib import Path
from urllib.error import URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener, urlopen

SRC_DIR = Path(__file__).resolve().parent
TRAINER_DIR = SRC_DIR.parent
REPO_DIR = TRAINER_DIR.parent
UA = {"User-Agent": "weather-ml-trainer/1.0"}


def _load_env_file() -> Path | None:
    candidates: list[Path] = []
    explicit = os.environ.get("WEATHER_ML_ENV_FILE")
    if explicit:
        candidates.append(Path(explicit))
    candidates.extend([TRAINER_DIR / ".env", REPO_DIR / ".env"])
    for p in candidates:
        try:
            if not p.is_file():
                continue
        except OSError:
            continue
        for raw in p.read_text(encoding="utf-8-sig", errors="replace").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            if line.lower().startswith("export "):
                line = line[7:].strip()
            key, val = line.split("=", 1)
            key, val = key.strip(), val.strip()
            if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
                val = val[1:-1]
            os.environ.setdefault(key, val)
        return p
    return None


def _env(name: str, default: str = "") -> str:
    v = os.environ.get(name)
    return default if v is None or v.strip() == "" else v.strip()


_INIT_UMASK = os.umask(0o022)
os.umask(_INIT_UMASK)
_WARNED_SECRET_FILES: set[str] = set()


def _secret_env(name: str, default: str = "") -> str:
    """Read secret from `<NAME>_FILE` when configured, falling back to `<NAME>`."""
    file_var = f"{name}_FILE"
    fp = _env(file_var)
    if fp:
        try:
            return Path(fp).expanduser().read_text(encoding="utf-8").strip()
        except OSError as exc:
            warn_key = f"{file_var}:{fp}"
            if warn_key not in _WARNED_SECRET_FILES:
                _WARNED_SECRET_FILES.add(warn_key)
                print(
                    f"[notify] WARNING: unable to read secret file {file_var} ({type(exc).__name__}); falling back to {name}",
                    file=sys.stderr,
                )
            return _env(name, default)
    return _env(name, default)


def _logs_dir() -> Path:
    _load_env_file()
    explicit_logs = _env("WEATHER_ML_LOGS")
    if explicit_logs:
        return Path(explicit_logs).expanduser()
    root = Path(_env("WEATHER_ML_ROOT", str(TRAINER_DIR))).expanduser()
    return root / "logs"


def _utc_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _os_replace_retry(src: Path, dst: Path, retries: int = 5, delay_s: float = 0.05) -> None:
    last_err: OSError | None = None
    for attempt in range(max(1, retries)):
        try:
            os.replace(src, dst)
            return
        except OSError as exc:
            last_err = exc
            if attempt + 1 < retries:
                time.sleep(delay_s * (2 ** attempt))
    try:
        src.unlink(missing_ok=True)
    except OSError:
        pass
    if last_err is not None:
        raise last_err


def atomic_write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_str = tempfile.mkstemp(prefix=f".{path.name}.tmp.", dir=str(path.parent))
    tmp = Path(tmp_str)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(payload, indent=2, default=str))
            fh.flush()
            os.fsync(fh.fileno())
        if os.name != "nt":
            os.chmod(tmp, 0o666 & ~_INIT_UMASK)
        _os_replace_retry(tmp, path)
    except Exception:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _mqtt_encode_remaining_len(n: int) -> bytes:
    out = bytearray()
    while True:
        digit = n % 128
        n //= 128
        if n > 0:
            digit |= 0x80
        out.append(digit)
        if n == 0:
            break
    return bytes(out)


def _mqtt_utf8(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("!H", len(b)) + b


def _publish_mqtt_stdlib(
    host: str,
    port: int,
    topic: str,
    payload_bytes: bytes,
    *,
    retain: bool = False,
    auth: tuple[str, str] | None = None,
    client_id: str = "weather-ml-trainer",
    timeout: float = 4.0,
    use_tls: bool = False,
    ca_file: str | None = None,
    cert_file: str | None = None,
    key_file: str | None = None,
) -> bool:
    """Minimal pure-stdlib MQTT v3.1.1 QoS-0 publisher (with optional stdlib TLS) so trainer requires no extra MQTT package."""
    flags = 0x02  # CleanSession
    body = bytearray(_mqtt_utf8(client_id))
    if auth and auth[0]:
        flags |= 0x80
        body.extend(_mqtt_utf8(auth[0]))
        if auth[1]:
            flags |= 0x40
            body.extend(_mqtt_utf8(auth[1]))
    var_hdr = b"\x00\x04MQTT\x04" + bytes([flags]) + struct.pack("!H", 15)
    connect_rem = var_hdr + bytes(body)
    connect_pkt = b"\x10" + _mqtt_encode_remaining_len(len(connect_rem)) + connect_rem

    pub_hdr_byte = 0x31 if retain else 0x30
    pub_rem = _mqtt_utf8(topic) + payload_bytes
    publish_pkt = bytes([pub_hdr_byte]) + _mqtt_encode_remaining_len(len(pub_rem)) + pub_rem
    disconnect_pkt = b"\xe0\x00"

    with socket.create_connection((host, port), timeout=timeout) as raw_sock:
        raw_sock.settimeout(timeout)
        if use_tls:
            ctx = ssl.create_default_context(cafile=ca_file or None)
            if cert_file:
                ctx.load_cert_chain(certfile=cert_file, keyfile=key_file or None)
            with ctx.wrap_socket(raw_sock, server_hostname=host) as tls_sock:
                tls_sock.settimeout(timeout)
                tls_sock.sendall(connect_pkt)
                connack = tls_sock.recv(4)
                if len(connack) < 4 or connack[0] != 0x20 or connack[3] != 0x00:
                    return False
                tls_sock.sendall(publish_pkt)
                tls_sock.sendall(disconnect_pkt)
            return True
        raw_sock.sendall(connect_pkt)
        connack = raw_sock.recv(4)
        if len(connack) < 4 or connack[0] != 0x20 or connack[3] != 0x00:
            return False
        raw_sock.sendall(publish_pkt)
        raw_sock.sendall(disconnect_pkt)
    return True


def publish_mqtt(topic: str, payload: dict, *, retain: bool = False) -> bool:
    _load_env_file()
    norm_topic = topic.strip()
    if norm_topic.lower() in ("", "none", "off", "false", "0", "disabled"):
        return False
    host = _env("WEATHER_ML_MQTT_HOST") or _env("MQTT_HOST")
    if not host:
        return False
    use_tls = (_env("WEATHER_ML_MQTT_TLS") or _env("MQTT_TLS")).lower() in ("1", "true", "yes")
    ca_file = _env("WEATHER_ML_MQTT_CA_FILE") or _env("MQTT_CA_FILE") or None
    cert_file = _env("WEATHER_ML_MQTT_CERT_FILE") or _env("MQTT_CERT_FILE") or None
    key_file = _env("WEATHER_ML_MQTT_KEY_FILE") or _env("MQTT_KEY_FILE") or None
    default_port = "8883" if use_tls else "1883"
    try:
        port = int(_env("WEATHER_ML_MQTT_PORT") or _env("MQTT_PORT") or default_port)
    except ValueError:
        port = int(default_port)
    user = _env("WEATHER_ML_MQTT_USERNAME") or _env("MQTT_USERNAME")
    pw = _secret_env("WEATHER_ML_MQTT_PASSWORD") or _secret_env("MQTT_PASSWORD")
    raw = json.dumps(payload, default=str).encode("utf-8")
    try:
        import paho.mqtt.publish as paho_publish  # optional fast path

        auth_dict = {"username": user, "password": pw} if user else None
        tls_dict = None
        if use_tls:
            tls_dict = {}
            if ca_file:
                tls_dict["ca_certs"] = ca_file
            if cert_file:
                tls_dict["certfile"] = cert_file
            if key_file:
                tls_dict["keyfile"] = key_file
        paho_publish.single(
            norm_topic,
            payload=raw.decode("utf-8"),
            qos=0,
            retain=retain,
            hostname=host,
            port=port,
            client_id=f"weather-ml-trainer-{os.getpid()}",
            keepalive=10,
            auth=auth_dict,
            tls=tls_dict,
        )
        return True
    except ImportError:
        pass
    except Exception:
        return False
    try:
        return _publish_mqtt_stdlib(
            host,
            port,
            norm_topic,
            raw,
            retain=retain,
            auth=(user, pw) if user else None,
            client_id=f"weather-ml-trainer-{os.getpid()}",
            use_tls=use_tls,
            ca_file=ca_file,
            cert_file=cert_file,
            key_file=key_file,
        )
    except Exception:
        return False


def _resolve_topic(env_name: str, default_prefix: str, component: str) -> str:
    configured = _env(env_name)
    if configured.lower() in ("none", "off", "false", "0", "disabled"):
        return ""
    if not configured:
        return f"{default_prefix}/{component}"
    if configured.endswith("/"):
        return f"{configured}{component}"
    return configured


def record_heartbeat(
    component: str,
    status: str = "ok",
    exit_code: int | None = None,
    details: dict | None = None,
) -> Path | None:
    """Write atomic logs/heartbeat_<component>.json and publish optional retained MQTT heartbeat."""
    _load_env_file()
    safe_comp = "".join(ch if (ch.isalnum() or ch in ("_", "-")) else "_" for ch in (component or "trainer"))
    payload = {
        "timestamp_utc": _utc_iso(),
        "component": safe_comp,
        "status": status,
        "exit_code": exit_code,
        "details": details or {},
    }
    hb_path: Path | None = None
    try:
        hb_path = _logs_dir() / f"heartbeat_{safe_comp}.json"
        atomic_write_json(hb_path, payload)
    except Exception:
        hb_path = None
    if _env("WEATHER_ML_MQTT_HOST") or _env("MQTT_HOST"):
        topic = _resolve_topic("WEATHER_ML_HEARTBEAT_TOPIC", "weather-ml/heartbeat", safe_comp)
        if topic:
            publish_mqtt(topic, payload, retain=True)
    return hb_path


_URL_CRED_RE = re.compile(r"([A-Za-z][A-Za-z0-9+.-]*://)([^/\s@]+@)")
_UNC_BACKSLASH_RE = re.compile(r"\\\\[A-Za-z0-9_.-]+\\[^\s\"']+")
_UNC_SLASH_RE = re.compile(r"(?<![A-Za-z0-9+.-]:)//[A-Za-z0-9_.-]+/[^\s\"']+")
_WIN_DRIVE_RE = re.compile(r"\b[A-Za-z]:\\[^\s\"']+")
_UNIX_USER_PATH_RE = re.compile(r"/(?:home|Users)/[^/\s\"']+(?:/[^\s\"']*)?")
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


def redact_alert_text(text: str) -> str:
    """Scrub URL userinfo, UNC shares, and local user/data-root paths from outbound webhook messages."""
    s = str(text or "")
    s = _URL_CRED_RE.sub(r"\1<redacted>@", s)
    s = _UNC_BACKSLASH_RE.sub("<unc-path>", s)
    s = _UNC_SLASH_RE.sub("<unc-path>", s)
    s = _WIN_DRIVE_RE.sub("<local-path>", s)
    s = _UNIX_USER_PATH_RE.sub("<user-path>", s)
    for env_key in ("WEATHER_ML_DATA_ROOT", "WEATHER_ML_DATA_ROOT_FALLBACK", "WEATHER_ML_ROOT"):
        root_val = _env(env_key)
        if root_val and root_val != "/" and root_val in s:
            s = s.replace(root_val, f"<{env_key.lower()}>")
    return s


def _redact_alert_details(obj):
    if isinstance(obj, str):
        return redact_alert_text(obj)
    if isinstance(obj, dict):
        return {str(k): _redact_alert_details(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_redact_alert_details(v) for v in obj]
    return obj


class _SafeNotifyRedirectHandler(HTTPRedirectHandler):
    """Allow only http/https redirects, block https->http downgrades, and strip Authorization across origins."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        old_parts = urlsplit(req.full_url)
        new_parts = urlsplit(newurl)
        new_scheme = (new_parts.scheme or "").lower()
        old_scheme = (old_parts.scheme or "").lower()
        if new_scheme not in ("http", "https"):
            raise URLError(f"refusing redirect to disallowed scheme {new_scheme!r}")
        if old_scheme == "https" and new_scheme != "https":
            raise URLError("refusing https->http redirect downgrade")
        new_req = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new_req is None:
            return None
        if (old_scheme, (old_parts.netloc or "").lower()) != (new_scheme, (new_parts.netloc or "").lower()):
            for hdr_dict in (new_req.headers, new_req.unredirected_hdrs):
                for k in list(hdr_dict.keys()):
                    if k.lower() == "authorization":
                        hdr_dict.pop(k, None)
        return new_req


def _validate_notify_url(url: str, *, auth_configured: bool) -> tuple[bool, str]:
    parts = urlsplit(str(url or "").strip())
    scheme = (parts.scheme or "").lower()
    host = (parts.hostname or "").lower()
    if scheme not in ("http", "https") or not host:
        return False, f"unsupported notification URL scheme {scheme!r} (only http/https allowed)"
    require_https = _env("WEATHER_ML_NOTIFY_REQUIRE_HTTPS", "0").lower() in ("1", "true", "yes")
    if scheme == "http" and auth_configured and host not in _LOOPBACK_HOSTS and require_https:
        return False, "refusing bearer credentials over non-loopback http:// (WEATHER_ML_NOTIFY_REQUIRE_HTTPS enabled)"
    return True, "ok"


def send_alert(
    title: str = "weather-ml alert",
    message: str = "",
    *,
    component: str = "trainer",
    severity: str = "error",
    details: dict | None = None,
) -> dict:
    """Best-effort alert delivery via local alerts.jsonl, MQTT, and/or HTTP ntfy/webhook (never raises)."""
    _load_env_file()
    safe_comp = "".join(ch if (ch.isalnum() or ch in ("_", "-")) else "_" for ch in (component or "trainer"))
    sent = {"logged": False, "mqtt": False, "http": False}
    ts_iso = _utc_iso()
    payload = {
        "timestamp_utc": ts_iso,
        "component": safe_comp,
        "severity": severity,
        "title": title,
        "message": message,
        "details": details or {},
    }
    try:
        alerts_file = _logs_dir() / "alerts.jsonl"
        alerts_file.parent.mkdir(parents=True, exist_ok=True)
        with open(alerts_file, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(payload, default=str) + "\n")
        sent["logged"] = True
    except Exception:
        sent["logged"] = False

    if _env("WEATHER_ML_MQTT_HOST") or _env("MQTT_HOST"):
        topic = _resolve_topic("WEATHER_ML_ALERT_TOPIC", "weather-ml/alerts", safe_comp)
        if topic:
            sent["mqtt"] = publish_mqtt(topic, payload, retain=False)

    notify_url = _env("WEATHER_ML_NOTIFY_URL")
    notify_token = _secret_env("WEATHER_ML_NOTIFY_TOKEN")
    notify_fmt = _env("WEATHER_ML_NOTIFY_FORMAT", "auto").lower()
    if notify_url:
        try:
            ok_url, _why = _validate_notify_url(notify_url, auth_configured=bool(notify_token))
            if not ok_url:
                return sent
            safe_title = redact_alert_text(title)
            safe_msg = redact_alert_text(message)
            http_payload = {
                "timestamp_utc": ts_iso,
                "component": safe_comp,
                "severity": severity,
                "title": safe_title,
                "message": safe_msg,
                "details": _redact_alert_details(details or {}),
            }
            use_json = notify_fmt == "json" or (
                notify_fmt == "auto"
                and any(tok in notify_url.lower() for tok in ("webhook", "discord", "slack", "hooks.", "/json"))
            )
            headers = dict(UA)
            headers["X-WeatherML-Component"] = safe_comp
            headers["X-WeatherML-Severity"] = severity
            if notify_token:
                headers["Authorization"] = f"Bearer {notify_token}"
            if use_json:
                headers["Content-Type"] = "application/json; charset=utf-8"
                text_line = f"[{severity.upper()}] {safe_title}: {safe_msg}".strip()
                body = json.dumps({"text": text_line, "content": text_line, **http_payload}, default=str).encode("utf-8")
            else:
                headers["Content-Type"] = "text/plain; charset=utf-8"
                headers["Title"] = safe_title[:120]
                headers["Priority"] = "high" if severity == "error" else "default"
                headers["Tags"] = "rotating_light" if severity == "error" else ("warning" if severity == "warning" else "white_check_mark")
                body = (safe_msg or safe_title).encode("utf-8")
            opener = build_opener(_SafeNotifyRedirectHandler())
            with opener.open(Request(notify_url, data=body, headers=headers, method="POST"), timeout=8) as resp:
                sent["http"] = 200 <= resp.status < 300
        except Exception:
            sent["http"] = False
    return sent


def main() -> int:
    ap = argparse.ArgumentParser(description="Record a weather-ML heartbeat and/or send an alert.")
    ap.add_argument("--component", default="trainer")
    ap.add_argument("--status", default=None, help="If set, record logs/heartbeat_<component>.json with this status")
    ap.add_argument("--exit-code", type=int, default=None)
    ap.add_argument("--alert", action="store_true", help="Send an alert notification")
    ap.add_argument("--severity", default="error", choices=("info", "warning", "error"))
    ap.add_argument("--title", default="weather-ml alert")
    ap.add_argument("--message", default="")
    ap.add_argument("--details-json", default="")
    args = ap.parse_args()

    details: dict = {}
    if args.details_json:
        try:
            parsed = json.loads(args.details_json)
            if isinstance(parsed, dict):
                details = parsed
        except Exception:
            details = {"raw": args.details_json}

    if args.status is not None:
        record_heartbeat(args.component, status=args.status, exit_code=args.exit_code, details=details)
    if args.alert:
        send_alert(args.title, args.message, component=args.component, severity=args.severity, details=details)
    return 0


if __name__ == "__main__":
    sys.exit(main())
