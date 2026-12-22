# TODO: delete ports from URLs


#!/usr/bin/python
from dashboard_contract import build_farm_dashboard
from farm_map_contract import build_farm_map, FarmMapContractError
from spatial_editing import parse_boundary_edit
from operations_store import get_operations_store
from api_contract import json_safe
from eo_observation import analyse_vegetation_history
from spaceiotbox_satellite import (
    diagnose_eo_catalog,
)
from plot_satellite import fetch_satellite_history
from spaceiotbox_client import diagnose_agro_climate_land
from farm_weather import fetch_farm_weather_frame as fetch_weather_frame
from state_store import get_app_state_store, RegistryConflictError
from geometry_validation import BoundaryValidationError
from plot_location import plot_reference_location
from planting_date import validate_planting_date
from weather_snapshot import snapshot_key, load_snapshot, save_snapshot
from weather_ranges import resolve_weather_range
from spatial_creation import CreationRequestError, parse_farm_creation, parse_plot_creation
from dateutil import parser
from collections import defaultdict
import numpy as np
import pathlib
from logging.handlers import RotatingFileHandler
import logging
import shutil
import glob
import usock
import pandas as pd
from urllib.parse import unquote, urlparse, parse_qs
import time
import threading
import json
from io import StringIO
from datetime import datetime, timedelta, timezone
import csv
import actuation
import plot_manager
from utils import NetworkUtils, TimeUtils
from crop_model import get_stress_threshold
from crops import get_crop_params
import requests
import os
import copy

# Configure noisy ML libraries before importing create_model/pycaret.
os.environ.setdefault("PYCARET_CUSTOM_LOGGING_LEVEL", "CRITICAL")
os.environ.setdefault("PYCARET_NO_LOGGING", "1")


# Heavy ML modules are loaded only after startup configuration passes. This
# keeps missing/invalid farm settings from being hidden by dependency errors.
training_thread = None
create_model = None

# ---------------------#
# Path to the root of the code
PATH = os.path.dirname(os.path.abspath(__file__))

# Set the threshold to cleanup models to 3 months (approximately 90 days)
THRESHOLD_DAYS_CLEANUP = 90
# Per-run scratch dirs in tmp/ are dead after the next run; set to 90 to match if preferred
TMP_DIR_CLEANUP_DAYS = 2
ALERT_NOTIFY_THROTTLE_SECONDS = 3600
ALERT_NOTIFY_URGENCIES = {"critical", "advise", "watch"}
SENSOR_REGISTRY_PATH = os.path.join(PATH, "config", "sensor_registry.json")

TENSION_SENSOR_KEYWORDS = ("tension", "tensiometer", "cbar", "cb", "kpa")
VWC_SENSOR_KEYWORDS = ("vwc", "volumetric", "capacitive", "cap")

# At startup, train every configured plot whose fitted model could not be
# restored, so predictions return after a container or gateway restart.
# Training runs in the background; the HTTP server is up before it starts.
Auto_start_training = True
# ---------------------#


def _trace_event(event, plot=None, **details):
    """Emit concise lifecycle evidence in explicitly traced deployments."""
    if os.getenv("IRRIGATION_TRACE_EVENTS", "").strip().lower() not in {
            "1", "true", "yes", "on"}:
        return
    payload = {
        "event": event,
        "plot_id": getattr(plot, "stable_id", None) if plot is not None else None,
        "plot_name": getattr(plot, "user_given_name", None) if plot is not None else None,
        **details,
    }
    serialized = json.dumps(payload, default=str, sort_keys=True)
    logging.getLogger("irrigation.trace").info(
        "[IRRIGATION_TRACE] %s", serialized)
    print(f"[IRRIGATION_TRACE] {serialized}", flush=True)


def _load_sensor_registry():
    store = get_app_state_store()
    if not store.legacy_import_complete('sensor_registry'):
        if os.path.exists(SENSOR_REGISTRY_PATH):
            with open(SENSOR_REGISTRY_PATH) as handle:
                store.save_sensor_registry(json.load(handle))
        store.mark_legacy_import_complete('sensor_registry')
    return store.load_sensor_registry()


def _save_sensor_registry(records):
    store = get_app_state_store()
    store.save_sensor_registry(records)
    store.mark_legacy_import_complete('sensor_registry')


def _sensor_registry_key(plot_id, role, sensor_id):
    return f"{plot_id}:{role}:{sensor_id}"


def _classify_moisture_sensor(sensor_id):
    name = str(sensor_id or "").lower()
    if any(keyword in name for keyword in TENSION_SENSOR_KEYWORDS):
        return "tension"
    if any(keyword in name for keyword in VWC_SENSOR_KEYWORDS):
        return "vwc"
    return "unknown"


def _split_moisture_sensors(sensor_ids):
    tension_ids = []
    vwc_ids = []
    unknown_ids = []
    for sensor_id in sensor_ids:
        kind = _classify_moisture_sensor(sensor_id)
        if kind == "tension":
            tension_ids.append(sensor_id)
        elif kind == "vwc":
            vwc_ids.append(sensor_id)
        else:
            unknown_ids.append(sensor_id)
    return tension_ids, vwc_ids, unknown_ids


def _is_tension_kind(sensor_kind):
    return str(sensor_kind or "").lower() in ("tension", "both")


def _numeric_average(values):
    numbers = [
        float(value) for value in values
        if isinstance(value, (int, float)) and np.isfinite(value)
    ]
    return sum(numbers) / len(numbers) if numbers else None


def _json_bytes(payload):
    """Encode strict JSON, replacing non-finite numeric values with null.

    Python's json module otherwise writes NaN/Infinity tokens. Those tokens are
    accepted by Python again but rejected by browsers, leaving fetch consumers
    stuck in their loading state.
    """
    def normalize(value):
        if isinstance(value, dict):
            return {key: normalize(item) for key, item in value.items()}
        if isinstance(value, (list, tuple, set)):
            return [normalize(item) for item in value]
        if isinstance(value, np.generic):
            return normalize(value.item())
        if isinstance(value, float) and not np.isfinite(value):
            return None
        if value is pd.NA:
            return None
        return value

    return json.dumps(
        normalize(payload), allow_nan=False, default=str
    ).encode("utf-8")


def _build_sensor_registry_entries(plot, include_readings=None, online=None):
    now_iso = datetime.utcnow().replace(microsecond=0).isoformat() + "Z"
    zone_name = (
        getattr(plot, "zone_name", None)
        or getattr(plot, "user_given_name", "")
        or f"plot_{getattr(plot, 'id', 'unknown')}"
    )
    gps = getattr(plot, "gps_info", {})
    try:
        lat = float(gps.get("latitude", gps.get("lattitude")))
        lon = float(gps.get("longitude"))
    except (AttributeError, TypeError, ValueError):
        lat, lon = None, None
    sensor_groups = [
        ("moisture", getattr(plot, "device_and_sensor_ids_moisture", [])),
        ("temperature", getattr(plot, "device_and_sensor_ids_temp", [])),
        ("flow", getattr(plot, "device_and_sensor_ids_flow", [])),
    ]
    include_readings = include_readings or {}
    records = []
    for role, sensor_ids in sensor_groups:
        for sensor_id in sensor_ids:
            reading = include_readings.get(role, {}).get(sensor_id)
            sensor_kind = getattr(plot, "sensor_kind", "")
            if role == "moisture" and str(sensor_kind).lower() == "both":
                sensor_kind = _classify_moisture_sensor(sensor_id)
            status = {
                "last_seen": now_iso if online is not False else None,
                "online": bool(online) if online is not None else False,
                "battery": None,
                "readings": [],
            }
            if reading is not None:
                status["readings"].append({
                    "timestamp": now_iso,
                    "value": reading,
                    "role": role,
                })
                status["last_seen"] = now_iso
                status["online"] = True
            records.append({
                "sensor_key": _sensor_registry_key(
                    getattr(plot, "id", "unknown"), role, sensor_id),
                "plot_id": getattr(plot, "id", None),
                "plot_name": getattr(plot, "user_given_name", ""),
                "zone_name": zone_name,
                "latitude": lat,
                "longitude": lon,
                "device_sensor_id": sensor_id,
                "role": role,
                "sensor_kind": sensor_kind,
                "status": status,
            })
    return records


def sync_sensor_registry_from_plots():
    registry = _load_sensor_registry()
    registry_index = {
        item.get("sensor_key"): item
        for item in registry if item.get("sensor_key")
    }
    merged = []
    for plot in plot_manager.getPlots().values():
        for entry in _build_sensor_registry_entries(plot):
            existing = registry_index.get(entry["sensor_key"], {})
            existing_status = (
                existing.get("status", {}) if isinstance(
                    existing, dict) else {}
            )
            merged_status = entry["status"]
            if isinstance(existing_status, dict):
                merged_status["battery"] = existing_status.get("battery")
                merged_status["readings"] = (
                    existing_status.get("readings", [])
                    or merged_status["readings"]
                )
                if existing_status.get("last_seen"):
                    merged_status["last_seen"] = existing_status["last_seen"]
                merged_status["online"] = existing_status.get(
                    "online", merged_status["online"])
            entry["status"] = merged_status
            merged.append(entry)
    _save_sensor_registry(merged)


def update_sensor_registry_status(plot, reading_map=None, online=None):
    with plot_manager._lock:
        if getattr(plot, '_farm_data_cleared', False):
            return
        return _update_sensor_registry_status(plot, reading_map, online)


def _update_sensor_registry_status(plot, reading_map=None, online=None):
    registry = _load_sensor_registry()
    registry_index = {
        item.get("sensor_key"): item
        for item in registry if item.get("sensor_key")
    }
    updated_entries = _build_sensor_registry_entries(
        plot, include_readings=reading_map or {}, online=online)
    for entry in updated_entries:
        existing = registry_index.get(entry["sensor_key"])
        if isinstance(existing, dict):
            status = existing.get("status", {})
            status = status if isinstance(status, dict) else {}
            new_status = entry["status"]
            new_status["battery"] = status.get("battery")
            prior_readings = status.get("readings", [])
            prior_readings = prior_readings if isinstance(
                prior_readings, list) else []
            new_status["readings"] = prior_readings + new_status["readings"]
            if status.get("last_seen") and new_status.get("last_seen") is None:
                new_status["last_seen"] = status["last_seen"]
            if online is None and "online" in status:
                new_status["online"] = status["online"]
            entry["status"] = new_status
    plot_id = getattr(plot, "id", None)
    registry = [item for item in registry if item.get("plot_id") != plot_id]
    registry.extend(updated_entries)
    _save_sensor_registry(registry)


def index(url, body=""):
    return 200, b"Salam Goloooo", []


usock.routerGET("/", index)

# ------------------#


def _serve_ui_file(url, prefix, directory, require_build=False):
    request_path = unquote(urlparse(url).path)
    if not request_path.startswith(prefix):
        return 404, b"File not found", ["text/plain"]
    filename = request_path[len(prefix):] or 'index.html'
    ui_root = (pathlib.Path(PATH) / directory).resolve()
    if require_build and filename == 'index.html' and not (ui_root / 'index.html').is_file():
        return 503, b"React build unavailable. Build frontend before starting the app.", ["text/plain"]
    file_path = (ui_root / filename).resolve()
    try:
        file_path.relative_to(ui_root)
    except ValueError:
        return 404, b"File not found", ["text/plain"]

    # ---------------#

    ext = file_path.suffix

    extMap = {
        '': 'application/octet-stream',
        '.manifest': 'text/cache-manifest',
        '.html': 'text/html',
        '.png': 'image/png',
        '.jpg': 'image/jpeg',
        '.gif': 'image/gif',
        '.svg':	'image/svg+xml',
        '.css':	'text/css',
        '.js': 'text/javascript',
        '.wasm': 'application/wasm',
        '.json': 'application/json',
        '.xml': 'application/xml',
    }

    if ext not in extMap:
        ext = ""

    conType = extMap[ext]

    # ---------------#

    try:
        with file_path.open(mode='rb') as file:
            return 200, file.read(), [conType]
    except (OSError, ValueError):
        return 404, b"File not found", ["text/plain"]


def ui(url, body=''):
    return _serve_ui_file(url, '/ui/', 'frontend/dist', require_build=True)


def legacy_ui(url, body=''):
    # Sibling route keeps existing ../api/ URLs valid under WaziGate's prefix.
    return _serve_ui_file(url, '/legacy-ui/', 'ui')


usock.routerGET("/legacy-ui/(.*)", legacy_ui)


usock.routerGET("/ui/(.*)", ui)
usock.routerPOST("/ui/(.*)", ui)

# ------------------#

# Cleans python and pycaret logs


class LogCleanerThread(threading.Thread):
    def __init__(self, file_path, age_limit_days=90, check_interval=86400, name=None):
        super().__init__(name=name)
        self.file_path = file_path
        self.age_limit_days = age_limit_days
        self.check_interval = check_interval
        self.stop_thread = threading.Event()

    def clean_log(self):
        """Clears log file if it is older than the age limit."""
        print(f"[{self.name}] Checking log file: {self.file_path}")
        if os.path.exists(self.file_path):
            last_modified_time = datetime.fromtimestamp(
                os.path.getmtime(self.file_path))
            if datetime.now() - last_modified_time > timedelta(days=self.age_limit_days):
                open(self.file_path, 'w').close()  # Clear the file contents
                print(f"[{self.name}] {self.file_path} has been cleaned.")
            else:
                print(f"[{self.name}] {self.file_path} is not old enough to clean.")
        else:
            print(f"[{self.name}] Log file does not exist: {self.file_path}")

    def run(self):
        while not self.stop_thread.is_set():
            self.clean_log()
            if self.stop_thread.wait(self.check_interval):
                break

    def stop(self):
        self.stop_thread.set()

# setup function for log cleaner => TODO: changed function WITHOUT TESTING IT!!!!!!!!!!!!!!!!!
# Bound logs.log by size via rotation. Age-based cleanup cannot bound an actively
# written log (its mtime stays recent), so rotation is the real cap here. Configured
# once on the root logger; pycaret's basicConfig call is then a no-op (root has a handler).


def setup_logging():
    """Install one bounded, key-value production log handler."""
    root = logging.getLogger()
    if any(getattr(handler, "_irrigation_handler", False) for handler in root.handlers):
        return
    try:
        handler = RotatingFileHandler(
            "logs.log", maxBytes=30 * 1024 * 1024, backupCount=1)
        file_error = None
    except OSError as exc:
        # Read-only or host-owned volumes must not hide startup diagnostics.
        handler = logging.StreamHandler()
        file_error = exc
    handler._irrigation_handler = True
    handler.setFormatter(logging.Formatter(
        "%(asctime)s level=%(levelname)s logger=%(name)s message=%(message)s"))
    root.setLevel(logging.INFO)
    root.addHandler(handler)
    if file_error is not None:
        root.warning("file_logging_unavailable error=%s", file_error)
    # runtime-effective even after pycaret is already imported
    logging.getLogger("pycaret").setLevel(logging.WARNING)


def schedule_log_cleanup():
    logs_to_clean = [
        ("logs.log", 90),       # Python log file
        ("python_logs.log", 90)  # Docker log file
    ]

    # Start a thread for each log file
    cleaners = []
    for log_path, age_limit in logs_to_clean:
        thread_name = f"LogCleaner-{os.path.basename(log_path)}"
        cleaner = LogCleanerThread(
            file_path=log_path, age_limit_days=age_limit, name=thread_name)
        cleaner.daemon = True  # Run thread in the background
        cleaner.start()
        cleaners.append(cleaner)
    return cleaners


class ModelCleanerThread(threading.Thread):
    def __init__(self, file_paths, dir_globs=None, file_globs=None,
                 interval_days=7, name="ModelCleaner"):
        super().__init__(name=name)
        # file_paths: folders to walk, pruning old FILES but keeping the folder tree
        self.file_paths = file_paths if isinstance(
            file_paths, list) else [file_paths]
        # dir_globs: glob patterns whose WHOLE matching folders are deleted once old
        self.dir_globs = dir_globs or []
        # file_globs: glob patterns whose matching FILES are pruned (folder kept)
        self.file_globs = file_globs or []
        self.interval_days = interval_days
        self.daemon = True
        self.stop_event = threading.Event()

    def run(self):
        while not self.stop_event.is_set():
            for folder in self.file_paths:
                # prune files, keep tree
                delete_old_files(folder)
            for pattern in self.dir_globs:
                # delete whole scratch dirs
                delete_old_dirs(pattern, TMP_DIR_CLEANUP_DAYS)
            for pattern in self.file_globs:
                # prune specific files
                delete_old_glob_files(pattern)
            if self.stop_event.wait(self.interval_days * 24 * 3600):
                break

    def stop(self):
        self.stop_event.set()

# Deletes files older than the threshold from the specified folder and its subfolders.


def delete_old_files(folder_path):
    current_time = time.time()
    threshold_time = current_time - THRESHOLD_DAYS_CLEANUP * 24 * 60 * 60
    protected = set()
    if pathlib.Path(folder_path).name == "models":
        # Never prune active/rollback artifacts referenced by model manifests.
        for manifest_path in pathlib.Path(folder_path).glob("*/model_manifest.json"):
            protected.add(manifest_path.resolve())
            try:
                manifest = json.loads(
                    manifest_path.read_text(encoding="utf-8"))
                for generation in (manifest.get("active"), manifest.get("previous")):
                    for artifact in (generation or {}).get("artifacts", []):
                        protected.add(pathlib.Path(artifact).resolve())
            except (OSError, ValueError, TypeError):
                logging.getLogger(__name__).exception(
                    "Invalid model manifest during cleanup: %s", manifest_path)

    # Traverse the directory, including subdirectories
    for root, _, files in os.walk(folder_path):
        for file_name in files:
            # Skip .gitkeep, .gitignore and readme files
            if file_name in {".gitkeep", ".gitignore", "README.md"}:
                continue

            file_path = os.path.join(root, file_name)
            if pathlib.Path(file_path).resolve() in protected:
                continue
            # Check if the file is older than the threshold
            if os.path.isfile(file_path) and os.path.getmtime(file_path) < threshold_time:
                try:
                    os.remove(file_path)
                    print(f"Deleted old file: {file_path}")
                except Exception as e:
                    print(f"Error deleting file {file_path}: {e}")

# Deletes WHOLE folders matching a glob once older than age_days (per-run scratch dirs).
# Uses glob.glob because os.walk does NOT expand '*' - passing "tmp/tuning_*" to os.walk
# silently matches nothing, which is why the old tmp cleanup never ran.


def delete_old_dirs(pattern, age_days=THRESHOLD_DAYS_CLEANUP):
    threshold_time = time.time() - age_days * 24 * 60 * 60
    for path in glob.glob(pattern):
        if os.path.isdir(path) and os.path.getmtime(path) < threshold_time:
            try:
                shutil.rmtree(path)
                print(f"Deleted old dir: {path}")
            except Exception as e:
                print(f"Error deleting dir {path}: {e}")

# Deletes only the files matching a glob (for folders shared with data we must keep,
# e.g. data/debug holds datasets alongside cache files - never rmtree that folder).


def delete_old_glob_files(pattern, age_days=THRESHOLD_DAYS_CLEANUP):
    threshold_time = time.time() - age_days * 24 * 60 * 60
    for file_path in glob.glob(pattern):
        if os.path.isfile(file_path) and os.path.getmtime(file_path) < threshold_time:
            try:
                os.remove(file_path)
                print(f"Deleted old file: {file_path}")
            except Exception as e:
                print(f"Error deleting file {file_path}: {e}")

# setup function for model cleaner


def schedule_model_cleanup(file_paths, dir_globs=None, file_globs=None, interval_days=7):
    """
    Periodically prunes old files/folders every interval_days.
    """
    cleaner = ModelCleanerThread(
        file_paths, dir_globs, file_globs, interval_days)
    cleaner.start()

    return cleaner


def stop_background_workers(plots, cleaners=(), join_timeout=30):
    """Signal plot and maintenance workers, then wait briefly for shutdown."""
    threads = list(cleaners)
    for plot in plots.values():
        for name in ("prediction_thread", "training_thread"):
            worker = getattr(plot, name, None)
            if worker is not None and worker.is_alive():
                worker.stop()
                threads.append(worker)
    for worker in threads:
        if worker.is_alive():
            worker.join(timeout=join_timeout)

# Get URL of API from .env file => TODO: better with try catch than locals, getenv can still stop backend


def getApiUrl(url, body):
    url = NetworkUtils.ApiUrl

    if url not in (None, ''):
        parsed = urlparse(url)
        # Never expose HTTP basic-auth/user-info credentials to browser code.
        # Preserve the endpoint itself for compatibility with this legacy API.
        safe_netloc = parsed.netloc.rsplit('@', 1)[-1]
        data = parsed._replace(netloc=safe_netloc).geturl()
        status_code = 200
    else:
        data = False,
        status_code = 400

    response = {
        "data": data,
        "status_code": status_code
    }

    return status_code, bytes(json.dumps(response), "utf8"), []


usock.routerGET("/api/getApiUrl", getApiUrl)

# Currently choosen plot in UI


def setPlot(url, body):
    # Parse the query parameters from Body
    # Preserve blank values so clearing an editable setting is intentional.
    parsed_data = parse_qs(body.decode('utf-8'), keep_blank_values=True)

    identifier = parsed_data.get(
        'plot_id', parsed_data.get('currentPlot', [None]))[0]
    try:
        plot_manager.setPlot(identifier)
        current = plot_manager.getCurrentPlot()
        payload = {"status": "ok", "plot_id": current.stable_id,
                   "currentPlot": current.tab_number}
        return 200, bytes(json.dumps(payload), "utf8"), []
    except (KeyError, TypeError, ValueError) as exc:
        return 404, bytes(json.dumps({"status": "error", "error": str(exc)}), "utf8"), []


usock.routerPOST("/api/setPlot", setPlot)

# When Page is reloaded it will return formerly loaded plots


def getPlots(url, body):
    with plot_manager._lock:
        # Call function in plot manager
        plots = plot_manager.getPlots()

        # Create array with names of tabs to return to frontend
        tab_name_array = []
        # for plot in plots:
        for i in range(1, len(plots)+1, 1):
            try:
                tab_name_array.append(plots[i].user_given_name)
            except KeyError:
                continue

        # Include the currently selected plot for the UI to avoid an extra request
        try:
            current_plot_number = getattr(
                plot_manager.getCurrentPlot(), 'tab_number', None)
        except Exception:
            current_plot_number = None

        registry = plot_manager.registrySnapshot()
        response = {
            "tabnames": tab_name_array,
            "currentPlot": current_plot_number,
            "current_plot_id": registry["current_plot_id"],
            "registry_revision": registry["registry_revision"],
            "farm": registry["farm"],
            "plots": registry["plots"],
            "status_code": 200
        }

        return response["status_code"], bytes(json.dumps(response), "utf8"), []

usock.routerGET("/api/getPlots", getPlots)

# Add a plot during runtine TODO: finish


def _creation_response(body, parser, create):
    headers = ['application/json']
    try:
        request = parser(body)
        result = create(**request)
        return 201, _json_bytes(result), headers
    except CreationRequestError as exc:
        return exc.status, _json_bytes(dict(status='error', code=exc.code,
            error=str(exc), fields=exc.fields)), headers
    except RegistryConflictError as exc:
        return 409, _json_bytes(dict(status='error', code='registry_revision_conflict',
            conflict='registry_revision', error=str(exc))), headers
    except plot_manager.SpatialSetupConflict as exc:
        return 409, _json_bytes(dict(status='error', code=exc.code, error=str(exc))), headers
    except BoundaryValidationError as exc:
        field = 'first_plot.geometry' if parser is parse_farm_creation else 'geometry'
        return 422, _json_bytes(dict(status='error', code=exc.code,
            error=str(exc), fields={field: str(exc)})), headers
    except Exception:
        logging.getLogger(__name__).exception('Spatial creation failed')
        return 500, _json_bytes(dict(status='error', code='creation_failed',
            error='Unable to confirm creation. Reload the farm registry before trying again.')), headers


def validateSetupBoundary(url, body):
    from spatial_creation import validate_creation_boundary
    try:
        result = validate_creation_boundary(body, plot_manager.registrySnapshot())
        return 200, _json_bytes(result), ['application/json']
    except CreationRequestError as exc:
        return exc.status, _json_bytes(dict(code=exc.code, error=str(exc), fields=exc.fields)), ['application/json']


usock.routerPOST('/api/validateSetupBoundary', validateSetupBoundary)


def addPlot(url, body):
    return _creation_response(body, parse_plot_creation, plot_manager.addPlot)


usock.routerPOST("/api/addPlot", addPlot)

# Delete a plot during runtine TODO: ids adjust on remove, API call


def removePlot(url, body):
    # Parse the query parameters from Body
    parsed_data = parse_qs(body.decode('utf-8'), keep_blank_values=True)
    plot_to_be_removed = parsed_data.get(
        'plot_id', parsed_data.get('currentPlot', [None]))[0]

    # Call function in plot manager
    try:
        removed_plot_id, oldfilename = plot_manager.removePlot(
            plot_to_be_removed)
    except KeyError as exc:
        return 404, bytes(json.dumps({"status": "error", "error": str(exc)}), "utf8"), []
    except ValueError as exc:
        return 409, bytes(json.dumps({"status": "error", "error": str(exc)}), "utf8"), []

    response = {
        "plot_id": removed_plot_id,
        "filename": oldfilename,
        "status_code": 200
    }

    return response["status_code"], bytes(json.dumps(response), "utf8"), []


usock.routerPOST("/api/removePlot", removePlot)


def clearFarmData(url, body):
    try:
        request = json.loads(body)
        if not isinstance(request, dict) or set(request) != {'registry_revision', 'confirmation'}:
            raise ValueError('Send the farm revision and confirmation text.')
        result = plot_manager.clearFarmData(**request)
        return 200, _json_bytes(result), []
    except RegistryConflictError as exc:
        return 409, _json_bytes({'error': str(exc)}), []
    except (ValueError, TypeError, UnicodeError) as exc:
        return 400, _json_bytes({'error': str(exc)}), []
    except OSError:
        logging.getLogger(__name__).exception('Farm reset artifact cleanup failed')
        return 500, _json_bytes({'error': 'Farm data could not be completely cleared. Please reload and try again.'}), []


usock.routerPOST('/api/clearFarmData', clearFarmData)


# Get historical sensor values from WaziGates API
def _set_config_update(url, body, currentPlot):
    # The handler pins this resource once; never re-read shared selection here.

    # Parse the query parameters from Body
    parsed_data = parse_qs(body.decode('utf-8'))

    def _get_first(key, default=""):
        return parsed_data.get(key, [default])[0]

    def _parse_float(value, field, errors, min_value=None, max_value=None):
        try:
            num = float(value)
        except (TypeError, ValueError):
            errors[field] = "Must be a number."
            return None
        if min_value is not None and num < min_value:
            errors[field] = f"Must be >= {min_value}."
        if max_value is not None and num > max_value:
            errors[field] = f"Must be <= {max_value}."
        return num

    def _parse_int(value, field, errors, min_value=None, max_value=None):
        try:
            num = int(float(value))
        except (TypeError, ValueError):
            errors[field] = "Must be an integer."
            return None
        if min_value is not None and num < min_value:
            errors[field] = f"Must be >= {min_value}."
        if max_value is not None and num > max_value:
            errors[field] = f"Must be <= {max_value}."
        return num

    # CSV debug sensors are columns in the configured dataset, not physical
    # WaziGate selections. Preserve/discover them when settings are saved.
    if currentPlot.load_data_from_csv:
        # A freshly-created debug plot has no JSON configuration yet.  The
        # old unconditional read_config() call opened that missing file and
        # turned the first Save-all request into an HTTP 500.  Discover the
        # CSV columns independently, then prefer the values submitted by the
        # settings form when the operator has selected them.
        config_exists = bool(
            get_app_state_store().load_plot_config(currentPlot.stable_id) is not None
        )
        if config_exists:
            currentPlot.read_config()
        else:
            try:
                csv_columns = list(pd.read_csv(
                    currentPlot.data_from_csv, nrows=0
                ).columns)
                currentPlot.device_and_sensor_ids_moisture = [
                    col for col in csv_columns if str(col).startswith((
                        "tension", "vwc", "volumetric", "capacitive"
                    ))
                ]
                currentPlot.device_and_sensor_ids_temp = [
                    col for col in csv_columns
                    if str(col).startswith("soil_temp")
                ]
                currentPlot.device_and_sensor_ids_flow = []
            except (OSError, ValueError, pd.errors.ParserError) as exc:
                logging.getLogger(__name__).warning(
                    "Unable to discover debug CSV sensors for plot %s: %s",
                    getattr(currentPlot, "id", "?"), exc,
                )
        selected_moisture = parsed_data.get("selectedOptionsMoisture", [])
        selected_temp = parsed_data.get("selectedOptionsTemp", [])
        selected_flow = parsed_data.get("selectedOptionsFlow", [])
        if selected_moisture:
            currentPlot.device_and_sensor_ids_moisture = selected_moisture
        if selected_temp:
            currentPlot.device_and_sensor_ids_temp = selected_temp
        if selected_flow:
            currentPlot.device_and_sensor_ids_flow = selected_flow
    else:
        currentPlot.device_and_sensor_ids_moisture = parsed_data.get(
            'selectedOptionsMoisture', [])
        currentPlot.device_and_sensor_ids_temp = parsed_data.get(
            'selectedOptionsTemp', [])
        currentPlot.device_and_sensor_ids_flow = parsed_data.get(
            'selectedOptionsFlow', [])
    # Parse JSON

    # Get data from forms
    errors = {}
    name_list = parsed_data.get('name', [])
    currentPlot.user_given_name = name_list[0].strip() if name_list else ""
    if not currentPlot.user_given_name:
        errors["name"] = "Farm name is required."

    currentPlot.zone_name = _get_first(
        'zone_name', currentPlot.user_given_name)
    if not currentPlot.zone_name:
        errors["zone_name"] = "Zone name is required."

    currentPlot.sensor_kind = _get_first('sensor_kind')
    if not currentPlot.sensor_kind:
        errors["sensor_kind"] = "Sensor kind is required."

    gps_raw = _get_first('gps')
    gps_parts = [p.strip() for p in gps_raw.strip().split(",") if p.strip()]
    gps_lat = None
    gps_lon = None
    if len(gps_parts) >= 2:
        gps_lat = _parse_float(gps_parts[0], "gps_latitude", errors, -90, 90)
        gps_lon = _parse_float(
            gps_parts[1], "gps_longitude", errors, -180, 180)
    else:
        errors["gps"] = "GPS must be 'lat, lon'."

    currentPlot.slope = _parse_float(_get_first('slope'), "slope", errors)
    threshold_value = _parse_float(
        _get_first('thres') or ('0' if _get_first('threshold_mode') == 'dynamic' else ''), "threshold", errors)
    currentPlot.threshold_static = threshold_value
    currentPlot.threshold = threshold_value
    threshold_mode_raw = _get_first('threshold_mode', '')
    if not threshold_mode_raw:
        threshold_mode_raw = (
            'dynamic' if _get_first('use_dynamic_threshold', 'false').lower()
            in {'true', '1'} else 'static'
        )
    currentPlot.threshold_mode = threshold_mode_raw.strip().lower()
    if currentPlot.threshold_mode not in {'static', 'dynamic'}:
        errors['threshold_mode'] = "Threshold mode must be static or dynamic."
    if currentPlot.threshold_mode == 'static' and (threshold_value is None or threshold_value <= 0):
        errors['threshold'] = 'Enter a positive static threshold.'
    for field in ('stage_thresholds_cbar', 'stage_depletion_fractions'):
        if field in parsed_data:
            try:
                values = json.loads(_get_first(field, '{}'))
                required = {'pre_emergence', 'development', 'mid_season', 'late_season', 'post_maturity'}
                if not isinstance(values, dict) or (values and set(values) != required):
                    raise ValueError('Provide all four active stages or leave stage calibration empty.')
                if any(not np.isfinite(float(v)) or float(v) <= 0 or
                       (field == 'stage_depletion_fractions' and float(v) >= 1)
                       for v in values.values()):
                    raise ValueError('Stage values must be positive and finite; depletion fractions must be below 1.')
                setattr(currentPlot, field, values)
            except (ValueError, TypeError) as exc:
                errors[field] = str(exc)
    plot_area_raw = parsed_data.get(
        'plot_area_m2', parsed_data.get('area', []))
    area_unit = _get_first('area_unit', getattr(
        currentPlot, 'area_unit', 'm2'))
    area_factors = {'m2': 1.0, 'ha': 10000.0, 'acre': 4046.8564224}
    if area_unit not in area_factors:
        errors['area_unit'] = "Area unit must be m2, ha, or acre."
    if plot_area_raw and str(plot_area_raw[0]).strip() != '':
        entered_area = _parse_float(
            plot_area_raw[0], "plot_area_m2", errors, 0.0)
        currentPlot.plot_area_m2 = (
            entered_area * area_factors.get(area_unit, 1.0)
            if entered_area is not None else None)
    else:
        currentPlot.plot_area_m2 = float(
            getattr(currentPlot, 'plot_area_m2', 0.0))
    currentPlot.application_efficiency = _parse_float(
        _get_first('application_efficiency', getattr(
            currentPlot, 'application_efficiency', 0.85)),
        "application_efficiency", errors, 0.01, 1.0)
    currentPlot.effective_rainfall_fraction = _parse_float(
        _get_first('effective_rainfall_fraction', getattr(
            currentPlot, 'effective_rainfall_fraction', 0.80)),
        "effective_rainfall_fraction", errors, 0.01, 1.0)
    currentPlot.irrigation_type = parsed_data.get(
        'irrigation_type', [getattr(currentPlot, 'irrigation_type', 'unknown')]
    )[0] or 'unknown'
    currentPlot.irrigation_mode = parsed_data.get(
        'irrigation_mode', [actuation.resolve_irrigation_mode(currentPlot)]
    )[0]
    if currentPlot.irrigation_mode not in {
            'automatic', 'approval_required', 'manual', 'advisory_only'}:
        errors['irrigation_mode'] = "Unsupported irrigation mode."
    currentPlot.look_ahead_time = _parse_float(
        _get_first('lookahead'), "look_ahead_time", errors, 0.0)

    # Optional lower bound for training; blank retains automatic discovery.
    currentPlot.start_date = parse_qs(body.decode('utf-8'), keep_blank_values=True).get(
        'start', [getattr(currentPlot, 'start_date', '')])[0].strip()
    try:
        from training_data_policy import training_history_start
        training_history_start(currentPlot.start_date, timezone_name=TimeUtils.for_plot(currentPlot))
    except (ValueError, TypeError) as exc:
        errors["start_date"] = str(exc)

    currentPlot.period = _parse_int(_get_first('period'), "period", errors, 1)
    currentPlot.soil_type = _get_first('soil')
    if not currentPlot.soil_type:
        errors["soil_type"] = "Soil type is required."
    soil_texture_raw = parsed_data.get('soil_texture_class', [None])[0]
    try:
        currentPlot.soil_texture_class = int(soil_texture_raw)
    except (TypeError, ValueError):
        currentPlot.soil_texture_class = getattr(
            currentPlot, 'soil_texture_class', None)
    currentPlot.permanent_wilting_point = _parse_float(
        _get_first('pwp'), "permanent_wilting_point", errors, 0)
    currentPlot.field_capacity_upper = _parse_float(
        _get_first('fcu'), "field_capacity_upper", errors, 0)
    currentPlot.field_capacity_lower = _parse_float(
        _get_first('fcl'), "field_capacity_lower", errors, 0)
    currentPlot.saturation = _parse_float(
        _get_first('sat'), "saturation", errors, 0)
    for field in ('permanent_wilting_point', 'field_capacity_upper',
                  'field_capacity_lower', 'saturation'):
        value = getattr(currentPlot, field)
        if value is not None and not np.isfinite(value):
            errors[field] = 'Must be a finite number.'
    try:
        currentPlot.soil_calibration = json.loads(_get_first('soil_calibration',
                                                             json.dumps(getattr(currentPlot, 'soil_calibration', {}))))
        if not isinstance(currentPlot.soil_calibration, dict):
            raise ValueError('Calibration must be an object')
    except (TypeError, ValueError) as exc:
        errors['soil_calibration'] = str(exc)
        currentPlot.soil_calibration = {}
    currentPlot.crop_type = _get_first(
        'crop_type', getattr(currentPlot, 'crop_type', ''))
    if currentPlot.crop_type:
        from crops import CROP_PARAMS
        if currentPlot.crop_type not in CROP_PARAMS:
            errors["crop_type"] = (
                "Select a supported crop from the crop library.")
    currentPlot.planting_date = _get_first(
        'planting_date', getattr(currentPlot, 'planting_date', ''))
    try:
        currentPlot.planting_date = validate_planting_date(currentPlot.crop_type, currentPlot.planting_date)
    except ValueError as exc:
        errors['planting_date'] = str(exc)

    def _extract_coords(plot):
        gps = getattr(plot, 'gps_info', None)
        if isinstance(gps, dict):
            lat = gps.get('latitude', gps.get('lattitude'))
            lon = gps.get('longitude')
            try:
                return float(lat), float(lon)
            except (TypeError, ValueError):
                return None
        return None

    if currentPlot.user_given_name and gps_lat is not None and gps_lon is not None:
        for pid, other in plot_manager.getPlots().items():
            if other is currentPlot:
                continue
            other_name = getattr(other, 'user_given_name', '') or ''
            if other_name and other_name.strip().lower() == currentPlot.user_given_name.strip().lower():
                errors["duplicate"] = (
                    f"Plot name already exists (plot {pid})."
                )
                break
            other_coords = _extract_coords(other)
            other_crop = getattr(other, 'crop_type', None)
            if other_coords is not None and other_crop:
                lat2, lon2 = other_coords
                if (
                    abs(lat2 - float(gps_lat)) <= 1e-6
                    and abs(lon2 - float(gps_lon)) <= 1e-6
                    and other_crop == currentPlot.crop_type
                ):
                    errors["duplicate"] = (
                        f"Plot with same GPS and crop already exists (plot {pid})."
                    )
                    break
    initial_gdd_raw = _get_first(
        'initial_gdd', getattr(currentPlot, 'initial_gdd', 0.0))
    try:
        currentPlot.initial_gdd = float(initial_gdd_raw)
    except (TypeError, ValueError):
        currentPlot.initial_gdd = float(
            getattr(currentPlot, 'initial_gdd', 0.0))
    if currentPlot.irrigation_mode in {'automatic', 'approval_required'}:
        control_label = (
            "Automatic mode" if currentPlot.irrigation_mode == 'automatic'
            else "Approval-required mode")
        if not currentPlot.device_and_sensor_ids_flow:
            errors['actuator'] = f"{control_label} requires a configured actuator."
        elif any(len(str(value).split('/')) != 2 for value in
                 currentPlot.device_and_sensor_ids_flow):
            errors['actuator'] = "Use device-id/actuator-id format."
        if not currentPlot.plot_area_m2 or currentPlot.plot_area_m2 <= 0:
            errors['plot_area_m2'] = (
                f"{control_label} requires plot area to calculate irrigation volume.")

    currentPlot.device_and_sensor_ids_flow_confirmation = parsed_data.get('selectedOptionsFlowConfirmation', [])
    currentPlot.flow_confirmation_mode = _get_first('flow_confirmation_mode', 'event')
    if currentPlot.flow_confirmation_mode not in {'event', 'metered'}:
        if currentPlot.flow_confirmation_mode != 'cumulative':
            errors['flow_confirmation_mode'] = 'Unsupported flow confirmation mode.'
    if currentPlot.irrigation_mode in {'automatic', 'approval_required'} and not currentPlot.device_and_sensor_ids_flow_confirmation and currentPlot.device_and_sensor_ids_flow:
        confirmation = currentPlot.getConfirmationDeviceID(currentPlot.device_and_sensor_ids_flow)
        if confirmation:
            currentPlot.device_and_sensor_ids_flow_confirmation = [confirmation]

    # Get soil water retention curve
    currentPlot.soil_water_retention_curve = _get_first('ret')
    if not currentPlot.soil_water_retention_curve:
        errors["soil_water_retention_curve"] = (
            "Soil water retention curve is required."
        )

    # Create a CSV file-like object from the CSV string
    csv_file = StringIO(currentPlot.soil_water_retention_curve or "")

    # Parse the CSV data into a list of dictionaries
    csv_data = []
    csv_reader = csv.DictReader(csv_file)
    for row in csv_reader:
        csv_data.append(row)
    if not csv_data:
        errors["soil_water_retention_curve"] = (
            "Soil water retention curve must include at least one row."
        )
    if csv_data:
        try:
            from crop_model import _retention_curve_points
            _retention_curve_points(csv_data)
        except ValueError as exc:
            errors['soil_water_retention_curve'] = str(exc)
    if currentPlot.threshold_mode == 'dynamic' and len(csv_data) < 3:
        errors['dynamic_threshold'] = (
            "Dynamic mode requires at least three points in the existing "
            "soil-water retention curve.")
    if csv_data:
        try:
            from soil_calibration import validate_soil_calibration
            validate_soil_calibration(csv_data, currentPlot.field_capacity_lower,
                                      currentPlot.permanent_wilting_point, currentPlot.saturation,
                                      currentPlot.soil_calibration)
        except (TypeError, ValueError) as exc:
            errors['soil_calibration'] = str(exc)

    # Organize the variables into a dictionary
    gps_lat = gps_lat if gps_lat is not None else 0.0
    gps_lon = gps_lon if gps_lon is not None else 0.0
    currentPlot.gps_info = {
        "latitude": gps_lat,
        "longitude": gps_lon,
        "lattitude": gps_lat,
    }
    try:
        currentPlot.timezone = TimeUtils.get_timezone(
            gps_lat, gps_lon) or "UTC"
    except Exception:
        logging.getLogger(__name__).warning(
            "Could not determine timezone for plot %s; using UTC",
            getattr(currentPlot, "id", "?"),
        )
        currentPlot.timezone = "UTC"
    currentPlot.configuration_source = "ui"

    pending_sensors = (
        len(currentPlot.device_and_sensor_ids_moisture) == 0
        or len(currentPlot.device_and_sensor_ids_temp) == 0
    )

    if errors:
        response = {
            "status": "error",
            "message": "Validation failed",
            "errors": errors,
        }
        return 400, bytes(json.dumps(response), "utf8"), []

    # Keep the live object on the same normalized representation that is
    # written to JSON. Leaving the raw CSV string in memory made retention-curve
    # readiness fail until the next process restart.
    currentPlot.soil_water_retention_curve = csv_data

    data = {

        "DeviceAndSensorIdsMoisture": currentPlot.device_and_sensor_ids_moisture,
        "DeviceAndSensorIdsTemp": currentPlot.device_and_sensor_ids_temp,
        "DeviceAndSensorIdsFlow": currentPlot.device_and_sensor_ids_flow,
        "DeviceAndSensorIdsFlowConfirmation": currentPlot.device_and_sensor_ids_flow_confirmation,
        "Flow_confirmation_mode": currentPlot.flow_confirmation_mode,
        "Sensor_kind": currentPlot.sensor_kind,
        "Name": currentPlot.user_given_name,
        "Plot_id": currentPlot.stable_id,
        "Zone_name": getattr(currentPlot, 'zone_name', currentPlot.user_given_name),
        # "Gps_info": {"lattitude": currentPlot.gps_info['lattitude'], "longitude": currentPlot.gps_info['longitude']},
        # "Gps_info": currentPlot.gps_info,
        "Gps_info": {
            "latitude": gps_lat,
            "longitude": gps_lon,
            "lattitude": gps_lat,
        },
        "Enable_experimental_ndre_kc": bool(getattr(
            currentPlot, 'enable_experimental_ndre_kc', False)),
        "Timezone": currentPlot.timezone,
        "Configuration_source": "ui",
        "Scenario_type": getattr(currentPlot, 'scenario_type', 'operational'),
        "Scenario_label": getattr(currentPlot, 'scenario_label', ''),
        "Assumption_notes": getattr(currentPlot, 'assumption_notes', []),
        "Slope": currentPlot.slope,
        "Threshold": getattr(currentPlot, 'threshold_static', currentPlot.threshold),
        "Threshold_mode": currentPlot.threshold_mode,
        "Stage_thresholds_cbar": getattr(currentPlot, 'stage_thresholds_cbar', {}),
        "Stage_depletion_fractions": getattr(currentPlot, 'stage_depletion_fractions', {}),
        "Depletion_fraction": getattr(currentPlot, 'depletion_fraction', None),
        "Threshold_hysteresis_cbar": getattr(currentPlot, 'threshold_hysteresis_cbar', 0.0),
        "Application_efficiency": currentPlot.application_efficiency,
        "Effective_rainfall_fraction": currentPlot.effective_rainfall_fraction,
        "Plot_area_m2": currentPlot.plot_area_m2,
        "Plot_area_unit": area_unit,
        "Irrigation_type": getattr(currentPlot, 'irrigation_type', 'unknown'),
        "Irrigation_mode": actuation.resolve_irrigation_mode(currentPlot),
        "Look_ahead_time": currentPlot.look_ahead_time,
        "Start_date": currentPlot.start_date,
        "Period": currentPlot.period,
        "Soil_type": currentPlot.soil_type,
        "Soil_water_retention_curve": csv_data,  # Use the parsed CSV data
        "PermanentWiltingPoint": currentPlot.permanent_wilting_point,
        "Soil_calibration": getattr(currentPlot, "soil_calibration", {}),
        "FieldCapacityUpper": currentPlot.field_capacity_upper,
        "FieldCapacityLower": currentPlot.field_capacity_lower,
        "Saturation": currentPlot.saturation,
        "Soil_texture_class": getattr(currentPlot, 'soil_texture_class', None),
        "Crop_type": getattr(currentPlot, 'crop_type', ''),
        "Planting_date": getattr(currentPlot, 'planting_date', ''),
        "Harvest_date": getattr(currentPlot, 'harvest_date', None),
        "Initial_gdd": float(getattr(currentPlot, 'initial_gdd', 0.0)),
        "Farm_data_bundle": {

            "crop": {
                "type": getattr(currentPlot, 'crop_type', ''),
                "planting_date": getattr(currentPlot, 'planting_date', ''),
                "initial_gdd": float(getattr(currentPlot, 'initial_gdd', 0.0)),
            },
            "soil": {
                "type": currentPlot.soil_type,
                "texture_class": getattr(currentPlot, 'soil_texture_class', None),
                "threshold_mode": currentPlot.threshold_mode,
                "static_threshold": getattr(currentPlot, 'threshold_static', currentPlot.threshold),
            },
            "sensors": {
                "moisture": currentPlot.device_and_sensor_ids_moisture,
                "temperature": currentPlot.device_and_sensor_ids_temp,
                "flow": currentPlot.device_and_sensor_ids_flow,
            },
            "water_demand": {
                "plot_area_m2": currentPlot.plot_area_m2,
                "application_efficiency": currentPlot.application_efficiency,
                "effective_rainfall_fraction": currentPlot.effective_rainfall_fraction,
                "demand_horizon_hours": currentPlot.look_ahead_time,
            },
            "weather_snapshot": getattr(currentPlot, 'weather_snapshot', None),
            "satellite_snapshot": getattr(currentPlot, 'satellite_snapshot', None),
            "model_snapshot": getattr(currentPlot, 'model_snapshot', None),
        },
        "Pending_sensors": pending_sensors,
        "Pending_sensors_reason": (
            "Missing moisture or temperature sensors"
            if pending_sensors else ""
        )
    }

    currentPlot.area_unit = data["Plot_area_unit"]
    plot_manager.updatePlotMetadata(
        currentPlot.stable_id, currentPlot.user_given_name,
        currentPlot.plot_area_m2, currentPlot.area_unit)

    get_app_state_store().save_plot_config(currentPlot.stable_id, data)
    currentPlot.settings_configured = True

    _trace_event(
        "plot.configuration.saved", currentPlot,
        latitude=gps_lat, longitude=gps_lon,
        moisture_sensors=currentPlot.device_and_sensor_ids_moisture,
        temperature_sensors=currentPlot.device_and_sensor_ids_temp,
        crop=currentPlot.crop_type, planting_date=currentPlot.planting_date,
        threshold_mode=currentPlot.threshold_mode,
        pending_sensors=pending_sensors,
    )

    if pending_sensors:
        response = {
            "status": "pending",
            "message": (
                "Configuration saved, but sensors are pending. "
                "Select moisture and temperature sensors to enable predictions."
            ),
        }
        return 202, bytes(json.dumps(response), "utf8"), []

    response = {
        "status": "ok",
        "message": "Configuration has been successfully saved!",
    }
    sync_sensor_registry_from_plots()
    return 200, bytes(json.dumps(response), "utf8"), []


_CONFIG_UPDATE_FIELDS = (
    "device_and_sensor_ids_moisture", "device_and_sensor_ids_temp",
    "device_and_sensor_ids_flow", "device_and_sensor_ids_flow_confirmation", "flow_confirmation_mode",
    "user_given_name", "zone_name", "sensor_kind", "gps_info",
    "slope", "threshold", "threshold_static", "threshold_mode",
    "stage_thresholds_cbar", "stage_depletion_fractions",
    "application_efficiency", "effective_rainfall_fraction",
    "plot_area_m2", "area_unit", "irrigation_type",
    "irrigation_mode", "look_ahead_time", "start_date", "period",
    "soil_calibration", "soil_type", "soil_texture_class", "permanent_wilting_point",
    "field_capacity_upper", "field_capacity_lower", "saturation",
    "soil_water_retention_curve", "crop_type", "planting_date",
    "initial_gdd", "enable_experimental_ndre_kc",
    "timezone",
    "configuration_source", "settings_configured", "farm_data_bundle",
)


def _settings_request_target(url, body=b""):
    """Resolve one stable resource ID; only legacy reads may omit it."""
    query = parse_qs(urlparse(url).query, keep_blank_values=True)
    form = parse_qs(body.decode("utf-8"), keep_blank_values=True)
    ids = query.get("plot_id", []) + form.get("plot_id", [])
    if ids:
        if any(not value.strip() for value in ids) or len(set(ids)) != 1 or any(
                len(values) > 1 for values in (query.get("plot_id", []), form.get("plot_id", []))):
            raise ValueError("Supply one nonempty, unambiguous plot_id.")
        plot = plot_manager.getPlotByStableId(ids[0])
        return plot, ids[0], True, form
    plot = plot_manager.getCurrentPlot()
    return plot, plot.stable_id, False, form


def _settings_error(status, message, **fields):
    return status, _json_bytes({"status": "error", "message": message, **fields}), []


def setConfig(url, body):
    """Save a pinned resource with an atomic optimistic concurrency check."""
    # Same order as selection/removal: runtime lock, database, registry. Holding
    # the runtime lock also prevents a legacy selection switch during this save.
    with plot_manager._lock:
        try:
            plot, plot_id, explicit, form = _settings_request_target(url, body)
        except (ValueError, UnicodeError):
            return _settings_error(400, "Invalid plot_id or settings form.")
        if plot is None:
            return _settings_error(404, "Unknown plot_id", plot_id=plot_id)
        if not explicit:
            return _settings_error(400, "Settings saves require an explicit plot_id.")
        versions = form.get("config_version", [])
        if len(versions) > 1:
            return _settings_error(400, "Supply one config_version.", plot_id=plot_id)
        if not versions or not versions[0].strip():
            return _settings_error(428, "Reload settings and supply config_version.", plot_id=plot_id)
        if getattr(plot, "currently_training", False):
            return _settings_error(409, "Wait for training to finish before saving settings.", plot_id=plot_id)
        snapshot = {name: copy.deepcopy(getattr(plot, name))
                    for name in _CONFIG_UPDATE_FIELDS if hasattr(plot, name)}
        store = get_app_state_store()
        try:
            with store.transaction():
                version = store.plot_config_version(plot_id)
                if versions and versions[0] != version:
                    return _settings_error(409, "Settings changed since this editor loaded. Reload before saving.",
                                           plot_id=plot_id, conflict="config_version")
                with plot_manager._registry.transaction():
                    response = _set_config_update(url, body, plot)
                    if response[0] >= 400:
                        for name, value in snapshot.items():
                            setattr(plot, name, value)
                    else:
                        payload = json.loads(response[1])
                        payload.update(plot_id=plot_id, config_version=store.plot_config_version(plot_id))
                        response = response[0], _json_bytes(payload), response[2]
                if response[0] < 400:
                    # Return the stored settings with the save, read in the
                    # same transaction: the editor then needs no second
                    # request, so the save finishes with this one response.
                    saved = _return_plot_config(plot)
                    if saved[0] == 200:
                        payload = json.loads(response[1])
                        payload["saved_settings"] = json.loads(saved[1])
                        response = response[0], _json_bytes(payload), response[2]
        except BaseException:
            for name, value in snapshot.items():
                setattr(plot, name, value)
            plot_manager._registry.reload()
            raise
    if response[0] != 200:
        return response
    # Saved settings change the model's inputs: train again in the background.
    started, missing = _start_training_in_background(plot, "settings_saved")
    payload = json.loads(response[1])
    payload["training"] = {"status": started, "missing": missing}
    if started == "started":
        payload["message"] = (
            "Configuration has been successfully saved! Training started in "
            "the background; predictions appear when it finishes.")
    elif started == "missing":
        payload["message"] = (
            "Configuration has been successfully saved! Training not started; "
            "missing: " + ", ".join(missing) + ".")
    return 200, _json_bytes(payload), response[2]


usock.routerPOST("/api/setConfig", setConfig)

# Load config from all file


def getConfigsFromAllFiles():
    for plot in plot_manager.getPlots().values():
        plot.getConfigFromFile()

# Get the config from backend to disply it in frontend settings.html


def returnConfig(url, body):
    with plot_manager._lock:
        try:
            plot, plot_id, _, _ = _settings_request_target(url)
        except (ValueError, UnicodeError):
            return _settings_error(400, "Invalid plot_id.")
        if plot is None:
            return _settings_error(404, "Unknown plot_id", plot_id=plot_id)
        # One database snapshot binds the settings representation and its token.
        with get_app_state_store().transaction():
            response = _return_plot_config(plot)
            payload = json.loads(response[1])
            payload.update(plot_id=plot_id, config_version=get_app_state_store().plot_config_version(plot_id))
            return response[0], _json_bytes(payload), response[2]


def _return_plot_config(currentPlot):
    try:

        # Call the getConfigFromFile function to load variables
        if currentPlot.getConfigFromFile():

            # Check if all necessary plot variables are properly defined
            if not all(isinstance(var, (int, float, str, list, dict)) for var in [
                    currentPlot.device_and_sensor_ids_moisture,
                    currentPlot.device_and_sensor_ids_temp,
                    currentPlot.device_and_sensor_ids_flow,
                    currentPlot.sensor_kind,
                    currentPlot.user_given_name,
                    currentPlot.gps_info,
                    currentPlot.slope,
                    currentPlot.threshold,
                    currentPlot.application_efficiency,
                    currentPlot.effective_rainfall_fraction,
                    currentPlot.plot_area_m2,
                    getattr(currentPlot, 'irrigation_type', 'unknown'),
                    currentPlot.look_ahead_time,
                    currentPlot.start_date,
                    currentPlot.period,
                    currentPlot.permanent_wilting_point,
                    currentPlot.field_capacity_upper,
                    currentPlot.field_capacity_lower,
                    currentPlot.saturation]):

                raise ValueError(
                    "Variables are still missing or of incorrect type after loading from config.")

            training_missing = _training_prerequisites(currentPlot)

            # Construct the response data
            response_data = {

                "DeviceAndSensorIdsMoisture": currentPlot.device_and_sensor_ids_moisture,
                "DeviceAndSensorIdsTemp": currentPlot.device_and_sensor_ids_temp,
                "DeviceAndSensorIdsFlow": currentPlot.device_and_sensor_ids_flow,
        "DeviceAndSensorIdsFlowConfirmation": currentPlot.device_and_sensor_ids_flow_confirmation,
        "Flow_confirmation_mode": currentPlot.flow_confirmation_mode,
                "Sensor_kind": currentPlot.sensor_kind,
                "Name": currentPlot.user_given_name,
                "Plot_id": currentPlot.stable_id,
                        "Zone_name": getattr(currentPlot, 'zone_name', currentPlot.user_given_name),
                "Scenario_type": getattr(currentPlot, 'scenario_type', 'operational'),
                "Scenario_label": getattr(currentPlot, 'scenario_label', ''),
                "Assumption_notes": getattr(currentPlot, 'assumption_notes', []),
                "Gps_info": currentPlot.gps_info,
                "Enable_experimental_ndre_kc": bool(getattr(
                    currentPlot, 'enable_experimental_ndre_kc', False)),
                "Slope": currentPlot.slope,
                "Threshold": getattr(currentPlot, 'threshold_static', currentPlot.threshold),
                "Threshold_mode": getattr(currentPlot, 'threshold_mode', 'static'),
                "Stage_thresholds_cbar": getattr(currentPlot, 'stage_thresholds_cbar', {}),
                "Stage_depletion_fractions": getattr(currentPlot, 'stage_depletion_fractions', {}),
                "Application_efficiency": currentPlot.application_efficiency,
                "Effective_rainfall_fraction": currentPlot.effective_rainfall_fraction,
                "Plot_area_m2": currentPlot.plot_area_m2,
                "Plot_area_unit": getattr(currentPlot, 'area_unit', 'm2'),
                "Irrigation_type": getattr(currentPlot, 'irrigation_type', 'unknown'),
                "Irrigation_mode": actuation.resolve_irrigation_mode(currentPlot),
                "Look_ahead_time": currentPlot.look_ahead_time,
                "Start_date": currentPlot.start_date,
                "Period": currentPlot.period,
                "Soil_type": currentPlot.soil_type,
                "Soil_water_retention_curve": currentPlot.soil_water_retention_curve,
                "PermanentWiltingPoint": currentPlot.permanent_wilting_point,
                "Soil_calibration": getattr(currentPlot, "soil_calibration", {}),
                "FieldCapacityUpper": currentPlot.field_capacity_upper,
                "FieldCapacityLower": currentPlot.field_capacity_lower,
                "Saturation": currentPlot.saturation,
                "Soil_texture_class": getattr(currentPlot, 'soil_texture_class', None),
                "Crop_type": getattr(currentPlot, 'crop_type', ''),
                "Planting_date": getattr(currentPlot, 'planting_date', ''),
                "Harvest_date": getattr(currentPlot, 'harvest_date', None),
                "Initial_gdd": float(getattr(currentPlot, 'initial_gdd', 0.0)),
                "Farm_data_bundle": getattr(currentPlot, 'farm_data_bundle', None),
                "Training_readiness": {
                    "ready": not training_missing,
                    "missing": training_missing,
                    "data_source": (
                        "csv" if currentPlot.load_data_from_csv else "gateway"
                    ),
                },
            }

            # If all is good, return a 200 status code and the data
            response = {
                "data": response_data,
                "status_code": 200
            }
            return 200, bytes(json.dumps(response), "utf8"), []
        else:
            error_response = {
                "error": "No config data present. Perform configuration.",
                "status_code": 400
            }
            return 400, bytes(json.dumps(error_response), "utf8"), []

    except ValueError as ve:
        # Return a 400 error for missing or invalid data
        error_response = {
            "error": "An Value error occured: " + str(ve),
            "status_code": 400
        }
        return 400, bytes(json.dumps(error_response), "utf8"), []

    except Exception as e:
        # Return a 500 error for any other internal server error
        error_response = {
            "error": "An unexpected error occurred: " + str(e),
            "status_code": 500
        }

        return 500, bytes(json.dumps(error_response), "utf8"), []


usock.routerGET("/api/returnConfig", returnConfig)


def checkConfigPresent(url, body):
    if get_app_state_store().load_plot_config(plot_manager.getCurrentPlot().stable_id) is not None:
        currentPlot = plot_manager.getCurrentPlot()
        currentPlot.getConfigFromFile()
        response_data = {"config_present": True}
        status_code = 200
    else:
        response_data = {"config_present": False}
        status_code = 404

    response = {
        "data": response_data,
        "status_code": status_code
    }

    return status_code, bytes(json.dumps(response), "utf8"), []


usock.routerGET("/api/checkConfigPresent", checkConfigPresent)

# Called on page load->important for checkActiveIrrigation


def checkActiveIrrigation(url, body):
    currentPlot = plot_manager.getCurrentPlot()
    config_present = bool(currentPlot.getConfigFromFile())
    response_data = {
        "activeIrrigation": bool(
            config_present and currentPlot.device_and_sensor_ids_flow),
    }
    status_code = 200

    response = {
        "data": response_data,
        "status_code": status_code
    }

    return status_code, bytes(json.dumps(response), "utf8"), []


usock.routerGET("/api/checkActiveIrrigation", checkActiveIrrigation)

# From key-value to series


def extract_and_format(data, key, datatype):
    values = []
    for items in data:
        for item in items:
            if datatype == "str":
                values.append(str(item[key]))
            elif datatype == "float":
                values.append(float(item[key]))

    return values


def group_sensor_data(
    sensor_lists,
    agg_func=lambda vals: sum(vals)/len(vals),
    resample_interval="30T",
    timezone_name="UTC",
):
    """
    Given a list of sensor-lists (each a list of {'time':…, 'value':…}),
    return two lists:
      - sorted timestamps (strings)
      - aggregated values (floats) per timestamp
    agg_func receives the list of values for that timestamp.
    """
    bucket = defaultdict(list)
    for series in sensor_lists:
        for rec in series:
            # normalize time strings if you want
            t = rec['time']
            bucket[t].append(rec['value'])

    # sort timestamps chronologically
    timestamps = sorted(bucket.keys(), key=lambda t: parser.isoparse(t))
    values = [agg_func(bucket[t]) for t in timestamps]

    # Convert to timezone-aware datetime index in UTC
    df = pd.DataFrame({"value": values})
    df.index = pd.to_datetime(timestamps, utc=True)  # force UTC

    # Resampling
    df = df.resample(resample_interval).mean().dropna()

    # Convert using the requesting plot's timezone; never shared mutable state.
    df.index = df.index.tz_convert(timezone_name)

    # Convert back to lists
    resampled_timestamps = df.index.strftime("%Y-%m-%dT%H:%M:%S").tolist()
    resampled_values = df["value"].tolist()

    return resampled_timestamps, resampled_values


# def interpolate_list(data_list):
#     data = np.array(data_list, dtype=float)

#     # Find indices where values are not NaN
#     not_nan = np.where(~np.isnan(data))[0]
#     nan = np.where(np.isnan(data))[0]

#     if len(nan) == 0 or len(not_nan) < 2:
#         return data.tolist()

#     # Interpolate
#     data[nan] = np.interp(nan, not_nan, data[not_nan])
#     return data.tolist()

def interpolate_list_with_limit(data_list, max_gap=10):
    data = np.array(data_list, dtype=float)
    n = len(data)

    isnan = np.isnan(data)
    result = data.copy()

    start = None

    for i in range(n):
        if isnan[i]:
            if start is None:
                start = i
        else:
            if start is not None:
                end = i
                gap_len = end - start
                if gap_len <= max_gap and start > 0:
                    # Interpolate between data[start - 1] and data[end]
                    x = [start - 1, end]
                    y = [data[start - 1], data[end]]
                    interp_vals = np.interp(range(start, end), x, y)
                    result[start:end] = interp_vals
                # else leave as NaN
                start = None

    return result.tolist()


def smooth_outliers(data_list, window=2, threshold=0.5):
    data = data_list.copy()

    for i in range(len(data)):
        # Define window bounds
        start = max(0, i - window)
        end = min(len(data), i + window + 1)

        # Get neighboring values excluding current
        neighbors = [data[j] for j in range(start, end) if j != i]

        if len(neighbors) < 2:
            continue  # Not enough context

        local_avg = sum(neighbors) / len(neighbors)

        # If current value deviates significantly, replace it
        if abs(data[i] - local_avg) > threshold:
            data[i] = local_avg

    return data

# From key-value to series for CSV


def extract_and_format_csv(data, key):
    values = []

    # Collect all columns that start with the given key
    for col in data:
        if col.startswith(key):
            values.append(data[col].tolist())

    amount_series = len(values)
    reduced_values = []

    # Iterate row-wise
    for i in range(len(values[0])):
        sum_vals = 0
        count = 0

        for j in range(amount_series):
            val = values[j][i]
            if not np.isnan(val):
                sum_vals += val
                count += 1

        # Append average if we have valid values, else np.nan
        reduced_values.append(sum_vals / count if count > 0 else np.nan)

    # Fill missing values first
    filled_series = interpolate_list_with_limit(reduced_values)

    # Then smooth suspicious values
    smoothed = smooth_outliers(filled_series)

    final = [smoothed[0]]  # initialize
    for i in range(1, len(smoothed)):
        final.append(smoothed[i] if not np.isnan(smoothed[i]) else final[-1])

    return final


def irrigateManually(url, body):
    request_values = parse_qs(body.decode('utf-8'))
    currentPlot = plot_manager.getCurrentPlot()
    mode = actuation.resolve_irrigation_mode(currentPlot)
    if mode == "advisory_only" or not actuation._has_actuator_support(currentPlot):
        return 400, bytes(json.dumps({"status": "error", "message": "Manual irrigation is disabled for advisory-only plots or plots without an actuator."}), "utf8"), []
    recommendation = actuation.get_irrigation_recommendation(currentPlot)
    if not (recommendation.get("action") or {}).get("should_irrigate", False):
        return 409, bytes(json.dumps({
            "status": "not_required",
            "message": "The current crop-water recommendation does not require irrigation."
        }), "utf8"), []
    amount = (recommendation.get("water") or {}).get(
        "recommended_volume_m3")
    try:
        amount = float(amount)
    except (TypeError, ValueError):
        amount = 0.0
    if not np.isfinite(amount) or amount <= 0:
        return 400, bytes(json.dumps({
            "status": "error",
            "message": (
                "Calculated irrigation volume is unavailable or zero. "
                "Check plot area, ET0, rainfall, and demand settings.")
        }), "utf8"), []

    request_key = request_values.get('idempotency_key', [None])[0]
    if not request_key:
        request_key = f"manual:{currentPlot.stable_id}:{amount}:{pd.Timestamp.now(tz='UTC').floor('min').isoformat()}"
    initial_status = "pending_approval" if mode == "approval_required" else "approved"
    operation, created = get_operations_store().create_operation(
        idempotency_key=request_key, plot_id=currentPlot.stable_id,
        plot_name=currentPlot.user_given_name,
        source="manual", mode=mode, status=initial_status, amount_m3=amount)
    if not created:
        return 200, bytes(json.dumps({"status": "duplicate", "operation": operation}), "utf8"), []
    if mode == "approval_required":
        return 202, bytes(json.dumps({"status": "pending_approval", "operation": operation}), "utf8"), []

    response = actuation.execute_operation_command(currentPlot, operation)
    updated = get_operations_store().get_operation(operation["operation_id"])
    if not response:
        return 400, bytes(json.dumps({"status": "error", "message": "Irrigation command failed.", "operation": updated}), "utf8"), []
    return 200, bytes(json.dumps({"status": "success", "amount": amount,
                                 "operation": updated}), "utf8"), []


usock.routerPOST("/api/irrigateManually", irrigateManually)


def getPumpControl(url, body):
    requested_id = parse_qs(urlparse(url).query).get('plot_id', [None])[0]
    plot = _plot_by_stable_id(requested_id) if requested_id else None
    if plot is None:
        return 404, _json_bytes({'message': 'Select a valid plot.'}), []
    import pump_control
    return 200, _json_bytes(pump_control.status(plot)), []


def pumpControl(url, body):
    try:
        values = parse_qs(body.decode('utf-8'))
    except UnicodeError:
        return 400, _json_bytes({'message': 'Invalid pump request.'}), []
    plot_id = values.get('plot_id', [None])[0]
    plot = _plot_by_stable_id(plot_id) if plot_id else None
    if plot is None:
        return 404, _json_bytes({'message': 'Select a valid plot.'}), []
    import pump_control
    code, payload = pump_control.command(
        plot, values.get('state', [''])[0], values.get('amount', [None])[0],
        values.get('idempotency_key', [None])[0])
    return code, _json_bytes(payload), []


usock.routerGET("/api/getPumpControl", getPumpControl)
usock.routerPOST("/api/pumpControl", pumpControl)


def _plot_by_stable_id(plot_id):
    return plot_manager.getPlotByStableId(plot_id)


def listOperations(url, body):
    query = parse_qs(urlparse(url).query)
    def first(key, default=None): return query.get(key, [default])[0]
    try:
        limit = int(first("limit", 100))
    except (TypeError, ValueError):
        return 400, bytes(json.dumps({"error": "limit must be an integer"}), "utf8"), []
    registry = plot_manager.registrySnapshot()
    operations = get_operations_store().list_operations(
        plot_id=first("plot_id"), status=first("status"),
        search=first("search"), limit=limit)
    return 200, bytes(json.dumps({"operations": operations, "count": len(operations)}), "utf8"), []


usock.routerGET("/api/operations", listOperations)


def operationEvents(url, body):
    query = parse_qs(urlparse(url).query)
    operation_id = query.get("operation_id", [None])[0]
    if not operation_id:
        return 400, bytes(json.dumps({"error": "operation_id is required"}), "utf8"), []
    return 200, bytes(json.dumps({"events": get_operations_store().events(operation_id)}), "utf8"), []


usock.routerGET("/api/operationEvents", operationEvents)


def createIrrigationSchedule(url, body):
    values = parse_qs(body.decode("utf-8"))
    def first(key, default=None): return values.get(key, [default])[0]
    plot_id = first("plot_id", getattr(
        plot_manager.getCurrentPlot(), "stable_id", None))
    plot = _plot_by_stable_id(plot_id)
    if plot is None:
        return 404, bytes(json.dumps({"error": "Unknown plot_id"}), "utf8"), []
    try:
        amount = float(first("amount_m3"))
        if not np.isfinite(amount) or amount <= 0:
            raise ValueError(
                "Irrigation amount must be finite and greater than zero")
        planned_start = pd.Timestamp(first("planned_start"))
        if pd.isna(planned_start):
            raise ValueError(
                "planned_start is required and must be a valid timestamp")
        planned_end_raw = first("planned_end")
        planned_end = pd.Timestamp(
            planned_end_raw) if planned_end_raw else None
        if planned_end is not None and pd.isna(planned_end):
            raise ValueError("planned_end must be a valid timestamp")
        if planned_end is not None and planned_end <= planned_start:
            raise ValueError("planned_end must be after planned_start")
        mode = actuation.resolve_irrigation_mode(plot)
        status = "pending_approval" if mode == "approval_required" else "planned"
        key = first("idempotency_key",
                    f"schedule:{plot_id}:{planned_start.isoformat()}:{amount}")
        operation, created = get_operations_store().create_operation(
            idempotency_key=key, plot_id=plot_id,
            plot_name=plot.user_given_name, source="schedule", mode=mode,
            status=status, amount_m3=amount, planned_start=planned_start.isoformat(),
            planned_end=planned_end.isoformat() if planned_end is not None else None)
    except (TypeError, ValueError) as exc:
        return 400, bytes(json.dumps({"error": str(exc)}), "utf8"), []
    return (201 if created else 200), bytes(json.dumps({"operation": operation,
                                                        "created": created}), "utf8"), []


usock.routerPOST("/api/irrigationSchedules", createIrrigationSchedule)


def approveIrrigation(url, body):
    values = parse_qs(body.decode("utf-8"))
    operation_id = values.get("operation_id", [None])[0]
    store = get_operations_store()
    try:
        operation, changed = store.transition(operation_id, "approved",
                                              {"actor": "farm_owner"})
    except KeyError as exc:
        return 404, bytes(json.dumps({"error": str(exc)}), "utf8"), []
    except ValueError as exc:
        return 409, bytes(json.dumps({"error": str(exc)}), "utf8"), []
    if not changed:
        return 200, bytes(json.dumps({"operation": operation, "duplicate": True}), "utf8"), []
    if actuation.schedule_window_error(operation) == 'schedule_not_due':
        return 200, bytes(json.dumps({"operation": operation,
                                     "message": "Approved and waiting for its scheduled start."}), "utf8"), []
    plot = _plot_by_stable_id(operation["plot_id"])
    if plot is None or not actuation._has_actuator_support(plot):
        operation = store.transition(operation_id, "failed",
                                     {"error": "plot_or_actuator_unavailable"})[0]
        return 409, bytes(json.dumps({"operation": operation}), "utf8"), []
    response = actuation.execute_operation_command(plot, operation)
    updated = store.get_operation(operation_id)
    return (200 if response else 409), bytes(json.dumps({"operation": updated}), "utf8"), []


usock.routerPOST("/api/approveIrrigation", approveIrrigation)


def declineIrrigation(url, body):
    values = parse_qs(body.decode("utf-8"))
    operation_id = values.get("operation_id", [None])[0]
    try:
        operation, changed = get_operations_store().transition(
            operation_id, "declined", {"actor": "farm_owner",
                                       "reason": values.get("reason", [""])[0]})
        return 200, bytes(json.dumps({"operation": operation,
                                     "duplicate": not changed}), "utf8"), []
    except KeyError as exc:
        return 404, bytes(json.dumps({"error": str(exc)}), "utf8"), []
    except ValueError as exc:
        return 409, bytes(json.dumps({"error": str(exc)}), "utf8"), []


usock.routerPOST("/api/declineIrrigation", declineIrrigation)


def _today_for_farm(registry):
    from zoneinfo import ZoneInfo
    return datetime.now(ZoneInfo(registry['farm'].get('timezone') or 'UTC')).date().isoformat()


def getTodaysPlan(url, body):
    query = parse_qs(urlparse(url).query)
    registry = plot_manager.registrySnapshot()
    farm = registry['farm']
    today = query.get('date', [_today_for_farm(registry)])[0]
    try:
        operations = get_operations_store().list_operations(
            today=today, timezone_name=farm.get("timezone") or "UTC", limit=500)
    except ValueError as exc:
        return 400, bytes(json.dumps({"error": str(exc)}), "utf8"), []
    from irrigation_plan import irrigation_plan, planned_water_total
    operations = irrigation_plan(operations)
    total = planned_water_total(operations)
    return 200, bytes(json.dumps({"date": today,
                                 "planned_water_m3": total,
                                  "operations": operations}), "utf8"), []


usock.routerGET("/api/todaysIrrigationPlan", getTodaysPlan)


def getActiveAlerts(url, body):
    alerts = get_operations_store().active_alerts()
    return 200, _json_bytes({'alerts': alerts, 'count': len(alerts)}), []


usock.routerGET("/api/activeAlerts", getActiveAlerts)


def _ui_read_key(plot):
    import hashlib
    config = get_app_state_store().load_plot_config(plot.stable_id)
    fields = ('crop_type', 'planting_date', 'harvest_date', 'gps_info', 'plot_area_m2',
              'timezone', 'initial_gdd', 'forecast_horizon_days', 'threshold_mode', 'threshold_static')
    pipeline = getattr(plot, 'pipeline_result', None)
    replay = None
    if getattr(plot, 'load_data_from_csv', False):
        module = _debug_replay_module()
        replay = module.state(plot) if module else None
    source = [config, {name: getattr(plot, name, None) for name in fields},
              getattr(plot, 'farm_gps_info', None), getattr(plot, 'farm_timezone', None),
              NetworkUtils.ApiUrl, id(pipeline), getattr(pipeline, 'calculated_at', None),
              str(replay.get('now')) if replay else None,
              pd.Timestamp.now(tz=TimeUtils.for_plot(plot)).date().isoformat()]
    return plot.stable_id, hashlib.sha256(json.dumps(source, sort_keys=True, default=str).encode()).hexdigest()


def _ui_recommendation(plot):
    # A new plot has no irrigation decision; computing a whole crop season
    # merely to report that fact must never delay the dashboard.
    pipeline = getattr(plot, 'pipeline_result', None)
    if pipeline is None:
        threshold = getattr(plot, 'threshold_static', None)
        if getattr(plot, 'threshold_mode', 'static') == 'dynamic':
            threshold = None
        try:
            threshold = float(threshold)
            if not np.isfinite(threshold) or threshold <= 0:
                threshold = None
        except (ValueError, TypeError):
            threshold = None
        return {'available': False, 'plot_id': plot.stable_id,
                'reason': 'No completed model forecast is available. Train this plot to create one.',
                'crop_type': getattr(plot, 'crop_type', None),
                'threshold_cbar': threshold, 'model_forecast_available': False}
    from background_reads import UI_READS
    from spaceiotbox_client import ui_request_budget
    def load():
        with ui_request_budget():
            return actuation.get_irrigation_recommendation(plot)
    latest = get_operations_store().latest_for_plot(plot.stable_id)
    ledger_version = tuple((latest or {}).get(field) for field in ('operation_id', 'updated_at', 'status', 'amount_m3'))
    def retain(previous, failed):
        if not previous.get('available'):
            return failed
        cached = copy.deepcopy(previous)
        cached['freshness'] = {**cached.get('freshness', {}), 'stale': True}
        cached['data_stale'] = True
        cached['reason'] = 'Irrigation advice could not be refreshed. Showing the previous readings.'
        return cached
    return UI_READS.get(('recommendation', *_ui_read_key(plot), ledger_version), load, ttl=10,
        pending={'available': False, 'loading': True, 'reason': 'Preparing irrigation advice…'},
        error={'available': False, 'reason': 'Irrigation advice could not be refreshed.'},
        failed=lambda result:not result.get('available'), retain=retain)


def _ui_plot_read(kind, url, body, handler, *, ttl=300):
    from background_reads import UI_READS
    from spaceiotbox_client import ui_request_budget
    from urllib.parse import urlencode, urlunparse
    plot, requested_id = _training_request_plot(url)
    if plot is None:
        return 404, _json_bytes({'available': False, 'reason': 'Plot not found.', 'plot_id': requested_id}), []
    parsed = urlparse(url)
    query = parse_qs(parsed.query)
    query['plot_id'] = [plot.stable_id]
    pinned_url = urlunparse(parsed._replace(query=urlencode(sorted(query.items()), doseq=True)))
    pending = 200, _json_bytes({'available': False, 'loading': True,
        'reason': 'Preparing '+kind+'…', 'plot_id': plot.stable_id}), []
    error = 200, _json_bytes({'available': False,
        'reason': kind.capitalize()+' could not be loaded. Retrying shortly.', 'plot_id': plot.stable_id}), []
    def load():
        with ui_request_budget():
            return handler(pinned_url, body)
    def lifetime(response):
        try:
            return ttl if json.loads(response[1]).get('available') else 30
        except (TypeError, ValueError):
            return 30
    def failed(response):
        payload = json.loads(response[1])
        return (response[0] >= 500 or payload.get('available') is False
                or (kind == 'crop growth' and payload.get('current_gdd') is None
                    and bool(payload.get('growth_reason'))))
    def retain(previous, response):
        payload = json.loads(previous[1])
        if not payload.get('available'):
            return response
        payload['cache_state'] = 'stale'
        payload['growth_reason'] = 'Could not refresh '+kind+'. Showing the last saved update.'
        return previous[0], _json_bytes(payload), previous[2]
    return UI_READS.get((kind, *_ui_read_key(plot), pinned_url), load,
        ttl=ttl, ttl_for=lifetime, pending=pending, error=error,
        failed=failed, retain=retain)


def _compose_farm_dashboard(registry):
    """Shared recommendation/alert composition for dashboard and spatial API."""
    farm = registry['farm']
    plot_records = registry['plots']
    runtime_plots = {getattr(plot, "stable_id", None): plot
                     for plot in plot_manager.getPlots().values()}
    recommendations = {}
    for record in plot_records:
        plot = runtime_plots.get(record["plot_id"])
        if plot is not None:
            try:
                recommendations[record["plot_id"]
                                ] = _ui_recommendation(plot)
            except Exception as exc:
                recommendations[record["plot_id"]] = {
                    "available": False, "reason": str(exc)}
        else:
            recommendations[record["plot_id"]] = {
                "available": False, "reason": "No completed prediction cycle."}
    store = get_operations_store()
    alerts = store.active_alerts()
    today = _today_for_farm(registry)
    operations = store.list_operations(today=today,
                                       timezone_name=farm.get("timezone") or "UTC", limit=500)
    activity = {}
    for plot_id, plot in runtime_plots.items():
        activity[plot_id] = {
            "pending": bool(store.latest_for_plot(plot_id, statuses={"active"})
                            or store.has_pending_flow_verification(plot_id)),
        }
    payload = build_farm_dashboard(
        farm=farm, plot_records=plot_records, runtime_plots=runtime_plots,
        recommendations=recommendations, alerts=alerts, operations=operations,
        activity=activity)
    return payload


def getFarmDashboard(url, body):
    return 200, _json_bytes(_compose_farm_dashboard(plot_manager.registrySnapshot())), []


usock.routerGET("/api/farmDashboard", getFarmDashboard)


def getFarmMap(url, body):
    # usock supplies Cache-Control; the handler list contains MIME types only.
    headers = ["application/json"]
    if parse_qs(urlparse(url).query, keep_blank_values=True):
        return 400, _json_bytes({"code": "unsupported_query",
            "error": "The installation has one farm; query parameters are not supported."}), headers
    try:
        registry = plot_manager.registrySnapshot()
        dashboard = (_compose_farm_dashboard(registry)
                     if registry["farm"] is not None else None)
        payload = build_farm_map(registry=registry, dashboard=dashboard)
        return 200, _json_bytes(payload), headers
    except (BoundaryValidationError, FarmMapContractError, KeyError, TypeError, ValueError):
        logging.exception("Invalid farm map contract")
        return 500, _json_bytes({"code": "invalid_farm_map",
            "error": "Stored farm map data could not be validated."}), headers
    except Exception:
        logging.exception("Farm map read failed")
        return 503, _json_bytes({"code": "farm_map_unavailable",
            "error": "Farm map data is temporarily unavailable."}), headers


usock.routerGET("/api/farmMap", getFarmMap)

def saveBoundary(url, body):
    headers = ['application/json']
    try:
        request = parse_boundary_edit(body)
        result = plot_manager.replaceBoundary(**request)
        return 200, _json_bytes(result), headers
    except CreationRequestError as exc:
        return exc.status, _json_bytes(dict(code=exc.code, error=str(exc), fields=exc.fields)), headers
    except RegistryConflictError as exc:
        return 409, _json_bytes(dict(code='geometry_conflict', error=str(exc))), headers
    except BoundaryValidationError as exc:
        return 422, _json_bytes(dict(code=exc.code, error=str(exc), fields={'geometry': str(exc)})), headers
    except Exception:
        logging.exception('Boundary save failed')
        return 500, _json_bytes(dict(code='boundary_save_unconfirmed',
            error='Unable to confirm the saved boundary. Reload before trying again.')), headers


usock.routerPOST('/api/saveBoundary', saveBoundary)

# Get latest values for dashboard


def _dashboard_vwc_percent(plot, tension):
    """VWC in % for the latest tension reading, whatever its age.

    None when the plot's retention curve cannot be used, so a bad curve
    empties only the VWC card instead of failing all current readings.
    """
    try:
        value = create_model.calc_volumetric_water_content_single_value(
            tension, plot)
    except (KeyError, TypeError, ValueError, IndexError, FileNotFoundError):
        logging.getLogger(__name__).warning(
            "VWC unavailable for plot %s: retention curve unusable",
            getattr(plot, "stable_id", plot.id), exc_info=True)
        return None
    return round(value * 100, 2) if np.isfinite(value) else None


def getValuesForDashboard(url, body):
    currentPlot, requested_id = _training_request_plot(url)
    if currentPlot is None:
        return 404, _json_bytes({"available": False, "reason": "Unknown plot_id",
                                 "plot_id": requested_id}), []
    # Load config, to get latest changes
    currentPlot.config = currentPlot.read_config()

    if not currentPlot.device_and_sensor_ids_temp or not currentPlot.device_and_sensor_ids_moisture:
        _trace_event("sensors.readings.unavailable", currentPlot,
                     reason="sensor_selection_incomplete")
        update_sensor_registry_status(currentPlot, online=False)
        response_data = {"available": False, "plot_id": requested_id}
        currentPlot.dashboard_snapshot = response_data
        status_code = 404

        return status_code, _json_bytes(response_data), []

    load_latest = (
        currentPlot.load_latest_data_csv
        if currentPlot.load_data_from_csv
        else currentPlot.load_latest_data_api
    )

    temp_readings = {}
    moisture_readings = {}
    for temp in currentPlot.device_and_sensor_ids_temp:
        temp_readings[temp] = load_latest(temp, "sensors")
    for moisture in currentPlot.device_and_sensor_ids_moisture:
        moisture_readings[moisture] = load_latest(moisture, "sensors")

    temp_average = _numeric_average(temp_readings.values())
    sensor_kind = str(currentPlot.sensor_kind or "").lower()

    if sensor_kind == "both":
        tension_ids, vwc_ids, unknown_ids = _split_moisture_sensors(
            currentPlot.device_and_sensor_ids_moisture)
        tension_ids_for_calc = list(tension_ids)
        if not tension_ids_for_calc and not vwc_ids and unknown_ids:
            tension_ids_for_calc = list(unknown_ids)

        tension_values = [moisture_readings.get(sid)
                          for sid in tension_ids_for_calc]
        vwc_values = [moisture_readings.get(sid) for sid in vwc_ids]

        tension_average = _numeric_average(tension_values)
        vwc_direct = _numeric_average(vwc_values)
        vwc_derived = None
        if tension_average is not None:
            vwc_derived = _dashboard_vwc_percent(currentPlot, tension_average)
        vwc_average = vwc_direct if vwc_direct is not None else vwc_derived

        dashboard_data = {
            "temp_average": temp_average,
            "moisture_average": tension_average,
            "vwc_average": vwc_average,
            "sensor_kind": currentPlot.sensor_kind,
            "vwc_source": "sensor" if vwc_direct is not None else (
                "derived" if vwc_derived is not None else "none"
            ),
            "tension_source": "sensor" if tension_average is not None else "none",
            "moisture_sensor_counts": {
                "tension": len(tension_ids),
                "vwc": len(vwc_ids),
                "unknown": len(unknown_ids),
            },
        }
        # Cache dashboard and sensor snapshots on the Plot object so they are
        # available to `setConfig()` and other endpoints.
        currentPlot.dashboard_snapshot = dashboard_data
        currentPlot.sensor_snapshot = {
            "temperature_readings": temp_readings,
            "moisture_readings": moisture_readings,
            "dashboard": dashboard_data,
        }
    else:
        moisture_average = _numeric_average(moisture_readings.values())
        if _is_tension_kind(currentPlot.sensor_kind):
            vwc_average = None
            if moisture_average is not None:
                vwc_average = _dashboard_vwc_percent(currentPlot, moisture_average)
            dashboard_data = {
                "temp_average": temp_average,
                "moisture_average": moisture_average,
                "vwc_average": vwc_average,
                "sensor_kind": currentPlot.sensor_kind,
            }
        else:
            dashboard_data = {
                "temp_average": temp_average,
                "moisture_average": None,
                "vwc_average": moisture_average,
                "sensor_kind": currentPlot.sensor_kind,
            }

        currentPlot.dashboard_snapshot = dashboard_data
        currentPlot.sensor_snapshot = {
            "temperature_readings": temp_readings,
            "moisture_readings": moisture_readings,
            "dashboard": dashboard_data,
        }

    dashboard_data["data_source"] = (
        "CSV debug fixture" if currentPlot.load_data_from_csv else "WaziGate IoT API"
    )
    dashboard_data["recorded_or_live"] = (
        "recorded" if currentPlot.load_data_from_csv else "live"
    )

    reading_map = {"moisture": {}, "temperature": {}, "flow": {}}
    for sensor_id, value in moisture_readings.items():
        reading_map["moisture"][sensor_id] = value
    for sensor_id, value in temp_readings.items():
        reading_map["temperature"][sensor_id] = value
    update_sensor_registry_status(
        currentPlot, reading_map=reading_map, online=True)

    _trace_event(
        "sensors.readings.loaded", currentPlot,
        source=dashboard_data["data_source"],
        moisture_channels=list(moisture_readings),
        temperature_channels=list(temp_readings),
        moisture_average=dashboard_data.get("moisture_average"),
        temperature_average=dashboard_data.get("temp_average"),
    )

    dashboard_data["plot_id"] = requested_id
    signature = _json_bytes({key: dashboard_data.get(key) for key in
                             ("temp_average", "moisture_average", "vwc_average")})
    previous_signature = getattr(currentPlot, '_forecast_sensor_signature', None)
    currentPlot._forecast_sensor_signature = signature
    if signature != previous_signature and any(
            dashboard_data.get(key) is not None for key in ("temp_average", "moisture_average")):
        from forecast_refresh import request_forecast_refresh
        request_forecast_refresh(currentPlot, 'sensor_readings_changed')
    return 200, _json_bytes(dashboard_data), []


usock.routerGET("/api/getValuesForDashboard", getValuesForDashboard)


def _debug_replay_module():
    """Replay is optional; missing debug tooling must not break production APIs."""
    try:
        import debug_replay
    except ModuleNotFoundError as exc:
        if exc.name != 'debug_replay':
            raise
        return None
    return debug_replay


def _chart_vwc_series(plot, tension_values):
    """Return VWC fractions for a soil-tension chart series, one per value.

    Uses the plot's soil-water retention curve and the same conversion as the
    dashboard reading and the forecast (create_model.soil). Gaps become None.
    None if the curve is unusable.
    """
    try:
        config = plot.config or plot.read_config()
        curve = sorted(
            (float(point['Soil tension']), float(point['VWC']))
            for point in config['Soil_water_retention_curve'])
        tensions = np.array(
            [np.nan if value is None else value for value in tension_values],
            dtype=float)
        converted = create_model.soil_tension_to_volumetric_water_content_spline(
            tensions, curve)
    except (KeyError, TypeError, ValueError, IndexError):
        return None
    return [round(float(value), 4) if np.isfinite(value) else None
            for value in np.atleast_1d(converted)]


def getHistoricalChartData(url, body):
    # Load data from local wazigate api -> each sensor individually, save as key-value pairs
    data_moisture = []
    data_temp = []
    # data_flow = [] # TODO:later also show flow in vis

    # Get current plot (selected in UI)
    currentPlot = plot_manager.getCurrentPlot()
    # Load config, to get latest changes
    currentPlot.config = currentPlot.read_config()

    if currentPlot.load_data_from_csv:
        data = currentPlot.load_data_csv()
        replay_module = _debug_replay_module()
        replay = replay_module.state(currentPlot) if replay_module else None
        if replay is not None:
            # Keep the full earlier history for training, but show only the
            # operational week plus one day of observed context on the chart.
            data = data.loc[replay_module.timestamps(
                data) >= replay["start"] - pd.Timedelta(days=1)]
        if "Time" not in data.columns and "timestamp" in data.columns:
            data = data.rename(columns={"timestamp": "Time"})

        # extract series from key value pairs
        f_data_time = data["Time"].tolist()
        f_data_moisture = extract_and_format_csv(data, "tension")
        f_data_temp = extract_and_format_csv(data, "soil_temp")

        # unite similar series
        # f_data_moisture = [item for sublist in f_data_moisture for item in sublist]

        # Make sure that the data is not empty
        if not f_data_moisture:
            response_data = {"available": False}
            currentPlot.sensor_snapshot = response_data
            status_code = 404

            return status_code, bytes(json.dumps(response_data), "utf8"), []
    else:
        # There is an Error if sensor data is loaded from file
        moisture_ids = list(currentPlot.device_and_sensor_ids_moisture)
        if str(currentPlot.sensor_kind or "").lower() == "both":
            tension_ids, vwc_ids, unknown_ids = _split_moisture_sensors(
                moisture_ids)
            if tension_ids:
                moisture_ids = tension_ids
            elif unknown_ids:
                moisture_ids = unknown_ids
            else:
                moisture_ids = vwc_ids

        # Chart navigation has its own bounded history window. The saved
        # start date belongs to legacy/training settings, not chart visibility.
        history_start = pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=90)
        for moisture in moisture_ids:
            data_moisture.append(currentPlot.load_data_api(
                moisture, "sensors", history_start))
        for temp in currentPlot.device_and_sensor_ids_temp:
            data_temp.append(currentPlot.load_data_api(
                temp, "sensors", history_start))
        # for flow in currentPlot.device_and_sensor_ids_flow: # TODO: maybe display that also here (is displayed in datasets data)
        #     data_flow.append(currentPlot.load_data_api(flow, "actuators", currentPlot.start_date))

        plot_timezone = TimeUtils.for_plot(currentPlot)
        f_data_time, f_data_moisture = group_sensor_data(
            data_moisture, timezone_name=plot_timezone)
        if any(data_temp):
            temp_times, temp_values = group_sensor_data(
                data_temp, timezone_name=plot_timezone)
            temperature_by_time = dict(zip(temp_times, temp_values))
            f_data_temp = [temperature_by_time.get(time) for time in f_data_time]
        else:
            f_data_temp = [None] * len(f_data_time)

        # extract series from key value pairs
        # f_data_time = extract_and_format(data_moisture, "time", "str")
        # f_data_moisture = extract_and_format(data_moisture, "value", "float")
        # f_data_temp = extract_and_format(data_temp, "value", "float")

        if not f_data_time or not f_data_moisture:
            response_data = {"available": False}
            currentPlot.sensor_snapshot = response_data
            status_code = 404

            return status_code, bytes(json.dumps(response_data), "utf8"), []

    if len(f_data_temp) != len(f_data_time):
        f_data_temp = [None] * len(f_data_time)

    # Create the chart_data dictionary
    static_threshold = getattr(
        currentPlot, "threshold_static", currentPlot.threshold)
    try:
        static_threshold = float(static_threshold)
    except (TypeError, ValueError):
        static_threshold = None
    if static_threshold is not None and not np.isfinite(static_threshold):
        static_threshold = None
    provenance_file = (
        os.getenv(
            "DEBUG_SENSOR_PROVENANCE",
            "data/debug/mwanza_tension_debug.provenance.csv",
        )
        if currentPlot.load_data_from_csv else None
    )
    provenance_summary = None
    if provenance_file and os.path.isfile(provenance_file):
        try:
            provenance_frame = pd.read_csv(provenance_file)
            cells = provenance_frame.drop(
                columns=["timestamp", "Time", "Timestamp"], errors="ignore")
            counts = cells.stack().value_counts().to_dict()
            total_cells = int(sum(counts.values()))
            provenance_summary = {
                "total_sensor_cells": total_cells,
                "observed_cells": int(counts.get("observed", 0)),
                "synthetic_short_gap_cells": int(
                    counts.get("synthetic_short_gap", 0)),
                "observed_percent": round(
                    100.0 * counts.get("observed", 0) / total_cells, 2
                ) if total_cells else None,
                "method": "bounded interpolation of gaps no longer than 3 hours",
            }
        except (OSError, ValueError, TypeError):
            logging.getLogger(__name__).exception(
                "Could not summarize debug provenance: %s", provenance_file)

    pipeline = getattr(currentPlot, "pipeline_result", None)
    crop_state = getattr(pipeline, "crop_state", None)
    active_threshold = (
        getattr(crop_state, "stress_threshold_cbar", None)
        if crop_state is not None else (
            static_threshold if getattr(currentPlot, "threshold_mode", "static") == "static" else None)
    )
    active_threshold_mode = (
        getattr(crop_state, "threshold_mode", None)
        if crop_state is not None else None
    ) or getattr(currentPlot, "threshold_mode", "static")

    chart_data = {
        "available": True,
        "timestamps": f_data_time,
        "temperatureSeries": f_data_temp,
        "moistureSeries": f_data_moisture,
        # Soil water content derived from the observed tension
        "moistureSeriesVol": (
            _chart_vwc_series(currentPlot, f_data_moisture)
            if _is_tension_kind(currentPlot.sensor_kind) else None),
        "unit": currentPlot.sensor_unit,
        "kind": "tension" if _is_tension_kind(currentPlot.sensor_kind) else currentPlot.sensor_kind,
        "threshold_cbar": active_threshold,
        "threshold_cbar_static": static_threshold,
        "threshold_mode": active_threshold_mode,
        "threshold_reason": getattr(crop_state, "threshold_reason", ""),
        "saturation": currentPlot.saturation,
        "fieldCapacityLower": currentPlot.field_capacity_lower,
        "fieldCapacityUpper": currentPlot.field_capacity_upper,
        "permanentWiltingPoint": currentPlot.permanent_wilting_point,
        "data_source": (
            "CSV debug fixture"
            if currentPlot.load_data_from_csv else "WaziGate IoT API"
        ),
        "data_file": (
            getattr(currentPlot, "data_from_csv", None)
            if currentPlot.load_data_from_csv else None
        ),
        "provenance_file": provenance_file,
        "provenance_summary": provenance_summary,
    }

    currentPlot.sensor_snapshot = chart_data

    return 200, _json_bytes(chart_data), []


usock.routerGET("/api/getHistoricalChartData", getHistoricalChartData)

# get values train + testset and display all elements -> stupid


def getDatasetChartData(url, body):
    # Get current plot (selected in UI)
    currentPlot = plot_manager.getCurrentPlot()

    # Get dataset data for chart of current plot
    data_dataset = currentPlot.get_Data_for_display(create_model.To_be_dropped)

    if data_dataset is False:
        response_data = {"model": False}
        status_code = 404

        return status_code, bytes(json.dumps(response_data), "utf8"), []

    # Conversion of dataframe to series
    f_data_time = []
    items_to_render = []
    # data_dataset.set_index('Timestamp', inplace=True)
    col_names = data_dataset.columns

    # index
    for item in data_dataset.index:
        f_data_time.append(item.to_pydatetime().strftime(
            '%Y-%m-%dT%H:%M:%S'))  # TODO:timezone is lost here!!!

    # other cols
    for col in col_names:
        if data_dataset[col].dtype == "float64" or data_dataset[col].dtype == "int64":
            items_to_render.append(data_dataset[col].tolist())
        else:
            print("Missed the col:", col)

    # Create the chart_data dictionary => has to be created in a loop
    chart_data = {
        "timestamps": f_data_time,
    }
    # Add other cols
    for i in range(0, len(items_to_render)):
        chart_data[col_names[i]] = items_to_render[i]

    return 200, bytes(json.dumps(chart_data), "utf8"), []


usock.routerGET("/api/getDatasetChartData", getDatasetChartData)


# get values from create_model.py if models had been trained
def getPredictionChartData(url, body):
    # Get current plot (selected in UI)
    currentPlot = plot_manager.getCurrentPlot()
    pipeline = getattr(currentPlot, "pipeline_result", None)
    crop_state = getattr(pipeline, "crop_state", None)
    active_threshold_mode = getattr(
        crop_state, "threshold_mode",
        getattr(currentPlot, "threshold_mode", "static"))

    # Get prediction data for chart of current plot
    data_pred = currentPlot.get_predictions()

    if data_pred is False:
        _trace_event("prediction.unavailable", currentPlot,
                     reason="no_trained_model_forecast")
        response_data = {
            "available": False,
            "model": False,
            "reason": "No trained model forecast is available for this plot.",
        }
        return 200, bytes(json.dumps(response_data), "utf8"), []

    # Extract specific columns into lists TODO: timezone lost here!!!
    f_data_time = []
    # f_data_time = data_pred.index.to_pydatetime().strftime('%Y-%m-%dT%H:%M:%S%z').tolist()=>love python
    for item in data_pred.index:
        f_data_time.append(
            item.to_pydatetime().strftime('%Y-%m-%dT%H:%M:%S%z'))
    # A model can emit an occasional non-finite point on a sparse debug
    # fixture. Keep the chart contract JSON-safe and continuous without
    # changing the persisted model or production training validation.
    moisture_values = pd.to_numeric(
        data_pred["smoothed_values"], errors="coerce").replace(
            [np.inf, -np.inf], np.nan)
    if moisture_values.isna().any():
        moisture_values = moisture_values.interpolate(
            method="linear", limit_direction="both")
    f_data_moisture = [
        float(value) if pd.notna(value) and np.isfinite(float(value)) else None
        for value in moisture_values
    ]

    # Quick and dirty adjusting predictions to match sensor values TODO: ??? right approach ??? -> NO, THE THRESHOLD WILL BE WRONG!!!! -> OMG
    adjustment = 1
    # adjust_threshold = lambda currentPlot.threshold, adjustment: currentPlot.threshold - adjustment if currentPlot.sensor_kind == "tension" else currentPlot.threshold + adjustment
    is_tension_kind = _is_tension_kind(currentPlot.sensor_kind)
    def adjust_threshold(adjustment): return currentPlot.threshold - \
        adjustment if is_tension_kind else currentPlot.threshold + adjustment

    #  Add a horizontal line at Threshold
    annotations = {
        'yaxis': [
            {
                'y': currentPlot.threshold,
                'y2': adjust_threshold(adjustment),
                'borderColor': '#FF4560',
                'fillColor': '#FF4560',
                'opacity': 0.25,
                'fillPattern': {
                    'style': 'slantedLines',
                    'width': 4,
                    'height': 4,
                    'strokeWidth': 1
                },
                'label': {
                    'borderColor': '#FF4560',
                    'style': {
                        'color': '#fff',
                        'background': '#FF4560'
                    },
                }
            },
            {
                # Line annotation at Threshold
                'y': currentPlot.threshold,
                'borderColor': '#FF4560',
                'strokeDashArray': 0,
                'borderWidth': 2,
                'label': {
                    'borderColor': '#FF4560',
                    'style': {
                        'color': '#fff',
                        'background': '#FF4560'
                    },
                    'text': 'Threshold for irrigation'
                }
            }
        ]
    }

    # Create the chart_data dictionary
    chart_data = {
        "timestamps": f_data_time,
        "moistureSeries": f_data_moisture,
        # Could be also just the value instead of annotations object
        "annotations": (
            annotations if active_threshold_mode != "dynamic" else {"yaxis": []}),
        "permanentWiltingPoint": currentPlot.permanent_wilting_point,
        "fieldCapacityUpper": currentPlot.field_capacity_upper,
        "fieldCapacityLower": currentPlot.field_capacity_lower,
        "saturation": currentPlot.saturation,
        "threshold_cbar": (
            crop_state.stress_threshold_cbar
            if crop_state is not None else currentPlot.threshold),
        "kind": "tension" if is_tension_kind else currentPlot.sensor_kind,
        "unit": currentPlot.sensor_unit,
        "threshold_mode": active_threshold_mode,
        "threshold_reason": getattr(crop_state, "threshold_reason", ""),
    }

    static_threshold = getattr(
        currentPlot, "threshold_static", currentPlot.threshold)
    try:
        static_threshold_value = float(static_threshold)
    except (TypeError, ValueError):
        static_threshold_value = None
    if static_threshold_value is not None and np.isfinite(static_threshold_value):
        chart_data["threshold_cbar_static"] = round(static_threshold_value, 1)
    else:
        chart_data["threshold_cbar_static"] = None

    if chart_data["threshold_cbar_static"] is not None:
        chart_data["threshold_series_static"] = [
            chart_data["threshold_cbar_static"]
        ] * len(data_pred.index)
    else:
        chart_data["threshold_series_static"] = []

    active_threshold_value = chart_data["threshold_cbar"]
    threshold_points = getattr(
        pipeline, "stress_threshold_timestamps", {}) if pipeline is not None else {}
    dynamic_thresholds = {}
    for timestamp, value in (threshold_points or {}).items():
        try:
            key = pd.Timestamp(timestamp)
            idx = pd.DatetimeIndex(data_pred.index)
            if idx.tz is None and key.tzinfo is not None:
                key = key.tz_localize(None)
            elif idx.tz is not None and key.tzinfo is None:
                key = key.tz_localize(idx.tz)
            elif idx.tz is not None and key.tzinfo is not None:
                key = key.tz_convert(idx.tz)
            dynamic_thresholds[key] = float(value)
        except (TypeError, ValueError):
            continue
    if dynamic_thresholds:
        projected = pd.Series(dynamic_thresholds, dtype=float).sort_index()
        chart_data["threshold_series"] = projected.reindex(
            data_pred.index, method="ffill").fillna(
                active_threshold_value).round(3).tolist()
    elif active_threshold_value is not None and active_threshold_mode != "dynamic":
        chart_data["threshold_series"] = [
            float(active_threshold_value)] * len(data_pred.index)
    else:
        chart_data["threshold_series"] = []

    # Chart horizons mirror the actual model output instead of fixed 24/48/120h
    # labels that may not exist at the configured cadence.
    pipeline_result = getattr(currentPlot, "pipeline_result", None)
    horizon_targets = []
    if pipeline_result is not None:
        horizon_targets = [
            float(label[:-1])
            for label in getattr(pipeline_result, "tension_forecast", {})
            if str(label).endswith("h")
        ]
    available_horizons = []
    max_hours = None
    if isinstance(data_pred.index, pd.DatetimeIndex) and len(data_pred.index) > 0:
        now = pd.Timestamp(datetime.now().replace(microsecond=0))
        if currentPlot.load_data_from_csv and pipeline_result is not None:
            try:
                debug_now = pd.Timestamp(
                    getattr(pipeline_result, "calculated_at", None))
                if not pd.isna(debug_now):
                    now = debug_now
            except (TypeError, ValueError):
                pass
        timezone_name = TimeUtils.for_plot(currentPlot)
        if timezone_name and now.tzinfo is None:
            now = now.tz_localize(timezone_name)
        now_cmp = now
        idx = data_pred.index
        if idx.tz is None and now.tzinfo is not None:
            now_cmp = now.tz_localize(None)
        elif idx.tz is not None and now.tzinfo is None:
            now_cmp = now.tz_localize(idx.tz)
        elif idx.tz is not None and now.tzinfo is not None and idx.tz != now.tzinfo:
            now_cmp = now.tz_convert(idx.tz)
        max_hours = (idx.max() - now_cmp).total_seconds() / 3600.0
        if max_hours < 0:
            max_hours = 0.0
        available_horizons = horizon_targets

    chart_data["forecast_horizons_target"] = horizon_targets
    chart_data["forecast_horizons_available"] = available_horizons
    chart_data["forecast_horizon_max_hours"] = max_hours

    # Soil water content of the forecast, as calculated by the model pipeline.
    # Plots with sensor kind "both" have no such column: derive it here.
    if is_tension_kind:
        if "smoothed_values_vol" in data_pred:
            chart_data["moistureSeriesVol"] = data_pred["smoothed_values_vol"].tolist()
        else:
            chart_data["moistureSeriesVol"] = _chart_vwc_series(
                currentPlot, f_data_moisture)

    currentPlot.model_snapshot = chart_data

    _trace_event(
        "prediction.loaded", currentPlot,
        points=len(f_data_time), threshold_mode=active_threshold_mode,
        threshold_cbar=chart_data.get("threshold_cbar"),
        horizon_hours=max_hours,
    )

    return 200, _json_bytes(chart_data), []


usock.routerGET("/api/getPredictionChartData", getPredictionChartData)


def _gps_from_plot(plot):
    return plot_reference_location(plot)


def _farm_weather_location(plot):
    """Resolve the one weather reference point shared by a farm's plots."""
    registry = plot_manager.registrySnapshot()
    farm = registry['farm']
    if farm is None:
        return None, None, None
    try:
        latitude = float(farm.get("latitude"))
        longitude = float(farm.get("longitude"))
    except (TypeError, ValueError):
        return farm, None, None
    if not (-90 <= latitude <= 90 and -180 <= longitude <= 180):
        return farm, None, None
    return farm, latitude, longitude


def _publish_farm_weather_snapshot(payload):
    """Keep one farm forecast snapshot visible to all of its runtime plots."""
    for plot in plot_manager.getPlots().values():
        plot.weather_snapshot = payload


def _weather_icon_from_rain(rain_mm):
    if rain_mm >= 10:
        return "rainy"
    if rain_mm > 0:
        return "rainy_light"
    return "partly_cloudy_day"


def _compute_weather_forecast(url, body):
    query = parse_qs(urlparse(url).query)
    view = query.get('view', ['forecast'])[0]
    selected_range = query.get('range', ['model' if view == 'forecast' else 'recent'])[0]
    requested_plot = query.get('plot_id', [None])[0]
    currentPlot = (plot_manager.getPlotByStableId(requested_plot)
                   if requested_plot else plot_manager.getCurrentPlot())
    if currentPlot is None:
        return 404, _json_bytes({'available': False, 'reason': 'Plot not found.', 'days': []}), []
    farm, lat, lon = _farm_weather_location(currentPlot)
    if not farm or not farm.get("configured", False):
        return 200, _json_bytes({"available": False,
                                 "reason": "configuration_required", "days": []}), []
    if lat is None or lon is None:
        _trace_event("weather.forecast.skipped", currentPlot,
                     scope="farm",
                     reason="missing_farm_gps")
        return 200, bytes(json.dumps({
            "available": False,
            "reason": "missing_farm_gps",
            "days": [],
        }), "utf8"), []

    def publish_snapshot(payload):
        if view == 'historical':
            currentPlot.weather_history_snapshot = payload
        else:
            _publish_farm_weather_snapshot(payload)
            from forecast_refresh import request_forecast_refresh
            signature = _json_bytes(payload.get('days', []))
            if signature != getattr(currentPlot, '_forecast_weather_signature', None):
                currentPlot._forecast_weather_signature = signature
                for plot in plot_manager.getPlots().values():
                    if getattr(plot, 'farm_id', None) == getattr(currentPlot, 'farm_id', None):
                        request_forecast_refresh(plot, 'weather_forecast_changed')

    replay_module = _debug_replay_module()
    replay = replay_module.state(currentPlot) if replay_module else None
    today = (replay["now"].date() if replay is not None
             else pd.Timestamp.now(tz="UTC").date())
    # Use the farm's local date for the contextual model/training windows.
    if replay is None:
        today = pd.Timestamp.now(tz=TimeUtils.for_plot(currentPlot)).date()
    range_days = {}
    for range_view, range_name in (('forecast', 'model'), ('historical', 'recent')):
        try:
            first, last = resolve_weather_range(currentPlot, range_view, range_name, today)
            range_days[range_name] = (float(getattr(currentPlot, 'forecast_horizon_days', 5) or 5)
                                     if range_name == 'model' else (last - first).days + 1)
        except (ValueError, TypeError, OverflowError):
            range_days[range_name] = None
    try:
        range_start, range_end = resolve_weather_range(currentPlot, view, selected_range, today)
    except (ValueError, TypeError, OverflowError) as exc:
        return 200, _json_bytes({'available': False, 'reason': str(exc), 'days': [], 'range_days': range_days}), []
    start_date, end_date = range_start.isoformat(), range_end.isoformat()
    horizon_days = (range_end - range_start).days + 1
    weather_store = get_app_state_store()
    weather_key = snapshot_key(farm, lat, lon, start_date, horizon_days) + ":" + view + ":" + selected_range
    if replay is None:
        cached = load_snapshot(weather_store, weather_key)
        if cached is not None:
            cached['range_days'] = range_days
            publish_snapshot(cached)
            return 200, _json_bytes(cached), []
    # Debug replay must never read or overwrite real provider snapshots.
    _trace_event(
        "weather.forecast.started", currentPlot, scope="farm",
        farm_name=farm.get("name"),
        latitude=lat, longitude=lon, start=start_date, end=end_date)

    try:
        frame = fetch_weather_frame(
            lat, lon,
            start_date=(range_start - timedelta(days=1)).isoformat(),
            end_date=(range_end + timedelta(days=1)).isoformat(),
        )
    except Exception as exc:
        _trace_event(
            "weather.forecast.failed", currentPlot, scope="farm",
            error=str(exc))
        cached = load_snapshot(weather_store, weather_key, allow_stale=True) if replay is None else None
        if cached is not None:
            cached['range_days'] = range_days
            publish_snapshot(cached)
            return 200, _json_bytes(cached), []
        return 200, bytes(json.dumps({
            "available": False,
            "reason": "fetch_failed",
            "range_days": range_days,
            "error": str(exc),
            "days": [],
        }), "utf8"), []

    if frame is None or frame.empty:
        _trace_event("weather.forecast.unavailable", currentPlot,
                     reason="provider_returned_no_data")
        payload = {
            "available": False,
            "reason": "no_data",
            "range_days": range_days,
            "days": [],
        }
        cached = load_snapshot(weather_store, weather_key, allow_stale=True) if replay is None else None
        if cached is not None:
            cached['range_days'] = range_days
            publish_snapshot(cached)
            return 200, _json_bytes(cached), []
        publish_snapshot(payload)
        return 200, bytes(json.dumps(payload), "utf8"), []

    try:
        frame.index = pd.to_datetime(frame.index, utc=True).tz_convert(
            TimeUtils.for_plot(currentPlot))
    except Exception:
        pass

    local_start = pd.Timestamp(range_start, tz=frame.index.tz)
    local_end = pd.Timestamp(range_end + timedelta(days=1), tz=frame.index.tz)
    if view == 'forecast' and selected_range == 'model':
        local_start = pd.Timestamp.now(tz=frame.index.tz).floor('h')
        local_end = local_start + pd.Timedelta(days=float(getattr(currentPlot, 'forecast_horizon_days', 5) or 5))
    frame = frame[(frame.index >= local_start) & (frame.index < local_end)]
    if frame.empty:
        return 200, _json_bytes({'available': False, 'reason': 'No weather data is available for this time range.', 'days': [], 'range_days': range_days}), []

    def numeric(field):
        if field not in frame:
            return pd.Series(index=frame.index, dtype=float)
        return pd.to_numeric(frame[field], errors="coerce")

    rain_series = numeric("Rain").fillna(0.0).clip(lower=0.0)
    temperature = numeric("Temperature")
    humidity = numeric("Humidity")
    windspeed = numeric("Windspeed").clip(lower=0.0)
    winddirection = numeric("Winddirection")
    daily_index = pd.DatetimeIndex(frame.resample("D").size().index)
    days = []
    for idx, ts in enumerate(daily_index):
        if idx >= horizon_days:
            break
        end = ts + pd.Timedelta(days=1)
        rain = float(rain_series[(rain_series.index >= ts)
                     & (rain_series.index < end)].sum())
        temp_day = temperature[(temperature.index >= ts) & (
            temperature.index < end)].dropna()
        humidity_day = humidity[(humidity.index >= ts)
                                & (humidity.index < end)].dropna()
        wind_day = windspeed[(windspeed.index >= ts) &
                             (windspeed.index < end)].dropna()
        direction_day = winddirection[(winddirection.index >= ts) & (
            winddirection.index < end)].dropna()
        direction = None
        if not direction_day.empty:
            radians = np.deg2rad(direction_day.to_numpy(dtype=float))
            direction = float((np.rad2deg(np.arctan2(
                np.sin(radians).mean(), np.cos(radians).mean())) + 360) % 360)
        label = ("Today" if ts.date() == today else ts.strftime("%a %d %b"))
        days.append({
            "date": ts.date().isoformat() if hasattr(ts, "date") else str(ts),
            "label": label,
            "rain_mm": round(float(rain), 2),
            "temperature_c": round(float(temp_day.mean()), 1) if not temp_day.empty else None,
            "temperature_min_c": round(float(temp_day.min()), 1) if not temp_day.empty else None,
            "temperature_max_c": round(float(temp_day.max()), 1) if not temp_day.empty else None,
            "humidity_percent": round(float(humidity_day.mean()), 1) if not humidity_day.empty else None,
            "wind_speed": round(float(wind_day.mean()), 1) if not wind_day.empty else None,
            "wind_gust": round(float(wind_day.max()), 1) if not wind_day.empty else None,
            "wind_direction_degrees": round(direction, 0) if direction is not None else None,
            "icon": _weather_icon_from_rain(float(rain)),
        })

    payload = {
        "available": True,
        "scope": "farm",
        "view": view,
        "range_days": range_days,
        "range": selected_range,
        "range_start": range_start.isoformat(),
        "range_end": range_end.isoformat(),
        "farm_name": farm.get("name"),
        "coordinates": {"latitude": lat, "longitude": lon},
        "days": days,
        "today": days[0] if days else None,
        "units": {"rain": "mm", "temperature": "°C",
                  "humidity": "%", "wind_speed": "km/h"},
        "source": frame.attrs.get("provider", "unknown"),
        "source_detail": (
            f"recorded debug data · {frame.attrs.get('debug_fixture')}"
            if frame.attrs.get("debug_fixture")
            else frame.attrs.get("fallback_reason")
        ),
        "generated_at": frame.attrs.get("retrieved_at") or pd.Timestamp.now(tz="UTC").isoformat(),
    }
    if replay is None:
        save_snapshot(weather_store, weather_key, payload)
    payload['cache_state'] = 'fresh'
    publish_snapshot(payload)
    _trace_event(
        "weather.forecast.completed", currentPlot, scope="farm",
        farm_name=farm.get("name"),
        provider=payload["source"], days=len(days),
        fallback_reason=frame.attrs.get("fallback_reason"),
    )
    return 200, bytes(json.dumps(payload), "utf8"), []


def getWeatherForecast(url, body):
    return _ui_plot_read('weather', url, body, _compute_weather_forecast, ttl=300)


usock.routerGET("/api/getWeatherForecast", getWeatherForecast)


def _compute_eo_observation(url, body):
    """Return crop-agnostic EO history for the selected plot."""
    requested_plot = parse_qs(urlparse(url).query).get('plot_id', [None])[0]
    currentPlot = (plot_manager.getPlotByStableId(requested_plot)
                   if requested_plot else plot_manager.getCurrentPlot())
    if currentPlot is None:
        return 404, _json_bytes({'available': False, 'reason': 'Plot not found.'}), []
    lat, lon = _gps_from_plot(currentPlot)
    if lat is None or lon is None:
        _trace_event("eo.observation.skipped", currentPlot,
                     reason="missing_gps")
        return 200, _json_bytes({
            "available": False,
            "reason": "Plot GPS coordinates are unavailable.",
            "plot_id": currentPlot.stable_id,
        }), []
    try:
        lookback_days = max(
            30, int(os.getenv("EO_OBSERVATION_LOOKBACK_DAYS", "365")))
    except ValueError:
        lookback_days = 365
    _trace_event("eo.observation.started", currentPlot, scope="plot",
                 latitude=lat, longitude=lon, lookback_days=lookback_days)
    try:
        history = fetch_satellite_history(
            lat,
            lon,
            lookback_days=lookback_days,
            limit=100,
            include_ndre=True,
        )
        payload = analyse_vegetation_history(history)
        source_values = []
        if isinstance(history, pd.DataFrame) and "source" in history:
            source_values = sorted({
                str(value) for value in history["source"].dropna().tolist()
            })
        provider = (
            " + ".join(
                "SpaceIoTBox agro-climate/land" if value == "agro_climate"
                else "SpaceIoTBox EO/STAC" if value == "eo_stac"
                else value
                for value in source_values
            )
            or "SpaceIoTBox agro-climate/land + EO/STAC"
        )
        payload.update({
            "provider": provider,
            "lookback_days": lookback_days,
            "crop_identity_confirmed": False,
            "phenology_inferred": False,
        })
    except Exception as exc:
        payload = {
            "available": False,
            "provider": "SpaceIoTBox agro-climate/land + EO/STAC",
            "reason": f"EO observation retrieval failed: {exc}",
        }
    payload["plot_id"] = currentPlot.stable_id
    currentPlot.satellite_snapshot = payload
    _trace_event(
        "eo.observation.completed", currentPlot, scope="plot",
        available=payload.get("available", False),
        provider=payload.get("provider"),
        observations=payload.get("valid_observations", 0),
        reason=payload.get("reason"),
    )
    return 200, _json_bytes(json_safe(payload)), []


def getEOObservation(url, body):
    return _ui_plot_read('satellite observations', url, body, _compute_eo_observation, ttl=3600)


usock.routerGET("/api/getEOObservation", getEOObservation)


def getSpaceIoTBoxDiagnostics(url, body):
    """Return sanitized diagnostics suitable for a provider issue report."""
    currentPlot = plot_manager.getCurrentPlot()
    lat, lon = _gps_from_plot(currentPlot)
    if lat is None or lon is None:
        return 200, _json_bytes({
            "available": False,
            "reason": "Plot GPS coordinates are unavailable.",
        }), []
    payload = {
        "available": True,
        "generated_at": pd.Timestamp.now(tz="UTC").isoformat(),
        "plot_id": getattr(currentPlot, "stable_id", currentPlot.id),
        "credentials_included": False,
        "agro_climate": diagnose_agro_climate_land(lat, lon),
        "eo_catalog": diagnose_eo_catalog(lat, lon),
        "weather_fallback_policy": "Open-Meteo fills missing weather coverage only.",
        "eo_fallback_policy": "No non-SpaceIoTBox EO fallback is enabled in this version.",
    }
    return 200, _json_bytes(json_safe(payload)), []


usock.routerGET("/api/getSpaceIoTBoxDiagnostics", getSpaceIoTBoxDiagnostics)


def _compute_phenology_summary(url, body):
    currentPlot, requested_id = _training_request_plot(url)
    if currentPlot is None:
        return 404, _json_bytes({"available": False, "reason": "Unknown plot_id", "plot_id": requested_id}), []
    crop_type = getattr(currentPlot, "crop_type", None) or ""
    planting_date = getattr(currentPlot, "planting_date", None)
    initial_gdd = getattr(currentPlot, "initial_gdd", 0.0)

    phenology_reference_date = planting_date if crop_type else None
    phenology_reference_source = 'farmer_reported_planting_date' if phenology_reference_date else None
    phenology_reference_confidence = 'reported' if phenology_reference_date else None
    phenology_reference_interval = None
    if not phenology_reference_date:
        payload = {
            "available": False,
            "status": "not_planted_or_unknown",
            "crop_type": crop_type,
            "planting_date": None,
            "growth_stage": None,
            "reason": (
                "Enter a crop and its planting date in Plot settings."
            ),
        }
        currentPlot.phenology_snapshot = payload
        _trace_event("phenology.unavailable", currentPlot,
                     reason="missing_planting_date")
        return 200, bytes(json.dumps(payload), "utf8"), []

    try:
        params = get_crop_params(crop_type)
    except Exception as exc:
        return 200, bytes(json.dumps({
            "available": False,
            "error": str(exc),
        }), "utf8"), []

    stage_rows = [
        {
            "stage": "Pre-emergence",
            "gdd_start": 0,
            "gdd_end": params.gdd_emergence,
            "kc_start": params.kc_ini,
            "kc_end": params.kc_ini,
        },
        {
            "stage": "Development",
            "gdd_start": params.gdd_emergence,
            "gdd_end": params.gdd_dev_end,
            "kc_start": params.kc_ini,
            "kc_end": params.kc_mid,
        },
        {
            "stage": "Mid-season",
            "gdd_start": params.gdd_dev_end,
            "gdd_end": params.gdd_mid_end,
            "kc_start": params.kc_mid,
            "kc_end": params.kc_mid,
        },
        {
            "stage": "Late-season",
            "gdd_start": params.gdd_mid_end,
            "gdd_end": params.gdd_maturity,
            "kc_start": params.kc_mid,
            "kc_end": params.kc_end,
        },
        {
            "stage": "Post-maturity",
            "gdd_start": params.gdd_maturity,
            "gdd_end": None,
            "kc_start": params.kc_ini,
            "kc_end": params.kc_ini,
        },
    ]

    threshold_mode = getattr(currentPlot, "threshold_mode", "static")
    if threshold_mode not in {"static", "dynamic"}:
        threshold_mode = "static"
    try:
        threshold_baseline = float(getattr(
            currentPlot, "threshold_static", currentPlot.threshold))
    except (TypeError, ValueError):
        threshold_baseline = None
    if threshold_baseline is not None and (
            not np.isfinite(threshold_baseline) or threshold_baseline <= 0):
        threshold_baseline = None
    representative_gdd = [
        0.0,
        params.gdd_emergence,
        params.gdd_dev_end,
        params.gdd_mid_end,
        params.gdd_maturity,
    ]
    pipeline = getattr(currentPlot, "pipeline_result", None)
    crop_state = getattr(pipeline, "crop_state", None)
    try:
        state_at = pd.Timestamp(getattr(pipeline, "calculated_at", None))
        state_at = state_at.tz_localize("UTC") if state_at.tzinfo is None else state_at.tz_convert("UTC")
        state_age = (pd.Timestamp.now(tz="UTC") - state_at).total_seconds()
        state_fresh = pd.notna(state_at) and 0 <= state_age <= 3600
    except (ValueError, TypeError, AttributeError):
        state_fresh = False
    if (crop_state is None
            or not state_fresh
            or getattr(crop_state, "crop_type", crop_type) != crop_type
            or getattr(crop_state, "phenology_reference_source", None) == "eo_estimated_emergence"
            or getattr(crop_state, "phenology_reference_date", planting_date) != planting_date):
        crop_state = None
    from growth_estimate import build_growth_estimate
    try:
        latitude, longitude = actuation._parse_weather_coordinates(currentPlot)
    except (ValueError, TypeError, AttributeError):
        latitude, longitude = None, None
    independent_growth = build_growth_estimate(
        currentPlot, fetch_weather=actuation.fetch_weather_frame,
        latitude=latitude, longitude=longitude,
        timezone_name=TimeUtils.for_plot(currentPlot),
        store=get_operations_store(), crop_state=crop_state)
    from phenology_engine import compute_kc_gdd
    from crop_model import project_stage_kc, get_stage_threshold_range
    stage_farm = actuation._build_runtime_farm_config(currentPlot)
    threshold_error = None
    # Never reuse a pipeline trigger: evaluate current growth and complete-day
    # demand together. Only compatible, fresh EO can refine independent growth.
    crop_state = None
    if independent_growth['current_gdd'] is not None:
        try:
            from crop_model import get_crop_state
            crop_state = get_crop_state(stage_farm, independent_growth['current_gdd'],
                et0_daily_mm=independent_growth.get('et0_today_mm'),
                etc_daily_mm=independent_growth.get('etc_today_mm'),
                as_of=pd.Timestamp(independent_growth['evaluated_at']).tz_convert(TimeUtils.for_plot(currentPlot)))
        except (ValueError, TypeError, AttributeError) as exc:
            threshold_error = str(exc)
    elif threshold_mode == "dynamic":
        threshold_error = independent_growth.get('growth_reason') or 'Current crop growth is unavailable.'
    stage_et0 = getattr(crop_state, "et0_today_mm", None)
    if crop_state is not None and not crop_state.season_active and threshold_mode == 'dynamic':
        threshold_error = 'The crop is outside its active season.'
    kc_delta = (float(independent_growth['kc_today']) - compute_kc_gdd(
        independent_growth['current_gdd'], crop_type)
        if independent_growth['kc_today'] is not None else 0.0)
    for row, stage_gdd in zip(stage_rows, representative_gdd):
        threshold = threshold_baseline
        threshold_source = "field_static"
        threshold_min = threshold_max = threshold
        if threshold_mode == "dynamic":
            details = getattr(crop_state, "threshold_details", {}) or {}
            threshold_source = details.get("source", "unavailable")
            if row["stage"] == "Post-maturity":
                threshold = None
                threshold_source = "inactive_season"
            elif threshold_source != "unavailable":
                try:
                    stage_etc = (float(stage_et0) * project_stage_kc(stage_gdd, crop_type, kc_delta)
                                 if stage_et0 is not None else None)
                    threshold = get_stress_threshold(
                        stage_farm, stage_gdd, stage_etc)
                    threshold_min, threshold_max = get_stage_threshold_range(
                        stage_farm, stage_gdd, row["gdd_end"], stage_et0, kc_delta)
                except (TypeError, ValueError):
                    threshold = None
            else:
                threshold = None
        if threshold is None:
            threshold_min = threshold_max = None
        row["threshold_cbar"] = threshold
        row["threshold_min_cbar"] = threshold_min
        row["threshold_max_cbar"] = threshold_max
        row["threshold_source"] = threshold_source
        row["threshold_basis"] = (
            "Field-calibrated stage target" if threshold_source == "farmer_calibrated_stage_curve"
            else ("At current ET0; varies with weather"
                  if threshold_mode == "dynamic" and threshold is not None else None))

    payload = {
        "available": True,
        "crop_type": crop_type,
        "crop_name": params.name,
        "planting_date": planting_date,
        "phenology_reference_date": phenology_reference_date,
        "phenology_reference_source": phenology_reference_source,
        "phenology_reference_confidence": phenology_reference_confidence,
        "phenology_reference_interval": phenology_reference_interval,
        "initial_gdd": float(initial_gdd or 0.0),
        "threshold_mode": threshold_mode,
        "threshold_baseline_cbar": threshold_baseline,
        "evaluated_at": independent_growth["evaluated_at"],
        "plot_id": currentPlot.stable_id,
        "kc_today": independent_growth["kc_today"],
        "etc_forecast_mm": independent_growth["etc_forecast_mm"],
        "et0_today_mm": independent_growth.get("et0_today_mm"),
        "etc_today_mm": independent_growth["etc_today_mm"],
        "growth_reason": independent_growth["growth_reason"],
        "water_demand": independent_growth["water_demand"],
        "threshold_active_cbar": getattr(
            crop_state, "stress_threshold_cbar",
            threshold_baseline if threshold_mode == "static" else None)
            if not (crop_state is not None and not crop_state.season_active and threshold_mode == 'dynamic') else None,
        "threshold_details": getattr(crop_state, "threshold_details", None),
        "threshold_reason": threshold_error,
        "current_stage": independent_growth["current_stage"],
        "current_gdd": independent_growth["current_gdd"],
        "gdd_thresholds": {
            "emergence": params.gdd_emergence,
            "development_end": params.gdd_dev_end,
            "mid_season_end": params.gdd_mid_end,
            "maturity": params.gdd_maturity,
        },
        "kc": {
            "kc_ini": params.kc_ini,
            "kc_mid": params.kc_mid,
            "kc_end": params.kc_end,
        },
        "stage_rows": stage_rows,
    }

    currentPlot.phenology_snapshot = payload

    _trace_event(
        "phenology.completed", currentPlot,
        crop=crop_type, stage=payload.get("current_stage"),
        reference_date=phenology_reference_date,
        reference_source=phenology_reference_source,
        gdd=payload.get("current_gdd"), threshold_mode=threshold_mode,
        threshold_cbar=payload.get("threshold_active_cbar"),
    )

    return 200, bytes(json.dumps(payload), "utf8"), []


def getPhenologySummary(url, body):
    return _ui_plot_read('crop growth', url, body, _compute_phenology_summary, ttl=300)


usock.routerGET("/api/getPhenologySummary", getPhenologySummary)

# get values from create_model.py if models had been trained


def getThreshold(url, body):
    # Get current plot (selected in UI)
    currentPlot = plot_manager.getCurrentPlot()

    # Get prediction data for chart of current plot
    threshold_timestamp = currentPlot.get_threshold_timestamp()

    if threshold_timestamp is False:
        response_data = {
            "threshold": False,
            "available": bool(getattr(currentPlot, "training_finished", False)
                              or getattr(currentPlot, "pipeline_result", None)),
            "reason": "No completed forecast is available for this plot yet.",
        }
        return 200, bytes(json.dumps(response_data), "utf8"), []

    else:
        timestamp_data = {
            "timestamp": str(threshold_timestamp)
        }

        return 200, bytes(json.dumps(timestamp_data), "utf-8"), []


usock.routerGET("/api/getThreshold", getThreshold)


def getIrrigationRecommendation(url, body):
    currentPlot, requested_id = _training_request_plot(url)
    if currentPlot is None:
        return 404, _json_bytes({"available": False, "reason": "Unknown plot_id",
                                 "plot_id": requested_id}), []
    # Always retain the rich crop/water/freshness contract consumed by the UI.
    # When a pipeline cycle exists, merge its exact decision into that payload
    # so the UI and actuator use the same urgency and breach timing.
    recommendation = _ui_recommendation(currentPlot)
    pipeline_result = getattr(currentPlot, "pipeline_result", None)
    if recommendation.get("available") and pipeline_result is not None and pipeline_result.recommendation is not None:
        decision = pipeline_result.to_dict().get("recommendation") or {}
        for key, value in decision.items():
            recommendation.setdefault(key, value)
        recommendation.setdefault("decision", decision)
    return 200, _json_bytes(recommendation), []


usock.routerGET("/api/getIrrigationRecommendation",
                getIrrigationRecommendation)


def getPipelineState(url, body):
    """Return the latest unified model, crop-state, and decision result."""
    currentPlot = plot_manager.getCurrentPlot()
    pipeline_result = getattr(currentPlot, "pipeline_result", None)
    if pipeline_result is None:
        # Return the concrete cache/lifecycle failure instead of hiding it.
        return 404, bytes(json.dumps({
            "available": False,
            "reason": getattr(
                currentPlot,
                "pipeline_cache_reason",
                None,
            ) or "No completed pipeline cycle for the selected plot.",
            "cache_status": getattr(currentPlot, "pipeline_cache_status", "empty"),
        }), "utf8"), []

    payload = pipeline_result.to_dict()
    payload["available"] = pipeline_result.error is None
    recommendation = payload.get("recommendation") or {}
    payload["recommendation_available"] = bool(
        recommendation) and recommendation.get("urgency") != "error"
    payload["recommendation_error"] = recommendation.get("error_message")
    return 200, _json_bytes(payload), []


usock.routerGET("/api/getPipelineState", getPipelineState)


def getAlertStatus(url, body):
    currentPlot = plot_manager.getCurrentPlot()
    alert_path = os.path.join(
        "data",
        "alerts",
        f"plot_{currentPlot.id}.latest.json",
    )
    notify_path = os.path.join(
        "data",
        "alerts",
        f"plot_{currentPlot.id}.notify.json",
    )
    store = get_app_state_store()
    alert_payload = store.load_latest_alert(currentPlot.id)
    if alert_payload is None and os.path.exists(alert_path):
        with open(alert_path) as handle:
            alert_payload = json.load(handle)
        store.append_alert(currentPlot.id, alert_payload)
    if alert_payload is None:
        return 200, bytes(json.dumps({"available": False}), "utf8"), []

    def _parse_utc(ts_value):
        if not ts_value:
            return None
        if isinstance(ts_value, str) and ts_value.endswith("Z"):
            ts_value = ts_value.replace("Z", "+00:00")
        try:
            parsed = datetime.fromisoformat(ts_value)
            # Legacy notification records without an offset also represent UTC.
            return (parsed.replace(tzinfo=timezone.utc) if parsed.tzinfo is None
                    else parsed.astimezone(timezone.utc))
        except (TypeError, ValueError):
            return None

    def _load_notify_state():
        key = f'alert_notification:{currentPlot.id}'
        state = store.load_runtime_state(key)
        if state is None and os.path.exists(notify_path):
            with open(notify_path) as handle:
                state = json.load(handle)
            store.save_runtime_state(key, state)
        return state or {}

    def _save_notify_state(state):
        store.save_runtime_state(f'alert_notification:{currentPlot.id}', state)

    try:
        payload = dict(alert_payload)
        payload["available"] = True

        urgency = str(payload.get("urgency", "")).lower()
        alert_timestamp = payload.get("timestamp_utc")
        now_utc = datetime.now(timezone.utc).replace(microsecond=0)
        notify = False
        notify_headline = None
        notify_message = None
        notify_next_allowed_utc = None

        if urgency in ALERT_NOTIFY_URGENCIES and alert_timestamp:
            notify_state = _load_notify_state()
            last_notified = _parse_utc(notify_state.get("last_notified_utc"))
            last_alert_ts = notify_state.get("last_alert_timestamp_utc")

            next_allowed = None
            if last_notified is not None:
                next_allowed = last_notified + timedelta(
                    seconds=ALERT_NOTIFY_THROTTLE_SECONDS)

            if last_alert_ts != alert_timestamp and (
                next_allowed is None or now_utc >= next_allowed
            ):
                notify = True
                notify_headline = f"Alert: {urgency.upper()}"
                breach = payload.get("first_breach_horizon", "none")
                tension = payload.get("current_tension")
                threshold = payload.get("stress_threshold")
                tension_txt = f"{tension:.1f} cbar" if isinstance(
                    tension, (int, float)) else "--"
                threshold_txt = f"{threshold:.1f} cbar" if isinstance(
                    threshold, (int, float)) else "--"
                notify_message = (
                    f"Breach {breach}. Current {tension_txt}, threshold {threshold_txt}."
                )

                notify_state.update({
                    "last_notified_utc": now_utc.isoformat().replace("+00:00", "Z"),
                    "last_alert_timestamp_utc": alert_timestamp,
                    "last_urgency": urgency,
                })
                _save_notify_state(notify_state)
                next_allowed = now_utc + \
                    timedelta(seconds=ALERT_NOTIFY_THROTTLE_SECONDS)

            if next_allowed is not None:
                notify_next_allowed_utc = next_allowed.isoformat().replace("+00:00", "Z")

        payload["notify"] = notify
        payload["notify_headline"] = notify_headline
        payload["notify_message"] = notify_message
        payload["notify_throttle_seconds"] = ALERT_NOTIFY_THROTTLE_SECONDS
        payload["notify_next_allowed_utc"] = notify_next_allowed_utc
        return 200, bytes(json.dumps(payload), "utf8"), []
    except Exception as exc:
        return 200, bytes(json.dumps({
            "available": False,
            "error": str(exc),
        }), "utf8"), []


usock.routerGET("/api/getAlertStatus", getAlertStatus)

# Returns the senors kind: e.g. capacitive or tension


def getSensorKind(url, body):
    response_data = {"SensorKind": plot_manager.getCurrentPlot().sensor_kind}

    return 200, bytes(json.dumps(response_data), "utf8"), []


usock.routerGET("/api/getSensorKind", getSensorKind)


def getFarmRegistry(url, body):
    return 200, bytes(json.dumps(plot_manager.registrySnapshot()), "utf8"), []


usock.routerGET("/api/getFarmRegistry", getFarmRegistry)


def createFarm(url, body):
    return _creation_response(body, parse_farm_creation, plot_manager.createFarm)


usock.routerPOST("/api/farms", createFarm)


def updateFarm(url, body):
    values = parse_qs(body.decode('utf-8'))
    fields = {key: entries[0] for key, entries in values.items()}
    try:
        farm = plot_manager.updateFarm(**fields)
        return 200, bytes(json.dumps({"farm": farm}), "utf8"), []
    except KeyError as exc:
        return 404, bytes(json.dumps({"status": "error", "error": str(exc)}), "utf8"), []
    except (TypeError, ValueError) as exc:
        return 400, bytes(json.dumps({"status": "error", "error": str(exc)}), "utf8"), []


usock.routerPOST("/api/updateFarm", updateFarm)


def getSensorRegistry(url, body):
    currentPlot = plot_manager.getCurrentPlot()
    registry = _load_sensor_registry()
    entries = [item for item in registry if item.get(
        "plot_id") == getattr(currentPlot, "id", None)]
    return 200, bytes(json.dumps({
        "plot_id": getattr(currentPlot, "id", None),
        "zone_name": getattr(currentPlot, "zone_name", getattr(currentPlot, 'user_given_name', '')),
        "sensors": entries,
    }), "utf8"), []


usock.routerGET("/api/getSensorRegistry", getSensorRegistry)


def _load_debug_device_catalog(plot):
    """Return CSV-backed device choices only for an explicit debug plot.

    Sensor records keep their physical gateway IDs for display/audit, while
    ``data_source`` maps each channel to the converted CSV column consumed by
    training. Production plots never enter this path.
    """
    catalog_setting = os.getenv("DEBUG_SENSOR_CATALOG", "").strip()
    csv_debug_enabled = (
        os.getenv("LOAD_DATA_FROM_CSV", "").strip().lower()
        in {"1", "true", "yes", "on"}
    )
    if not catalog_setting or not csv_debug_enabled:
        return None
    catalog_path = pathlib.Path(catalog_setting)
    if not catalog_path.is_absolute():
        catalog_path = pathlib.Path(PATH) / catalog_path
    with catalog_path.open(encoding="utf-8") as handle:
        catalog = json.load(handle)
    devices = catalog.get("devices") if isinstance(catalog, dict) else None
    if not isinstance(devices, list):
        raise ValueError("Debug sensor catalog must contain a devices list")

    csv_path = pathlib.Path(getattr(plot, "data_from_csv", ""))
    if not csv_path.is_absolute():
        csv_path = pathlib.Path(PATH) / csv_path
    csv_columns = set(pd.read_csv(csv_path, nrows=0).columns)
    sources = {
        sensor.get("data_source")
        for device in devices if isinstance(device, dict)
        for sensor in device.get("sensors", []) if isinstance(sensor, dict)
    }
    missing = sorted(source for source in sources if source not in csv_columns)
    if missing:
        raise ValueError(
            f"Debug sensor catalog references missing CSV columns: {missing}")
    return devices


def getDevices(url, body):
    """Proxy endpoint to fetch `devices` from the configured WaziGate API.
    This lets the UI request `../api/devices` without needing direct access
    to the external gateway URL or handling tokens in the client.
    """
    current_plot, requested_id = _training_request_plot(url)
    if current_plot is None:
        return 404, _json_bytes({"error": "Unknown plot_id", "plot_id": requested_id}), []

    def available(devices):
        # Unscoped discovery retains the full gateway catalog for other clients.
        if not parse_qs(urlparse(url).query).get("plot_id"):
            return devices
        from sensor_availability import available_plot_devices
        return available_plot_devices(
            devices, current_plot, plot_manager.getPlots().values())
    try:
        debug_devices = _load_debug_device_catalog(current_plot)
    except (OSError, ValueError, TypeError, json.JSONDecodeError) as exc:
        logging.getLogger(__name__).exception("Invalid debug sensor catalog")
        return 500, _json_bytes({"error": str(exc)}), ["application/json"]
    if debug_devices is not None:
        _trace_event(
            "devices.discovery.completed", current_plot, scope="plot",
            source="debug_catalog", devices=len(debug_devices),
            sensors=sum(len(device.get("sensors", []))
                        for device in debug_devices),
        )
        return 200, _json_bytes(available(debug_devices)), ["application/json"]

    api_base = NetworkUtils.ApiUrl or ""
    if not api_base:
        return 400, bytes(json.dumps({"error": "ApiUrl not configured"}), "utf8"), []

    devices_url = api_base + "devices"
    headers = {}
    if getattr(NetworkUtils, 'Token', None):
        headers['Authorization'] = f"Bearer {NetworkUtils.Token}"

    try:
        resp = requests.get(devices_url, headers=headers, timeout=10)
        if resp.status_code == 200 and parse_qs(urlparse(url).query).get("plot_id"):
            catalog = resp.json()
            if isinstance(catalog, list):
                catalog = available(catalog)
            elif isinstance(catalog, dict) and isinstance(catalog.get("devices"), list):
                catalog = {**catalog, "devices": available(catalog["devices"])}
            return 200, _json_bytes(catalog), []
        return resp.status_code, bytes(resp.text, "utf8"), []
    except Exception as exc:
        logging.getLogger(__name__).exception("WaziGate device request failed")
        return 500, bytes(json.dumps({"error": "Gateway request failed"}), "utf8"), []


usock.routerGET("/api/devices", getDevices)
usock.routerGET("/api/getAvailableDevices", getDevices)

# Resolve training requests against an explicit stable plot ID when supplied.
# The fallback preserves compatibility with older clients, while the dashboard
# always sends the ID so another browser cannot change its training target.


def _training_request_plot(url):
    query = parse_qs(urlparse(url).query)
    requested_id = query.get("plot_id", [None])[0]
    if requested_id:
        return _plot_by_stable_id(requested_id), requested_id
    plot = plot_manager.getCurrentPlot()
    return plot, getattr(plot, "stable_id", None)


# Frontend polls this to reload the selected plot when training is ready.


def isTrainingReady(url, body):
    current_plot, requested_id = _training_request_plot(url)
    if current_plot is None:
        payload = {"status": "error", "error": "Unknown plot_id",
                   "plot_id": requested_id}
        return 404, _json_bytes(payload), []
    finished = bool(getattr(current_plot, "training_finished", False))
    running = bool(getattr(current_plot, "currently_training", False))
    cache_status = getattr(current_plot, "pipeline_cache_status", "empty")
    reason = getattr(current_plot, "pipeline_cache_reason", None)

    # Running first: a retraining plot keeps its previous model meanwhile.
    if running:
        status = "running"
    elif finished:
        status = "finished"
    elif cache_status == "waiting_for_data":
        status = "waiting_for_data"
    elif cache_status == "error":
        status = "error"
    else:
        status = "idle"

    response_data = {
        "isTrainingFinished": finished,
        "currentlyTraining": running,
        "status": status,
        "error": reason if status in {"error", "waiting_for_data"} else None,
        "training_data_report": getattr(current_plot, "training_data_report", None),
        "recovery_status": getattr(current_plot, "runtime_recovery_status", None),
        "recovery_reason": getattr(current_plot, "runtime_recovery_reason", None),
        "plot_id": getattr(current_plot, "stable_id", requested_id),
    }
    pipeline = getattr(current_plot, "pipeline_result", None)
    recommendation = getattr(pipeline, "recommendation", None)
    response_data["recommendation_available"] = (
        recommendation is not None
        and getattr(recommendation, "urgency", "error") != "error"
    )
    response_data["recommendation_error"] = getattr(
        recommendation, "error_message", None)
    return 200, _json_bytes(response_data), []


usock.routerGET("/api/isTrainingReady", isTrainingReady)

# Starts a thread that runs training, this thread will also start prediction afterwards


def _training_prerequisites(plot):
    missing = []
    if not getattr(plot, 'device_and_sensor_ids_moisture', []):
        missing.append('moisture sensors')
    if not getattr(plot, 'device_and_sensor_ids_temp', []):
        missing.append('temperature sensors')
    if (not getattr(plot, 'crop_type', '')
            and not getattr(plot, 'load_data_from_csv', False)):
        missing.append('production crop')
    if not getattr(plot, 'load_data_from_csv', False):
        try:
            validate_planting_date(getattr(plot, 'crop_type', ''), getattr(plot, 'planting_date', ''))
        except ValueError:
            missing.append('planting date')
    # CSV debug plots may train the physical tension model as observation-only
    # plots. Production/API-backed plots still require a real planting date so
    # no agronomic recommendation can be built from an invented season.
    try:
        threshold = float(getattr(plot, 'threshold_static', 0))
    except (TypeError, ValueError):
        threshold = 0
    if threshold <= 0:
        missing.append('field-calibrated static threshold')
    return missing


def _training_enabled():
    state = create_model.state
    return bool(state.Perform_training) and not (
        state.SkipTraining or state.SkipDataPreprocessing)


def _start_training_in_background(plot, reason):
    """Start (re)training a plot without blocking the caller.

    Returns (status, missing): "started", "running" (already training),
    "missing" (prerequisites incomplete, listed in missing) or "disabled".
    training_thread.start first waits for a running prediction cycle, so it
    runs in its own thread. The plot is marked as training at once: the next
    status request already reports it, and a second start or settings save
    is refused meanwhile.
    """
    if not _training_enabled() or getattr(plot, "_farm_data_cleared", False):
        return "disabled", []
    if getattr(plot, "currently_training", False):
        return "running", []
    missing = _training_prerequisites(plot)
    if missing:
        return "missing", missing
    if not _launch_training(plot, reason):
        return "running", []
    return "started", []


# Claims a plot for training: checking and setting currently_training happen
# under this lock, so two triggers arriving together (button, API call,
# settings save, startup) cannot both start a run for the same plot.
_training_start_lock = threading.Lock()


def _launch_training(plot, reason):
    """Mark the plot as training and run training_thread.start in a thread.

    training_thread.start stops and joins the plot's prediction worker. That
    worker can wait for the shared model lock while another plot trains, so
    a request thread must never call it directly: the request would stay
    open until that other training ends.

    Returns False without starting anything when the plot is already
    training, whichever trigger started that run (including the training
    thread's own scheduled retraining, which sets currently_training itself).
    """
    with _training_start_lock:
        if getattr(plot, "currently_training", False):
            return False
        plot.currently_training = True
        plot.pipeline_cache_status = "running"
        plot.pipeline_cache_reason = None

    def run():
        try:
            training_thread.start(plot)
        except Exception as exc:
            plot.currently_training = False
            plot.pipeline_cache_status = "error"
            plot.pipeline_cache_reason = f"Training could not be started: {exc}"
            logging.getLogger(__name__).exception(
                "Training start (%s) failed for plot %s", reason,
                getattr(plot, "stable_id", plot.id))

    threading.Thread(target=run, daemon=True,
                     name=f"TrainingStart_{getattr(plot, 'stable_id', plot.id)}").start()
    _trace_event(
        "training.started", plot, trigger=reason,
        data_source="csv" if plot.load_data_from_csv else "gateway",
        moisture_sensors=plot.device_and_sensor_ids_moisture,
        temperature_sensors=plot.device_and_sensor_ids_temp,
        threshold_mode=getattr(plot, "threshold_mode", "static"),
    )
    return True


def startTraining(url, body):
    plot, requested_id = _training_request_plot(url)
    if plot is None:
        payload = {"status": "error", "message": "Unknown plot_id",
                   "plot_id": requested_id}
        return 404, _json_bytes(payload), []
    if getattr(plot, 'currently_training', False):
        return 409, _json_bytes({'status': 'error', 'message': 'Training is already running.'}), []
    # A trained plot may be retrained on request: training_thread.start stops
    # the prediction worker and the idle training thread before refitting.
    replay_module = _debug_replay_module()
    replay = replay_module.state(plot) if replay_module else None
    if replay is not None and (replay["busy"] or replay["now"] != replay["start"]):
        return 409, _json_bytes({"status": "error", "message": "Reset the replay before training; the held-out week must not enter training."}), []
    missing = _training_prerequisites(plot)
    if missing:
        payload = {"status": "error", "message": "Training prerequisites missing",
                   "missing": missing}
        return 409, bytes(json.dumps(payload), "utf8"), []
    # Answer at once; training starts in its own thread. The replay check
    # reads currently_training, which _launch_training sets before returning.
    if replay is not None:
        # Starting training and advancing the replay share a lock: otherwise
        # two concurrent UI requests could reveal future rows during fitting.
        with _replay_control_lock:
            if replay["busy"] or replay["now"] != replay["start"] or plot.currently_training:
                return 409, _json_bytes({"status": "error", "message": "Replay is busy or has advanced; reset before training."}), []
            launched = _launch_training(plot, "button")
    else:
        launched = _launch_training(plot, "button")
    if not launched:
        # Another trigger claimed the plot between the check above and here.
        return 409, _json_bytes({'status': 'error', 'message': 'Training is already running.'}), []
    return 200, _json_bytes({"status": "started",
                             "plot_id": getattr(plot, "stable_id", requested_id)}), []


usock.routerGET("/api/startTraining", startTraining)


def getDebugReplay(url, body):
    replay_module = _debug_replay_module()
    if replay_module is None:
        return 503, _json_bytes({"error": "Operational replay is unavailable"}), []
    return 200, _json_bytes(replay_module.payload(plot_manager.getCurrentPlot())), []


_replay_control_lock = threading.Lock()


def controlDebugReplay(url, body):
    replay_module = _debug_replay_module()
    if replay_module is None:
        return 503, _json_bytes({"error": "Operational replay is unavailable"}), []
    payload = replay_module.payload
    plot = plot_manager.getCurrentPlot()
    replay = replay_module.state(plot)
    if replay is None:
        return 404, _json_bytes({"error": "Operational replay is disabled"}), []
    values = parse_qs(body.decode("utf-8")
                      if isinstance(body, bytes) else body)
    action = values.get("action", [""])[0]
    with _replay_control_lock:
        if replay["busy"] or getattr(plot, "currently_training", False):
            return 409, _json_bytes({"error": "Wait for the current model cycle to finish"}), []
        if action == "reset":
            replay.update(now=replay["start"], trained_at=None, error=None)
            plot.training_finished = False
            plot.pipeline_result = None
            plot.predictions = pd.DataFrame()
            plot.best_model = None
            plot.pipeline_cache_status = "empty"
            return 200, _json_bytes(payload(plot)), []
        if action != "step":
            return 400, _json_bytes({"error": "Action must be step or reset"}), []
        if replay["trained_at"] is None or plot.best_model is None:
            return 409, _json_bytes({"error": "Train at the replay start first"}), []
        from runtime_config import get_timing_config
        target = min(replay["end"], replay["now"] + pd.Timedelta(
            hours=get_timing_config(plot).prediction_interval_hours))
        if target <= replay["now"]:
            return 409, _json_bytes({"error": "The replay week has finished"}), []
        replay.update(now=target, busy=True, error=None)

    def predict_step(stop_event):
        try:
            import create_model
            import pipeline_cache
            result = create_model.run_prediction_cycle(plot)
            if stop_event.is_set():
                return
            current, crossing, forecast = result
            plot.predictions = forecast
            plot.threshold_timestamp = crossing
            pipeline_cache.save_cycle(plot, current, crossing, forecast)
        except Exception as exc:
            replay["error"] = str(exc)
            logging.getLogger(__name__).exception("Replay prediction failed")
        finally:
            replay["busy"] = False

    worker = replay_module.ReplayWorker(predict_step)
    plot.prediction_thread = worker
    worker.start()
    return 202, _json_bytes(payload(plot)), []


usock.routerGET("/api/debugReplay", getDebugReplay)
usock.routerPOST("/api/debugReplay", controlDebugReplay)

# Returns tabId of current plot


def getCurrentPlot(url, body):
    response_data = {"currentPlot": plot_manager.CurrentPlotTab}

    return 200, bytes(json.dumps(response_data), "utf8"), []


usock.routerGET("/api/getCurrentPlot", getCurrentPlot)

# ------------------#


if __name__ == "__main__":
    # Load environment variables
    NetworkUtils.get_env()

    # Load all plots once on startup. Debug/demo deployments may point at an
    # isolated configuration directory; production continues to use config/.
    # This keeps presentation fixtures and UI writes out of installation data.
    config_directory = os.getenv("IRRIGATION_CONFIG_DIR", "").strip()
    plot_manager.loadPlots(config_folder=config_directory or None)

    # Activate CSV debug mode before configuration discovery so the sensor
    # columns come from the selected dataset during startup.
    if os.getenv("LOAD_DATA_FROM_CSV") == "True":
        for plot in plot_manager.Plots.values():
            plot.load_data_from_csv = True

    # Bound logs.log by SIZE (an active log's mtime is always recent, so the age-based
    # cleaner below never fires on it) - set up before anything logs
    setup_logging()

    # Get saved config from all plots and save it in objects
    getConfigsFromAllFiles()
    # Import the ML runtime only after fail-fast configuration checks succeed.
    import create_model as create_model_module
    import training_thread as training_thread_module
    create_model = create_model_module
    training_thread = training_thread_module

    # Detect debug configuration on start, adjust globals accordingly.
    if os.getenv("LOAD_DATA_FROM_CSV") == "True":
        for plot in plot_manager.Plots.values():
            plot.load_data_from_csv = True
    if os.getenv("SKIP_DATA_PREPROCESSING") == "True":
        # Workers read shared flags from create_model.state, not package aliases.
        create_model.state.SkipDataPreprocessing = True
    if os.getenv("SKIP_TRAINING") == "True":
        create_model.state.SkipTraining = True
    if os.getenv("PERFORM_TRAINING") == "False":
        create_model.state.Perform_training = False

    sync_sensor_registry_from_plots()

    # Keep runtime snapshots on the same persistent installation mount as SQLite.
    if os.getenv("APP_STATE_DB"):
        os.environ.setdefault("IRRIGATION_CACHE_DIR", str(
            pathlib.Path(os.environ["APP_STATE_DB"]).parent / "forecast_cache"))
    from runtime_recovery import recover_plot
    import runtime_config
    recovered_models = []
    for restored_plot in plot_manager.getPlots().values():
        try:
            if recover_plot(restored_plot, runtime_config.Max_fallback_prediction_age_hours):
                recovered_models.append(restored_plot)
        except Exception:
            logging.getLogger(__name__).exception("Runtime recovery failed for plot %s", restored_plot.stable_id)

    # Start thread that deletes old models and data regularly to save memory.
    # file paths: prune old FILES, keep the folder tree (models/<plot>/... stays intact)
    file_cleanup_paths = ["models", "hyperband_dir", "data/subprocess_temp",
                          "catboost_info", "test-reports"]
    # dir globs: delete the WHOLE matching folder once old (per-run scratch)
    dir_cleanup_globs = ["tmp/tuning_*", "tmp/nn_*"]
    # file globs: prune only these files (data/debug also holds datasets - never rmtree it)
    file_cleanup_globs = ["data/cache/saved_variables_plot_*.pkl"]
    model_cleaner = schedule_model_cleanup(
        file_cleanup_paths, dir_cleanup_globs,
        file_cleanup_globs, interval_days=7)  # Check every week

    # Clean logs
    log_cleaners = schedule_log_cleanup()

    # Former Start serving -> obsolete, now start in thread with recovery mechanism
    # usock.sockAddr = NetworkUtils.Proxy
    # usock.start() # will be "stuck" in here, code afterwards is not executed

    # Start serving in a dedicated thread -> no blocking, always
    server_thread = threading.Thread(
        target=usock.start_with_recovery, name="HTTP_Server")
    server_thread.daemon = False  # Keep alive until shutdown
    server_thread.start()
    print("Server started and running in thread:", server_thread.name)

    # A restored forecast is display-only. Only a new successful prediction
    # cycle may publish live evidence; no cached commands are replayed here.
    if create_model.state.Perform_training and not (
            create_model.state.SkipTraining or create_model.state.SkipDataPreprocessing):
        for restored_plot in recovered_models:
            training_thread.resume(restored_plot)

    # DEBUG: directly start training for testing purposes, if production check configuration is present
    # training_thread.start(plot_manager.getCurrentPlot())

    # Start training for all untrained plots that have a config, heavy, only PRODUCTION, DEBUG
    # A plot whose fitted model was not restored has no live predictions, even
    # when an old forecast was restored for display: train it again.
    if Auto_start_training:
        for p in plot_manager.getPlots().values():
            if p in recovered_models:
                continue
            started, missing = _start_training_in_background(p, "startup")
            if started == "missing":
                logging.getLogger(__name__).warning(
                    "Auto-training skipped for plot %s; prerequisites missing: %s",
                    getattr(p, "stable_id", getattr(p, "id", "?")), missing)

    # Keep main thread alive
    from schedule_dispatcher import ScheduleDispatcher
    schedule_worker = ScheduleDispatcher()
    schedule_worker.start()
    try:
        while True:
            # A dead prediction worker must recover independently of training.
            if create_model.state.Perform_training and not (
                    create_model.state.SkipTraining or create_model.state.SkipDataPreprocessing):
                import prediction_thread
                for monitored_plot in list(plot_manager.getPlots().values()):
                    try:
                        prediction_thread.ensure_running(monitored_plot)
                    except Exception:
                        logging.getLogger(__name__).exception(
                            "Prediction worker recovery failed for plot %s", monitored_plot.stable_id)
            time.sleep(30)
    except KeyboardInterrupt:
        print("\nShutting down server...")
    finally:
        # Stop workers before the HTTP server so no background task continues
        # mutating plot state during container shutdown.
        schedule_worker.stop()
        schedule_worker.join()
        for cleaner in [model_cleaner, *log_cleaners]:
            cleaner.stop()
        stop_background_workers(
            plot_manager.getPlots(), [model_cleaner, *log_cleaners])
        usock.stop()
        server_thread.join(timeout=30)
