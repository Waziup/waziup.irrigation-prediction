# Irrigation Prediction (WaziFarm): Developer Documentation

This WaziApp runs on a WaziGate. For every plot of a farm it:

- trains a model that forecasts soil tension from sensor history and weather;
- tracks the crop's growth stage from temperature (growing degree days) and satellite vegetation indices;
- combines both into an irrigation recommendation: whether to irrigate, when, and how many cubic metres;
- optionally switches a pump or valve through the WaziGate and checks the delivered volume with a flow meter.

The user interface is a React app called WaziFarm (`frontend/`). The older HTML interface (`ui/`) is still served.

About this document:

- It describes `main` after the phenology-engine merge (PR #17), plus the uncommitted working-tree changes of 2026-12-17.
- End-user instructions are in [help/user_guide.md](help/user_guide.md). Install and build basics are in [README.md](README.md).
- Line numbers are left out because they go stale. Search for the function names given here.
- The sections describe what the code does. Behaviour that looks unintended is collected in [Known issues and open ends](#17-known-issues-and-open-ends).

## Contents

1. [Architecture](#1-architecture)
2. [Repository layout](#2-repository-layout)
3. [Development workflow](#3-development-workflow)
4. [Runtime](#4-runtime)
5. [Configuration reference](#5-configuration-reference)
6. [Persistence](#6-persistence)
7. [Farm, plots and boundaries](#7-farm-plots-and-boundaries)
8. [Sensors and soil](#8-sensors-and-soil)
9. [Weather](#9-weather)
10. [ML pipeline](#10-ml-pipeline)
11. [Phenology engine and crop model](#11-phenology-engine-and-crop-model)
12. [Irrigation decision and water amount](#12-irrigation-decision-and-water-amount)
13. [Irrigation execution](#13-irrigation-execution)
14. [HTTP API](#14-http-api)
15. [Frontend](#15-frontend)
16. [Legacy UI](#16-legacy-ui)
17. [Known issues and open ends](#17-known-issues-and-open-ends)

---

## 1. Architecture

### Deployment

| Item | Value |
|---|---|
| Container | `waziup.irrigation-prediction`, compose service `wazi-app`, arm64, `restart: always`, memory limit 3100 MB |
| Process | `python main.py` in `/root/src`, output piped through `tee -a python_logs.log` |
| HTTP | Unix socket `/var/lib/waziapp/proxy.sock`. The WaziGate edge forwards `/apps/waziup.irrigation-prediction/<path>` to it as `/<path>`, so the app sees `/ui/…` and `/api/…` |
| Gateway API | `API_URL`. In the container this is `http://wazigate:80/`, via `extra_hosts: wazigate:host-gateway` |
| Volume | The app folder on the gateway, `/var/lib/wazigate/apps/waziup.irrigation-prediction/`, mounted at `/var/lib/waziapp/` |
| Persistent state | SQLite `/var/lib/waziapp/data/wazifarm.sqlite3`, plus `forecast_cache/` and `runtime_models/` in the same folder |
| Not persistent | Everything under `/root/src`: code, `models/`, `logs.log`, `python_logs.log`, `tmp/`. It is lost when the container is recreated |

External services:

- **WaziGate API**: devices, sensor values, actuator commands, auth token.
- **SpaceIoTBox** (`SPACEIOTBOX_BASE_URL`, key in `SPACEIOTBOX_API_KEY`): hourly weather (`/v1/agro_climate/land`) and NDVI/NDRE satellite scenes (`/v1/eo/stac/…`). It covers the Lake Victoria region only.
- **Open-Meteo**: ERA5 archive and forecast. Used outside the SpaceIoTBox coverage and to fill gaps.
- **Browser map tiles**: Esri World Imagery and OpenStreetMap. The map falls back to a drawn schematic when tiles fail.

### Threads and processes

| Thread or process | Started by | Job |
|---|---|---|
| Main thread | `main.py` | Startup, then every 30 s it restarts dead prediction workers (`prediction_thread.ensure_running`) |
| `HTTP_Server` | Startup | `usock.start_with_recovery`: threaded HTTP server with one thread per request, restarted 5 s after a crash |
| `TrainingThread_<plot>` | `/api/startTraining`, restart recovery | Runs the first training at once, then retrains daily at noon |
| `PredictionThread`, one per plot | After training, recovery, watchdog | Prediction cycle about every hour, earlier on refresh requests |
| `ScheduleDispatcher` | Startup | Executes due irrigation schedules, polling every 30 s |
| `IrrigationMonitor-<op>` | Automatic irrigation | Polls the flow meter until the target volume is delivered, then switches off |
| `IrrigationCheckRoutine-<op>` | Non-automatic irrigation command | One flow-meter check 3 h after the command |
| `ui-read`, at most 4 | Slow GET endpoints | Computes weather, satellite, crop growth and recommendations in the background |
| Model and log cleaners | Startup | Prune old files weekly; check log files daily |
| Child processes | Training | PyCaret and Keras tuning and ensembling (`subprocess_manager.py`) |

Only one training or prediction runs at a time in the whole process, across all plots. Both take the lock in `create_model.state.model_operation()`.

### Data flow of one pipeline cycle

```
WaziGate API ─── sensor history ─────┐
SpaceIoTBox / Open-Meteo ─ weather ──┼─► create_model: features ─► model ─► soil-tension forecast
SpaceIoTBox EO ─ NDVI / NDRE ────────┤                                      (smoothed_values)
                                     └─► phenology: GDD ─► stage ─► Kc ─► ETc ─► stress threshold(s)
                                                              │
                     run_complete_cycle ◄─────────────────────┘
                       ├─ sensor safety gates (sensor_quality)
                       ├─ decision_engine.evaluate_forecast ─► urgency
                       └─ PipelineCycleResult ─► plot.pipeline_result, forecast cache
                                     │
recommendation_contract (v2: action, timing, water volume) ◄── forecast_irrigation (water balance)
                                     │
actuation.main ─► operations ledger (SQLite) ─► pump or valve through the WaziGate actuator API
```

### Terms

- **Farm**: exactly one per installation, with a boundary polygon. There are no farm IDs.
- **Plot**: a boundary inside the farm. A plot is identified in three ways:
  - stable ID `plot-<12 hex>`, used by new endpoints and the React app;
  - legacy numeric ID `N`, from the config file name `current_config_plotN.json`, still used as a key in caches, sensor registry and alert history;
  - tab number, its 1-based position in the UI.
- **Current plot**: one selection for the whole server (`POST /api/setPlot`), persisted in SQLite. Many older endpoints act on it; newer ones take `plot_id`.
- **Pipeline cycle**: one training or prediction run. Its result is a `PipelineCycleResult` in `plot.pipeline_result`.
- **Operation**: an irrigation entry in the operations ledger. It comes from a recommendation, a manual command or a schedule.

---

## 2. Repository layout

### Entry point, HTTP, shared helpers

| File | Purpose |
|---|---|
| [main.py](main.py) | Application entry point, all HTTP route handlers, startup and shutdown, log and model cleaners, sensor registry helpers |
| [usock.py](usock.py) | HTTP server on the Unix socket: routing, origin check, body limits, `start_with_recovery` |
| [utils.py](utils.py) | `NetworkUtils` (env loading, `API_URL`, gateway token) and `TimeUtils` (timezones) |
| [api_contract.py](api_contract.py) | `json_safe`: JSON normalization (NaN to null, timestamps to ISO) |
| [background_reads.py](background_reads.py) | `ReadCache` / `UI_READS`: background single-flight cache for slow GET endpoints |

### Farm, plots, storage

| File | Purpose |
|---|---|
| [state_store.py](state_store.py) | SQLite access for farm, plots, plot settings, sensor registry, irrigation history, alerts and metadata |
| [farm_registry.py](farm_registry.py) | `FarmRegistry`: the one farm and its plots, with stable IDs and boundaries |
| [plot_manager.py](plot_manager.py) | Runtime `Plot` objects, current plot, create, remove and reset plots |
| [plot.py](plot.py) | `Plot` class: settings, sensor data access, runtime state |
| [spatial_creation.py](spatial_creation.py) | Validates JSON requests that create a farm or plot |
| [spatial_editing.py](spatial_editing.py) | Replaces a farm or plot boundary, with versioning |
| [geometry_validation.py](geometry_validation.py) | Polygon rules: containment, overlap, geodesic area |
| [farm_reset.py](farm_reset.py) | Clears all farm data owned by the app |
| [removal_recovery.py](removal_recovery.py) | Reconciles old plot-removal journals at startup |
| [plot_location.py](plot_location.py) | Plot reference point for satellite data (GPS or boundary) |
| [farm_config.py](farm_config.py) | `FarmConfig` dataclass. Only used as a type hint; never instantiated |

### Sensors, soil, weather, satellite

| File | Purpose |
|---|---|
| [sensor_roles.py](sensor_roles.py) | Splits moisture channels into tension, VWC and unknown |
| [sensor_availability.py](sensor_availability.py) | Hides sensors already used by other plots in device lists |
| [sensor_quality.py](sensor_quality.py) | Raw tension observations and safety gates for advice and automatic control |
| [soil_calibration.py](soil_calibration.py) | Validates retention curves and soil calibration |
| [soil_presets.json](soil_presets.json) | 17 soil presets (retention curve, FC, PWP, texture class). Also imported by the frontend |
| [spaceiotbox_client.py](spaceiotbox_client.py) | SpaceIoTBox HTTP client and weather frame, with Open-Meteo fallback |
| [farm_weather.py](farm_weather.py) | Shared hourly weather cache in SQLite |
| [weather_ranges.py](weather_ranges.py) | Date ranges for the weather endpoint |
| [weather_snapshot.py](weather_snapshot.py) | Last weather endpoint payload, kept for provider outages |
| [weather_quality.py](weather_quality.py) | Daily ET0 sums with completeness rules, duplicate checks |
| [spaceiotbox_satellite.py](spaceiotbox_satellite.py) | NDVI/NDRE from the SpaceIoTBox EO/STAC catalog and `/land` |
| [plot_satellite.py](plot_satellite.py) | Shared satellite history cache per location |
| [eo_observation.py](eo_observation.py) | Vegetation trend and green-up detection for display |

### Phenology and crop water

| File | Purpose |
|---|---|
| [crops.py](crops.py) | Crop parameter registry (`CROP_PARAMS`) |
| [phenology_engine.py](phenology_engine.py) | GDD, growth stage, Kc from GDD and satellite, canopy validation |
| [crop_model.py](crop_model.py) | `CropState`, season status, stress thresholds (static and dynamic), forecast thresholds |
| [growth_estimate.py](growth_estimate.py) | Growth and water demand for the UI panel |
| [water_demand.py](water_demand.py) | ETc, net and gross irrigation, volume |
| [planting_date.py](planting_date.py) | Planting date validation; the date is always entered by the farmer |

### ML pipeline and workers

| File | Purpose |
|---|---|
| [create_model/](create_model/) | Training and prediction pipeline (package, [section 10](#10-ml-pipeline)) |
| [training_data_policy.py](training_data_policy.py) | History window selection, minimum data checks, `InsufficientTrainingData` |
| [subprocess_manager.py](subprocess_manager.py) | Runs tuning and ensembling in child processes |
| [tune_grids.py](tune_grids.py) | PyCaret hyperparameter grids |
| [training_thread.py](training_thread.py) | Training worker per plot |
| [prediction_thread.py](prediction_thread.py) | Prediction worker per plot |
| [forecast_refresh.py](forecast_refresh.py) | Coalesced "refresh the forecast" requests |
| [runtime_config.py](runtime_config.py) | Timing defaults and `get_timing_config` |
| [pipeline_cache.py](pipeline_cache.py) | Signed cache of the last pipeline cycle per plot |
| [runtime_recovery.py](runtime_recovery.py) | Restores models and forecasts after a restart |

### Decision and irrigation

| File | Purpose |
|---|---|
| [decision_engine.py](decision_engine.py) | Urgency from the tension forecast and thresholds |
| [forecast_irrigation.py](forecast_irrigation.py) | Soil-water balance and volume for the next irrigation |
| [recommendation_contract.py](recommendation_contract.py) | Recommendation JSON, schema version 2.0 |
| [irrigation_plan.py](irrigation_plan.py) | Which operations count as planned irrigation |
| [actuation.py](actuation.py) | Runtime crop state, recommendation assembly, operation execution, pump commands, flow verification |
| [pump_control.py](pump_control.py) | Manual pump on/off per plot |
| [schedule_dispatcher.py](schedule_dispatcher.py) | Executes due schedules |
| [operations_store.py](operations_store.py) | Operations ledger, events, alerts (SQLite) |
| [dashboard_contract.py](dashboard_contract.py) | Farm dashboard payload |
| [farm_map_contract.py](farm_map_contract.py) | Farm map payload (dashboard plus geometry) |

### Tests, tools, other

| Path | Purpose |
|---|---|
| [tests/test_satellite_validation.py](tests/test_satellite_validation.py) | Offline unit tests of the canopy validation |
| [unittest_irrigation_prediction_app.py](unittest_irrigation_prediction_app.py) | API integration tests, run inside the container (outdated, see [3.11](#311-tests)) |
| [test_kisumu_live.py](test_kisumu_live.py) | Live smoke test against SpaceIoTBox |
| [probe_spaceiot.py](probe_spaceiot.py) | One-off probe of SpaceIoTBox `/land` and `/water` |
| `testifu.py` | Untracked. Runs PyCaret tuning in-process for debugging |
| `scripts/push-to-gateway.sh` | Local helper, ignored by git and Docker ([3.9](#39-copying-changed-files-into-a-running-container)) |
| [frontend/](frontend/) | React app (WaziFarm), [section 15](#15-frontend) |
| [ui/](ui/) | Legacy HTML UI, [section 16](#16-legacy-ui) |
| [config/](config/) | Legacy plot config files and templates ([6.3](#63-legacy-files)) |
| `data/` | Local SQLite DB, caches and debug CSV fixtures (`data/debug/`) |
| [help/](help/) | End-user guide (md, docx, pdf), screenshots, architecture diagram |
| [Dockerfile](Dockerfile), [docker-compose.yml](docker-compose.yml) | Image and container definition |
| [Jenkinsfile](Jenkinsfile) | CI: cross-build, deploy to a test gateway, tests, optional Docker Hub push |
| [package.json](package.json) | WaziApp manifest (name, menu entry, icons) |
| [requirements.txt](requirements.txt) | Python dependencies for local use. The image installs its own list |
| `models/`, `hyperband_dir/`, `catboost_info/`, `tmp/`, `test-reports/` | Generated at runtime |
| [notes.txt](notes.txt) | Old personal notes |

---

## 3. Development workflow

### 3.1 Prerequisites

- **Python 3.9**, the image's version (`python:3.9-slim-bookworm`).
  - The `pip install` lines in the Dockerfile are the authoritative dependency list.
  - `requirements.txt` is similar, adds numpy, pandas and cloudpickle, and is not used by the image.
  - TensorFlow, PyCaret, scikit-learn, XGBoost, CatBoost, scikeras and keras-tuner are needed only for training and prediction.
- **Node 24.22.0** (`frontend/.nvmrc`) for the frontend. `.npmrc` sets `save-exact=true`.

### 3.2 Running the backend on a PC

1. Edit `.env` in the repo root. It is tracked in git despite the ignore rule, so don't commit personal values.
   - `API_URL`: the gateway API, e.g. `http://<gateway-ip>/`, or `http://localhost:8080/` for a local wazigate-edge.
   - `Proxy_URL=proxy.sock`: the socket is created in the repo root.
   - `TRUSTED_BROWSER_ORIGINS`: browser origins allowed to POST ([3.4](#34-running-inside-a-local-wazigate-edge)).
   - Debug flags ([3.5](#35-debug-data-modes)).
2. For a gateway that is not `wazigate`, `localhost`, `127.0.0.1` or `::1`, also set `WAZIGATE_USERNAME` and `WAZIGATE_PASSWORD`. The app then gets a token from `POST <API_URL>auth/token`, and renews it once on a 401.
3. Run `python main.py` from the repo root.
   - Startup fails without a valid `API_URL`.
   - The database is created as `data/wazifarm.sqlite3` unless `APP_STATE_DB` is set.
4. An empty database has no farm. The UI then opens the setup wizard (`#/setup`).

`SpatialSchemaError` at startup means the database was created by an older version (a `farms` table, or no geometry columns). Move the file aside or point `APP_STATE_DB` at a new file.

### 3.3 Frontend dev server

```bash
cd frontend
npm ci
npm run dev        # http://127.0.0.1:5173/
```

- Vite forwards `/api` and `/legacy-ui` to the backend socket `../proxy.sock` (`WAZIFARM_API_SOCKET` in `frontend/.env.development`).
- The proxy keeps the browser `Host` header, so the backend's same-origin check passes.
- `npm run check` runs every frontend check:
  - dependency tree;
  - style rules (`scripts/check-styles.mjs`: Tailwind only, no CSS files, no `style` attributes);
  - eslint with zero warnings;
  - prettier;
  - typecheck and build.
- The backend serves the built app at `/ui/` from `frontend/dist`. Without a build, `/ui/` answers 503 "React build unavailable".

### 3.4 Running inside a local wazigate-edge

With wazigate-edge and wazigate-dashboard running locally on port 8080, open:

```
http://localhost:8080/dev.html#/apps/waziup.irrigation-prediction/ui/
```

POST requests from that page carry `Origin: http://localhost:8080`. The backend rejects them with 403 `Cross-origin request rejected` unless one of these holds:

- the origin is listed exactly (scheme, host and port) in `TRUSTED_BROWSER_ORIGINS`;
- the origin equals the `Host` header;
- `TRUST_WAZIGATE_PROXY_HEADERS` is on and `Sec-Fetch-Site: same-origin` or a matching `X-Forwarded-Host` is present.

GET requests are never checked. See [14.1](#141-routing-and-request-rules).

### 3.5 Debug data modes

| Variable | Effect |
|---|---|
| `LOAD_DATA_FROM_CSV="True"` | Sensor data comes from `plot.data_from_csv` (default `data/debug/synthetic_tension_dresden.csv`) instead of the gateway. The device list comes from `DEBUG_SENSOR_CATALOG` (JSON, path relative to the repo). The history chart reads the CSV. Past predictions are not cut ([10.6](#106-forecast-and-post-processing)) |
| `IRRIGATION_CONFIG_DIR` | Alternative folder for legacy config files |
| `PERFORM_TRAINING="False"` | No model runs. Workers restore the last cached cycle if it is at most 24 h old |
| `SKIP_TRAINING="True"`, `SKIP_DATA_PREPROCESSING="True"` | Now only stop three things: resuming recovered plots, the prediction watchdog, and starting the prediction thread after training. Loading debug CSVs instead of training exists only in `create_model/legacy.py` |
| `IRRIGATION_TRACE_EVENTS=1` | Writes `[IRRIGATION_TRACE] {json}` lines for configuration, training, sensor, weather, satellite and phenology events |
| `Auto_start_training` (constant in `main.py`, `True`) | Startup trains every plot whose fitted model was not restored ([4.1](#41-startup-sequence)) |

The variables are compared as exact strings: `"True"` or `"False"`.

`/api/debugReplay` expects a `debug_replay` module that is not in the repository, so it always answers 503.

### 3.6 Building the image

```bash
docker buildx build --platform linux/arm64/v8 -t waziup/irrigation-prediction:latest --load .
```

The Dockerfile is layered so that a source change rebuilds only the last layers:

1. `frontend-build` stage: `npm ci`, then `npm run build`. This stage also needs `soil_presets.json`.
2. System packages.
3. ML stack (tensorflow, pycaret, …). This is the slow layer.
4. Light Python dependencies.
5. WaziApp package: `/index.zip` containing `docker-compose.yml` and `package.json`.
6. Built UI, then `COPY . /root/src/`.

Notes:

- `--no-cache` (used in the README and Jenkinsfile) defeats this layering.
- The Dockerfile declares no `CACHEBUST` build argument, so passing one has no effect.
- `.dockerignore` excludes, among others: `.env`, logs, pickles, `*.md`, `*.txt`, `*.csv`, `config/*` (except `farms.yaml`), `help/`, model and cache folders, `frontend/node_modules`, `frontend/dist`, and `scripts/push-to-gateway.sh`.

### 3.7 Installing on a gateway

1. Copy `docker-compose.yml` and `package.json` to `/var/lib/wazigate/apps/waziup.irrigation-prediction/`.
2. Load the image: `docker save <image> | gzip | ssh pi@<gateway-ip> docker load`.
3. Run `docker-compose up -d` in that folder.

Alternatively, install `waziup/irrigation-prediction:latest` from Docker Hub through the WaziGate UI.

### 3.8 Debugging the container on a gateway

The repository has no debug configuration for the container. On the gateway, put a `docker-compose.override.yml` next to `docker-compose.yml`; compose reads it automatically:

```yaml
services:
  wazi-app:
    entrypoint: ["sh", "-c", "pip install -q debugpy && unbuffer python -m debugpy --listen 0.0.0.0:5678 --configure-subProcess False main.py 2>&1 | tee -a python_logs.log"]
    ports:
      - "127.0.0.1:5678:5678"
```

1. `docker-compose up -d` recreates the container with the override.
2. Open a tunnel from the PC: `ssh -N -L 5678:127.0.0.1:5678 pi@<gateway-ip>`.
3. In VS Code, start "Python: Attach to gateway container" from `.vscode/launch.json`. It attaches to `localhost:5678` and maps the workspace to `/root/src`.

`--configure-subProcess False` keeps debugpy out of the tuning child processes. Any change to the compose files recreates the container on the next `up -d` ([what is lost](#deployment)).

### 3.9 Copying changed files into a running container

`scripts/push-to-gateway.sh` is a local helper, ignored by git and Docker:

```bash
scripts/push-to-gateway.sh pi@<gateway-ip>                    # every *.py that differs from HEAD
scripts/push-to-gateway.sh pi@<gateway-ip> frontend/dist      # given paths, relative to the repo root
```

- It sends the files with `tar` over one SSH connection, then runs `docker cp` into `/root/src/` and `docker restart` on the gateway.
- `CONTAINER` overrides the container name.
- The files stay until the container is recreated.

A restart starts a new process, so fitted models come back only through restart recovery ([4.4](#44-restart-recovery)). Recovery refuses snapshots whose code or settings changed:

- Editing any of these invalidates the model snapshot: `create_model/features.py`, `nn_training.py`, `prediction.py`, `constants.py`, `soil.py`, or `sensor_roles.py`. The plot then has to be trained again.
- Editing any of these invalidates only the cached forecast: `crop_model.py`, `phenology_engine.py`, `decision_engine.py`, `create_model/orchestration.py`, `recommendation_contract.py`.
- Saving plot settings has the same effect as the first list. The only exception is the training start date.

### 3.10 Logs

| File (in `/root/src`) | Source | Limit |
|---|---|---|
| `logs.log`, `logs.log.1` | Python `logging`, set up by `setup_logging()` | Rotates at 30 MiB, one backup |
| `python_logs.log` | stdout and stderr through `tee -a` in the entrypoint | None |

`docker logs waziup.irrigation-prediction` shows the same stream as `python_logs.log`. Both files are in the container layer, not on the volume.

### 3.11 Tests

| Test | How to run | Notes |
|---|---|---|
| `tests/test_satellite_validation.py` | `PYTHONPATH=. python3 tests/test_satellite_validation.py` | Offline. **2 of 5 tests fail** (`test_aligned_trends_agreement`, `test_lagged_satellite_history_is_used`). They still expect the old tension-based satellite comparison |
| `unittest_irrigation_prediction_app.py` | Inside the container: `python3 unittest_irrigation_prediction_app.py`. Writes JUnit XML to `test-reports/` | Needs the running app socket and a gateway. **Outdated**: uses form-encoded `addPlot`, GET on the POST-only `irrigateManually`, `/api/api/…` URLs. It also rewrites `.env` |
| `test_kisumu_live.py` | `RUN_LIVE_SPACEIOTBOX_TESTS=1 SPACEIOTBOX_API_KEY=… python -m unittest test_kisumu_live` | Live network. Writes `data/test_kisumu_live_outputs/` |
| `probe_spaceiot.py` | `python probe_spaceiot.py` | Prints SpaceIoTBox coverage for three sites |
| Crop registry | `python phenology_engine.py --list-crops` | Prints the crop table |
| Frontend | `cd frontend && npm run check` | vitest is installed but there are no frontend tests |

### 3.12 CI (Jenkins)

The `Jenkinsfile` has a global timeout of 3 h. Stages:

1. Buildx setup with QEMU.
2. arm64 cross-build with `--no-cache --pull`.
3. Removal of old untagged images.
4. Deployment to a LAN test gateway: `docker save | ssh docker load`, copy the compose file and manifest, write the SpaceIoTBox key to `/var/lib/wazigate/secrets/<app>/spaceiotbox_api_key`, then `docker-compose stop/rm/up`.
5. Startup log inspection.
6. Integration tests inside the deployed container.
7. Image archived as `irrigation_prediction_docker_image.tar.gz`.
8. Optional Docker Hub push, controlled by the parameter `perform_push_duckerhub`.

Credential IDs: `SSH_PASSWORD_WAZIGATE`, `SPACEIOTBOX_API_KEY`. The frontend lint and format checks do not run in CI; the Docker build only typechecks and builds.

---

## 4. Runtime

### 4.1 Startup sequence

All of this is in `main.py` under `if __name__ == "__main__":`.

1. `NetworkUtils.get_env()` loads `.env` (existing environment variables win) and validates `API_URL`.
2. `plot_manager.loadPlots()` reads the farm registry from SQLite and builds a `Plot` per plot. It first reconciles old removal journals.
3. If `LOAD_DATA_FROM_CSV == "True"`, every plot is switched to CSV mode.
4. `setup_logging()`, then `getConfigsFromAllFiles()`, which loads each plot's settings.
5. Lazy import of `create_model` and `training_thread`. The debug flags are written to `create_model.state`.
6. `sync_sensor_registry_from_plots()`.
7. If `APP_STATE_DB` is set, `IRRIGATION_CACHE_DIR` defaults to `<db folder>/forecast_cache`.
8. `runtime_recovery.recover_plot()` for each plot ([4.4](#44-restart-recovery)).
9. Model cleaner (runs once now, then every 7 days) and log cleaners ([4.5](#45-background-cleanup)).
10. The HTTP server thread starts.
11. Plots with a recovered model are resumed (`training_thread.resume`): the prediction thread starts and retraining is scheduled. This is skipped when training is disabled or a skip flag is set.
12. If `Auto_start_training` is set (the default), every plot whose fitted model was not restored is trained in the background, if it meets the training prerequisites. A restored old forecast does not count: without a model there are no new predictions. Training is off when `PERFORM_TRAINING` is not `True` or a skip flag is set.
13. `ScheduleDispatcher` starts.
14. Watchdog loop: every 30 s, `prediction_thread.ensure_running(plot)` for every plot.

### 4.2 Training worker (`training_thread.py`)

**Starting.** `training_thread.start(plot)` runs these steps under the prediction start lock:

1. Stops and joins the plot's prediction thread. This waits for a running prediction cycle to finish.
2. Stops and joins the old training thread.
3. Sets `currently_training=True` and `pipeline_cache_status="running"`.
4. Starts `TrainingThread(plot, start_immediately=True)`.

`resume(plot)` instead starts the prediction thread and a training thread that waits for its schedule.

**Automatic starts.** `main._start_training_in_background(plot, reason)` is used after a successful settings save (`setConfig` with status 200) and at startup ([4.1](#41-startup-sequence)).
- It checks that training is enabled, the plot is not already training, and the training prerequisites are met.
- It marks the plot as training at once (`currently_training`, status `running`), then calls `training_thread.start` in a short-lived thread (`main._launch_training`). That call stops and joins the prediction worker, and the worker can be waiting for the shared model lock while another plot trains. A request thread must therefore never call `training_thread.start` directly, or the request stays open until that other training ends.
- It returns `started`, `running`, `missing` (with the missing items) or `disabled`. `setConfig` passes this on as `training: {status, missing}` and in its `message`.
- `GET /api/startTraining` (the settings page's button) remains for plots that are not trained, for example after a training error. It also starts through `_launch_training` and answers at once.

**Schedule.**
- The first cycle after `start()` runs at once.
- After that, the thread sleeps until 12:00 (container clock), `retrain_interval_days` days later (default 1). In practice that means daily retraining at noon.
- The waits use `Event.wait`, which is not checked against the wall clock (unlike the prediction worker).
- `plot.train_period_days` is calculated during feature creation but no code reads it.

**One cycle (`run_cycle`).**
- With `Perform_training`:
  1. `create_model.run_training_cycle(plot)`.
  2. `pipeline_cache.save_cycle()`.
  3. `runtime_recovery.save_model_state()`. A failure here is only recorded.
  4. Status `saved`.
- Without `Perform_training`: restore the cached cycle (at most 24 h old), or record it as unavailable.

**After success.**
1. `training_finished=True`, then memory is freed.
2. `actuation.main()` runs for the new result.
3. The prediction thread starts if it isn't already running.

**Errors.**
- `InsufficientTrainingData`: `pipeline_cache_status="waiting_for_data"`, reason = exception text. The thread then **ends without retrying**; training must be started again.
- Any other exception: `pipeline_cache_status="error"`, `training_finished=False`. It retries after `error_retry_seconds` (1800 s). After a failed scheduled retrain, it also waits for the next noon.

`pipeline_cache_status` values: `empty`, `running`, `saved`, `loaded`, `unavailable`, `error`, `waiting_for_data`.

### 4.3 Prediction worker and refresh requests

**`prediction_thread.py`**

- The first cycle runs as soon as the thread starts.
- Each cycle:
  1. `create_model.run_prediction_cycle(plot)`.
  2. `pipeline_cache.save_cycle()`.
  3. `actuation.main()`.
  4. Arms a 10 s health-check timer (`plot.check_threads`).
- **Interval:** the worker waits `min(predict_period_hours, 1)` hours. The default setting is 3 h, so in practice it runs hourly.
- Waits re-check the wall clock at least every 30 s, so a suspended host or a clock jump cannot hold up an overdue cycle.
- **On errors:** status `error`, retry after `error_retry_seconds`.
- `ensure_running(plot)` starts a worker only if all of these hold:
  - the farm was not cleared;
  - the plot is not training;
  - a fitted model exists (`best_model`);
  - no worker is alive.

  It never trains.

**`forecast_refresh.request_forecast_refresh(plot, reason)`** wakes the plot's prediction worker early.
- Requests are coalesced: at most one refresh-driven cycle per 5 min.
- It never trains and never actuates.
- Callers:
  - Changed sensor averages (`getValuesForDashboard`): `sensor_readings_changed`.
  - Changed weather forecast days (`getWeatherForecast`): `weather_forecast_changed`, for all plots of the farm.
  - An irrigation operation reaching `completed` or `verified`: `irrigation_delivery_changed`.
  - A manual pump OFF: `manual_irrigation_stopped`.
  - A due automatic recommendation operation (schedule dispatcher): `forecast_irrigation_due`.

### 4.4 Restart recovery

At startup `runtime_recovery.recover_plot(plot, 24)` runs per plot. It never trains and never sends commands.

| What | File | Check before use |
|---|---|---|
| Forecast (last `PipelineCycleResult`, predictions) | `<IRRIGATION_CACHE_DIR>/saved_variables_plot_<N>.pkl`, plus `.sig` | HMAC signature, `cache_version=4`, config digest, forecast implementation digest, at most 24 h old |
| Fitted model (`best_model`, `best_exp`, `data_scaler`, `use_pycaret`, `model_artifacts`) | `<IRRIGATION_MODEL_STATE_DIR>/<plot_id>/inference.snapshot` (HMAC line plus cloudpickle) | Signature, version, plot ID, config digest, implementation digest, exact versions of Python, pycaret, tensorflow, scikit-learn, numpy, pandas and cloudpickle. No age limit |

**Digests.**
- The config digest is computed over the plot settings without `Start_date`, plus the timezone and the CSV mode.
- The implementation digest is computed over the files listed in [3.9](#39-copying-changed-files-into-a-running-container).

**Signing keys.**
- `IRRIGATION_CACHE_SIGNING_KEY` if it is set.
- Otherwise a random `.cache_hmac_key` file (mode 0600), created next to the signed files.

**What a restored forecast does.** It is display-only: `inference_source` is `cache`, and `actuation.main` refuses non-live results. A restored model sets `training_finished=True`, after which the plot resumes prediction.

### 4.5 Background cleanup

| What | Rule |
|---|---|
| Files in `models`, `hyperband_dir`, `data/subprocess_temp`, `catboost_info`, `test-reports` | Deleted when older than 90 days; folders are kept. The protection for `models/*/model_manifest.json` has no effect, because no code writes that file |
| `tmp/tuning_*`, `tmp/nn_*` | Whole folder deleted when older than 2 days |
| `data/cache/saved_variables_plot_*.pkl` | Deleted when older than 90 days. In Docker the cache is in `forecast_cache/` instead, so nothing matches |
| `logs.log`, `python_logs.log` | Emptied when the file's last change is more than 90 days old. That never happens to a log that is being written |

### 4.6 Shutdown

The `finally` block runs only on `KeyboardInterrupt`; there is no SIGTERM handler. Order:

1. Stop and join the schedule dispatcher.
2. Stop the cleaners.
3. Stop and join every plot's prediction and training threads (30 s each).
4. Stop the HTTP server.

---

## 5. Configuration reference

### 5.1 Environment variables

`.env` is loaded by `NetworkUtils.get_env()` and `usock.start()` and does not override variables that are already set. Variables read when a module is imported ignore `.env`: `MAX_REQUEST_BODY_BYTES`, `REQUEST_READ_TIMEOUT_SECONDS` and the `SPACEIOTBOX_*` timeouts.

| Variable | Default | Meaning |
|---|---|---|
| `API_URL` | required | WaziGate API base URL (http or https). In compose: `${WAZIGATE_API_URL:-http://wazigate:80/}` |
| `Proxy_URL` | required | Unix socket path of the HTTP server. Compose: `/var/lib/waziapp/proxy.sock` |
| `WAZIGATE_USERNAME`, `WAZIGATE_PASSWORD` | empty | Token login. Only needed for a gateway that is not local |
| `TRUSTED_BROWSER_ORIGINS` | empty (compose: the staging dashboard origin) | Comma-separated origins (`scheme://host:port`) allowed to POST, PUT and DELETE |
| `TRUST_WAZIGATE_PROXY_HEADERS` | off (compose: `true`) | Accept `Sec-Fetch-Site: same-origin` and `X-Forwarded-Host` in the origin check |
| `MAX_REQUEST_BODY_BYTES` | 1048576 | Request body limit; larger bodies get 413 |
| `REQUEST_READ_TIMEOUT_SECONDS` | 20 | Socket read timeout; slower requests get 408 |
| `APP_STATE_DB` | `<repo>/data/wazifarm.sqlite3` | The SQLite database. Its folder is also the default location of `forecast_cache/` and `runtime_models/` |
| `IRRIGATION_CACHE_DIR` | `data/cache`, or `<db folder>/forecast_cache` when `APP_STATE_DB` is set | Forecast cache |
| `IRRIGATION_MODEL_STATE_DIR` | `<db folder>/runtime_models` | Model snapshots |
| `IRRIGATION_CACHE_SIGNING_KEY` | random key file | HMAC key for the cache and snapshots |
| `IRRIGATION_CONFIG_DIR` | `config/` | Folder of legacy config files |
| `IRRIGATION_OPERATIONS_DB` | `data/operations.sqlite3` | Only read once, to import an old operations database |
| `IRRIGATION_TRACE_EVENTS` | off | Trace log lines (`1`, `true`, `yes`, `on`) |
| `IRRIGATION_FLOW_POLL_SECONDS` | 5 (minimum 0.1) | Flow meter poll interval during automatic irrigation |
| `LOAD_DATA_FROM_CSV`, `SKIP_TRAINING`, `SKIP_DATA_PREPROCESSING`, `PERFORM_TRAINING` | `False`, `False`, `False`, `True` | Debug modes ([3.5](#35-debug-data-modes)) |
| `DEBUG_SENSOR_CATALOG` | none | Device catalog JSON for CSV mode |
| `DEBUG_SENSOR_PROVENANCE` | `data/debug/mwanza_tension_debug.provenance.csv` | Provenance summary for the CSV history chart |
| `EO_OBSERVATION_LOOKBACK_DAYS` | 365 (minimum 30) | Satellite history window of `/api/getEOObservation` |
| `SPACEIOTBOX_BASE_URL` | `https://www.smartafrihub.com/spaceiotbox/api` | SpaceIoTBox API |
| `SPACEIOTBOX_API_KEY` (also `API_KEY`, `api_key`) | none | Sent as `X-API-Key` |
| `SPACEIOTBOX_TIMEOUT_SECONDS`, `SPACEIOTBOX_REQUEST_ATTEMPTS` | 30, 3 | Provider timeout and retries |
| `NN_TUNER_MAX_EPOCHS`, `NN_TUNER_MAX_SECONDS` | 50 (minimum 2), 3600 (minimum 60) | Keras Hyperband limits |
| `RUN_LIVE_SPACEIOTBOX_TESTS` | off | Enables `test_kisumu_live.py` |

Set by the code itself:
- `PYCARET_CUSTOM_LOGGING_LEVEL=CRITICAL` and `PYCARET_NO_LOGGING=1` (via `setdefault`).
- `MALLOC_ARENA_MAX=2` (Dockerfile).
- TensorFlow, MLflow and pydevd variables in the tuning subprocesses.

Frontend build variables:
- `VITE_API_BASE_URL`: `/api/` in development, `../api/` in production.
- `WAZIFARM_API_SOCKET`: Vite dev proxy only.

### 5.2 Plot settings

Plot settings are a JSON document per plot in the SQLite table `plot_configs`. `POST /api/setConfig` writes it (form-encoded) and `GET /api/returnConfig` reads it.

A successful `setConfig` response (status 200 or 202) also carries `saved_settings`: the same envelope `returnConfig` returns, read in the save's own transaction. The settings editor uses it, so a save is a single request; it re-reads with `returnConfig` only when the field is missing (older backends). The editor sends no training-status request before saving; `setConfig` itself answers 409 while the plot is training.

| Form field | Stored key | Meaning and validation |
|---|---|---|
| `name` | `Name` | Required, unique among plots (case-insensitive) |
| `zone_name` | `Zone_name` | Defaults to the name |
| `sensor_kind` | `Sensor_kind` | `tension`, `capacitive` or `both` |
| `selectedOptionsMoisture` (repeated) | `DeviceAndSensorIdsMoisture` | `deviceId/sensorId` |
| `selectedOptionsTemp` | `DeviceAndSensorIdsTemp` | Soil temperature sensors |
| `selectedOptionsFlow` | `DeviceAndSensorIdsFlow` | Actuators, `deviceId/actuatorId` |
| `selectedOptionsFlowConfirmation` | `DeviceAndSensorIdsFlowConfirmation` | Flow meter. Found automatically (`xlppChan == 5`) in the automatic and approval modes |
| `flow_confirmation_mode` | `Flow_confirmation_mode` | `event` or `cumulative`. `metered` is accepted here but refused by actuation |
| `gps` | `Gps_info` | `"lat, lon"`. The plot timezone is derived from it (timezonefinder) |
| `slope` | `Slope` | Gradient limit for the pump-state heuristic in features |
| `thres` | `Threshold` | Static trigger in cbar. Must be > 0 in static mode |
| `threshold_mode` | `Threshold_mode` | `static` or `dynamic` |
| `stage_thresholds_cbar` | `Stage_thresholds_cbar` | JSON with the five stage keys, or empty |
| `stage_depletion_fractions` | `Stage_depletion_fractions` | Same keys; values must be < 1 |
| `plot_area_m2` or `area`, `area_unit` | `Plot_area_unit` | The stored `Plot_area_m2` is always overwritten by the boundary area |
| `application_efficiency` | `Application_efficiency` | 0.01 to 1 (default 0.85) |
| `effective_rainfall_fraction` | `Effective_rainfall_fraction` | 0.01 to 1 (default 0.80) |
| `irrigation_type` | `Irrigation_type` | Free text, informational only |
| `irrigation_mode` | `Irrigation_mode` | `automatic`, `approval_required`, `manual` or `advisory_only`. The first two require an actuator and an area > 0 |
| `lookahead` | `Look_ahead_time` | "Advise" window in hours. 0 means 24 |
| `start` | `Start_date` | Training data start, optional (default: last 90 days); not in the future |
| `period` | `Period` | Integer ≥ 1 (legacy) |
| `soil` | `Soil_type` | Required |
| `soil_texture_class` | `Soil_texture_class` | Integer |
| `pwp`, `fcu`, `fcl`, `sat` | `PermanentWiltingPoint`, `FieldCapacityUpper`, `FieldCapacityLower`, `Saturation` | cbar, ≥ 0 |
| `ret` | `Soil_water_retention_curve` | CSV `Soil tension,VWC` (cbar, VWC fraction). At least 3 points in dynamic mode |
| `soil_calibration` | `Soil_calibration` | JSON ([8.5](#85-retention-curve-calibration-and-presets)) |
| `crop_type` | `Crop_type` | A key of `CROP_PARAMS`, or empty |
| `planting_date` | `Planting_date` | `YYYY-MM-DD`. Required with a crop, forbidden without one |
| `initial_gdd` | `Initial_gdd` | GDD already accumulated at planting |

Rules that span several fields:
- Two plots with the same GPS position and the same crop are rejected.
- Saving needs `plot_id` and the current `config_version` (optimistic concurrency).

Status codes:

| Status | Meaning |
|---|---|
| 200 | Saved. Training then starts in the background ([4.2](#42-training-worker-training_threadpy)) |
| 202 `pending` | Saved, but moisture or temperature sensors are missing |
| 400 | Validation errors, listed in `errors` |
| 409 | Training is running, or the version doesn't match |
| 428 | `config_version` is missing |

Keys stored by `setConfig` without a form field: `Plot_id`, `Timezone`, `Configuration_source`, `Enable_experimental_ndre_kc`, `Depletion_fraction`, `Threshold_hysteresis_cbar`, `Harvest_date`, `Farm_data_bundle`, `Pending_sensors(_reason)`, plus scenario notes.

Keys read by `Plot` that no form field sets and `setConfig` does not write. They can only come from a hand-edited configuration; a UI save drops them, and after the next restart their defaults apply:

| Key | Default | Used for |
|---|---|---|
| `Predict_period_hours` | 3 | Prediction interval (capped at 1 h by the worker) |
| `Forecast_interval_minutes` | 60 | Must equal the model step |
| `Forecast_horizon_days` | 5 | Forecast length |
| `Retrain_interval_days` | 1 | Retraining schedule |
| `Irrigation_confirmation_seconds` | 10800 | Flow verification delay |
| `Error_retry_seconds` | 1800 | Retry after a training or prediction error |
| `Field_capacity_vwc`, `Wilting_point_vwc`, `Root_depth_m`, `Sensor_depth_m` | none | FAO-56 threshold method and the root-zone starting deficit |
| `Owner` | empty | Not used by any calculation |

### 5.3 Timing and safety defaults

| Setting | Default | Where |
|---|---|---|
| Sensor sampling and model time step | 60 min | `runtime_config.DEFAULT_SENSOR_SAMPLING_INTERVAL_MINUTES` |
| Forecast horizon | 5 days | `DEFAULT_FORECAST_HORIZON_DAYS`, `plot.forecast_horizon_days` |
| Prediction interval | 3 h setting; the worker waits at most 1 h | `DEFAULT_PREDICTION_INTERVAL_HOURS`, `prediction_thread` |
| Retraining | daily at noon | `plot.retrain_interval_days = 1` |
| Retry after an error | 1800 s | `plot.error_retry_seconds` |
| Flow verification delay and automatic maximum run time | 10800 s (3 h) | `DEFAULT_IRRIGATION_CONFIRMATION_SECONDS` |
| Maximum age of a restored forecast | 24 h | `Max_fallback_prediction_age_hours` |
| Default history window | 90 days | `training_data_policy.HISTORY_DAYS` |
| Stale sensor or weather data | 6 h | `sensor_quality.SENSOR_STALE_HOURS`, `actuation.WEATHER_STALE_HOURS` |
| Advise and watch windows | 24 h and 72 h | `look_ahead_time` (0 means 24), `watch_horizon_time` (not configurable) |

---

## 6. Persistence

### 6.1 SQLite database

There is a single file, `APP_STATE_DB`. Connections use WAL mode, `busy_timeout` of 10 s and foreign keys. Writes run in `BEGIN IMMEDIATE` transactions. `AppStateStore.transaction()` shares one transaction per thread between the stores, and nested transactions raise.

| Table | Owner | Contents |
|---|---|---|
| `app_metadata` | `state_store` | Key/JSON pairs: registry counters (`registry_revision`, `current_plot_id`, `next_plot_legacy_id`, …), legacy import flags, weather cache rows (`weather:hourly:shared:v2:<hash>`), weather snapshots, satellite cache (`satellite:plot:<hash>`) |
| `farm` | `state_store` | The one farm (enforced by `CHECK(singleton=1)`): name, owner, location, timezone, area unit, boundary GeoJSON, `geometry_version`, `area_m2` |
| `plots` | `state_store` | `plot_id`, `legacy_id`, `config_file`, name, crop, area (m²), unit, position, boundary columns |
| `plot_configs` | `state_store` | Plot settings JSON ([5.2](#52-plot-settings)). This is the authoritative copy |
| `sensor_registry` | `main.py` helpers | Sensor records with status and last readings |
| `irrigation_history` | `actuation` | Compatibility log of irrigation commands, keyed by legacy plot ID |
| `alert_history` | `actuation` | Append-only alert payloads, keyed by legacy plot ID |
| `runtime_state` | various | `latest_alert:<id>`, `alert_notification:<id>` |
| `operations`, `operation_events`, `alerts` | `operations_store` | Irrigation ledger ([13.2](#132-operations-ledger)) |

Optimistic concurrency uses three tokens:

| Token | Covers | Mismatch result |
|---|---|---|
| `registry_revision` | Whole registry | `RegistryConflictError`, HTTP 409 |
| `geometry_version` | One boundary: SHA-256 of entity ID plus GeoJSON | 409 |
| `config_version` | One plot's settings: SHA-256 of plot ID plus config | 409 |

There is no migration framework: tables are created with `CREATE TABLE IF NOT EXISTS`. An old spatial schema raises `SpatialSchemaError` ([3.2](#32-running-the-backend-on-a-pc)).

### 6.2 Files

Paths are relative to `/root/src` unless noted. "Volume" means the file survives recreating the container.

| Path | Content | Volume |
|---|---|---|
| `<db folder>/forecast_cache/saved_variables_plot_<N>.pkl` and `.sig` | Last pipeline cycle | yes |
| `<db folder>/runtime_models/<plot_id>/inference.snapshot` | Fitted model and scaler | yes |
| `.cache_hmac_key` next to the above | Signing keys | yes |
| `models/<plot name>/generations/<UTC timestamp>/soil_tension_prediction_*` | Final model of each training (`.pkl`, `.keras` plus meta and hyperparameters, or `.joblib` ensemble) | no |
| `models/<plot>/{intermediate_models,tuned_models,ensemble_models,best_models}/` | Intermediate models, histories, ensemble scores | no |
| `hyperband_dir/hyperband_<model>/` | Keras Tuner trials | no |
| `catboost_info/` | CatBoost training logs | no |
| `tmp/tuning_<plot>_<ts>/`, `tmp/nn_<random>/` | Handoff data for tuning subprocesses | no |
| `data/irrigations_plot_<N>.json` | Created by feature engineering when an actuator is configured | no |
| `data/debug/` | CSV fixtures for CSV mode | no |
| `logs.log`, `python_logs.log` | Logs | no |

### 6.3 Legacy files

- `config/current_config_plotN.json` are the old per-plot settings files.
  - A file is imported into `plot_configs` once, and only if the plot has no SQLite row and the import flag is not set.
  - Plots created through the setup wizard never use these files, so they are effectively fixtures for development.
  - A farm reset deletes them.
- `config/sensor_registry.json` is imported once into the `sensor_registry` table.
- `config/farms.yaml` holds three disabled site templates. No code loads it.
- `config/farm_registry.json` and `data/operations.sqlite3` are import sources only.
- `data/alerts/plot_<id>.{latest,notify}.json` are a fallback for `getAlertStatus`.
- `saved_variables_plot_*.pkl` files in the repo root are old caches. They are git-ignored.

---

## 7. Farm, plots and boundaries

### Registry and identities

- `FarmRegistry` (`farm_registry.py`) keeps a snapshot of the farm and plots in memory. Every change goes through `AppStateStore.save_registry`. On failure the snapshot is rolled back.
- `save_registry` validates the whole registry:
  - version 3, unique plot IDs, the current plot exists, `registry_revision` matches;
  - names not empty, area unit in `m2`, `ha`, `acre`, valid timezone, `crop_type` known;
  - the boundary layout ([below](#boundary-rules));
  - legacy IDs and config file names never change and are never reused, even after a reset.

  It then increments `registry_revision`.
- Areas come from the boundaries:
  - plot `area` is stored in m² and copied into `Plot_area_m2`;
  - farm `size` is calculated in the farm's unit;
  - `update_farm` refuses manual size changes.
- `plot_manager` holds the runtime side:
  - module state: `Plots` (tab number to `Plot`), `CurrentPlotTab`, `CurrentPlotId`;
  - `_lock`, the lock that settings saves and resets take;
  - helpers `getPlots()`, `getCurrentPlot()` (raises `KeyError` when there are no plots), `getPlotByStableId()`, `registrySnapshot()`, `setPlot()`, `createFarm()`, `addPlot()`, `removePlot()`, `replaceBoundary()`, `clearFarmData()`.
- Identifier lookup (`_resolve_key`) tries, in order: stable ID, tab number, legacy ID.

### Boundary rules

`geometry_validation.validate_polygon` never repairs a polygon. A boundary must be:

- a GeoJSON `Polygon` with one ring (no holes) and 4 to 2000 positions `[lon, lat]`;
- closed, with at least 3 distinct vertices and no repeated vertices;
- at most 1° across, and with |lat| < 89;
- valid according to shapely, with an area between 0 and 1e9 m².

The area is geodesic (WGS84, geographiclib). Topology checks are done in plain lon/lat.

`validate_farm_layout` adds two rules:
- every plot must be covered by the farm (touching the edge is allowed);
- plot interiors must not overlap (shared edges and corners are allowed).

Error codes: `geometry_type`, `rings`, `positions`, `coordinate`, `coordinate_range`, `closure`, `vertices`, `extent`, `topology`, `area`, `containment`, `overlap`.

### Creating, editing, removing

| Action | Endpoint | Rules |
|---|---|---|
| Create the farm and first plot | `POST /api/farms` (JSON) | Exactly one farm per installation. Needs `timezone` and both boundaries |
| Add a plot | `POST /api/addPlot` (JSON) | The new plot becomes the current plot |
| Preflight | `POST /api/validateSetupBoundary` | Same checks, nothing is saved |
| Replace a boundary | `POST /api/saveBoundary` (JSON) | Needs `geometry_version` and `registry_revision`. Boundaries cannot be deleted. The whole layout is re-validated, so shrinking the farm cannot leave plots outside it |
| Remove a plot | `POST /api/removePlot` (form) | At least one plot must remain. The plot's threads are not stopped, active irrigation is not checked, and its ledger rows stay |

Creation requests are parsed strictly:
- Duplicate keys, NaN and unknown fields are rejected.
- A missing `registry_revision` gives 428.
- A revision conflict gives 409.
- Geometry errors give 422 with the code above.

### Clearing all farm data

`POST /api/clearFarmData` with `{registry_revision, confirmation: "CLEAR <farm name>"}`. It is implemented in `plot_manager.clearFarmData` and `farm_reset.py`.

The reset is refused while:
- training is running;
- irrigation is active;
- a flow verification is pending.

If none of these holds, it:
1. pauses the UI read cache;
2. stops all workers;
3. moves the plot files aside;
4. deletes the database rows;
5. deletes the moved files. If anything fails, they are restored.

Deleted:
- the tables `farm`, `plots`, `plot_configs`, `sensor_registry`, `irrigation_history`, `alert_history`, `runtime_state`, `operations`, `operation_events`, `alerts`;
- all of `app_metadata`, including the weather cache;
- the forecast cache;
- model snapshots;
- `models/`;
- the legacy config files.

Kept:
- the registry counters;
- the WaziGate's devices and sensor data;
- `data/debug`;
- logs;
- the database file itself.

---

## 8. Sensors and soil

### 8.1 Sensor roles

| Role | Setting | Unit and notes |
|---|---|---|
| Soil moisture | `DeviceAndSensorIdsMoisture` | Tension in cbar, or VWC. `sensor_kind` is `tension`, `capacitive` or `both` |
| Soil temperature | `DeviceAndSensorIdsTemp` | Model input |
| Actuator | `DeviceAndSensorIdsFlow` | `deviceId/actuatorId` of the pump or valve |
| Flow meter | `DeviceAndSensorIdsFlowConfirmation` | Delivered volume in m³, read as `event` (per delivery) or `cumulative` (meter total) |

Two classifiers decide which moisture channels are tension and which are VWC:
- `sensor_roles.soil_sensor_groups` looks at the last ID segment: a `vwc`, `volumetric` or `capacitive` prefix means VWC, a `tension` prefix means tension, and anything else follows `sensor_kind`. The model pipeline uses it.
- `main.py` uses substring keywords for the dashboard averages.

### 8.2 Device discovery and readings

- `GET /api/devices?plot_id=` proxies the WaziGate `GET /devices` with the token. `sensor_availability.available_plot_devices` hides sensors that another plot uses.
- `Plot.load_data_api` reads history from `GET <API_URL>devices/<d>/sensors/<s>/values?from=&limit=`.
- `load_latest_data_api` reads the latest value for the dashboard.
- `Plot.getConfirmationDeviceID` finds the flow meter: the sensor with `meta.xlppChan == 5` on the actuator's device.

### 8.3 Sensor registry

- Stored in the `sensor_registry` table. The key is `<legacy plot id>:<role>:<device/sensor>`.
- Each record holds plot name, zone, location, role, sensor kind and `status{last_seen, online, battery, readings[]}`.
- `sync_sensor_registry_from_plots()` rebuilds it at startup and after a settings save with status 200.
- Each `getValuesForDashboard` call updates the status and appends the readings.

### 8.4 Quality gates (`sensor_quality.py`)

**Constants** (not configurable from the UI):

| Constant | Value |
|---|---|
| `SENSOR_STALE_HOURS` | 6 |
| `TENSION_MIN_CBAR` | 0 |
| `TENSION_MAX_CBAR` | 200 |
| `MAX_SENSOR_SPREAD_CBAR` | 20 |
| `AUTOMATIC_MINIMUM_SENSORS` | 2 |

Readings more than 5 min in the future are rejected.

**Capture.** `capture_tension_observations()` runs during feature preparation. It stores the latest raw reading per tension sensor in `plot.tension_sensor_observations`, before any interpolation.

**Evaluation.** `evaluate_tension_sensor_safety(plot, current_value)` returns `safe_for_advisory`, `safe_for_automatic`, the reasons, valid and rejected observations, the spread and the age of the freshest reading.

- **Advisory gate.** All of these must hold:
  - at least one fresh, plausible reading;
  - the spread between valid sensors is ≤ 20 cbar;
  - the model's current tension is within 20 cbar of the median of the raw readings.
- **Automatic gate:** additionally at least 2 valid sensors.

**Other users.** Training masks tension values outside 0 to 200 cbar (`training_data_policy`).

### 8.5 Retention curve, calibration and presets

- The retention curve (`Soil_water_retention_curve`) is a list of `{"Soil tension": cbar, "VWC": fraction}` points.
- `crop_model._retention_curve_points` requires at least 3 points, VWC in (0, 1), tension strictly increasing and VWC strictly decreasing.
- **Tension to VWC:** `create_model.soil.soil_tension_to_volumetric_water_content_spline`.
  - A natural cubic spline (`scipy.interpolate.CubicSpline`) through the curve points, clipped to 0–1.
  - It extends past the first and last point, so every tension gets a value. With the 4-point presets, whose points lie on a straight line, the spline is that line.
  - It does not use `_retention_curve_points`. Thresholds in `crop_model` still interpolate on log(1 + tension) between the points and do not extend past them.
  - The dashboard card uses the latest reading whatever its age. If the curve is unusable, only the VWC value is empty.
- **Where VWC is shown:**
  - the dashboard reading `vwc_average`, in %;
  - the history chart series `moistureSeriesVol`, a fraction;
  - the forecast chart series `moistureSeriesVol` (column `smoothed_values_vol`), a fraction.

  The plot overview chart draws both series on a second axis in %.
- **`soil_calibration.validate_soil_calibration` rules:**
  - source must be `estimate`, `manual`, `laboratory` or `field`;
  - at least 3 points, monotonic;
  - `0 ≤ saturation < field capacity < PWP` (cbar);
  - the curve must span saturation to PWP;
  - a PWP other than 1500 needs a laboratory or field source.

  The original presets are exempt from the last two rules.
- **`soil_presets.json`** holds 17 named soils, each with 4 retention points, `FieldCapacity`, `PermanentWiltingPoint` and `soilTextureClass`. Only 4 distinct curves exist among them. The frontend imports the file to fill in FC, PWP and saturation when a preset is chosen.

---

## 9. Weather

### Providers (`spaceiotbox_client.fetch_weather_frame`)

1. SpaceIoTBox `/v1/agro_climate/land` is used when the location is inside lat −5.1 to 2.5, lon 28.95 to 36.7.
2. Open-Meteo fills missing days:
   - ERA5 archive (`archive-api.open-meteo.com/v1/era5`) for days up to today − 5;
   - forecast (`api.open-meteo.com/v1/forecast`) for later days.

Columns after normalization:

```
Temperature, Humidity, Rain, Cloudcover, Shortwave_Radiation, Windspeed,
Winddirection, Soil_temperature_7-28, Soil_moisture_0-7, Et0_evapotranspiration
```

Weather always uses the **farm** location (`farm_gps_info`). Satellite data uses the **plot** location ([11.11](#1111-satellite-data-chain)).

### Shared hourly cache (`farm_weather.py`)

- One `app_metadata` row per location holds hourly rows grouped by day.
- When a cached day is valid:
  - A day that ended more than 5 days ago and was fetched more than 5 days after it ended is final and never expires.
  - Any other day expires 30 min after it was fetched.
- Only complete days count: 24 rows, with all values finite.
- How missing days are fetched:
  - in groups of at most 31 days;
  - recent days and old days are never mixed in one group;
  - the newest group is fetched first;
  - each group is saved before the next request.
- Requests for the same day are coalesced inside the process.
- Callers: model training and prediction (`create_model/weather.py`), runtime crop state (`actuation`), the weather endpoint.

### Helpers

- `weather_ranges.resolve_weather_range(view, range)`:

  | view | range | Days covered |
  |---|---|---|
  | `forecast` | `model` | today until today + horizon |
  | `forecast` | `today` | today only |
  | `historical` | `recent` | the last 30 completed days |

- `weather_snapshot`: one stored snapshot each for the forecast and the history view. It is fresh for 30 min and served as stale data when the provider fails.
- `weather_quality.complete_daily_et0`: daily ET0 sums per local day, handling DST days. A day with any missing or invalid hour becomes NaN.
- In UI requests, provider calls run under `ui_request_budget(30)`: one attempt per request, at most 5 s each.

---

## 10. ML pipeline

### 10.1 Package layout (`create_model/`)

`create_model/__init__.py` re-exports the names of the former single file `create_model.py`, so `main.py`, the workers and the generated subprocess scripts keep working.

Reading `create_model.<flag>` is passed through to `state`. Writes must go to `create_model.state.<flag>`.

| Module | Main contents |
|---|---|
| `constants.py` | See the table below |
| `state.py` | Runtime flags (table below), `model_operation()` (the lock shared by all plots) |
| `runtime.py` | `TimeLimitCallback`, `MemoryLimitCallback` (raises above 85 % RAM), `HardCleanupCallback`, `free_memory()` (gc and `malloc_trim`) |
| `cleaning.py` | `fill_gaps`, `remove_large_gaps`, `convert_cols`, `resample` |
| `soil.py` | Tension to VWC ([8.5](#85-retention-curve-calibration-and-presets)), `add_volumetric_col_to_df`, `calc_volumetric_water_content_single_value` |
| `weather.py` | Model weather windows from the shared cache |
| `features.py` | `prepare_data`, `create_features`, `add_weather_derived_features`, pump and irrigation features, `split_by_ratio` |
| `pycaret_models.py` | Comparing, tuning, ensembling and saving PyCaret regressors |
| `nn_architectures.py` | Keras builders: dense, CNN, RNN, GRU, bidirectional LSTM |
| `nn_training.py` | NN data preparation (`prepare_data_for_cnn2`, `StandardScaler`), training, Hyperband tuning, saving and loading |
| `nn_ensemble.py` | `EnsemblePredictor`, `compare_nn_ensembles` (single, average, bagging, stacking) |
| `evaluation.py` | Metrics, ranking, `eval_approach_mix` (PyCaret vs NN) |
| `prediction.py` | `create_future_values`, inference, `cut_past_predictions`, `align_with_latest_sensor_values`, `calc_threshold` |
| `orchestration.py` | `PipelineCycleResult`, `data_pipeline`, `main`, `predict_with_updated_data`, `run_complete_cycle`, `run_training_cycle`, `run_prediction_cycle` |
| `legacy.py` | Old code with no remaining callers, including `main_old` |

`constants.py`:

| Constant | Value | Use |
|---|---|---|
| `Sample_rate` | 60 min | Model time step |
| `Forecast_horizon` | 5 days | Fallback for the forecast horizon |
| `Forecast_horizon_periods` | 120 | Gap and test size of time-series cross-validation |
| `RollingMeanWindowGrouped` | 5 | Target smoothing window |
| `To_be_dropped` | 9 columns | Columns excluded from the model |
| `Model_mapping` | class name to PyCaret ID | Grid lookup for tuning |
| `Memory_limit_percent` | 85 | `MemoryLimitCallback` threshold |

`state.py`:

| Flag | Default | Meaning |
|---|---|---|
| `Perform_training` | True | Whether workers run models |
| `SkipTraining`, `SkipDataPreprocessing` | False | See [3.5](#35-debug-data-modes) |
| `Use_subprocess` | True | Tuning and ensembling in child processes. No env override |
| `Verbose_logging` | True | Prints, NN history plots, ensemble score CSV |
| `Config` | {} | PyCaret setup, passed to subprocesses |

### 10.2 Training data selection (`training_data_policy.py`)

**History start.** `training_history_start(Start_date, tz)` returns:
- the last 90 days when no start date is set;
- otherwise the given date, read in the plot timezone. Future dates and invalid dates raise `InsufficientTrainingData`.

**Sensor window.** `select_sensor_window(histories, tension_ids, sampling_minutes, start_date, tz)` works per channel:
1. Drops invalid values: tension outside 0 to 200 cbar on moisture channels, and the sentinel −127 elsewhere.
2. Averages duplicate timestamps.
3. Resamples to the model step.

Then it combines the channels:
- **Window start**: the latest first valid reading over all channels.
- **Window end**: the **earliest last valid reading** over all channels. A single stale channel therefore moves the whole window, and with it the forecast start, into the past.
- Gaps of up to 6 h are interpolated over time. Longer gaps stay empty.
- The window is trimmed to rows where every channel has data.
- The selection is reported in `plot.training_data_report`.

**Minimum data.**
- `check_training_rows` applies the 64 % training share and PyCaret's 90 % to the usable rows, then calls `chronological_cv_plan(rows, 120)`.
- `chronological_cv_plan` needs at least 2 folds with a gap and test size of 120 rows.
- In practice that is **about 835 usable hourly rows (about 35 days)**.

### 10.3 Features and target

- **Target:** `rolling_mean_grouped_soil`, a Gaussian rolling mean (window 5) of the mean of the plot's tension sensors (or of the VWC sensors for `capacitive` plots).
- **No lagged soil value is used as a model input.** The model maps weather, time and irrigation to tension. The latest measurement enters only through `align_with_latest_sensor_values` after inference.
- **Inputs, about 22 after dropping `To_be_dropped`:**
  - `rolling_mean_grouped_soil_temp`, `hour`;
  - the weather columns ([9](#9-weather)) except wind direction;
  - `pump_state` (a heuristic, when no actuator is configured) or `irrigation_amount` in mm (from the irrigation history, divided by plot area);
  - derived features:
    - `rain_sum_24h`, `rain_sum_72h`, `rain_sum_7d`
    - `et0_sum_72h`
    - `water_balance_7d`
    - `vpd`
    - `hours_since_rain`
    - `et0_since_rain`
    - `hour_sin`, `hour_cos`
- **Split:** chronological, 64 % train, 16 % validation, 20 % test.

### 10.4 Training cycle

Called as `run_training_cycle(plot)`, which runs `run_complete_cycle(plot, training=True)`, which runs `main(plot)` inside the model lock.

1. **Data** (`data_pipeline`, `prepare_data`):
   1. Fetch each sensor channel from the history start.
   2. `select_sensor_window`.
   3. `capture_tension_observations`.
   4. `create_features`, with weather from the shared cache.
   5. `plot.forecast_history` keeps all hours. `plot.data` is that frame without rows that have gaps.
2. **NN preparation:** `prepare_data_for_cnn2` fits a `StandardScaler` on the training part and stores it as `plot.data_scaler`. This happens for both model families.
3. **PyCaret:** `create_and_compare_model_reg(train)`.
   - Setup: target as above, `TimeSeriesSplit` folds from `chronological_cv_plan`, normalization, no shuffling.
   - `compare_models(n_select=19, sort='R2')`, excluding `lar`, `dummy`, `lightgbm`, `lr` and `par`.
4. **NN:** `train_nn_models` trains five architectures with fixed hyperparameters (50 epochs, batch size 32).
5. **Scoring on the validation set.** `eval_approach_mix` picks the family:
   1. MAE, |MPE| and R² are each winsorized and normalized.
   2. The three are weighted equally.
   3. Each family is scored by the mean of its top 3. A tie goes to PyCaret.

   The result is stored as `plot.use_pycaret`.
6. **Tuning and ensembles** ([10.5](#105-tuning-ensembles-and-subprocesses)).
7. **Final fit** on train plus validation.
   - PyCaret: `train_best`.
   - NN: refit, with the last 10 % held out for early stopping. Stacking ensembles are not refitted.
8. **Test evaluation.** It only fails if no candidate can be scored; the scores are not used further.
9. **Saving** to `models/<plot name>/generations/<UTC timestamp>/`. If nothing could be saved, the cycle fails.
10. **Forecast and post-processing** ([10.6](#106-forecast-and-post-processing)).

### 10.5 Tuning, ensembles and subprocesses

| Winner | With `Use_subprocess` | In-process |
|---|---|---|
| PyCaret (top 3) | `init_pycaret_subprocess_tuning_and_ensemble`: writes `tmp/tuning_<plot>_<ts>/` (`data.csv`, `config.pkl`, models). The child process repeats the setup, runs `tune_models` (grids from `tune_grids.py`), then `create_and_compare_ensemble` (stacking, blending, bagging, boosting compared by R²) | `tune_models`, plus `create_and_compare_ensemble` if `plot.ensemble` |
| NN (top 3), with `plot.ensemble` | `init_nn_subprocess_tuning_and_ensemble`: weights and `.npy` arrays in `tmp/nn_*`. One child process per model runs `tune_model_nn`, then one child process builds the ensemble | `tune_model_nn` per model, then `compare_nn_ensembles` |

`tune_model_nn` settings:
- Keras Tuner Hyperband with objective `val_mae`.
- `max_epochs` from `NN_TUNER_MAX_EPOCHS`, factor 3, time limit `NN_TUNER_MAX_SECONDS`.
- Early stopping with patience 5, plus the memory limit callback.

`subprocess_manager.py`:
- **Why:** PyCaret and TensorFlow do not return memory reliably. A child process that exits gives all of its memory back.
- **How it runs a child:**
  1. Writes a generated Python script into the run's tmp folder.
  2. Starts it with `Popen` in its own session.
  3. Streams its output.
  4. Kills the whole process group after 3600 s.
- **Current directory:** the child imports `create_model` from the working directory, so that directory must be the app root.
- **Result check:** a result is accepted only if the expected file exists and is not empty.
- **Memory limit:** `max_memory_percent` is stored but never checked. The real limit is the container's 3100 MB.

Fallbacks:

| Failure | Fallback |
|---|---|
| PyCaret tuning of a model | The untuned model |
| The whole PyCaret subprocess | The first untuned candidate |
| An in-process ensemble technique | Scored −9999 |
| The whole in-process ensemble step | The first tuned model |
| Tuning of one NN | That model is skipped |
| Tuning of all NNs | The training cycle fails |
| The NN ensemble subprocess | The first tuned model |

### 10.6 Forecast and post-processing

1. **`create_future_values(plot.forecast_history, plot)`** builds the input rows:
   - From the last usable sensor row to that time plus `forecast_horizon_days`, every 60 min.
   - The forecast interval must equal `Sample_rate`.
   - Weather must be complete for every row.
   - Soil temperature comes from the weather's `Soil_temperature_7-28`.
   - Irrigation is set to 0.
2. **Inference.** Every output passes `_validated_predictions`: exactly one finite number per row, otherwise `ValueError`. Negative values are clipped to 0.
3. **`cut_past_predictions(predictions, latest_sensor_timestamp, tz)`** (skipped in CSV mode):
   - If the latest usable sensor reading is from **today** (plot timezone), rows before the current hour are dropped.
   - Otherwise the whole forecast is kept, although it lies in the past. The UI then shows it as an old forecast.
   - Before this change, a forecast that lay entirely in the past was cut to nothing and the cycle failed.
4. **`align_with_latest_sensor_values`** blends the forecast towards the last measured value:

   `smoothed_values = w · last_actual + (1 − w) · prediction`

   `w` falls from 0.5 to about 0.11 along the rows.
5. **`calc_threshold`** returns the first timestamp at or above `plot.threshold`. `run_complete_cycle` later replaces it with the decision engine's first breach.
6. **VWC column:** tension plots get `smoothed_values_vol`.

### 10.7 Prediction-only cycle

Called as `run_prediction_cycle(plot)`, which runs `run_complete_cycle(training=False)`, which runs `predict_with_updated_data(plot)` inside the model lock.

1. It always uses the automatic 90-day window and ignores `Start_date`.
2. It fetches sensors and weather again and rebuilds the features.
3. It reuses the fitted scaler and model, with no refit. Without a scaler it fails, even for PyCaret plots.
4. It then does the same post-processing as training ([10.6](#106-forecast-and-post-processing)).

### 10.8 `run_complete_cycle` and `PipelineCycleResult`

Around the model run, `run_complete_cycle` does four things:

1. **Crop state before the model:** `actuation.get_runtime_crop_state(plot)` ([11](#11-phenology-engine-and-crop-model)). In dynamic mode its stress threshold becomes `plot.threshold`.
2. **Forecast metadata:**
   - `decision_engine.build_timestamp_forecast` turns the future rows of `smoothed_values` into `{"3h": value, …}`;
   - the forecast timestamps, interval and horizon.
3. **Per-horizon thresholds:** `crop_model.build_forecast_thresholds`.
4. **Decision**, the first matching case wins:

   | Situation | Result |
   |---|---|
   | No crop state | Error recommendation |
   | Season inactive | Inactive-season recommendation |
   | Threshold error | Error recommendation |
   | Sensors pass the advisory gate | `evaluate_forecast` |
   | Otherwise | Error recommendation that lists the sensor reasons |

`PipelineCycleResult` fields:

```
current_tension, threshold_timestamp, predictions, tension_forecast,
forecast_timestamps, forecast_interval_hours, forecast_horizon_hours,
stress_threshold_cbar, stress_threshold_forecast, stress_threshold_timestamps,
crop_state, recommendation, data_freshness, data_sources,
model_status ("trained" | "prediction_only" | "failed"),
inference_source ("live" | "cache"), calculated_at, previous_calculated_at,
fallback_used, fallback_reason, error
```

`to_dict()` leaves out the predictions; `/api/getPipelineState` returns it. On failure, a result with `model_status="failed"` and `error` is stored, and the exception is raised again.

---

## 11. Phenology engine and crop model

### 11.1 Crop registry (`crops.py`)

`CropParams` fields:

- `name`
- `t_base`, `t_ceiling`
- `gdd_emergence`, `gdd_dev_end`, `gdd_mid_end`, `gdd_maturity`
- `kc_ini`, `kc_mid`, `kc_end`
- `depletion_fraction` (p)
- `is_perennial`, `continuous_leaf_harvest`, `validation_lag_days` (only read by dead code)

| Key | Tbase / Tceil (°C) | GDD emergence / dev end / mid end / maturity | Kc ini / mid / end | p | Notes |
|---|---|---|---|---|---|
| `maize` | 10 / 30 | 100 / 700 / 1100 / 1400 | 0.30 / 1.20 / 0.35 | 0.55 | |
| `beans` | 10 / 30 | 80 / 400 / 700 / 1100 | 0.35 / 1.10 / 0.30 | 0.45 | |
| `wheat` | 0 / 26 | 120 / 500 / 1000 / 1500 | 0.30 / 1.15 / 0.25 | 0.55 | |
| `tomato` | 10 / 30 | 90 / 450 / 800 / 1200 | 0.45 / 1.15 / 0.70 | 0.40 | |
| `sorghum` | 10 / 38 | 100 / 600 / 900 / 1500 | 0.30 / 1.00 / 0.55 | 0.55 | |
| `rice` | 12 / 35 | 100 / 650 / 1050 / 1450 | 1.05 / 1.20 / 1.05 | 0.20 | Flooded rice, FAO-56 Rev.1 (2025) |
| `sukuma_wiki` | 4.5 / 30 | 80 / 450 / 1000 / 1600 | 0.60 / 0.95 / 0.90 | 0.40 | Kale. Leaves are harvested continuously, so the crop stays in mid-season |
| `olive` | 7 / 35 | 0 / 400 / 1200 / 2000 | 0.55 / 0.70 / 0.65 | 0.65 | Perennial: GDD resets every planting anniversary |

**Sources.** Kc and p come from FAO-56 (rice and kale from the 2025 revision). The GDD method follows McMaster and Wilhelm (1997). The **GDD breakpoints are engineering estimates** and need local validation.

**Adding a crop.**
1. Add an entry to `CROP_PARAMS`.
2. Check it with `python phenology_engine.py --list-crops`.
3. Add the key to the frontend lists. They are hard-coded in two places:
   - `frontend/src/features/settings/components/CropSettingsForm.tsx`;
   - `frontend/src/features/farm-setup/types.ts`, which lacks `sukuma_wiki`.

### 11.2 Growing degree days

- **Daily GDD** (`compute_daily_gdd`): clip Tmax and Tmin to [Tbase, Tceiling], average them, subtract Tbase, floor at 0.
- **Temperatures** come from the hourly `Temperature` of the farm weather. They are reduced to local-day maximum and minimum by `daily_temperature_extrema`, which includes today's partial day.
- **Cumulative GDD** (`compute_gdd_series`):
  - Days before planting count 0.
  - `initial_gdd` is added at the start.
  - Temperature gaps of up to 7 days are interpolated.
  - Perennials reset at each planting anniversary.
- **Runtime callers** refuse incomplete days instead of interpolating.

### 11.3 Growth stage

Taken from cumulative GDD only (`get_growth_stage`). Satellite data never changes the stage.

| Code | Stage | GDD range |
|---|---|---|
| 0 | Pre-emergence | below `gdd_emergence` |
| 1 | Development | below `gdd_dev_end` |
| 2 | Mid-season | below `gdd_mid_end` |
| 3 | Late-season | below `gdd_maturity` |
| 4 | Post-maturity | from `gdd_maturity` |

### 11.4 Kc from GDD

`compute_kc_gdd` follows the FAO-56 piecewise-linear curve, keyed on GDD:

| Stage | Kc |
|---|---|
| Pre-emergence | `kc_ini` |
| Development | linear from `kc_ini` to `kc_mid` |
| Mid-season | `kc_mid` |
| Late-season | linear from `kc_mid` to `kc_end` |
| Post-maturity | back to `kc_ini` (bare soil) |

### 11.5 Kc from satellite and the fusion

**Kc from NDVI** (`compute_kc_ndvi`):
- `1.457 · NDVI − 0.1725`, clipped to [`kc_ini`, min(`kc_mid` · 1.10, 1.35)].
- **NDRE** (`2.5 · NDRE − 0.05`, same bounds) is experimental. It is only used if `Enable_experimental_ndre_kc` is set and the crop is in mid-season.

**Fusion** (`compute_kc_dynamic_diagnostics`):

```
w          = base · quality · plausibility
base       = clip(0.85 · NDVI, 0, 0.35)          # at most 35 % satellite influence
quality    = empirical freshness score (0..1)     # 0 for missing or stale scenes
Kc_dynamic = (1 − w) · Kc_GDD + w · Kc_satellite
```

- **Plausibility** compares the "satellite stage" implied by `Kc_satellite` with the GDD stage:
  - satellite not ahead: 1.0;
  - one stage ahead: 0.5;
  - two or more stages ahead: 0.0.

  A low Kc in mid-season is treated as possible drought stress, with weight 0.7.
- **Freshness** (`spaceiotbox_satellite.empirical_freshness_quality`) is the share of past gaps between scenes that are at least as long as the current scene age.
- **Outputs:**
  - `kc_dynamic`, `kc_gdd`, `kc_eo`;
  - `eo_source` (`none`, `ndvi`, `ndre`, `ndvi+ndre`);
  - `eo_weight`, `eo_kc_delta`, a reason, and per-index details.

  Missing or stale satellite data silently falls back to `Kc_GDD`.

### 11.6 ETc

```
ETc = ET0_today · Kc_dynamic
```

`ET0_today` is the complete local-day sum of hourly ET0. If any hour is missing, it is unknown.

- Computed by `crop_model.get_crop_state` and `actuation`.
- `eo_etc_delta_mm` = ET0 · (Kc − Kc_GDD).
- `cumulative_etc_mm` uses Kc_GDD only.

### 11.7 Season status (`crop_model.get_crop_season_status`)

| Status | Reason | When |
|---|---|---|
| `active` | | During the season |
| `not_started` | `before_planting_date` | Before the planting date |
| `harvested` | `harvest_date_reached` | After the harvest date (re-anchored every year for perennials) |
| `mature` | `physiological_maturity_reached` | Annual crops that are not leaf-harvested, once GDD ≥ maturity |

An inactive season gives urgency `none`, and the forecast thresholds become `None`.

### 11.8 Stress thresholds

The trigger is a soil tension in cbar. Irrigation is due when the tension is at or above it.

- **Static mode** uses `Threshold` (> 0) unchanged. The threshold source is `field_static`.
- **Dynamic mode** (`crop_model.get_dynamic_threshold_details`). The first available method wins:

  | Order | Inputs | Method | Source |
  |---|---|---|---|
  | 1 | Five farmer stage thresholds (`Stage_thresholds_cbar`) | Linear interpolation over GDD anchors 0, emergence, dev end, mid end, maturity | `farmer_calibrated_stage_curve` |
  | 2 | Rice without a calibrated p | Target VWC = θsat · (1 − p) on the retention curve, capped at 10 cbar | `rice_saturation_soil_curve` |
  | 3 | Retention curve plus FC and PWP tensions (the normal UI case) | θfc and θwp from the curve; target θ = θfc − p · (θfc − θwp); trigger = tension at θ on the curve | `existing_soil_curve_crop_demand` |
  | 4 | Field capacity VWC, wilting point VWC, root and sensor depth | FAO-56 TAW and RAW | `fao56_root_zone_depletion` |

- **Depletion fraction.** p starts from the crop's FAO-56 value, a configured value, or a per-stage interpolation. It is then adjusted for evaporative demand:

  `p = clip(p_ref + 0.04 · (5 − ETc), 0.1, 0.8)`

  Default rice keeps the unadjusted p.
- **Estimated soils** (not laboratory or field calibrations) additionally cap the trigger with a texture band:

  `limit = low + (high − low) · (p − 0.1) / 0.7`

  | Texture classes | Band |
  |---|---|
  | 0, 1, 2 | 20 to 30 cbar |
  | 3, 4, 9 | 30 to 50 cbar |
  | 7, 11 | 50 to 60 cbar |
- **Today's ET0 is required.** Dynamic mode raises an error without it, and the recommendation reports an invalid configuration.

The old formula `max(1, threshold_static + stage_delta_cbar)` is gone. The code states explicitly that fixed additive cbar offsets per stage are not used.

### 11.9 Forecast thresholds

`build_forecast_thresholds` gives every forecast horizon its own threshold:
- GDD is projected from the forecast's hourly temperature: the sum of the clipped (T − Tbase) · h / 24.
- That horizon's threshold uses the forecast ET0 × projected Kc, including the satellite Kc delta.
- The threshold is `None` once the season would be inactive.
- It raises an error when the forecast weather does not cover the horizon.

### 11.10 Canopy validation

`check_canopy_consistency` compares the trend of NDVI (and NDRE) with the trend the GDD stage expects:

| Stage | Expected trend |
|---|---|
| Pre-emergence, Development | increasing |
| Mid-season | stable |
| Late-season | decreasing |
| Post-maturity | stable |

- A trend is "increasing" or "decreasing" when the slope exceeds ±0.003 per day.
- **Agreement score:**
  - 0.8 when the trends match;
  - 0.5 when either is neutral or there is too little data (fewer than 3 scenes);
  - 0.2 when they are opposite.
- **Canopy status:**
  - `consistent_with_gdd`;
  - `below_gdd_expectation` or `above_gdd_expectation`, when Kc_EO − Kc_GDD < −0.15 or > 0.15;
  - `mixed_index_trends`.
- The check is **report-only**. It never changes Kc, the stage or thresholds.
- The recommendation shows its verdict:
  - `supports` at agreement ≥ 0.7;
  - `contradicts` below 0.4;
  - otherwise `insufficient_data` or `stale_data`.

### 11.11 Satellite data chain

1. **Location:** `plot_location.plot_reference_location`. It uses the plot GPS, or else a point inside the plot boundary, and never the farm GPS.
2. **Provider:** `spaceiotbox_satellite`.
   1. `/v1/agro_climate/land` gives one dated NDVI value.
   2. The EO/STAC catalog lookup:
      1. Pick the first collection whose bounding box contains the point.
      2. Page through its items.
      3. Read the `NDVI` and `NDRE` pixel from the Cloud Optimized GeoTIFF through rasterio (`/vsicurl`).
   - **rasterio is not installed in the image.** Without it only the `/land` NDVI arrives.
3. **Cache:** `plot_satellite`, one `app_metadata` row per location.
   - Kept for 24 h; empty results for 5 min.
   - Always fetched as 365 days and 100 scenes, then filtered per caller.
   - `fetch_satellite_snapshot` returns the latest value per index with age and quality.
4. **Consumers:**
   - runtime crop state (Kc fusion, 180-day history for validation);
   - `/api/getEOObservation` (`eo_observation.analyse_vegetation_history`: trend and green-up detection, display only);
   - growth estimate.

SAR inputs (`sar_adjusted_ndvi_age`) exist in the engine but no provider delivers them.

### 11.12 Growth estimate and next stage

- **`growth_estimate.build_growth_estimate`** feeds the "Growth & water demand" page (`/api/getPhenologySummary`). It computes:
  - GDD from the season start;
  - Kc_GDD, replaced by the pipeline's satellite-adjusted Kc when its GDD is the same;
  - ET0 and ETc for today and for the forecast window.

  `water_demand.calculate_crop_water_requirement` then gives the net and gross depth and the volume, minus the irrigation already delivered.
- **`recommendation_contract.estimate_next_stage`** predicts the date the next stage starts from the forecast daily GDD. Beyond the forecast it extrapolates at the mean rate, with a ± range.

### 11.13 Where each piece is used

| Consumer | GDD | Kc used | Threshold |
|---|---|---|---|
| Runtime crop state (`actuation._compute_runtime_crop_state`). Cached per plot for the same local day, at most 1 h | Daily min/max | Kc_dynamic (GDD plus satellite) | Current threshold |
| Forecast thresholds (`build_forecast_thresholds`) | Hourly forecast temperatures | Kc_GDD plus satellite delta | Per horizon |
| Water outlook (`recommendation_contract.build_water_outlook`) | Daily min/max | Kc_GDD only, per interval | Static or per horizon |
| Growth page (`growth_estimate`) | Daily min/max | One Kc for the whole window | Per stage table |

The three water-demand paths use different Kc values on purpose or by history. Keep this in mind when comparing numbers between pages.

---

## 12. Irrigation decision and water amount

### 12.1 Urgency (`decision_engine.evaluate_forecast`)

**Inputs:**
- current tension;
- the forecast `{"<n>h": cbar}`;
- the current threshold and the per-horizon thresholds;
- `advise_horizon_hours` (`look_ahead_time`, default 24);
- `watch_horizon_hours` (72).

A **breach** is forecast tension ≥ the threshold for that horizon. Horizons whose threshold is `None` (season over) are skipped. Invalid labels or values, or a missing threshold, give `error`.

| Urgency | Condition | `should_irrigate` |
|---|---|---|
| `critical` | Current tension ≥ current threshold | true |
| `advise` | First breach within the advise window | true |
| `watch` | First breach within the watch window | false |
| `none` | No breach in the watch window | false |
| `error` | Inputs unusable; fails safe | false |

`IrrigationRecommendation` fields:
- `should_irrigate`, `urgency`
- `first_breach_horizon` (`now` if already breached), `first_breach_timestamp`, `breach_horizons`
- `current_tension`, `stress_threshold`
- `forecast_summary`, `forecast_thresholds`
- `error_message`, `status_message`

### 12.2 Water amount (`forecast_irrigation.plan_next_irrigation`)

**Starting deficit.**
- With a root depth, retention curve and field capacity: `(θfc − θ(current tension)) · root depth · 1000` mm. Source `root_zone_water_balance`.
- Otherwise 0. Source `forecast_crop_demand`.

**Per forecast interval:**

```
deficit += (ET0 · Kc_GDD − rain · effective_rainfall_fraction) · share of interval
```

**Delivered water.** Deliveries from the operations ledger since the last checkpoint are subtracted: `volume · 1000 / area · efficiency` mm each.

**The advisory.**
- If tension is already at the threshold, the advisory is now.
- Otherwise it is the first forecast point at or above the threshold (dynamic: per horizon; static: the fixed value).
- An event is only created if there is remaining water.

**Amount:**

```
gross_mm  = net_mm / application_efficiency
volume_m3 = gross_mm · area_m2 / 1000
```

**Validity.** All of these must hold:
- area > 0;
- 0 < efficiency ≤ 1;
- 0 < rain fraction ≤ 1;
- weather complete.

Otherwise volumes are `None`.

`water_demand.py` implements the same formula for the growth page.

### 12.3 Recommendation contract v2 (`recommendation_contract.compose_recommendation`)

`actuation.get_irrigation_recommendation(plot)` builds the input (crop state, staleness, area, delivered water, capability check) and returns the old v1 flat keys merged with the v2 blocks. The frontend accepts only `schema_version: "2.0"`.

| Block | Contents |
|---|---|
| `schema_version`, `generated_at`, `available`, `reason`, `plot` | Header |
| `action` | `should_irrigate`, `urgency`, `label`, `mode`, `advisory_only` (no actuator), `reason` |
| `condition` | Current tension, threshold, margin, status (`within_threshold`, `at_threshold`, `threshold_exceeded`, `unknown`), threshold mode and details, forecast thresholds |
| `crop` | Type, stage, GDD, Kc (`kc`, `kc_gdd`, `kc_eo`), season status, `next_stage` (name, target GDD, estimated date and range) |
| `timing` | `recommended_start_timestamp`, first breach, forecast interval and horizon |
| `water` | `recommended_volume_m3`, the requirement before and after delivered water, credited operations, `volume_source`, area, efficiency, rain fraction, `outlook` (points, days, totals, plan) |
| `weather` | Daily ETc, rain since planting, last 24 h and forecast, cumulative ETc, age |
| `satellite` | Verdict ([11.10](#1110-canopy-validation)), NDVI and NDRE, Kc contribution |
| `freshness` | `stale` and `stale_sources`: `weather` older than 6 h, `satellite` quality 0, `model` older than the prediction interval or forecast ended |
| `capability_readiness` | Readiness of tension evidence, tension trigger, satellite Kc refinement, calculated irrigation |
| `limitations[]` | Caveats in plain language |

How the contract sets `action`:
- A forecast crossing with water to apply gives `should_irrigate=true` and urgency `advise`, even beyond the engine's advise window.
- An inactive season forces `none`.
- Labels:

  | Urgency | Label |
  |---|---|
  | `critical` | "Irrigate now" |
  | `advise` | "Prepare to irrigate" |
  | `watch` | "Monitor closely" |
  | `none` | "No irrigation needed" |
  | `error` | "Recommendation unavailable" |
  | `unknown` | "Awaiting forecast" |

The UI, the dashboard and the operations ledger follow the contract's `action`. `getAlertStatus` and the safety re-check before execution follow the decision engine's result. The two can differ ([17](#17-known-issues-and-open-ends)).

---

## 13. Irrigation execution

### 13.1 Modes

The mode is `Irrigation_mode`. Without a mode setting it is `approval_required` when an actuator is configured, otherwise `advisory_only`.

| Mode | What `actuation.main` does with a recommendation | Hardware |
|---|---|---|
| `automatic` | Creates an operation (`planned`) and runs it at once if critical, or if due and the forecast does not recover | Metered ON/OFF ([13.4](#134-commands-to-the-wazigate)) |
| `approval_required` | Creates an operation (`pending_approval`) | Runs after `/api/approveIrrigation` |
| `manual` | Records the operation and alert only | The farmer uses pump control |
| `advisory_only` | Records the operation and alert only | None (pump control still works as a manual override) |

### 13.2 Operations ledger

Stored in the tables `operations`, `operation_events` and `alerts` (`operations_store.py`).

**Statuses and transitions:**

| From | Allowed next statuses |
|---|---|
| `planned` | `pending_approval`, `approved`, `active`, `declined`, `failed` |
| `pending_approval` | `approved`, `declined` |
| `approved` | `pending_approval`, `active`, `declined`, `failed` |
| `active` | `completed`, `verified`, `failed` |
| `completed` | `verified`, `failed` |

**Recording.** Each change writes an `operation_events` row. Moving to the current status again is not an error.

**Idempotency.** Every operation has a unique idempotency key:
- recommendations: a hash of plot, anchor time, evaluation time, urgency and amount;
- manual commands and schedules: a key from the client, or one derived from the request.

**Constraints:**
- At most one operation per plot can be `active`.
- A plot is blocked while a non-automatic command waits for its flow-meter check, which can take up to 3 h.

**Superseding.** A new evaluation declines older `planned` and `pending_approval` recommendation operations.

### 13.3 `actuation.main(current_value, threshold_timestamp, predictions, plot)`

It runs after every training and prediction cycle and fails closed. It returns without action if any of these holds:
- the farm was cleared;
- there is no pipeline result, or the result is an error or a failed model;
- there is no crop state;
- weather is missing or older than 6 h;
- there is no tension forecast;
- the result is not live (`inference_source != "live"`);
- the plot is not a tension plot.

Otherwise:
1. **Recommendation:** it takes `pipeline_result.recommendation`. If the sensors fail the advisory gate, it is replaced by an error recommendation.
2. **Records:** stores the satellite validation, appends the alert history, and creates the operation and alert in the ledger (idempotent).
3. **Automatic mode only:**
   1. Requires the automatic sensor gate (at least 2 sensors).
   2. Runs a `critical` operation at once.
   3. Other due operations run unless `find_recovery_after_breach` sees the forecast fall back below `threshold − hysteresis` within the look-ahead window.
4. **Execution:** `execute_operation_command(plot, operation)`:
   1. Re-reads the operation and checks that no other operation is active or awaiting verification. It also checks the schedule window: `schedule_not_due`, `schedule_window_expired`, `schedule_window_invalid`.
   2. Claims the operation atomically (`active`).
   3. Recommendation operations re-check safety. The command is refused if any of these holds:
      - the automatic sensor gate fails;
      - the latest pipeline no longer recommends irrigation;
      - the operation is older than 6 h.
   4. Automatic plots go to `start_automatic_irrigation`. All other modes go to `irrigate_amount`.

### 13.4 Commands to the WaziGate

Both calls use `POST <API_URL>devices/<deviceId>/actuators/<actuatorId>/value` with a bearer token and a 30 s timeout. The actuator is the first entry of `DeviceAndSensorIdsFlow`.

| Function | Payload | Used for |
|---|---|---|
| `set_pump_state(plot, True/False)` | JSON boolean | Automatic ON/OFF, and every safety OFF |
| `irrigate_amount(plot, m3, authorized=…)` | JSON number: the volume in m³ | Approval, manual, manual override and schedule commands on non-automatic plots |

The app never converts a volume into a run time; there is no flow rate anywhere.

- **Automatic plots** switch the pump on and poll the flow meter.
- **Other modes** send the volume once, and **the app sends no OFF**. Whether the controller doses that volume depends on its firmware.

### 13.5 Automatic metered irrigation

1. `start_automatic_irrigation` needs a flow meter with a readable baseline.
2. It stores the flow context (`baseline`, `command_time`) in the operation **before** switching ON.
3. It then starts the `IrrigationMonitor-<op>` thread.
4. The monitor polls every `IRRIGATION_FLOW_POLL_SECONDS`:

   | Outcome | Result |
   |---|---|
   | Delivered ≥ target | OFF, `verified` with the measured volume |
   | 3 h passed (`irrigation_confirmation_seconds`) | OFF, `failed automatic_irrigation_timeout` |
   | Monitor error | OFF, `failed automatic_monitor_failed` |

   A failed OFF is retried until the deadline.

### 13.6 Flow verification (non-automatic commands)

**Meter reading.** `GET <API_URL>devices/<d>/sensors/<s>`, value in m³.

| Meter mode | Delivered volume |
|---|---|
| `event` | The latest reading |
| `cumulative` | The latest reading minus the baseline taken before the command |

**The check.** `verify_irrigation` runs **once**, 3 h after the command. The reading must be:
- newer than the command;
- no later than the deadline plus max(300 s, one sampling interval).

**Tolerance:** max(0.01 m³, 10 % of the expected volume).

| Result | Status |
|---|---|
| Within tolerance | `verified` |
| Outside tolerance | `failed delivery_mismatch` |

A mismatch is never retried automatically.

### 13.7 Schedules

- `POST /api/irrigationSchedules` creates an operation with `source='schedule'`, an amount and a time window. Its status is `pending_approval` on approval plots, otherwise `planned`.
- `ScheduleDispatcher` polls every 30 s. It picks up planned or approved schedules, and automatic recommendation operations, whose start has passed.
- These cases go to `pending_approval` with a reason:
  - a missed open-ended schedule;
  - the plot or actuator is missing;
  - the mode needs the owner;
  - the actuator is shared with another plot.
- Due recommendation operations only trigger a forecast refresh. Their possibly outdated amount is never executed.
- Everything else goes to `execute_operation_command`.
- Failures are logged and not retried.

### 13.8 Pump control and manual irrigation

**`GET /api/getPumpControl?plot_id=`** returns:
- the latest operation and its status;
- `configured` (an actuator exists);
- `mode`;
- `busy`: an operation is active or waits for verification.

**`POST /api/pumpControl`, `state=on`:**
- Needs `amount` (0.01 to 1000 m³) and `idempotency_key`.
- Creates a manual operation (`approved`) and executes it.
- On automatic plots the volume command is used as well, and it still needs a readable flow baseline.
- A repeated key returns `duplicate`, or 409 if the amount differs.

**`POST /api/pumpControl`, `state=off`:**
1. Sends `false`. If that is not confirmed, the result is 502.
2. Measures what was delivered for the active operation and any unverified ones, and marks each `verified` or `failed delivery_unverified_after_manual_stop`.
3. Requests a forecast refresh.

**`POST /api/irrigateManually`** is the older form. It uses the recommended volume and the current plot.

### 13.9 Alerts and notifications

There are two separate stores:

1. **`alerts` table.**
   - Written idempotently with each recommendation.
   - Active means urgency `watch`, `advise` or `critical`; the newest alert of a plot replaces the older ones.
   - Served by `/api/activeAlerts` and the farm dashboard.
2. **Alert history.**
   - Written on every evaluation into `alert_history` and `runtime_state["latest_alert:<id>"]`.
   - Served by `GET /api/getAlertStatus`.
   - Adds `notify` fields: `notify=true` for urgency `critical`, `advise` or `watch` when the alert is new and at least 3600 s have passed since the last notification.
   - The GET request itself records the notification, so only the first caller sees `notify: true`.
   - There is no push, SMS or e-mail; this is a UI flag.

### 13.10 Safety rules

- At most one active operation per plot. A plot is also blocked while a command waits for its meter check.
- OFF is sent when:
  - an automatic start fails;
  - the target volume is reached;
  - the run times out;
  - the monitor crashes;
  - the farmer presses OFF.
- Recommendation operations older than 6 h are not executed.
- Automatic mode needs at least 2 fresh, plausible tension sensors and a readable flow meter.
- Results restored from cache never trigger commands.
- Shared actuators always go to owner review.

---

## 14. HTTP API

### 14.1 Routing and request rules

**Routing (`usock.py`).**
- Routes are registered with `usock.routerGET/POST(regex, handler)`. They are matched against the path without the query string, first match wins.
- Handlers get `(full_url, body)` and return `(status, bytes, [content types])`.

**Errors from `usock` itself:**

| Status | Cause |
|---|---|
| 404 | No route matches |
| 405 | The route exists for another method; the response has an `Allow` header |
| 500 | The handler raised an exception; plain text "Internal server error" |

Every response has `Cache-Control: no-store`, `X-Content-Type-Options: nosniff` and `Connection: close`.

**Origin check (POST, PUT and DELETE only).**
- A request without `Origin` is allowed (service clients).
- With an `Origin`, the request needs exactly one `Origin` and one `Host`. It is allowed if any of these holds:
  - the origin authority equals `Host`;
  - the origin is listed in `TRUSTED_BROWSER_ORIGINS`;
  - with `TRUST_WAZIGATE_PROXY_HEADERS`: `Sec-Fetch-Site: same-origin`, or a single matching `X-Forwarded-Host`.
- Otherwise: 403, with `{"status":"error","error":"Cross-origin request rejected"}` for `/api/` paths.

**Body limits:**

| Status | Cause |
|---|---|
| 413 | Body over `MAX_REQUEST_BODY_BYTES` |
| 408 | Read timeout |
| 400 or 501 | `Transfer-Encoding` |
| 400 | Bad `Content-Length` |

**Server lifecycle.**
- The socket is created with mode 0666.
- A stale socket file is replaced.
- A socket that a running server still answers on raises `FileExistsError`. `start_with_recovery` then retries every 5 s.

### 14.2 Plot selection

| Pattern | Endpoints |
|---|---|
| Optional `plot_id` (stable ID); without it the current plot is used; an unknown ID gives 404 | `returnConfig`, `getValuesForDashboard`, `getIrrigationRecommendation`, `getWeatherForecast`, `getEOObservation`, `getPhenologySummary`, `isTrainingReady`, `startTraining`, `devices` |
| Required `plot_id` | `setConfig`, `getPumpControl`, `pumpControl` |
| Always the current plot (`plot_id` ignored) | `getHistoricalChartData`, `getPredictionChartData`, `getDatasetChartData`, `getThreshold`, `getPipelineState`, `getAlertStatus`, `getSensorKind`, `getSensorRegistry`, `checkConfigPresent`, `checkActiveIrrigation`, `irrigateManually`, `getSpaceIoTBoxDiagnostics`, `debugReplay` |

Because the current plot is shared, two browsers looking at different plots affect each other. The React app re-checks the selection after switching. With no plots at all, current-plot endpoints raise and answer 500.

### 14.3 Response conventions

There is no single envelope. Five shapes are in use:

| Shape | Example | Used by |
|---|---|---|
| Legacy wrapper | `{"data": …, "status_code": 200}` | `getApiUrl`, `returnConfig`, `checkConfigPresent`, `checkActiveIrrigation` |
| Read model | `{"available": false, "reason": …}`. Sent with 404 by sensor and history reads, with 200 by forecast, weather, satellite, phenology, threshold and alerts | Most GET reads |
| Command status | `{"status": "ok" \| "error" \| "pending" \| "started" \| "success" \| "duplicate" \| …}` | `setPlot`, `setConfig`, `startTraining`, `irrigateManually` |
| Bare error | `{"error": "…"}` | Operations, schedules, approve, decline, reset, devices |
| Spatial error | `{"status": "error", "code", "error", "fields"}` | `farms`, `addPlot`, `validateSetupBoundary`, `saveBoundary`, `farmMap` |

**JSON encoding.**
- `_json_bytes` turns NaN, ±Infinity and `pd.NA` into `null`, unwraps NumPy values, and refuses non-finite numbers.
- Some older handlers still use plain `json.dumps` and can emit `NaN`; `getDatasetChartData` is one of them.
- Most handlers send no `Content-Type` header.

The React client accepts a 404 only if its body has `available: false`.

### 14.4 Background reads for slow endpoints

Weather, satellite, crop growth and recommendation responses can take seconds or more. They are computed in `ui-read` threads (`background_reads.UI_READS`: 4 workers, 256 entries).

| Situation | Response |
|---|---|
| First request, or cache key changed | 200 `{"available": false, "loading": true, "reason": "Preparing <kind>…"}`. The React app polls every 3 s while `loading` |
| Fresh result in the cache | The result |
| Result older than its lifetime | The old result, while a refresh runs |
| Refresh failed after an earlier success | The old result with `cache_state: "stale"` (recommendation: `freshness.stale = true`) |
| Failure with no earlier result | 200 `{"available": false, "reason": "… could not be loaded. Retrying shortly."}`, kept for 30 s |

**Cache lifetimes:**

| Kind | Lifetime |
|---|---|
| Weather | 300 s |
| Satellite observations | 3600 s |
| Crop growth | 300 s |
| Recommendation | 10 s |

**Cache key.** It covers the plot settings, crop and location fields, the farm location and timezone, `API_URL`, the pipeline result and its time, and the plot's local date. So a new cycle, a settings change or local midnight starts a new computation. The recommendation key also includes the latest ledger operation.

### 14.5 Route table

"Used by": R = React app, L = legacy UI, – = no caller in either UI.

| Method | Path | Purpose | Used by |
|---|---|---|---|
| GET | `/` | Liveness ("Salam Goloooo"); used by the compose healthcheck | – |
| GET, POST | `/ui/<file>` | React build from `frontend/dist`; 503 without a build | R |
| GET | `/legacy-ui/<file>` | Legacy UI from `ui/` | L |
| GET | `/api/getApiUrl` | Gateway URL without credentials | – |
| GET | `/api/getFarmRegistry` | Farm, plots, current plot, `registry_revision` | R L |
| POST | `/api/farms` | Create farm and first plot (JSON) | R |
| POST | `/api/updateFarm` | Edit farm name, owner, location, unit, timezone (form) | L |
| POST | `/api/validateSetupBoundary` | Boundary preflight (JSON) | R |
| POST | `/api/addPlot` | Add a plot (JSON) | R |
| POST | `/api/removePlot` | Remove a plot (form `plot_id`) | R L |
| POST | `/api/saveBoundary` | Replace a farm or plot boundary (JSON) | R |
| POST | `/api/clearFarmData` | Reset the installation (JSON) | R |
| GET | `/api/getPlots` | Tab names, current plot, registry snapshot | R L |
| POST | `/api/setPlot` | Change the current plot (form `plot_id`) | R L |
| GET | `/api/getCurrentPlot` | Current tab number | – |
| GET | `/api/returnConfig` | Plot settings, `config_version`, training readiness | R L |
| POST | `/api/setConfig` | Save plot settings ([5.2](#52-plot-settings)) | R L |
| GET | `/api/checkConfigPresent` | Settings exist? | – |
| GET | `/api/devices`, `/api/getAvailableDevices` | WaziGate devices, filtered per plot | R L |
| GET | `/api/getSensorRegistry` | Sensor registry of the current plot | – |
| GET | `/api/getSensorKind` | Sensor kind of the current plot | – |
| GET | `/api/getValuesForDashboard` | Latest averages: `temp_average`, `moisture_average` (cbar), `vwc_average` (%) | R L |
| GET | `/api/getHistoricalChartData` | Last 90 days of sensor data, with `moistureSeriesVol` | R L |
| GET | `/api/getPredictionChartData` | Model forecast for the chart, with `moistureSeriesVol` | R L |
| GET | `/api/getDatasetChartData` | Numeric columns of the training dataset | – |
| GET | `/api/getThreshold` | First breach timestamp | R L |
| GET | `/api/getIrrigationRecommendation` | Recommendation v2 ([12.3](#123-recommendation-contract-v2-recommendation_contractcompose_recommendation)) | R L |
| GET | `/api/getPipelineState` | `PipelineCycleResult.to_dict()` | – |
| GET | `/api/getAlertStatus` | Latest alert plus notification flag | R L |
| GET | `/api/activeAlerts` | Active alerts of all plots | – (dashboard has them) |
| GET | `/api/farmDashboard` | Farm dashboard: summary, plot cards, alerts, today's plan | R L |
| GET | `/api/farmMap` | Dashboard plus geometry; no query parameters allowed | R |
| GET | `/api/getWeatherForecast` | Daily farm weather (`view`, `range`) | R L |
| GET | `/api/getEOObservation` | Satellite vegetation history and trend | R L |
| GET | `/api/getSpaceIoTBoxDiagnostics` | Provider and catalog diagnostics | – |
| GET | `/api/getPhenologySummary` | Stage, GDD, Kc, stage thresholds, water demand | R L |
| GET | `/api/isTrainingReady` | Training status (`finished`, `running`, `waiting_for_data`, `error`, `idle`), data report, recovery status | R L |
| GET | `/api/startTraining` | Start training (409 if running, already trained or prerequisites missing). Note: a GET that changes state | R L |
| GET | `/api/getPumpControl` | Pump status | R |
| POST | `/api/pumpControl` | Pump on or off | R L |
| POST | `/api/irrigateManually` | Apply the recommended volume on the current plot | – |
| GET | `/api/checkActiveIrrigation` | Actuator configured? Despite the name it says nothing about running irrigation | L |
| GET | `/api/operations` | Ledger (`plot_id`, `status`, `search`, `limit` ≤ 500) | – |
| GET | `/api/operationEvents` | Events of one operation | – |
| POST | `/api/irrigationSchedules` | Create a schedule | – |
| POST | `/api/approveIrrigation` | Approve an operation; runs it if due | – |
| POST | `/api/declineIrrigation` | Decline an operation | – |
| GET | `/api/todaysIrrigationPlan` | Today's operations and planned water | – |
| GET, POST | `/api/debugReplay` | Replay control; always 503 (module missing) | – |

**Training prerequisites** for `startTraining`:
- moisture and temperature sensors;
- a crop and a valid planting date (not needed in CSV mode);
- a static threshold > 0.

### 14.6 Selected endpoint details

**`getPredictionChartData`**
- `timestamps` are formatted with their UTC offset.
- `moistureSeries` comes from `smoothed_values`, with gaps interpolated.
- `threshold_series` is the per-horizon threshold (dynamic mode).
- `forecast_horizon_max_hours` is the time from now to the last forecast row. It is clamped to 0 when the whole forecast lies in the past (old data, [10.6](#106-forecast-and-post-processing)).
- With no forecast: 200 `{available: false, model: false}`.

**`getHistoricalChartData`**
- Fetches the last 90 days per moisture and temperature sensor.
- Averages per timestamp and resamples to 30 min.
- Timestamps are in plot-local time without an offset.
- Also returns `threshold_cbar`, the soil reference lines (saturation, field capacity, wilting point) and the data source.

**`getWeatherForecast`** returns `days[]`. Each day has:
- `date`, `label`
- `rain_mm`
- `temperature_c`, `temperature_min_c`, `temperature_max_c`
- `humidity_percent`
- `wind_speed`, `wind_gust`; the gust is the maximum of the hourly mean wind
- `wind_direction_degrees`
- `icon`

It also returns the source, `cache_state` and coordinates. Reasons for `available: false`: `configuration_required`, `missing_farm_gps`, `fetch_failed`, `no_data`.

**`farmDashboard`** (`dashboard_contract.build_farm_dashboard`, schema 1.0) returns `farm`, `summary`, `plots[]`, `active_alerts` and `todays_plan`, plus `refresh_pending`.
- `summary` holds:
  - plot counts and alert counts;
  - planned water;
  - equipment configured and active;
  - plots with stale or unavailable data.
- Each plot card holds:
  - `setup_state`: `settings_required`, `unplanted` or `complete`;
  - stage, tension, threshold, margin;
  - next action, urgency and time;
  - the alert;
  - `equipment.state`: `unconfirmed`, `not_configured`, `advisory_only` or `ready`;
  - the operation;
  - `data_state`: `fresh`, `stale` or `unavailable`.

**`farmMap`** (`farm_map_contract.build_farm_map`, schema 1.0) adds GeoJSON boundaries, areas and geometry versions to the dashboard data. It drops alerts and the plan.

---

## 15. Frontend

### 15.1 Tooling

- React 19, `react-router` 8 with a hash router, TanStack Query 5, Leaflet with react-leaflet, turf for client-side geometry checks, Tailwind 4, Vite 8, TypeScript 6.
- TypeScript is strict, including `noUncheckedIndexedAccess` and `exactOptionalPropertyTypes`.
- Style rules: Tailwind classes only. eslint forbids `style` attributes, and `scripts/check-styles.mjs` forbids CSS files other than `src/styles/base.css`.
- Chart.js 4.4.0 is not bundled. `loadChart.ts` loads it at runtime from `public/vendor/chart.umd.min.js`.
- `vite.config.ts` uses `base: './'`, so the same build works under `/apps/waziup.irrigation-prediction/ui/`.

### 15.2 Routes (`src/app/router.ts`)

All routes live in the URL fragment, so the server only ever sees `/ui/`.

| Route | Page |
|---|---|
| `#/setup`, `#/settings/farm/new` | Farm setup wizard (farm boundary, plot boundary, review) |
| `#/setup/plot`, `#/settings/plots/new` | Add-plot wizard |
| `#/dashboard` (also `#/` and `#/map`) | Farm overview: map, weather, plot list, alerts, today's plan |
| `#/plot` | Plot overview: recommendation, pump control, current readings, sensor and forecast chart |
| `#/phenology` | Growth and water demand: stages, GDD, Kc, satellite panel |
| `#/settings` | Plot settings, training, plot switching and removal |
| `#/settings/boundaries` | Boundary editor, clear farm data |

`InstallationGate` redirects to `#/setup` when the registry is confirmed empty.

### 15.3 API client (`src/api/`)

**Base URL.** `client.ts` resolves `VITE_API_BASE_URL` against the page URL:
- production: `../api/`, which becomes `/apps/waziup.irrigation-prediction/api/<name>`;
- development: `/api/`, through the Vite proxy.

Endpoint names must be bare words such as `getPlots`.

**Validation.** Every response is checked by hand-written decoders (`validation.ts`, `adapters.ts`). A mismatch becomes an `ApiError` of kind `contract`. Other kinds: `configuration`, `network`, `http`, `validation`, `context`.

**Writes:**
- are locked against double submission;
- are never retried;
- are verified by re-reading the data (revision, geometry version or `config_version`).

A lost response or a 5xx means "may have been saved, reload".

### 15.4 Farm context and data refresh

`FarmContextProvider` loads `getFarmRegistry` and `getPlots` and checks that they agree. It exposes:

- `status`:

  | Status | Meaning |
  |---|---|
  | `loading` | First load, no data yet |
  | `refreshing` | Background reload while data exists |
  | `switching` | Plot change in progress |
  | `ready` | Data loaded, nothing in flight |
  | `error` | Load failed, or the selection couldn't be confirmed |

- `snapshot`: only while `ready`.
- `lastConfirmedSnapshot`: the last good data. During `refreshing`, pages and hooks keep using it, so a background reload does not remount the page.
- `selectPlot(id)`: runs `setPlot`, reloads, and confirms that the backend now has that plot.
- `holdContext()`: pauses reloads and plot switching while an editor is open.

Data queries run only while the context is `ready`. A context change removes all plot queries.

**Polling** (`DATA_REFRESH_MS` = 10 min in `src/shared/refresh.ts`). Data also reloads when the window regains focus.

| Data | Interval |
|---|---|
| Farm context, farm map, plot preview, settings devices | 10 min |
| Plot page queries (`usePlotQuery`) | 10 min; 3 s while the response says `loading`; after an error max(interval, 30 s) |
| Current readings, alert status | 30 s |
| Farm dashboard | 10 min; 3 s while `refresh_pending`; 15 s while equipment is unconfirmed; 30 s after an error |
| Weather | 2 h; 3 s while loading; 30 s when unavailable or failed |
| Satellite observations | 24 h; 3 s while loading; 5 min when unavailable or failed |
| Pump status | 15 s |
| Training status | 10 s |

### 15.5 Plot overview chart

`ForecastChart` combines `getHistoricalChartData` and `getPredictionChartData`. The configuration is built in `chart/configuration.ts`.

**Lines:**
- observed tension;
- dashed forecast;
- static threshold, or the per-horizon dynamic threshold;
- historical and forecast VWC on a second axis in %.

**Background bands** for saturation, field capacity and wilting point, plus a "Today" marker (`soilDecorations.ts`).

**Views** (`chart/views.ts`):

| View | Range |
|---|---|
| `recent` | Last 7 days plus the forecast after now |
| `planting` | From the planting date |
| `all` | Everything |

The chart can be panned and zoomed (`navigation.ts`).

**Old data.** When the readings are old and the whole forecast lies in the past, `recentWindow` shows the 7 days up to the last reading plus the whole old forecast. The chart then says: "No current sensor readings. Showing the last forecast…".

### 15.6 Build and serving

1. The Docker stage `frontend-build` runs `npm ci` and `npm run build`. That build typechecks; lint does not run.
2. The result is copied to `/root/src/frontend/dist`.
3. `main.py` serves `/ui/<file>` from there, with an extension-based MIME map and path traversal protection.

There is no fallback to `index.html` for unknown paths; none is needed with the hash router.

---

## 16. Legacy UI

The plain HTML and JavaScript UI in `ui/` is served at `/apps/waziup.irrigation-prediction/legacy-ui/`. Nothing in the React app links to it.

| File | Content |
|---|---|
| `index.html` | Dashboard and plot view with Chart.js charts. Polls metrics every 30 s and the dashboard every 60 s |
| `settings.html` | Farm details, plots, plot settings, devices, training. Uses jQuery |
| `eo-panel.js`, `eo-panel.css` | NDVI/NDRE panel |
| `ui-icons.js` | Icon glyphs |
| `tooltips.json` | Help texts for settings fields |
| `libs/` | Chart.js, jQuery, ApexCharts (unused) |

The root `package.json` manifest still points the WaziGate menu icons to `ui/icon.svg` and `ui/menu-icon.svg`.

Parts of the legacy UI use older request formats:
- `settings.html` sends `farms` and `addPlot` form-encoded, but the backend now requires JSON.
- `pumpControl` is posted without `plot_id` and amount.

---

## 17. Known issues and open ends

Checked against the code on 2026-12-17. Items marked "(reported)" come from reading the code but were not reproduced.

### Safety and irrigation

- **Boolean commands to a quantity actuator.** On the field hardware an irrigation is one LoRa message with the quantity; the actuator doses it. Approval, manual and schedule commands send that quantity. But `automatic` mode, the pump control OFF button and every safety OFF send `true`/`false` instead ([13.4](#134-commands-to-the-wazigate)). With a quantity actuator, `automatic` mode and OFF therefore do not work as intended.
- **Flow checks are lost on restart.** `actuation.resume_pending_irrigation_verifications` is never called; the call was removed from `main.py` in commit `1f2d1cb`. A quantity command waiting for its 3-hour flow check when the app restarts is never verified. Its water is not credited to the water balance, and the plot refuses every later irrigation command ("a prior command still awaits flow confirmation"). Pressing OFF in pump control clears it. For `automatic` mode the same applies to a running ON/OFF cycle: it stays `active` without a monitor.
- **Approved recommendation operations can wait forever** on `approval_required` plots. If an operation is approved before its start time, `due_schedules` never picks it up, because it only selects automatic recommendation operations.
- **Contract vs decision engine.** The contract turns any forecast crossing with water to apply into `advise` with `should_irrigate=true`, beyond the engine's 24 h and 72 h windows. The pre-execution safety check uses the engine's result. As a result, recommendation operations on approval plots also need the automatic gate (2 sensors) and must be younger than 6 h.
- `flow_confirmation_mode = "metered"` is accepted by `setConfig` and the UI, but refused by actuation.
- The legacy fallback in `actuation.main` calls `irrigate_amount` directly when no operation could be created. This bypasses the ledger.

### Training and workers

- **`InsufficientTrainingData` ends the training thread for good.** On an already trained plot, scheduled retraining stops until the next restart, and `startTraining` refuses because the plot is "already trained".
- **A failed scheduled retrain** sets `training_finished=False` and waits until the next noon, not 30 min.
- **The prediction interval is capped at 1 h** (`min(predict_period_hours, 1)`), although the setting defaults to 3 h.
- **Hand-set settings keys are dropped on save.** Keys that no form field sets are not written by `setConfig` ([5.2](#52-plot-settings)). No configuration in the repository sets them, so this only matters once someone tunes them by hand.
- **`watch_horizon_time`** (72 h) cannot be configured. `FarmConfig.apply_to_plot` is never called.
- **`look_ahead_time`** defaults to 0, which means 24 h.
- **Recovery and code edits.** Any edit to the digest files makes restart recovery refuse the model snapshot ([3.9](#39-copying-changed-files-into-a-running-container)).
- **Unenforced subprocess memory limit.** `SubprocessManager.max_memory_percent` is never checked. One training can take up to about 4 h of child-process time while it holds the lock shared by all plots.
- **PyCaret subprocess path (reported):**
  - it ignores the `ensemble` argument and always ensembles;
  - it never deletes its `tmp/tuning_*` folder (the cleaner removes it after 2 days).

### Data, phenology and units

- **rasterio is missing from the image and `requirements.txt`.** Only the latest `/land` NDVI reaches the app; the EO catalog's NDVI and NDRE history does not. With a single observation the freshness quality is 0, so the satellite weight in the Kc fusion is 0. Canopy validation and the vegetation trend on the growth page have no history either. In effect the crop model runs on GDD alone.
- **Soil texture class numbers disagree** between `crop_model` (texture bands), `soil_presets.json` and `crops.py`.
- **The GDD method differs by consumer.** Runtime and outlook use daily min/max; forecast thresholds use hourly sums ([11.13](#1113-where-each-piece-is-used)).
- **`getPredictionChartData` for `both` plots.** The model only adds `smoothed_values_vol` for `tension`. The endpoint now derives VWC for `both` plots; other `both` paths are untested.
- **`plot.py`, `read_config`.** The `FileNotFoundError` handler refers to an undefined `e`.

### API and storage

- **`GET /api/startTraining` changes state** but, like every GET, skips the origin check.
- **Shared current plot.** Several endpoints ignore `plot_id` and use the server-wide current plot ([14.2](#142-plot-selection)).
- **`/api/debugReplay` needs a `debug_replay` module** that is not in the repository.
- **Sensor registry (reported):**
  - records use the legacy plot ID, so the cleanup in `save_registry`, which uses the stable ID, never matches;
  - `status.readings` grows with every dashboard call.
- **Shared weather cache.** The row for a location is never pruned, and `load_registry` parses all of `app_metadata` on each call.
- **`python_logs.log` grows without limit.**
- **`setConfig` and the registry revision (reported).** A settings save, even one that fails validation, increments `registry_revision`. Open boundary editors then get 409.
- **`setConfig` holds the write transaction during network I/O.** It looks up the flow meter on the gateway (30 s timeout) inside `BEGIN IMMEDIATE`.

### Code that is unused

- `create_model/legacy.py` has no callers.
- `phenology_engine._legacy_satellite_tension_consistency` and its helpers are unused.
- `crop_model.compute_phenology_features`, the SAR path, and `crops.IRRIGATION_TRIGGER_BASE_BY_TEXTURE` are unused.
- `farm_config.FarmConfig` is never instantiated.
- `removal_recovery.record_removal`, `state_store.delete_plot_config`, and several `plot_manager` helpers are never called:
  - `readFiles`, `getCurrentConfig`, `setCurrentConfig`, `getCurrentPlotWithId`, `getCurrentPlotNumberWithId`, `removePlotWithId`, `updateCurrentPlotMetadata`.
- In `subprocess_manager.py`, `_monitor_process`, `_cleanup`, `cleanup_old_temps`, and the `run_ensemble_with_subprocess` path are unused.
- `decision_engine.evaluate_forecast_series`, `build_threshold_series_for_eval` and `evaluate_training_results` are offline helpers without callers.
- `runtime_config.Global_base_model_key` and `Enable_farm_specific_training` are unused.

### Tests

- `tests/test_satellite_validation.py`: 2 of 5 tests fail ([3.11](#311-tests)).
- `unittest_irrigation_prediction_app.py` targets the old API.
- The frontend has no tests.

---

**Last updated:** 2026-12-17
