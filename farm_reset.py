"""Clear app-owned farm data; never call or erase the gateway's device API."""
from contextlib import contextmanager
from pathlib import Path
import os
import re
import shutil
import time
import uuid


def stop_workers(plots, timeout=3):
    if any(getattr(plot, 'currently_training', False) for plot in plots):
        raise ValueError('Training is running. Wait for it to finish before clearing farm data.')
    workers = [getattr(plot, attr, None) for plot in plots
               for attr in ('training_thread', 'prediction_thread')]
    for worker in workers:
        if worker is not None:
            worker.stop()
    deadline = time.monotonic() + timeout
    for worker in workers:
        if worker is not None and worker.is_alive():
            worker.join(max(0, deadline - time.monotonic()))
            if worker.is_alive():
                raise ValueError('A prediction is finishing. Please try clearing again shortly.')
    for plot in plots:
        timer = getattr(plot, '_check_thread_timer', None)
        if timer is not None:
            timer.cancel()


def farm_artifacts(store, config_dir, root):
    """Only known app-managed names; uploaded CSVs and gateway data are excluded."""
    root, config_dir = Path(root), Path(config_dir)
    cache = Path(os.getenv('IRRIGATION_CACHE_DIR') or store.path.parent / 'forecast_cache')
    recovery = Path(os.getenv('IRRIGATION_MODEL_STATE_DIR') or store.path.parent / 'runtime_models')
    paths = []
    for directory in {cache, root / 'data/cache'}:
        paths.extend(directory.glob('saved_variables_plot_*.pkl*'))
    if recovery.is_dir():
        paths.extend(path for path in recovery.iterdir() if re.fullmatch(r'plot-[a-zA-Z0-9_-]+', path.name))
    models = root / 'models'
    if models.is_dir():
        paths.extend(path for path in models.iterdir() if path.name != '.gitkeep')
    paths.extend(path for path in config_dir.glob('current_config_plot*.json*')
                 if re.fullmatch(r'current_config_plot\d+\.json(?:\.removed(?:\.\d+)?|\.removal\.json)?', path.name))
    paths.extend(config_dir / name for name in ('sensor_registry.json', 'farm_registry.json'))
    return list(dict.fromkeys(path for path in paths if path.exists() or path.is_symlink()))


@contextmanager
def stage_artifacts(paths):
    """Restore files if DB clearing fails. Renames stay on the same filesystem."""
    staged = []
    try:
        for path in paths:
            temporary = path.with_name(path.name + '.clearing-' + uuid.uuid4().hex)
            path.rename(temporary)
            staged.append((path, temporary))
        yield
    except BaseException:
        for path, temporary in reversed(staged):
            temporary.rename(path)
        raise
    else:
        for _, temporary in staged:
            if temporary.is_dir() and not temporary.is_symlink():
                shutil.rmtree(temporary)
            else:
                temporary.unlink()
