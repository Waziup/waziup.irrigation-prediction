"""Optional manual history selection and chronological training validation."""
import logging
import math

import numpy as np
import pandas as pd

LOG = logging.getLogger(__name__)
HISTORY_DAYS = 90  # Default automatic history; explicit dates override it.
MAX_INTERPOLATION_HOURS = 6


class InsufficientTrainingData(ValueError):
    """A normal data-readiness condition, before model fitting starts."""


def chronological_cv_plan(rows, gap, max_folds=10):
    """Reserve a full horizon for each validation block and initial training."""
    gap = max(1, int(gap))
    folds = min(max_folds, (int(rows) - 2 * gap) // gap)
    if folds < 2:
        raise InsufficientTrainingData(
            f"Not enough usable history to train yet: validation has {rows} rows; "
            f"at least {4 * gap} are needed for two {gap}-row validation blocks, "
            f"a {gap}-row separation gap and {gap} initial training rows. "
            "Check sensor coverage and weather gaps; a wider calendar range alone is not sufficient.")
    return dict(n_splits=folds, gap=gap, test_size=gap)


def check_training_rows(rows, gap):
    # Match split_by_ratio (64/16/20), then PyCaret's 90% training split.
    cv_rows = math.floor(math.floor(rows * .64) * .9)
    chronological_cv_plan(cv_rows, gap)


def _short_gap_interpolation(series, max_missing):
    missing = series.isna()
    runs = missing.groupby((~missing).cumsum()).transform('sum')
    filled = series.interpolate(method='time', limit_area='inside')
    return filled.mask(missing & (runs > max_missing))


def training_history_start(value=None, *, timezone_name='UTC', now=None):
    """Use the explicit plot-local date, or default to the last 90 days."""
    now = pd.Timestamp.now(tz='UTC') if now is None else pd.Timestamp(now)
    now = now.tz_localize('UTC') if now.tzinfo is None else now.tz_convert('UTC')
    cutoff = now - pd.Timedelta(days=HISTORY_DAYS)
    if value is None or (isinstance(value, str) and not value.strip()):
        return cutoff
    try:
        start = pd.Timestamp(value)
        if pd.isna(start):
            raise ValueError('Missing timestamp')
        start = (start.tz_localize(timezone_name, ambiguous='raise', nonexistent='raise')
                 if start.tzinfo is None else start.tz_convert(timezone_name))
    except (TypeError, ValueError, OverflowError) as exc:
        raise InsufficientTrainingData('Training data start date must be a valid date.') from exc
    if start > now:
        raise InsufficientTrainingData('Training data start date cannot be in the future.')
    return start.tz_convert('UTC')


def select_sensor_window(channels, *, tension_ids=(), sampling_minutes=60, now=None,
                         start_date=None, timezone_name='UTC'):
    """Align independent channels without fabricating readings across outages."""
    now = pd.Timestamp.now(tz='UTC') if now is None else pd.Timestamp(now)
    now = now.tz_localize('UTC') if now.tzinfo is None else now.tz_convert('UTC')
    cutoff = training_history_start(start_date, timezone_name=timezone_name, now=now)
    frames, stats = {}, {}
    for channel, records in channels.items():
        if records is not None and not isinstance(records, list):
            raise InsufficientTrainingData(f"Gateway did not return a reading list for {channel}.")
        frame = pd.DataFrame(records or [])
        if not {'time', 'value'} <= set(frame):
            raise InsufficientTrainingData(f"No sensor history returned for {channel}.")
        times = pd.to_datetime(frame['time'], utc=True, errors='coerce')
        values = pd.to_numeric(frame['value'], errors='coerce').replace([np.inf, -np.inf], np.nan)
        # Use the app's existing tension safety bounds; zero may be a real wet reading.
        if channel in tension_ids:
            from sensor_quality import TENSION_MIN_CBAR, TENSION_MAX_CBAR
            values = values.where(values.between(TENSION_MIN_CBAR, TENSION_MAX_CBAR))
        else:
            values = values.mask(values == -127)  # Invalid temperature sentinel in exported nodes.
        series = pd.Series(values.to_numpy(), index=pd.DatetimeIndex(times))
        series = series[~series.index.isna()]
        series = series.loc[(series.index >= cutoff) & (series.index <= now)]
        series = series.groupby(level=0).mean().sort_index()
        valid = series.dropna()
        stats[channel] = {'returned': len(frame), 'valid': len(valid),
                          'first': str(valid.index.min()), 'last': str(valid.index.max())}
        LOG.info('training.sensor_history channel=%s stats=%s', channel, stats[channel])
        if valid.empty:
            raise InsufficientTrainingData(
                f"No valid readings for {channel} in the selected training period "
                f"({cutoff.isoformat()} onward). Check the selected sensors and date, "
                "or leave the date empty for automatic selection.")
        resampled = series.resample(f'{sampling_minutes}min').mean()
        frames[channel] = resampled.loc[resampled.index >= cutoff] if start_date else resampled
        if frames[channel].dropna().empty:
            raise InsufficientTrainingData(f'No complete sampling interval for {channel} in the selected training period.')
    if not frames:
        raise InsufficientTrainingData('Select tension and temperature sensors before training.')
    first = max(s.dropna().index.min() for s in frames.values())
    last = min(s.dropna().index.max() for s in frames.values())
    if first > last:
        raise InsufficientTrainingData('Selected sensors have no overlapping recent history.')
    index = pd.date_range(first, last, freq=f'{sampling_minutes}min')
    aligned = pd.DataFrame({k: s.reindex(index) for k, s in frames.items()})
    observed_complete_rows = int(aligned.notna().all(axis=1).sum())
    limit = max(1, int(MAX_INTERPOLATION_HOURS * 60 / sampling_minutes))
    aligned = aligned.apply(lambda s: _short_gap_interpolation(s, limit))
    eligible = aligned.notna().all(axis=1)
    if not eligible.any():
        raise InsufficientTrainingData('Selected sensors have no usable overlapping readings.')
    aligned = aligned.loc[eligible[eligible].index[0]:eligible[eligible].index[-1]]
    report = dict(sensors=stats, start=aligned.index[0].isoformat(),
                  end=aligned.index[-1].isoformat(), hourly_rows=len(aligned),
                  complete_rows=int(aligned.notna().all(axis=1).sum()), observed_complete_rows=observed_complete_rows,
                  history_cap_days=None if start_date else HISTORY_DAYS, requested_start=start_date or None,
                  selection_mode='manual' if start_date else 'automatic',
                  fetch_start=cutoff.isoformat())
    LOG.info('training.window_selected %s', report)
    return aligned, report
