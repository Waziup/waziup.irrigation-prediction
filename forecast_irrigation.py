"""Calculate water only for the next irrigation advisory.

Amounts use chronological ETc/rain accounting. A saved, usable root depth and
retention curve allow an initial soil deficit; without them the result remains
an explicit crop-demand estimate, not an invented root-zone refill volume.
No hypothetical second irrigation is emitted from the unchanged tension trace.
Water-balance reference: https://www.fao.org/4/X0490E/x0490e0e.htm
"""
import math
import pandas as pd


def _number(value):
    try:
        value = float(value)
    except (ValueError, TypeError):
        return None
    return value if math.isfinite(value) else None


def _initial_deficit(plot, current_tension):
    from crop_model import _vwc_for_tension
    depth = _number(getattr(plot, 'root_depth_m', None))
    if depth is None or depth <= 0 or current_tension is None:
        return 0.0, 'forecast_crop_demand'
    curve = getattr(plot, 'soil_water_retention_curve', None)
    if not curve:
        curve = (getattr(plot, 'config', None) or {}).get('Soil_water_retention_curve')
    try:
        fc = _number(getattr(plot, 'field_capacity_vwc', None))
        if fc is None:
            fc = _vwc_for_tension(getattr(plot, 'field_capacity_lower', None), curve)
        if not 0 < fc < 1:
            raise ValueError('Invalid field capacity')
        current = _vwc_for_tension(current_tension, curve)
        return max(0.0, (fc - current) * depth * 1000), 'root_zone_water_balance'
    except (ValueError, TypeError):
        return 0.0, 'forecast_crop_demand'


def irrigation_input_checkpoint(plot, calculated_at):
    """Do not forget delivered water while the physical sensors still lag.

    New model runs alone do not prove that a sensor observed a watering event.
    For mixed sensors use the oldest contributing reading conservatively.
    """
    checkpoint = pd.to_datetime(calculated_at, utc=True, errors='coerce')
    if pd.isna(checkpoint):
        return None
    for observation in getattr(plot, 'tension_sensor_observations', []) or []:
        stamp = pd.to_datetime(observation.get('timestamp'), utc=True, errors='coerce')
        if not pd.isna(stamp) and _number(observation.get('value_cbar')) is not None:
            checkpoint = min(checkpoint, stamp)
    return checkpoint


def plan_next_irrigation(outlook, *, plot, pipeline, current_tension,
                         threshold, now, area_m2, efficiency, rain_fraction,
                         applied_m3=0, as_of=None, deliveries=None):
    """Apply weather and confirmed deliveries in time order, then pick one event.

    Weather totals are prorated uniformly within each forecast interval when
    splitting at a delivery or `as_of`. Root-zone balances drain excess water at
    field capacity; demand-only estimates retain their signed water budget and
    do not pretend to know the plot's storage capacity. An untimed legacy credit
    is applied at `as_of`, never silently moved to a future event.
    """
    now = pd.Timestamp(now)
    now = now.tz_localize('UTC') if now.tzinfo is None else now.tz_convert('UTC')
    as_of = pd.Timestamp(as_of) if as_of is not None else now
    as_of = as_of.tz_localize('UTC') if as_of.tzinfo is None else as_of.tz_convert('UTC')
    if as_of < now:
        raise ValueError('The recommendation time must not precede the balance checkpoint')
    points = outlook['points']
    area, efficiency, rain_fraction = map(_number, (area_m2, efficiency, rain_fraction))
    current, threshold = _number(current_tension), _number(threshold)
    initial, source = _initial_deficit(plot, current)
    root_balance = source == 'root_zone_water_balance'
    valid_settings = (area is not None and area > 0 and efficiency is not None
                      and 0 < efficiency <= 1 and rain_fraction is not None
                      and 0 < rain_fraction <= 1)
    dynamic = getattr(plot, 'threshold_mode', 'static') == 'dynamic'
    forecast_thresholds = getattr(pipeline, 'stress_threshold_forecast', {}) or {}

    def horizon(item):
        return float(str(item[0]).lower().removesuffix('h'))

    try:
        labels = sorted((getattr(pipeline, 'tension_forecast', {}) or {}).items(), key=horizon)
        timestamps = sorted(pd.to_datetime(getattr(pipeline, 'forecast_timestamps', []), utc=True))
        thresholds = {stamp.isoformat(): _number(forecast_thresholds.get(label))
                      for stamp, (label, _) in zip(timestamps, labels)}
    except (TypeError, ValueError):
        thresholds = {}

    # Timestamped ledger entries are authoritative. The aggregate is only a
    # compatibility input for older callers without per-delivery timestamps.
    raw_deliveries = deliveries if deliveries is not None else [
        {'timestamp': as_of.isoformat(), 'volume_m3': applied_m3}]
    timed_deliveries = []
    seen = set()
    known = bool(valid_settings)
    for delivery in raw_deliveries:
        amount = _number(delivery.get('volume_m3'))
        stamp = pd.to_datetime(delivery.get('timestamp'), utc=True, errors='coerce')
        if amount == 0:
            continue
        if amount is None or amount < 0 or pd.isna(stamp):
            known = False
            continue
        operation_id = delivery.get('operation_id')
        if operation_id is not None:
            if operation_id in seen:
                continue
            seen.add(operation_id)
        if stamp <= as_of:
            timed_deliveries.append((max(stamp, now), amount))
    timed_deliveries.sort(key=lambda item: item[0])
    delivery_index = 0
    deficit, uncredited = initial, initial
    etc_total, rain_total, applied_total = 0.0, 0.0, 0.0

    def bound(value):
        return max(0.0, value) if root_balance else value

    def apply_deliveries(until):
        nonlocal deficit, applied_total, delivery_index
        while delivery_index < len(timed_deliveries) and timed_deliveries[delivery_index][0] <= until:
            _, volume = timed_deliveries[delivery_index]
            if valid_settings:
                deficit = bound(deficit - volume * 1000 / area * efficiency)
            applied_total += volume
            delivery_index += 1

    def advance(etc, rain, fraction):
        nonlocal known, deficit, uncredited, etc_total, rain_total
        if etc is None or rain is None or etc < 0 or rain < 0:
            known = False
        if not known:
            return
        etc_total += etc * fraction
        rain_total += rain * fraction
        change = (etc - rain * rain_fraction) * fraction
        deficit = bound(deficit + change)
        uncredited = bound(uncredited + change)

    def requirement_at(stamp):
        result = {
            'period_hours': (stamp - now).total_seconds() / 3600,
            'forecast_coverage_hours': (stamp - now).total_seconds() / 3600,
            'complete': known, 'source': source,
            'calculated_for_timestamp': stamp.isoformat(),
            'initial_soil_deficit_mm': round(initial, 3),
            'application_efficiency': efficiency,
            'effective_rainfall_fraction': rain_fraction,
            'recorded_applied_irrigation_m3': round(applied_total, 3),
        }
        if not known:
            result.update(volume_m3=None, remaining_volume_m3=None,
                          credited_applied_irrigation_m3=None,
                          reason='Complete weather and valid plot/delivery data are required.')
            return result
        net, remaining_net = max(0.0, uncredited), max(0.0, deficit)
        gross, remaining_gross = net / efficiency, remaining_net / efficiency
        volume, remaining_volume = gross * area / 1000, remaining_gross * area / 1000
        result.update({
            'etc_mm': round(etc_total, 3), 'rainfall_mm': round(rain_total, 3),
            'effective_rainfall_mm': round(rain_total * rain_fraction, 3),
            'net_irrigation_mm': round(net, 3), 'gross_irrigation_mm': round(gross, 3),
            'volume_m3': round(volume, 3),
            'remaining_net_irrigation_mm': round(remaining_net, 3),
            'remaining_gross_irrigation_mm': round(remaining_gross, 3),
            'remaining_volume_m3': round(remaining_volume, 3),
            # This is the effective reduction after drainage, not a second
            # subtraction of all water ever delivered since the checkpoint.
            'credited_applied_irrigation_m3': round(max(0.0, volume - remaining_volume), 3),
        })
        return result

    at_threshold = current is not None and threshold is not None and current >= threshold
    first_crossing = as_of.isoformat() if at_threshold else None
    event = None
    apply_deliveries(now)
    current_requirement = requirement_at(now) if as_of == now else None
    advisory_requirement = None

    def immediate_event(requirement):
        if (at_threshold and requirement is not None and requirement['complete']
                and requirement['remaining_volume_m3'] > 0):
            return {'timestamp': as_of.isoformat(),
                    'volume_m3': requirement['remaining_volume_m3'],
                    'requirement': dict(requirement)}
        return None

    event = immediate_event(current_requirement)
    if event is not None:
        advisory_requirement = event['requirement']
    previous = now
    for point in points:
        if advisory_requirement is not None:
            break
        stamp = pd.Timestamp(point['timestamp'])
        trigger = thresholds.get(stamp.isoformat()) if dynamic else threshold
        point['threshold_cbar'] = trigger
        if stamp <= previous:
            known = False
            continue
        etc, rain = _number(point.get('etc_mm')), _number(point.get('rainfall_mm'))
        # Split the interval at every delivery and at the display/evaluation
        # time. Future weather must not leak into an immediate recommendation.
        boundaries = {stamp}
        if previous < as_of < stamp:
            boundaries.add(as_of)
        boundaries.update(time for time, _ in timed_deliveries[delivery_index:]
                          if previous < time < stamp)
        cursor = previous
        for boundary in sorted(boundaries):
            fraction = (boundary - cursor).total_seconds() / (stamp - previous).total_seconds()
            advance(etc, rain, fraction)
            apply_deliveries(boundary)
            if boundary == as_of:
                current_requirement = requirement_at(boundary)
                event = immediate_event(current_requirement)
                if event is not None:
                    advisory_requirement = event['requirement']
                    break
            cursor = boundary
        if advisory_requirement is not None:
            break
        requirement = requirement_at(stamp)
        tension = _number(point.get('tension_cbar'))
        crossed = tension is not None and trigger is not None and tension >= trigger
        future = stamp > as_of
        if crossed and future and first_crossing is None:
            first_crossing = stamp.isoformat()
        if future and crossed:
            # This is the next advisory. Zero/unknown water is still a result;
            # do not search later hours for a more convenient positive amount.
            advisory_requirement = requirement
            if known and requirement['remaining_volume_m3'] > 0:
                event = {'timestamp': stamp.isoformat(),
                         'volume_m3': requirement['remaining_volume_m3'],
                         'requirement': dict(requirement)}
            break
        previous = stamp
    if advisory_requirement is None:
        if at_threshold and current_requirement is not None and (root_balance or points):
            advisory_requirement = current_requirement
        else:
            complete = known and bool(points)
            amount = 0.0 if complete else None
            advisory_requirement = {
                'complete': complete, 'source': source,
                'calculated_for_timestamp': None,
                'volume_m3': amount, 'remaining_volume_m3': amount,
                'remaining_net_irrigation_mm': amount,
                'remaining_gross_irrigation_mm': amount,
                'credited_applied_irrigation_m3': 0.0 if complete else None,
                'reason': 'No threshold crossing is forecast.' if complete
                          else 'Complete forecast data is required to assess the next advisory.',
            }
    return {'next_event': event, 'first_crossing_timestamp': first_crossing,
            'advisory_requirement': advisory_requirement, 'source': source}
