"""Coalesced inference refresh signals; never starts training or hardware."""
import time


def request_forecast_refresh(plot, reason):
    worker = getattr(plot, 'prediction_thread', None)
    request = getattr(worker, 'request_refresh', None)
    if callable(request) and not getattr(plot, '_farm_data_cleared', False):
        request(reason)


def wait_for_forecast_refresh(stop, refresh, scheduled_seconds, *,
                              minimum_seconds=300, clock=None):
    """Coalesce changed inputs into one cycle, with a bounded inference rate.

    Check wall time at least every 30 seconds so suspend/resume cannot hold an
    overdue forecast. stop_event interrupts the wait promptly during shutdown.
    """
    clock = clock or time.time
    started = clock()
    deadline = started + max(0, scheduled_seconds)
    earliest = started + min(max(0, minimum_seconds), max(0, scheduled_seconds))
    while not stop.is_set():
        now = clock()
        if now >= deadline or (refresh.is_set() and now >= earliest):
            return False
        target = min(deadline, earliest) if refresh.is_set() else deadline
        if stop.wait(min(30, max(0, target - now))):
            return True
    return True
