import { useId, useRef } from 'react';
import { Icon } from '../../../components/Icon';
import type { FarmDashboard } from '../../../domain/farm';
import { useFarmDashboard } from '../hooks/useFarmDashboard';
import { AlertSummary } from './AlertSummary';
import { DataFreshnessNotice } from './DataFreshnessNotice';
import { plotsWithAdviceWarnings } from '../adviceWarnings';

export function FarmAlertsButton({
  dashboard,
  loading = false,
  failed = false,
}: {
  dashboard?: FarmDashboard | undefined;
  loading?: boolean;
  failed?: boolean;
}) {
  const id = useId();
  const panel = useRef<HTMLDivElement>(null);
  const count = dashboard
    ? dashboard.activeAlerts.length +
      plotsWithAdviceWarnings(dashboard.plots).length
    : 0;
  return (
    <>
      <button
        type="button"
        popoverTarget={id}
        aria-label={`Farm alerts${count ? `, ${count} requiring attention` : ''}`}
        aria-haspopup="dialog"
        className="relative flex size-9 shrink-0 items-center justify-center rounded-lg border border-[#dfe5df] bg-white text-[#66776d] hover:bg-[#e7f2e4]"
      >
        <Icon name="bell" />
        {count > 0 && (
          <span className="absolute -top-2 -right-2 flex min-w-5 items-center justify-center rounded-full bg-[#a84428] px-1 text-[10px] font-bold leading-5 text-white">
            {count > 99 ? '99+' : count}
          </span>
        )}
      </button>
      <div
        ref={panel}
        id={id}
        popover="auto"
        role="dialog"
        aria-labelledby={`${id}-title`}
        className="fixed inset-auto top-18 right-4 m-0 max-h-[calc(100dvh-6rem)] w-[calc(100vw-2rem)] max-w-100 overflow-y-auto rounded-2xl border border-[#dfe5df] bg-white p-5 text-[#263f30] shadow-xl md:right-8 xl:right-10"
      >
        <div className="mb-4 flex items-center justify-between gap-3">
          <h2 id={`${id}-title`} className="text-base font-semibold">
            Farm alerts
          </h2>
          <button
            type="button"
            aria-label="Close alerts"
            onClick={() => panel.current?.hidePopover()}
            className="flex size-9 items-center justify-center rounded-lg hover:bg-[#f5f9f3]"
          >
            <Icon name="close" />
          </button>
        </div>
        {loading && !dashboard ? (
          <p role="status" className="text-sm">
            Loading alerts…
          </p>
        ) : failed ? (
          <p role="status" className="text-sm">
            Alerts couldn’t be updated. Please try again shortly.
          </p>
        ) : dashboard ? (
          <div className="grid gap-4">
            {dashboard.activeAlerts.length > 0 && (
              <AlertSummary
                alerts={dashboard.activeAlerts}
                plots={dashboard.plots}
              />
            )}
            <DataFreshnessNotice
              count={dashboard.summary.staleOrUnavailablePlots}
              plots={dashboard.plots}
            />
            {count === 0 && (
              <p className="text-sm text-[#66776d]">No active alerts.</p>
            )}
          </div>
        ) : (
          <p className="text-sm">Alerts are unavailable.</p>
        )}
      </div>
    </>
  );
}

export function FarmAlerts() {
  const query = useFarmDashboard();
  return (
    <FarmAlertsButton
      dashboard={query.data}
      loading={query.isPending}
      failed={query.isError}
    />
  );
}
