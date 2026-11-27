import { failedDashboardRefresh } from './dashboardRefresh';
import { formatDashboardTime } from '../../shared/presentation';
import { lazy, Suspense, useId, useRef } from 'react';
import { UrgentIrrigationNotice } from './components/UrgentIrrigationNotice';
import { useFarmMap } from '../farm-map/hooks/useFarmMap';
import { MapLegend } from '../farm-map/MapLegend';
import { dashboardMap } from '../farm-map/dashboardMap';
const FarmMap = lazy(() =>
  import('../farm-map/FarmMap').then((module) => ({ default: module.FarmMap })),
);
import { EmptyFarmOverview } from './components/EmptyFarmOverview';
import { useNavigate } from 'react-router';
import { ApiError } from '../../api/errors';
import { FarmWeather } from './components/FarmWeather';
import { useFarmContext } from '../farm-context/FarmContext';
import { useFarmDashboard } from './hooks/useFarmDashboard';
import type { FarmOverviewContentProps } from './types';
import { PlotList } from './components/PlotList';
import { IrrigationPlanSummary } from './components/IrrigationPlanSummary';

export function FarmOverviewContent({
  dashboard,
  currentPlotId,
  onSelectPlot,
  onConfigurePlot,
  disabled,
  farmMap,
  mapError,
  weather,
}: FarmOverviewContentProps) {
  const plotList = useRef<HTMLDetailsElement>(null);
  const plotListId = useId();
  const showPlots = () => {
    const details = plotList.current;
    if (!details) return;
    details.open = true;
    details.scrollIntoView({ block: 'start' });
    details.querySelector('summary')?.focus({ preventScroll: true });
  };
  let mapped = farmMap;
  let boundaryError = mapError;
  if (mapped) {
    try {
      mapped = dashboardMap(mapped, dashboard);
    } catch (cause) {
      mapped = undefined;
      boundaryError =
        cause instanceof Error ? cause.message : 'Farm boundaries unavailable.';
    }
  }
  return (
    <div className="grid gap-5">
      {dashboard.plots
        .filter((plot) => plot.setupState === 'settings_required')
        .map((plot) => (
          <section
            key={plot.plotId}
            className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-[#dfe5df] bg-white px-5 py-4"
          >
            <div>
              <h3 className="text-sm font-semibold">
                Finish setting up {plot.name}
              </h3>
              <p className="mt-1 text-sm text-[#66776d]">
                Configure sensors, soil and irrigation in Plot settings.
              </p>
            </div>
            <button
              type="button"
              disabled={disabled}
              className="rounded-lg bg-[#315f48] px-4 py-2.5 text-sm font-semibold text-white disabled:opacity-50"
              onClick={() => onConfigurePlot?.(plot.plotId)}
            >
              Configure plot
            </button>
          </section>
        ))}
      <UrgentIrrigationNotice
        plots={dashboard.plots}
        onSelectPlot={onSelectPlot}
        disabled={disabled ?? false}
      />
      <div className="grid min-w-0 gap-5">
        <section
          aria-label="Farm map"
          className="overflow-hidden rounded-2xl border border-[#dfe5df] bg-white shadow-sm shadow-[#233f2d]/3"
        >
          <div className="flex items-center justify-between gap-3 border-b border-[#dfe5df] px-5 py-3.5">
            <div>
              <h3 className="text-sm font-semibold text-[#263f30]">
                {dashboard.farm.name}
              </h3>
              <p className="mt-1 text-[10px] text-[#66776d]">
                Updated{' '}
                {formatDashboardTime(
                  dashboard.generatedAt,
                  dashboard.farm.timezone,
                )}
              </p>
            </div>
            <button
              type="button"
              onClick={showPlots}
              aria-controls={plotListId}
              className="min-h-10 shrink-0 rounded-lg px-3 py-2 text-xs font-semibold text-[#315f48] hover:bg-[#f5f9f3]"
            >
              View plots ({dashboard.plots.length}) ↓
            </button>
          </div>
          {mapped ? (
            <Suspense
              fallback={
                <p
                  role="status"
                  className="flex h-116 items-center justify-center p-6 text-sm text-[#66776d] sm:h-150 xl:h-[min(70vh,760px)] xl:min-h-150"
                >
                  Loading farm map…
                </p>
              }
            >
              <FarmMap
                showPlotPreview
                data={mapped}
                selected={currentPlotId}
                onInspect={(id) => {
                  if (!disabled) onSelectPlot(id);
                }}
              />
            </Suspense>
          ) : (
            <p
              role="status"
              className="flex h-116 items-center justify-center p-6 text-sm text-[#66776d] sm:h-150 xl:h-[min(70vh,760px)] xl:min-h-150"
            >
              {boundaryError ?? 'Loading farm boundaries…'}
            </p>
          )}
          <div className="border-t border-[#dfe5df] px-5 py-3">
            <MapLegend />
          </div>
        </section>
      </div>
      <IrrigationPlanSummary
        onSelectPlot={onSelectPlot}
        disabled={disabled ?? false}
        operations={dashboard.todaysPlan}
        plots={dashboard.plots}
        timezone={dashboard.farm.timezone}
      />
      {weather}
      <details
        ref={plotList}
        id={plotListId}
        className="scroll-mt-5 border-t border-[#dfe5df] pt-4 text-sm text-[#5c7154]"
      >
        <summary className="cursor-pointer font-medium">All plots</summary>
        <div className="mt-4">
          <PlotList
            plots={dashboard.plots}
            currentPlotId={currentPlotId}
            onSelectPlot={onSelectPlot}
            timezone={dashboard.farm.timezone}
            disabled={disabled ?? false}
          />
        </div>
      </details>
    </div>
  );
}

export function FarmOverviewPage() {
  const context = useFarmContext();
  const dashboard = useFarmDashboard();
  const geometry = useFarmMap();
  const navigate = useNavigate();
  if (context.status === 'error')
    return (
      <section className="grid gap-3">
        <h2 className="text-xl font-semibold">
          {context.selectionError
            ? 'Plot selection needs confirmation'
            : 'Farm overview unavailable'}
        </h2>
        <p role="alert">
          {context.error?.message ??
            context.selectionError?.message ??
            'Refresh the farm context before continuing.'}
        </p>
        <button
          type="button"
          className="w-fit rounded-lg border border-[#dce4dc] bg-white px-4 py-2 text-sm text-[#315f48]"
          onClick={() => {
            void context.refresh().catch(() => {});
          }}
        >
          Refresh farm context
        </button>
      </section>
    );
  if (context.status === 'switching') return <p role="status">Opening plot…</p>;
  if (context.status !== 'ready' && context.status !== 'refreshing')
    return <EmptyFarmOverview />;
  if (
    dashboard.isError &&
    (!dashboard.data ||
      (dashboard.error instanceof ApiError &&
        dashboard.error.kind === 'context'))
  )
    return (
      <>
        <section className="min-w-0 rounded-xl border border-gray-200 bg-white p-5 shadow-xs sm:p-8 [&>h2]:mt-0">
          <h2 className="mt-4 mb-2.5 text-xl font-semibold">
            Farm overview unavailable
          </h2>
          <p className="my-3 leading-relaxed text-gray-600" role="alert">
            {dashboard.error.message}
          </p>
          <button
            type="button"
            className="min-h-11 cursor-pointer rounded-lg border border-[#aac9a5] bg-[#f5f9f3] px-4 py-2.5 font-semibold text-[#315f48] hover:bg-[#e8f5e6] disabled:cursor-wait disabled:opacity-65"
            onClick={() => {
              void (
                dashboard.error instanceof ApiError &&
                dashboard.error.kind === 'context'
                  ? context.refresh()
                  : dashboard.refetch()
              ).catch(() => {});
            }}
          >
            Retry
          </button>
        </section>
      </>
    );
  if (!dashboard.data) return <EmptyFarmOverview />;
  const displayedDashboard = dashboard.isError
    ? failedDashboardRefresh(dashboard.data)
    : dashboard.data;
  return (
    <>
      {context.selectionError && (
        <p
          role="alert"
          className="mb-4 rounded-lg bg-red-50 p-3 text-sm text-red-800"
        >
          {context.selectionError.message}
        </p>
      )}
      {dashboard.isFetching && (
        <p role="status" className="sr-only">
          Updating farm status…
        </p>
      )}
      {dashboard.isError && (
        <p role="status" className="mb-3 text-xs text-amber-900">
          Farm status could not be refreshed. Showing the last update; live
          water-flow status is unavailable.
        </p>
      )}
      <FarmOverviewContent
        dashboard={displayedDashboard}
        {...(geometry.data ? { farmMap: geometry.data } : {})}
        {...(geometry.isError ? { mapError: geometry.error.message } : {})}
        weather={<FarmWeather />}
        currentPlotId={
          context.currentPlot?.id ??
          context.lastConfirmedSnapshot?.currentPlotId ??
          ''
        }
        disabled={context.status !== 'ready'}
        onConfigurePlot={(plotId) => {
          void context
            .selectPlot(plotId)
            .then(() => navigate('/settings'))
            .catch(() => {
              /* Selection errors are displayed by the shell. */
            });
        }}
        onSelectPlot={(plotId) => {
          void context
            .selectPlot(plotId)
            .then(() => navigate('/plot'))
            .catch(() => {
              /* The shell displays the persisted-selection error. */
            });
        }}
      />
    </>
  );
}
