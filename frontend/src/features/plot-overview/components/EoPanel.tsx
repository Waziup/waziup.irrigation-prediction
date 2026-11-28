import { Icon } from '../../../components/Icon';
import { HelpTooltip } from '../../../components/HelpTooltip';
import type { EOObservation } from '../../../domain/eo';
import type { ResourceState } from '../types';
import {
  formatAmount,
  formatDashboardTime,
} from '../../../shared/presentation';
const satelliteHelp =
  'Satellite images measure vegetation greenness (NDVI) and canopy chlorophyll (NDRE). The app uses these observations to refine the crop water-use factor (Kc) and its water-use estimates.';
export function EoPanel({
  state,
  timezone,
  onRetry,
}: {
  state: ResourceState<EOObservation>;
  timezone: string;
  onRetry: () => void;
}) {
  const heading = (
    <h2 className="py-1 text-base font-semibold text-[#263f30]">
      <span className="inline-flex items-center gap-2.5">
        <span className="flex size-9 items-center justify-center rounded-xl bg-[#edf4e8] text-[#547742]">
          <Icon name="leaf" />
        </span>
        Satellite crop observations
        <HelpTooltip label="Satellite crop observations" text={satelliteHelp} />
      </span>
    </h2>
  );
  if (state.status !== 'ready' || !state.data.available)
    return (
      <section
        aria-label="Satellite crop observations"
        className="min-w-0 rounded-2xl border border-[#dfe7da] bg-white p-5 sm:p-6"
      >
        {heading}
        <p className="mt-1 text-xs text-slate-500">
          Satellite vegetation indices for this plot.
        </p>
        <dl className="mt-5 grid grid-cols-1 gap-4 sm:grid-cols-3">
          {['NDVI', 'NDRE', 'Vegetation trend'].map((label) => (
            <div key={label} className="border-l-2 border-[#dce8d5] pl-4">
              <dt className="text-xs text-slate-500">{label}</dt>
              <dd className="mt-2 font-semibold text-black">—</dd>
            </div>
          ))}
        </dl>
        <p className="mt-3 text-xs text-slate-500">
          {state.status === 'loading'
            ? 'Loading satellite observations…'
            : state.status === 'ready' && !state.data.available
              ? state.data.reason
              : 'Satellite observations couldn’t be loaded.'}
        </p>
        {state.status === 'error' && (
          <button
            type="button"
            className="mt-2 text-xs text-[#315f48] underline"
            onClick={onRetry}
          >
            Refresh observations
          </button>
        )}
      </section>
    );
  const eo = state.data;
  return (
    <section
      aria-label="Satellite crop observations"
      className="min-w-0 rounded-2xl border border-[#dfe7da] bg-white p-5 sm:p-6"
    >
      {heading}
      <dl className="mt-6 mb-1 grid grid-cols-[repeat(auto-fit,minmax(min(100%,180px),1fr))] gap-5 [&_dt]:text-xs [&_dt]:text-slate-500 [&_dd]:mt-2 [&_dd]:font-semibold [&_dd]:text-lg [&_dd]:tabular-nums [&_dd]:text-black [&_dd]:wrap-anywhere [&>div]:border-l-2 [&>div]:border-[#dce8d5] [&>div]:pl-4">
        <div>
          <dt>NDVI</dt>
          <dd>{formatAmount(eo.latestNdvi, '', 3)}</dd>
        </div>
        <div>
          <dt>NDRE</dt>
          <dd>{formatAmount(eo.latestNdre, '', 3)}</dd>
        </div>
        <div>
          <dt>Vegetation trend</dt>
          <dd>{eo.ndvi.available ? eo.ndvi.trend : eo.ndre.trend}</dd>
        </div>
        <div>
          <dt>Last observation</dt>
          <dd>{formatDashboardTime(eo.latestObservation, timezone)}</dd>
        </div>
      </dl>
    </section>
  );
}
