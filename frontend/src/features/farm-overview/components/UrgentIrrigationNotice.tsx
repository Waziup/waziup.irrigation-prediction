import type { FarmPlotCard } from '../../../domain/farm';
import { Icon } from '../../../components/Icon';
import { mapStatus } from '../../farm-map/mapStyles';

export function UrgentIrrigationNotice({
  plots,
  onSelectPlot,
  disabled = false,
}: {
  plots: FarmPlotCard[];
  onSelectPlot: (plotId: string) => void;
  disabled?: boolean;
}) {
  // Use the map's current advice status; stale advice and active irrigation
  // must not be presented as a new instruction to irrigate.
  const urgent = plots.filter((plot) => mapStatus(plot) === 'critical');
  if (!urgent.length) return null;
  return (
    <section
      aria-label="Urgent irrigation"
      className="flex flex-wrap items-center gap-x-4 gap-y-2 rounded-xl border border-[#edd1c8] bg-[#fff8f5] px-4 py-3 text-[#813523]"
    >
      <div className="flex items-center gap-2 text-sm font-semibold">
        <Icon name="alert" />
        {urgent.length === 1
          ? '1 plot needs water'
          : `${urgent.length} plots need water`}
      </div>
      <ul className="flex min-w-0 flex-1 flex-wrap gap-x-4 gap-y-1">
        {urgent.map((plot) => (
          <li key={plot.plotId} className="min-w-0">
            <button
              type="button"
              disabled={disabled}
              onClick={() => onSelectPlot(plot.plotId)}
              className="min-h-10 text-left text-xs font-semibold underline underline-offset-4 wrap-anywhere hover:text-[#542317] disabled:opacity-50"
              aria-label={`View recommendation for ${plot.name}`}
            >
              {plot.name}: View recommendation →
            </button>
          </li>
        ))}
      </ul>
    </section>
  );
}
