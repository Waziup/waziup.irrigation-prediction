import { useState } from 'react';
import { fromSquareMetres } from '../../../domain/plot';
import { useFarmContext } from '../../farm-context/FarmContext';

export function FarmManagement({
  disabled = false,
  onBegin,
  onEnd,
}: {
  disabled?: boolean;
  preview?: boolean;
  onBegin?: () => void;
  onEnd?: () => void;
}) {
  const context = useFarmContext();
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const unavailable = disabled || busy || context.status !== 'ready';
  const hasFarm = context.farm !== null;
  async function edit(plotId: string) {
    if (unavailable) return;
    setError('');
    if (plotId === context.currentPlot?.id) {
      document
        .getElementById('plot-settings-workspace')
        ?.scrollIntoView({ block: 'start' });
      return;
    }
    setBusy(true);
    onBegin?.();
    try {
      await context.selectPlot(plotId);
    } catch (cause) {
      setError(
        cause instanceof Error ? cause.message : 'Plot selection failed.',
      );
    } finally {
      setBusy(false);
      onEnd?.();
    }
  }
  return (
    <section className="rounded-2xl border border-[#dfe5df] bg-white p-5 shadow-xs sm:p-6">
      <h2 className="text-base font-bold text-[#263f30]">Farm and plots</h2>
      {hasFarm && context.plots.length > 0 && (
        <details className="mt-4 text-sm text-[#66776d]">
          <summary className="cursor-pointer py-1">
            Switch plot · {context.currentPlot?.name ?? 'Choose a plot'}
          </summary>
          <div className="mt-3 grid gap-2">
            {context.plots.map((plot) => (
              <div
                key={plot.id}
                className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-[#dfe5df] bg-white px-3.5 py-3 shadow-xs"
              >
                <div>
                  <h3 className="text-base font-semibold text-[#263f30]">
                    {plot.name}
                  </h3>
                  <p className="mt-0.5 text-xs text-[#66776d]">
                    {context.farm?.name} ·{' '}
                    {plot.areaM2 > 0
                      ? `${fromSquareMetres(plot.areaM2, plot.areaUnit).toFixed(2)} ${plot.areaUnit}`
                      : 'Not measured'}
                    {plot.id === context.currentPlot?.id
                      ? ' · Currently editing'
                      : ''}
                  </p>
                </div>
                <div className="flex items-center gap-2">
                  {plot.id === context.currentPlot?.id && (
                    <span className="rounded-full bg-[#e5f3df] px-2.5 py-1 text-[10px] font-bold text-[#315f48]">
                      ACTIVE
                    </span>
                  )}
                  <button
                    type="button"
                    disabled={unavailable}
                    onClick={() => void edit(plot.id)}
                    className="min-h-8 rounded-full border border-[#dfe5df] px-3 text-xs text-[#315f48] hover:bg-[#f5f9f3] disabled:opacity-45"
                  >
                    Edit settings
                  </button>
                </div>
              </div>
            ))}
          </div>
        </details>
      )}
      {error && (
        <p className="mt-3 text-sm text-red-700" role="alert">
          {error}
        </p>
      )}
    </section>
  );
}
