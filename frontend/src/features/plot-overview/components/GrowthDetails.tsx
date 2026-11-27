import { HelpTooltip } from '../../../components/HelpTooltip';
import type { PhenologySummary } from '../../../domain/phenology';
import type { IrrigationRecommendation } from '../../../domain/recommendation';
import { Icon } from '../../../components/Icon';
import { GrowthStages } from './GrowthStages';
import { formatAmount } from '../../../shared/presentation';
import type { ReactNode } from 'react';

type Summary = Extract<PhenologySummary, { available: true }>;
type Advice = Extract<IrrigationRecommendation, { available: true }>;
function Metric({
  label,
  value,
  detail,
  help,
}: {
  label: string;
  value: string;
  detail?: string;
  help?: string;
}) {
  return (
    <div className="min-w-0 rounded-xl border border-[#e1e6df] bg-[#f5f9f3] p-4">
      <h3 className="flex items-center gap-2 text-xs font-semibold text-[#66776d]">
        {label}
        {help && <HelpTooltip label={label} text={help} />}
      </h3>
      <p className="mt-3 text-2xl font-semibold text-black">
        {value === 'Unavailable' ? '—' : value}
      </p>
      {detail && <p className="mt-2 text-xs text-[#66776d]">{detail}</p>}
    </div>
  );
}
export function GrowthDetails({
  summary,
  advice,
  children,
}: {
  summary: Summary | null;
  advice: Advice | null;
  children?: ReactNode;
}) {
  const stage = summary?.currentStage ?? advice?.crop.currentStage;
  return (
    <>
      <section
        aria-labelledby="crop-growth-title"
        className="min-w-0 overflow-hidden rounded-2xl border border-[#d9e5dc] border-t-3 border-t-[#487351] bg-linear-to-br from-[#f5f9f3] via-white to-white p-5 sm:p-7"
      >
        <div className="mb-7 flex flex-wrap items-center justify-between gap-4">
          <h2
            id="crop-growth-title"
            className="inline-flex items-center gap-2 text-lg font-semibold tracking-tight text-[#263f30]"
          >
            Crop growth
            <HelpTooltip
              label="Growth stages"
              text="Accumulated Growing Degree Days (GDD) measure heat since planting. The app compares them with the crop’s stage ranges to estimate the highlighted growth stage."
            />
          </h2>
          <p className="flex items-center gap-2 text-xs text-[#66776d]">
            <Icon name="temperature" className="size-4 text-[#a47732]" />
            <span className="text-lg font-semibold tabular-nums text-black">
              {formatAmount(
                summary?.currentGdd ?? advice?.crop.gddCumulative ?? null,
                '',
                1,
              ).replace('Unavailable', '—')}
            </span>{' '}
            accumulated GDD
          </p>
        </div>
        <GrowthStages
          stages={summary?.stages.map((row) => row.stage) ?? []}
          currentStage={stage}
        />
        {summary?.growthReason && (
          <p role="status" className="mt-3 text-xs text-slate-500">
            {summary.growthReason}
          </p>
        )}
      </section>
      <div className="grid gap-4">
        <section
          aria-labelledby="water-demand-title"
          className="min-w-0 rounded-2xl border border-[#dce7ec] bg-white p-5 sm:p-6"
        >
          <div className="mb-5 flex items-center gap-3">
            <span className="flex size-10 items-center justify-center rounded-xl bg-[#eaf4f8] text-[#347493]">
              <Icon name="rain" />
            </span>
            <h2
              id="water-demand-title"
              className="text-base font-semibold text-[#263f30]"
            >
              Water demand
            </h2>
          </div>
          <div className="flex flex-wrap items-end justify-between gap-3">
            <div>
              <h3 className="inline-flex items-center gap-2 text-xs font-medium text-[#66776d]">
                Estimated crop water use today
                <HelpTooltip
                  label="Crop water use today"
                  text="ETc is Kc multiplied by ET₀ for today. It estimates crop water use in millimetres, before rainfall and irrigation adjustments."
                />
              </h3>
              <p className="mt-2 text-2xl font-semibold tracking-tight tabular-nums text-black">
                {formatAmount(
                  summary?.etcTodayMm ?? advice?.weather.etcDailyMm ?? null,
                  'mm',
                ).replace('Unavailable', '—')}
              </p>
            </div>
            <span className="rounded-full bg-[#eff6f9] px-3 py-1 text-[10px] font-semibold tracking-wide text-[#497387]">
              ETc
            </span>
          </div>
          <details className="mt-4 border-t border-[#dfe5df] pt-3">
            <summary className="cursor-pointer py-2 text-sm font-semibold text-[#315f48]">
              How water demand is calculated
            </summary>
            <div className="mt-3">
              <p className="mb-4 text-xs text-[#66776d]">
                Crop water use (ETc) = crop coefficient (Kc) × reference water
                demand (ET₀).
              </p>
              <div className="grid gap-3 sm:grid-cols-2">
                <Metric
                  label="Crop coefficient (Kc)"
                  value={formatAmount(
                    summary?.kcToday ?? advice?.crop.kc ?? null,
                    '',
                    3,
                  )}
                  detail="Water-use factor for this stage"
                  help="Kc describes how much water the crop uses relative to reference vegetation. It follows crop development and can be refined using satellite observations."
                />
                <Metric
                  label="ET₀ today"
                  value={formatAmount(summary?.et0TodayMm ?? null, 'mm')}
                  detail="Reference water demand from weather"
                  help="ET₀ estimates water loss from well-watered reference vegetation using weather data. Multiplying it by Kc estimates this crop’s water use."
                />
              </div>
            </div>
          </details>
        </section>
      </div>
      <details className="min-w-0 rounded-2xl border border-[#dfe5df] bg-[#fafbf8] p-5">
        <summary className="cursor-pointer text-sm font-semibold text-[#263f30]">
          Crop development reference
        </summary>
        <div className="mt-4">
          {summary?.thresholdMode === 'dynamic' && (
            <p className="mb-3 text-xs text-slate-500">
              Trigger ranges use today’s weather across each stage.
            </p>
          )}
          <div className="max-w-full overflow-x-auto">
            <table className="w-full border-collapse text-sm">
              <thead>
                <tr>
                  {['Stage', 'GDD range', 'Kc range', 'Tension trigger'].map(
                    (label) => (
                      <th
                        key={label}
                        scope="col"
                        className="border-b border-gray-200 p-3 text-left whitespace-nowrap"
                      >
                        {label}
                      </th>
                    ),
                  )}
                </tr>
              </thead>
              <tbody>
                {summary?.stages.length ? (
                  summary.stages.map((stage) => (
                    <tr
                      key={stage.stage}
                      aria-current={
                        stage.stage === summary.currentStage
                          ? 'step'
                          : undefined
                      }
                      className="aria-[current=step]:bg-[#e8f5e6] aria-[current=step]:font-semibold"
                    >
                      <th
                        scope="row"
                        className="border-b border-gray-200 p-3 text-left whitespace-nowrap"
                      >
                        {stage.stage}
                      </th>
                      <td className="border-b border-gray-200 p-3 whitespace-nowrap">
                        {stage.gddStart} – {stage.gddEnd ?? 'onward'}
                      </td>
                      <td className="border-b border-gray-200 p-3 whitespace-nowrap">
                        {stage.kcStart} – {stage.kcEnd}
                      </td>
                      <td className="border-b border-gray-200 p-3 whitespace-nowrap">
                        {stage.thresholdSource === 'inactive_season'
                          ? 'Not applicable'
                          : stage.thresholdMinCbar != null &&
                              stage.thresholdMaxCbar != null &&
                              stage.thresholdMinCbar.toFixed(1) !==
                                stage.thresholdMaxCbar.toFixed(1)
                            ? `${stage.thresholdMinCbar.toFixed(1)} – ${stage.thresholdMaxCbar.toFixed(1)} cbar`
                            : formatAmount(
                                stage.thresholdMinCbar ?? stage.thresholdCbar,
                                'cbar',
                              )}
                      </td>
                    </tr>
                  ))
                ) : (
                  <tr>
                    <td colSpan={4} className="p-3 text-gray-500">
                      —
                    </td>
                  </tr>
                )}
              </tbody>
            </table>
          </div>
        </div>
      </details>
      {children}
    </>
  );
}
