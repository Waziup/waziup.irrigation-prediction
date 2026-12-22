import { HelpTooltip } from '../../../components/HelpTooltip';
import { adviceSources } from '../../../shared/adviceWarnings';
import type { IrrigationRecommendation } from '../../../domain/recommendation';
import type { ResourceState } from '../types';
import { PumpControls } from './PumpControls';
import { ResourcePanel } from './ResourcePanel';
import { StatusBadge } from '../../../components/StatusBadge';
import {
  formatAmount,
  formatDashboardTime,
  urgencyPresentation,
} from '../../../shared/presentation';
export function RecommendationCard({
  state,
  timezone,
  onRetry,
  plotId,
}: {
  state: ResourceState<IrrigationRecommendation>;
  timezone: string;
  onRetry: () => void;
  plotId?: string;
}) {
  if (state.status !== 'ready' || !state.data.available) {
    return (
      <section
        aria-label="Today's plot status"
        aria-busy={state.status === 'loading'}
        className="min-w-0 rounded-2xl border border-[#dce7ec] bg-[#f7fbfd] p-5 sm:p-8"
      >
        <h2 className="text-xs font-bold uppercase tracking-wide text-[#285c76]">
          Today’s plot status
        </h2>
        <p className="my-5 text-2xl font-semibold text-[#253247]">--</p>
        <dl className="grid grid-cols-1 gap-4 sm:grid-cols-3 [&>div]:min-w-0 [&>div]:rounded-xl [&>div]:border [&>div]:border-[#dce7ec] [&>div]:bg-white/70 [&>div]:p-4 [&_dt]:text-xs [&_dt]:text-[#285c76] [&_dd]:mt-3 [&_dd]:text-xl [&_dd]:font-semibold">
          <div>
            <dt>
              <span className="inline-flex items-center gap-2">
                Calculated water to apply
                <HelpTooltip
                  label="Calculated water to apply"
                  text="Water estimated for the next recommended irrigation, using forecast crop water use, rainfall, recorded irrigation and plot settings. This is advice, not confirmation of delivery."
                />
              </span>
            </dt>
            <dd>--</dd>
          </div>
          <div>
            <dt>
              <span className="inline-flex items-center gap-2">
                Recommended time
                <HelpTooltip
                  label="Recommended time"
                  text="The forecast threshold-crossing time is shown only when irrigation with a positive water amount is recommended. It is not a scheduled start."
                />
              </span>
            </dt>
            <dd>--</dd>
          </div>
          {plotId && (
            <div>
              <dt className="sr-only">Water pump controls</dt>
              <dd>
                <PumpControls key={plotId} plotId={plotId} embedded />
              </dd>
            </div>
          )}
        </dl>
      </section>
    );
  }
  return (
    <ResourcePanel
      tone="water"
      title="Today’s plot status"
      state={state}
      onRetry={onRetry}
    >
      {(recommendation) => {
        if (!recommendation.available) return null;
        const urgency = urgencyPresentation[recommendation.action.urgency];
        const volume = recommendation.water.recommendedVolumeM3;
        const crossing =
          recommendation.timing.firstBreachTimestamp ??
          recommendation.timing.firstBreachHorizon;
        const zeroWater =
          volume === 0 &&
          !['error', 'unknown'].includes(recommendation.action.urgency);
        const forecastAdvisory = zeroWater && !!crossing && crossing !== 'none';
        const recommendsWater =
          volume != null && volume > 0 && recommendation.action.shouldIrrigate;
        const timeLabel = recommendsWater
          ? 'Recommended time'
          : 'Expected threshold crossing';
        const timeValue =
          volume == null
            ? 'Unavailable'
            : formatDashboardTime(
                recommendsWater
                  ? (recommendation.timing.recommendedStartTimestamp ??
                      crossing)
                  : crossing,
                timezone,
              );
        const staleSources = adviceSources(
          recommendation.freshness.staleSources,
        );
        return (
          <>
            <StatusBadge tone={forecastAdvisory ? 'neutral' : urgency.tone}>
              {forecastAdvisory ? 'Forecast advisory' : urgency.label}
            </StatusBadge>
            {recommendation.freshness.stale &&
              (staleSources.length > 0 ||
                recommendation.freshness.staleSources.length === 0) && (
                <p
                  className="m-0 rounded-md border-l-3 border-[#b88000] bg-[#fff8e1] p-4 text-[#775300]"
                  role="status"
                >
                  Stale source data:{' '}
                  {staleSources.join(', ') || 'Source not specified'}.
                </p>
              )}
            {(zeroWater || recommendation.action.urgency !== 'none') && (
              <h3 className="text-lg font-semibold">
                {zeroWater
                  ? forecastAdvisory
                    ? 'Threshold crossing expected'
                    : 'No additional water calculated'
                  : recommendation.action.label}
              </h3>
            )}
            {!zeroWater && (
              <p className="my-3 text-xs leading-relaxed text-gray-600">
                {recommendation.reason ?? recommendation.condition.message}
              </p>
            )}
            <dl className="my-4 grid grid-cols-1 sm:grid-cols-3 gap-5 [&>div]:min-w-0 [&_dt]:text-xs [&_dt]:text-gray-600 [&_dd]:mt-2 [&_dd]:font-semibold [&_dd]:wrap-anywhere">
              <div>
                <dt>
                  <span className="inline-flex items-center gap-2">
                    Calculated water to apply
                    <HelpTooltip
                      label="Calculated water to apply"
                      text="Water estimated for the next recommended irrigation, using forecast crop water use, rainfall, recorded irrigation and plot settings. This is advice, not confirmation of delivery."
                    />
                  </span>
                </dt>
                <dd>
                  {formatAmount(
                    recommendation.water.recommendedVolumeM3,
                    'm³',
                    2,
                  )}
                </dd>
              </div>
              <div>
                <dt>
                  <span className="inline-flex items-center gap-2">
                    {timeLabel}
                    <HelpTooltip
                      label={timeLabel}
                      text={
                        recommendsWater
                          ? 'The next recommended irrigation time, paired with the water amount calculated for that event. It updates as conditions change.'
                          : 'When soil tension is forecast to reach the threshold. This forecast does not recommend applying water when the calculated amount is zero.'
                      }
                    />
                  </span>
                </dt>
                <dd>{timeValue}</dd>
              </div>
              {plotId && (
                <div>
                  <dt className="sr-only">Water pump controls</dt>
                  <dd>
                    <PumpControls key={plotId} plotId={plotId} embedded />
                  </dd>
                </div>
              )}
            </dl>
          </>
        );
      }}
    </ResourcePanel>
  );
}
