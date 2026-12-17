import { DATA_REFRESH_MS } from '../../shared/refresh';
import { useQuery } from '@tanstack/react-query';
import { sensorApi } from '../../api/sensorApi';
import { phenologyApi } from '../../api/phenologyApi';
import { usePlotSatellite } from '../earth-observation/usePlotSatellite';
import type { FarmMapPlot } from '../../domain/map';
import { formatAmount } from '../../shared/presentation';

const readable = (value: string) =>
  value.replaceAll('_', ' ').replace(/^\w/, (letter) => letter.toUpperCase());

export function PlotPreview({
  plot,
  active,
}: {
  plot: FarmMapPlot;
  active: boolean;
}) {
  const readings = useQuery({
    queryKey: ['map-plot', plot.plotId, 'readings'],
    queryFn: ({ signal }) =>
      sensorApi.getCurrentReadings({ signal }, plot.plotId),
    enabled: active,
    staleTime: 60_000,
    refetchInterval: active ? DATA_REFRESH_MS : false,
    retry: false,
  });
  const growth = useQuery({
    queryKey: ['plot', plot.plotId, 'phenology'],
    queryFn: ({ signal }) =>
      phenologyApi.getCurrentSummary({ signal }, plot.plotId),
    enabled: active,
    staleTime: 60_000,
    refetchInterval: (query) =>
      active &&
      query.state.data?.available === false &&
      query.state.data.loading
        ? 3_000
        : false,
    retry: false,
  });
  const satellite = usePlotSatellite(plot.plotId, active);
  const sensors = readings.data?.available ? readings.data : null;
  const phenology = growth.data?.available ? growth.data : null;
  const eo = satellite.data?.available ? satellite.data : null;
  const crop =
    phenology?.cropName?.replace(/\s*\([^)]*\)/g, '').trim() ||
    (plot.cropType
      ? readable(plot.cropType)
      : plot.setupState === 'unplanted'
        ? 'Not planted'
        : 'Crop not set');
  const stage = phenology?.currentStage || plot.growthStage;
  const tension = sensors?.tensionCbar ?? plot.tensionCbar;
  const lastTension = sensors?.tensionCbar == null && tension != null;
  return (
    <section
      aria-label={`${plot.name} plot details`}
      className="grid min-w-0 gap-3 text-[#263f30]"
    >
      <div className="pr-4">
        <h4 className="text-sm font-semibold wrap-anywhere">
          {plot.name}{' '}
          <span className="font-normal text-[#66776d]">• {crop}</span>
        </h4>
        {stage && (
          <p className="m-0! mt-1! text-xs italic text-[#66776d]">
            {readable(stage)}
          </p>
        )}
      </div>
      <dl className="grid grid-cols-[auto_1fr] gap-x-5 gap-y-2 border-t border-[#dfe5df] py-3 text-xs">
        <dt className="text-[#66776d]">
          {lastTension ? 'Last tension' : 'Tension'}
        </dt>
        <dd className="text-right font-semibold text-black">
          {tension == null && readings.isFetching
            ? 'Loading…'
            : formatAmount(tension, 'kPa')}
        </dd>
        <dt className="text-[#66776d]">NDVI</dt>
        <dd className="text-right font-semibold text-black">
          {eo?.latestNdvi != null
            ? eo.latestNdvi.toFixed(2)
            : satellite.isFetching
              ? 'Loading…'
              : 'Unavailable'}
        </dd>
        <dt className="text-[#66776d]">Soil temp</dt>
        <dd className="text-right font-semibold text-black">
          {sensors?.temperatureC == null && readings.isFetching
            ? 'Loading…'
            : formatAmount(sensors?.temperatureC ?? null, '°C')}
        </dd>
      </dl>
    </section>
  );
}
