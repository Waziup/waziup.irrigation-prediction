import { adviceSources } from '../../shared/adviceWarnings';
import type { FarmPlotCard } from '../../domain/farm';

export function plotsWithAdviceWarnings(plots: FarmPlotCard[]) {
  const advicePlots = plots.map((plot) => ({
    ...plot,
    dataSources: adviceSources(plot.dataSources ?? []),
    satelliteOnly:
      (plot.dataSources?.length ?? 0) > 0 &&
      adviceSources(plot.dataSources ?? []).length === 0,
  }));
  return advicePlots.filter(
    (plot) =>
      !plot.satelliteOnly &&
      plot.dataState !== 'fresh' &&
      (!plot.setupState || plot.setupState === 'complete'),
  );
}
