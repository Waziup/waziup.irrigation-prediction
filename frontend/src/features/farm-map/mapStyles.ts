import type { FarmPlotCard } from '../../domain/farm';

export const mapStatuses = {
  unavailable: {
    label: 'Advice unavailable',
    color: '#94a3b8',
    dot: 'bg-[#94a3b8]',
  },
  stale: {
    label: 'Advice needs updating',
    color: '#94a3b8',
    dot: 'bg-[#94a3b8]',
  },
  pending: {
    label: 'Irrigation awaiting confirmation',
    color: '#e6a800',
    dot: 'bg-[#e6a800]',
  },
  critical: { label: 'Water needed', color: '#c62828', dot: 'bg-[#c62828]' },
  advise: {
    label: 'Threshold alert',
    color: '#e6a800',
    dot: 'bg-[#e6a800]',
  },
  watch: { label: 'Needs attention', color: '#e6a800', dot: 'bg-[#e6a800]' },
  healthy: {
    label: 'No irrigation needed',
    color: '#3a7d34',
    dot: 'bg-[#3a7d34]',
  },
} as const;
export type MapStatus = keyof typeof mapStatuses;
export function mapStatus(plot: FarmPlotCard): MapStatus {
  if (
    plot.equipment.state === 'unconfirmed' ||
    plot.equipment.state === 'active' ||
    plot.operation?.status === 'active'
  )
    return 'pending';
  if (plot.dataState !== 'fresh') return plot.dataState;
  const urgencies = [plot.urgency, plot.alert?.urgency];
  if (
    urgencies.includes('critical') ||
    plot.conditionStatus === 'threshold_exceeded'
  )
    return 'critical';
  if (urgencies.includes('advise') || plot.conditionStatus === 'at_threshold')
    return 'advise';
  if (urgencies.includes('watch')) return 'watch';
  return plot.conditionStatus === 'within_threshold'
    ? 'healthy'
    : 'unavailable';
}

/** Describe the condition without turning a forecast warning into a water command. */
export function mapStatusLabel(plot: FarmPlotCard): string {
  const status = mapStatus(plot);
  if (status === 'advise') {
    if (plot.conditionStatus === 'at_threshold') return 'At tension threshold';
    if (plot.nextActionTime && plot.nextActionTime !== 'none')
      return 'Threshold crossing expected';
  }
  return mapStatuses[status].label;
}
