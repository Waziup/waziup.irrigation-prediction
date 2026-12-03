import { useState } from 'react';
import { PlotPreview } from './PlotPreview';
import { GeoJSON, Popup, Tooltip } from 'react-leaflet';
import type { FarmMapPlot } from '../../domain/map';
import { geometryJson } from '../farm-setup/validation/farmSetupValidation';
import { mapStatus, mapStatusLabel, mapStatuses } from './mapStyles';
export function PlotLayer({
  plot,
  selected,
  onInspect,
  showPreview = false,
}: {
  plot: FarmMapPlot;
  showPreview?: boolean;
  selected: boolean;
  onInspect: (id: string) => void;
}) {
  const [previewOpen, setPreviewOpen] = useState(false);
  const currentStatus = mapStatus(plot);
  const status = mapStatuses[currentStatus];
  const statusLabel = mapStatusLabel(plot);
  return (
    <GeoJSON
      key={`${plot.plotId}:${plot.geometryVersion}`}
      data={geometryJson(plot.geometry)}
      onEachFeature={(_, layer) => {
        Object.assign(layer.options, { smoothFactor: 0 });
      }}
      pathOptions={{
        color: status.color,
        fillColor: status.color,
        weight: selected ? 3 : 2,
        fillOpacity: selected ? 0.27 : 0.14,
        dashArray: ['unavailable', 'stale'].includes(currentStatus)
          ? '6 4'
          : undefined,
      }}
      eventHandlers={{
        popupopen: () => setPreviewOpen(true),
        popupclose: () => setPreviewOpen(false),
        click: () => {
          onInspect(plot.plotId);
        },
        mouseover: (event) => {
          if (showPreview && window.matchMedia('(hover: hover)').matches)
            event.target.openPopup(event.latlng);
        },
      }}
    >
      <Tooltip
        permanent
        direction="center"
        className="border-0! bg-transparent! p-0! shadow-none! before:hidden!"
      >
        <span
          className={`flex items-center gap-2 rounded-lg border bg-white/95 px-2 py-2 text-[10px] sm:px-3 sm:text-xs font-semibold text-[#263f30] shadow-md ${selected ? 'border-[#809883]' : 'border-white/80'}`}
        >
          <span className={`size-2 rounded-full ${status.dot}`} />
          <span
            title={
              showPreview
                ? undefined
                : `${plot.name} · ${plot.cropType ?? 'Crop unavailable'} · ${statusLabel}`
            }
            className="max-w-44"
          >
            <span className="block truncate">{plot.name}</span>
            <span className="mt-0.5 block text-[10px] font-normal">
              {statusLabel}
            </span>
          </span>
        </span>
      </Tooltip>
      {showPreview && (
        <Popup
          pane="popupPane"
          autoPanPadding={[24, 24]}
          maxWidth={300}
          minWidth={220}
        >
          <PlotPreview plot={plot} active={previewOpen} />
        </Popup>
      )}
    </GeoJSON>
  );
}
