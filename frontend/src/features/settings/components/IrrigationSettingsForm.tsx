import { useContext, useId } from 'react';
import { SettingsDataContext } from '../settingsDataContext';
import type { IrrigationMode } from '../../../domain/operation';
import type { SectionProps } from '../types';
export function IrrigationSettingsForm({
  draft: d,
  update,
  errors: e,
}: SectionProps) {
  const available = useContext(SettingsDataContext);
  const id = useId();
  const requiresActuator = ['automatic', 'approval_required'].includes(
    d.irrigationMode,
  );
  const actuatorMessage =
    'This mode requires an actuator. Select a pump or valve under “Water flow sensor”, then save.';
  const actuatorError =
    requiresActuator && !d.actuatorIds.length
      ? actuatorMessage
      : (e.actuatorIds ?? e.actuator);
  const modes: [IrrigationMode, string, string][] = [
    [
      'automatic',
      'Automatic',
      'The app starts irrigation and stops at the calculated amount.',
    ],
    // Semi-auto is temporarily hidden; manual ON/OFF remains available in either mode.
    [
      'advisory_only',
      'Off',
      'Automatic irrigation is off. You can still use ON/OFF manually.',
    ],
  ];
  return (
    <>
      <fieldset className="col-span-full min-w-0 border-0 p-0">
        <legend className="mb-3 text-xs font-bold uppercase text-[#374151]">
          Irrigation mode
        </legend>
        <div className="grid gap-3 sm:grid-cols-2">
          {modes.map(([mode, label, hint]) => (
            <label
              key={mode}
              className={`flex cursor-pointer items-start gap-3 rounded-xl border p-4 ${available && d.irrigationMode === mode ? 'border-[#315f48] bg-[#edf3eb]' : 'border-[#dfe5df] bg-white'}`}
            >
              <input
                type="radio"
                name={`${id}-mode`}
                value={mode}
                checked={available && d.irrigationMode === mode}
                aria-describedby={
                  actuatorError ? `${id}-actuator-error` : undefined
                }
                onChange={() => update('irrigationMode', mode)}
                className="mt-1 size-4 shrink-0 accent-[#315f48]"
              />
              <span>
                <strong className="text-sm">{label}</strong>
                <small className="mt-1 block text-xs leading-relaxed text-[#66776d]">
                  {hint}
                </small>
              </span>
            </label>
          ))}
        </div>
        {actuatorError && (
          <p
            id={`${id}-actuator-error`}
            role="alert"
            className="mt-3 text-sm text-red-700"
          >
            {actuatorError}
          </p>
        )}
        {e.irrigationMode && (
          <p role="alert" className="mt-2 text-xs text-red-700">
            {e.irrigationMode}
          </p>
        )}
      </fieldset>
    </>
  );
}
