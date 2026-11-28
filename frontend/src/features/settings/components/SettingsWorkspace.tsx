import { ui } from '../../../shared/ui';
import type { ReactNode } from 'react';
export function SettingsWorkspace({
  name,
  onOpenPlot,
  openingDisabled = false,
  dirty,
  children,
}: {
  name?: string | undefined;
  onOpenPlot?: () => void;
  openingDisabled?: boolean;
  dirty?: boolean;
  children: ReactNode;
}) {
  return (
    <section
      id="plot-settings-workspace"
      className="grid gap-3 rounded-2xl border border-[#dfe5df] bg-[#f7f8f3] p-3.5"
    >
      <header className="flex flex-wrap items-center justify-between gap-3 px-2 py-2">
        <div>
          <span className="text-[11px] font-semibold uppercase tracking-wide text-[#315f48]">
            {dirty ? 'Unsaved changes' : 'Configuration'}
          </span>
          <h2 className="mt-1 text-xl font-semibold tracking-tight text-[#263f30]">
            {name ? `${name} settings` : 'Plot settings'}
          </h2>
        </div>
        {onOpenPlot && (
          <button
            type="button"
            className={ui.primary}
            disabled={openingDisabled}
            onClick={onOpenPlot}
          >
            Open plot →
          </button>
        )}
      </header>
      {children}
    </section>
  );
}
