import { colorRoles, type PanelColorRole } from '../shared/colors';
import { HelpTooltip } from './HelpTooltip';
import type { ReactNode } from 'react';

export function DataSection({
  title,
  children,
  help,
  tone = 'neutral',
}: {
  title: string;
  help?: string;
  tone?: PanelColorRole;
  children?: ReactNode;
}) {
  return (
    <section
      className={`min-w-0 rounded-2xl border ${colorRoles[tone].panel} p-4 shadow-xs sm:p-5`}
    >
      <h2
        className={`mb-3 flex items-center justify-between gap-3 text-base font-bold ${colorRoles[tone].heading}`}
      >
        <span>{title}</span>
        {help && <HelpTooltip label={title} text={help} />}
      </h2>
      {children ?? <span className="text-gray-500">—</span>}
    </section>
  );
}
export function EmptyValues({ labels }: { labels: readonly string[] }) {
  return (
    <dl className="grid grid-cols-[repeat(auto-fit,minmax(min(100%,180px),1fr))] gap-5">
      {labels.map((label) => (
        <div key={label}>
          <dt className="text-sm text-gray-600">{label}</dt>
          <dd className="mt-2 text-2xl text-[#315f48]">—</dd>
        </div>
      ))}
    </dl>
  );
}
