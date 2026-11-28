import { colorRoles } from '../../../shared/colors';
import { HelpTooltip } from '../../../components/HelpTooltip';
const readingLabels = [
  'Soil tension',
  'Tension threshold',
  'Soil temperature',
  'Soil VWC',
] as const;
export function ReadingCards({ values }: { values?: readonly string[] }) {
  return (
    <div className="grid grid-cols-2 gap-2.5 min-[1000px]:grid-cols-4">
      {readingLabels.map((label, index) => (
        <div
          key={label}
          className={`flex min-w-0 flex-col min-h-26 justify-between gap-6 rounded-2xl border px-3.5 py-4 ${colorRoles.neutral.panel}`}
        >
          <span className="inline-flex items-center gap-2 text-xs text-[#66776d]">
            {label}
            {label === 'Tension threshold' && (
              <HelpTooltip
                label="Tension threshold"
                text="The soil-tension limit used for irrigation advice. Higher tension means drier soil. Static uses your saved value; Dynamic changes with crop stage, soil and weather. Choose the mode in Plot settings."
              />
            )}
          </span>
          <strong className="text-2xl font-semibold text-black">
            {values?.[index] ?? '—'}
          </strong>
        </div>
      ))}
    </div>
  );
}
