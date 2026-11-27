const fallbackStages = [
  'Pre-emergence',
  'Development',
  'Mid-season',
  'Late-season',
  'Post-maturity',
];
const normalize = (stage: string) =>
  stage.trim().toLowerCase().replaceAll('_', '-');

export function GrowthStages({
  stages,
  currentStage,
}: {
  stages: string[];
  currentStage: string | null | undefined;
}) {
  const names = stages.length ? stages : fallbackStages;
  const current = currentStage
    ? names.findIndex((name) => normalize(name) === normalize(currentStage))
    : -1;
  return (
    <ol aria-label="Growth stages" className="grid md:grid-cols-5">
      {names.map((name, index) => {
        const active = index === current;
        const completed = current >= 0 && index < current;
        return (
          <li
            key={name}
            aria-current={active ? 'step' : undefined}
            className={`relative flex min-w-0 gap-4 pb-6 last:pb-0 md:block md:pb-0 md:pr-3 after:absolute after:top-6 after:bottom-0 after:left-3 after:w-px last:after:hidden md:after:top-3 md:after:bottom-auto md:after:h-px md:after:w-full ${completed ? 'after:bg-[#a1bda6]' : 'after:bg-[#dce5df]'}`}
          >
            <span
              aria-hidden="true"
              className={`relative z-1 flex size-6 shrink-0 items-center justify-center rounded-full border-2 ${active ? 'border-[#315f48] bg-[#315f48] ring-5 ring-[#e4eee5]' : completed ? 'border-[#87a78e] bg-[#e9f1e9] text-[#315f48]' : 'border-[#d0dad4] bg-white'}`}
            >
              {completed ? (
                <svg
                  viewBox="0 0 16 16"
                  className="size-3"
                  fill="none"
                  stroke="currentColor"
                  strokeWidth="2"
                >
                  <path d="m3 8 3 3 7-7" />
                </svg>
              ) : active ? (
                <span className="size-2 rounded-full bg-white" />
              ) : null}
            </span>
            <div className="min-w-0 md:mt-4">
              <span
                className={`block text-sm leading-snug wrap-anywhere ${active ? 'font-bold text-[#244b37]' : 'text-[#66776d]'}`}
              >
                {name.replaceAll('_', ' ')}
              </span>
              {active && (
                <span className="mt-1 block text-[10px] font-semibold tracking-wide text-[#45734c] uppercase">
                  Current stage
                </span>
              )}
            </div>
          </li>
        );
      })}
    </ol>
  );
}
