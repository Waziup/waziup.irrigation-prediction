/** Topic accents for headings; measurements stay black and statuses stay separate. */
const neutralHeading = 'text-[#263f30]';

export const colorRoles = {
  neutral: {
    panel: 'border-[#dfe5df] bg-white',
    heading: neutralHeading,
  },
  growth: {
    heading: neutralHeading,
  },
  water: {
    panel: 'border-[#dce7ec] bg-[#f7fbfd]',
    heading: 'text-[#285c76]',
  },
  threshold: {
    heading: 'text-[#51472e]',
  },
} as const;

export type ColorRole = keyof typeof colorRoles;
export type PanelColorRole = Extract<ColorRole, 'neutral' | 'water'>;
