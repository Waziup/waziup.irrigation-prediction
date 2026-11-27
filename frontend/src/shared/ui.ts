/** Shared presentation rules; keep workflows and status meanings in feature code. */
export const ui = {
  app: '[&_dd]:text-black [&_td]:text-black [&_input]:text-black [&_select]:text-black min-h-dvh bg-[#f7f8f3] text-[#253247] antialiased selection:bg-[#dcebdc] [&_button:focus-visible]:outline-2 [&_button:focus-visible]:outline-offset-2 [&_button:focus-visible]:outline-[#315f48] [&_a:focus-visible]:outline-2 [&_a:focus-visible]:outline-offset-2 [&_a:focus-visible]:outline-[#315f48] [&_input:focus-visible]:outline-2 [&_input:focus-visible]:outline-offset-2 [&_input:focus-visible]:outline-[#315f48] [&_select:focus-visible]:outline-2 [&_select:focus-visible]:outline-offset-2 [&_select:focus-visible]:outline-[#315f48] [&_summary:focus-visible]:outline-2 [&_summary:focus-visible]:outline-offset-2 [&_summary:focus-visible]:outline-[#315f48]',
  primary:
    'inline-flex min-h-11 items-center justify-center gap-2 rounded-lg bg-[#315f48] px-4 py-2.5 text-sm font-semibold text-white transition-colors hover:bg-[#244b37] disabled:cursor-default disabled:opacity-45 motion-reduce:transition-none',
  secondary:
    'inline-flex min-h-11 items-center justify-center gap-2 rounded-lg border border-[#829186] bg-white px-4 py-2.5 text-sm font-semibold text-[#315f48] transition-colors hover:bg-[#f5f9f3] disabled:cursor-default disabled:opacity-45 motion-reduce:transition-none',
  input:
    'min-h-11 w-full min-w-0 rounded-lg border border-[#829186] bg-white px-3.5 py-2.5 text-sm text-[#253247] focus:outline-2 focus:outline-offset-2 focus:outline-[#315f48] disabled:bg-[#f4f6f3]',
} as const;
