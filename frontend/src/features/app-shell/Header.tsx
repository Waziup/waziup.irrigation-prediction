import type { ReactNode } from 'react';
import { Link } from 'react-router';
import { Icon } from '../../components/Icon';
export function Header({
  title,
  onOpenNavigation,
  actions,
}: {
  title: string;
  actions?: ReactNode;
  onOpenNavigation?: () => void;
}) {
  return (
    <header className="relative flex min-h-15.5 items-center gap-3 border-b border-[#dfe5df] bg-white px-4 py-3 md:px-8 xl:px-10">
      <button
        type="button"
        aria-label="Open navigation"
        aria-haspopup="dialog"
        onClick={onOpenNavigation}
        className="flex size-10 shrink-0 items-center justify-center rounded-lg border border-gray-300 text-[#315f48] md:hidden"
      >
        <Icon name="menu" />
      </button>
      <h1
        className="min-w-0 flex-1 text-base font-semibold tracking-tight text-[#263f30]"
        id="page-title"
      >
        {title}
      </h1>
      {actions}
      <Link
        to="/settings"
        aria-label="Farm settings"
        className="flex size-9 shrink-0 items-center justify-center rounded-lg border border-[#dfe5df] bg-white text-[#66776d] hover:bg-[#e7f2e4]"
      >
        <Icon name="settings" />
      </Link>
    </header>
  );
}
