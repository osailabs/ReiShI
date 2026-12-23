import type { ReactNode } from 'react';
import { Inbox } from 'lucide-react';

interface EmptyStateProps {
  title: string;
  description: string;
  commandHint?: string;
  icon?: ReactNode;
  action?: ReactNode;
}

export function EmptyState({
  title,
  description,
  commandHint,
  icon,
  action,
}: EmptyStateProps) {
  return (
    <div
      data-testid="empty-state"
      className="flex flex-col items-center justify-center rounded-xl border border-dashed border-slate-700/80 bg-obsidian-950/60 px-6 py-12 text-center"
    >
      <div className="mb-3 flex h-11 w-11 items-center justify-center rounded-full border border-slate-700/80 bg-obsidian-850 text-slate-400">
        {icon ?? <Inbox className="h-5 w-5" />}
      </div>
      <h3 className="text-sm font-semibold text-slate-200">{title}</h3>
      <p className="mt-1.5 max-w-md text-xs leading-relaxed text-slate-400">{description}</p>
      {commandHint && (
        <pre className="mt-4 overflow-x-auto rounded-lg border border-slate-800 bg-obsidian-950 px-3.5 py-2 font-mono text-[11px] text-cyan-300">
          {commandHint}
        </pre>
      )}
      {action && <div className="mt-4">{action}</div>}
    </div>
  );
}
