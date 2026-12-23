import type { ReactNode } from 'react';

interface BadgeProps {
  children: ReactNode;
  tone?: 'slate' | 'cyan' | 'emerald' | 'amber' | 'rose' | 'violet' | 'blue';
  className?: string;
}

const TONE_CLASSES: Record<NonNullable<BadgeProps['tone']>, string> = {
  slate: 'border-slate-700/80 bg-slate-800/70 text-slate-300',
  cyan: 'border-cyan-500/40 bg-cyan-500/10 text-cyan-300',
  emerald: 'border-emerald-500/40 bg-emerald-500/10 text-emerald-300',
  amber: 'border-amber-500/40 bg-amber-500/10 text-amber-300',
  rose: 'border-rose-500/40 bg-rose-500/10 text-rose-300',
  violet: 'border-violet-500/40 bg-violet-500/10 text-violet-300',
  blue: 'border-blue-500/40 bg-blue-500/10 text-blue-300',
};

export function Badge({ children, tone = 'slate', className = '' }: BadgeProps) {
  return (
    <span
      className={`inline-flex items-center gap-1 rounded-full border px-2 py-0.5 font-mono text-[11px] font-medium whitespace-nowrap ${TONE_CLASSES[tone]} ${className}`}
    >
      {children}
    </span>
  );
}

export function VerdictBadge({ verdict }: { verdict: string }) {
  const tone: BadgeProps['tone'] =
    verdict === 'confirmed'
      ? 'emerald'
      : verdict === 'running'
        ? 'cyan'
        : verdict === 'refuted' || verdict === 'invalid'
          ? 'rose'
          : verdict === 'inconclusive' || verdict === 'superseded'
            ? 'amber'
            : 'slate';
  return <Badge tone={tone}>{verdict}</Badge>;
}

export function RunStatusBadge({ status }: { status: string }) {
  const tone: BadgeProps['tone'] =
    status === 'completed'
      ? 'emerald'
      : status === 'running'
        ? 'cyan'
        : status === 'preflight' || status === 'queued'
          ? 'blue'
          : status === 'awaiting_approval' || status === 'pruned' || status === 'preempted'
            ? 'amber'
            : status === 'failed'
              ? 'rose'
              : 'slate';
  return <Badge tone={tone}>{status}</Badge>;
}

export function NoveltyBadge({ novelty }: { novelty: string }) {
  const tone: BadgeProps['tone'] =
    novelty === 'novel'
      ? 'emerald'
      : novelty === 'composition'
        ? 'violet'
        : novelty === 'refines_precedent'
          ? 'cyan'
          : 'amber';
  return <Badge tone={tone}>{novelty}</Badge>;
}

export function IncidentStatusBadge({ status }: { status: string }) {
  const tone: BadgeProps['tone'] =
    status === 'resolved'
      ? 'emerald'
      : status === 'mitigated'
        ? 'cyan'
        : status === 'investigating'
          ? 'blue'
          : status === 'open' || status === 'regressed'
            ? 'rose'
            : 'slate';
  return <Badge tone={tone}>{status}</Badge>;
}

export function SeverityBadge({ severity }: { severity: string }) {
  const tone: BadgeProps['tone'] =
    severity === 'critical'
      ? 'rose'
      : severity === 'high' || severity === 'warning'
        ? 'amber'
        : severity === 'medium'
          ? 'cyan'
          : 'slate';
  return <Badge tone={tone}>{severity}</Badge>;
}

export function ProviderStatusBadge({ status }: { status: string }) {
  const tone: BadgeProps['tone'] =
    status === 'healthy'
      ? 'emerald'
      : status === 'rate_limited' || status === 'degraded' || status === 'draining'
        ? 'amber'
        : 'rose';
  return <Badge tone={tone}>{status}</Badge>;
}
