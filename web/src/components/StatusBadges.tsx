import type { ReactNode } from 'react';

interface BadgeProps {
  children: ReactNode;
  tone?: 'slate' | 'cyan' | 'emerald' | 'amber' | 'rose' | 'violet' | 'blue';
  className?: string;
}

const TONE_CLASSES: Record<NonNullable<BadgeProps['tone']>, string> = {
  slate: 'border-white/10 bg-white/[0.04] text-slate-300',
  cyan: 'border-[#93b4ff]/35 bg-[#93b4ff]/10 text-[#b4ccff]',
  emerald: 'border-emerald-400/30 bg-emerald-500/10 text-emerald-300',
  amber: 'border-amber-400/30 bg-amber-500/10 text-amber-300',
  rose: 'border-rose-400/30 bg-rose-500/10 text-rose-300',
  violet: 'border-violet-400/30 bg-violet-500/10 text-violet-300',
  blue: 'border-sky-400/30 bg-sky-500/10 text-sky-300',
};

export function Badge({ children, tone = 'slate', className = '' }: BadgeProps) {
  return (
    <span
      className={`inline-flex items-center gap-1 rounded-md border px-2 py-0.5 font-mono text-[10.5px] font-medium whitespace-nowrap ${TONE_CLASSES[tone]} ${className}`}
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
