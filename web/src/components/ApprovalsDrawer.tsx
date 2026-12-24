import { useCallback, useEffect, useState } from 'react';
import {
  Bell,
  CheckCircle2,
  ChevronRight,
  Clock,
  ExternalLink,
  GitPullRequest,
  RefreshCw,
  ShieldAlert,
  Sparkles,
  X,
  XCircle,
} from 'lucide-react';
import { reishiApi } from '../api/client';
import type {
  ApprovalDecisionRequest,
  ApprovalDecisionResponse,
  ApprovalRequestItem,
} from '../api/types';
import { formatTimestamp } from '../utils/format';
import { EmptyState } from './EmptyState';
import { ErrorBanner } from './ErrorBanner';
import { Badge } from './StatusBadges';

interface ApprovalsDrawerProps {
  open: boolean;
  onClose: () => void;
  onDecisionComplete?: () => void;
}

type ApprovalFilter = 'pending' | 'all';

function statusBadgeTone(
  status: string,
): 'amber' | 'emerald' | 'rose' | 'slate' {
  switch (status) {
    case 'pending':
      return 'amber';
    case 'approved':
      return 'emerald';
    case 'rejected':
      return 'rose';
    default:
      return 'slate';
  }
}

function requestKindTone(kind: string): 'cyan' | 'violet' | 'blue' | 'amber' {
  if (kind === 'frontier_promotion') return 'cyan';
  if (kind === 'graduation_pr') return 'violet';
  if (kind.includes('budget') || kind.includes('compute')) return 'amber';
  return 'blue';
}

function formatCriticalFinding(entry: unknown): string {
  if (typeof entry === 'string') return entry;
  if (entry && typeof entry === 'object') {
    const rec = entry as Record<string, unknown>;
    const rule = typeof rec.rule_id === 'string' ? rec.rule_id : null;
    const title = typeof rec.title === 'string' ? rec.title : null;
    const summary = typeof rec.summary === 'string' ? rec.summary : null;
    const message = typeof rec.message === 'string' ? rec.message : null;
    const parts = [rule, title ?? summary ?? message].filter(Boolean);
    if (parts.length > 0) {
      const base = parts.join(': ');
      if (title && summary && summary !== title) {
        return `${base} — ${summary}`;
      }
      return base;
    }
    try {
      return JSON.stringify(entry);
    } catch {
      return String(entry);
    }
  }
  return String(entry);
}

export function ApprovalsDrawer({
  open,
  onClose,
  onDecisionComplete,
}: ApprovalsDrawerProps) {
  const [filter, setFilter] = useState<ApprovalFilter>('pending');
  const [approvals, setApprovals] = useState<ApprovalRequestItem[]>([]);
  const [pendingCount, setPendingCount] = useState<number>(0);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const [notesById, setNotesById] = useState<Record<string, string>>({});
  const [openPrById, setOpenPrById] = useState<Record<string, boolean>>({});
  const [submittingId, setSubmittingId] = useState<string | null>(null);
  const [decisionError, setDecisionError] = useState<string | null>(null);
  const [lastDecision, setLastDecision] = useState<ApprovalDecisionResponse | null>(null);

  const fetchApprovals = useCallback(
    async (opts?: { fresh?: boolean }) => {
      setLoading(true);
      setError(null);
      try {
        const res = await reishiApi.getApprovals({
          status: filter === 'pending' ? 'pending' : undefined,
          fresh: opts?.fresh ?? true,
        });
        setApprovals(res.approvals);
        setPendingCount(res.pending_count);
      } catch (err) {
        setError(err instanceof Error ? err.message : String(err));
      } finally {
        setLoading(false);
      }
    },
    [filter],
  );

  useEffect(() => {
    if (!open) return;
    void fetchApprovals({ fresh: true });
  }, [open, fetchApprovals]);

  useEffect(() => {
    if (!open) return;
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === 'Escape') {
        onClose();
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [open, onClose]);

  if (!open) return null;

  const handleDecide = async (
    approval: ApprovalRequestItem,
    decision: 'approved' | 'rejected',
  ) => {
    setSubmittingId(approval.approval_id);
    setDecisionError(null);
    try {
      const noteText = (notesById[approval.approval_id] ?? '').trim();
      const shouldOpenPr =
        decision === 'approved' &&
        approval.request_kind === 'frontier_promotion' &&
        Boolean(openPrById[approval.approval_id]);

      const payload: ApprovalDecisionRequest = {
        decision,
        note: noteText,
        execute_action: decision === 'approved',
        open_graduation_pr: shouldOpenPr,
      };

      const result = await reishiApi.decideApproval(approval.approval_id, payload);
      setLastDecision(result);
      setNotesById((prev) => {
        const next = { ...prev };
        delete next[approval.approval_id];
        return next;
      });
      setOpenPrById((prev) => {
        const next = { ...prev };
        delete next[approval.approval_id];
        return next;
      });

      await fetchApprovals({ fresh: true });
      onDecisionComplete?.();
    } catch (err) {
      setDecisionError(err instanceof Error ? err.message : String(err));
    } finally {
      setSubmittingId(null);
    }
  };

  return (
    <div
      role="dialog"
      aria-modal="true"
      aria-label="Approvals Inbox"
      data-testid="approvals-drawer"
      className="fixed inset-0 z-50 flex justify-end bg-black/75 backdrop-blur-sm"
      onClick={(e) => {
        if (e.target === e.currentTarget) {
          onClose();
        }
      }}
    >
      <div className="flex h-full w-full max-w-2xl flex-col border-l border-white/10 bg-[#080a0e] shadow-2xl shadow-black">
        {/* Drawer Header */}
        <div className="flex items-start justify-between gap-4 border-b border-white/[0.08] px-6 py-4">
          <div className="min-w-0">
            <div className="prime-axis-kicker">HUMAN-IN-THE-LOOP · APPROVALS INBOX</div>
            <div className="mt-1 flex flex-wrap items-center gap-2">
              <h2 className="text-base font-medium tracking-tight text-white">
                Approvals Inbox
              </h2>
              <Badge tone={pendingCount > 0 ? 'amber' : 'slate'}>
                <Bell className="h-3 w-3" />
                {pendingCount} pending
              </Badge>
            </div>
            <p className="mt-0.5 text-xs text-slate-400">
              Review integrity-gated promotions, compute approvals, and graduation PR triggers before execution.
            </p>
          </div>
          <button
            type="button"
            onClick={onClose}
            aria-label="Close approvals drawer"
            className="rounded-lg border border-white/10 p-1.5 text-slate-400 transition hover:border-white/20 hover:bg-white/[0.06] hover:text-white"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        {/* Filter Tabs & Controls */}
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-white/[0.06] bg-[#06070a] px-6 py-2.5">
          <div className="flex items-center gap-1" role="tablist" aria-label="Approval status filter">
            <button
              type="button"
              role="tab"
              aria-selected={filter === 'pending'}
              onClick={() => setFilter('pending')}
              className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-medium transition ${
                filter === 'pending'
                  ? 'bg-white/[0.09] text-white ring-1 ring-white/[0.14]'
                  : 'text-slate-400 hover:bg-white/[0.04] hover:text-slate-200'
              }`}
            >
              <span>Pending</span>
              <span className="rounded bg-white/[0.08] px-1.5 py-0.5 font-mono text-[10px] tabular-nums">
                {pendingCount}
              </span>
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={filter === 'all'}
              onClick={() => setFilter('all')}
              className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-medium transition ${
                filter === 'all'
                  ? 'bg-white/[0.09] text-white ring-1 ring-white/[0.14]'
                  : 'text-slate-400 hover:bg-white/[0.04] hover:text-slate-200'
              }`}
            >
              <span>All</span>
            </button>
          </div>

          <button
            type="button"
            onClick={() => void fetchApprovals({ fresh: true })}
            disabled={loading}
            className="telemetry-btn-secondary"
          >
            <RefreshCw className={`h-3.5 w-3.5 ${loading ? 'animate-spin' : ''}`} />
            Refresh
          </button>
        </div>

        {/* Drawer Body */}
        <div className="flex-1 space-y-4 overflow-y-auto px-6 py-5">
          {error && (
            <ErrorBanner
              title="Failed to Load Approvals"
              message={error}
              onRetry={() => void fetchApprovals({ fresh: true })}
            />
          )}

          {decisionError && (
            <ErrorBanner
              title="Approval Decision Failed"
              message={decisionError}
            />
          )}

          {lastDecision && (
            <div
              data-testid="approval-decision-result"
              className={`rounded-xl border px-4 py-3 text-xs ${
                lastDecision.approval.status === 'approved'
                  ? 'border-emerald-500/35 bg-emerald-500/[0.08] text-emerald-100'
                  : 'border-slate-500/35 bg-white/[0.04] text-slate-200'
              }`}
            >
              <div className="flex items-start justify-between gap-2">
                <div className="space-y-1.5">
                  <div className="flex flex-wrap items-center gap-2 font-semibold">
                    {lastDecision.approval.status === 'approved' ? (
                      <CheckCircle2 className="h-4 w-4 shrink-0 text-emerald-300" />
                    ) : (
                      <XCircle className="h-4 w-4 shrink-0 text-rose-300" />
                    )}
                    <span>
                      Approval{' '}
                      <code className="font-mono text-[11px]">
                        {lastDecision.approval.approval_id}
                      </code>{' '}
                      {lastDecision.approval.status}
                    </span>
                    {lastDecision.webhook_delivered && (
                      <Badge tone="cyan">Webhook delivered</Badge>
                    )}
                  </div>

                  {lastDecision.promoted_anchor_id && (
                    <div className="flex flex-wrap items-center gap-1.5 font-mono text-[11px] text-emerald-200">
                      <Sparkles className="h-3.5 w-3.5 shrink-0 text-emerald-300" />
                      <span>
                        Promoted anchor: <strong>{lastDecision.promoted_anchor_id}</strong>
                      </span>
                      {lastDecision.promotion_reason && (
                        <span className="text-emerald-300/80">
                          · {lastDecision.promotion_reason}
                        </span>
                      )}
                    </div>
                  )}

                  {lastDecision.graduation_pr && lastDecision.graduation_pr.opened && (
                    <div className="flex flex-wrap items-center gap-2 font-mono text-[11px]">
                      <GitPullRequest className="h-3.5 w-3.5 shrink-0 text-[#93b4ff]" />
                      <span className="text-slate-200">Graduation PR opened:</span>
                      {lastDecision.graduation_pr.pr_url ? (
                        <a
                          href={lastDecision.graduation_pr.pr_url}
                          target="_blank"
                          rel="noopener noreferrer"
                          className="inline-flex items-center gap-1 text-[#93b4ff] underline decoration-[#93b4ff]/40 hover:text-white"
                        >
                          {lastDecision.graduation_pr.repo
                            ? `${lastDecision.graduation_pr.repo}#${lastDecision.graduation_pr.pr_number ?? ''}`
                            : lastDecision.graduation_pr.pr_url}
                          <ExternalLink className="h-3 w-3 shrink-0" />
                        </a>
                      ) : (
                        <span className="text-[#93b4ff]">
                          #{lastDecision.graduation_pr.pr_number}
                        </span>
                      )}
                    </div>
                  )}

                  {lastDecision.graduation_pr &&
                    !lastDecision.graduation_pr.opened &&
                    lastDecision.graduation_pr.error && (
                      <div className="rounded-lg border border-amber-500/35 bg-amber-950/30 px-2.5 py-1.5 font-mono text-[11px] text-amber-200">
                        Graduation PR not opened: {lastDecision.graduation_pr.error}
                      </div>
                    )}
                </div>

                <button
                  type="button"
                  onClick={() => setLastDecision(null)}
                  aria-label="Dismiss decision banner"
                  className="rounded p-1 text-slate-400 hover:bg-white/[0.06] hover:text-white"
                >
                  <X className="h-3.5 w-3.5" />
                </button>
              </div>
            </div>
          )}

          {loading && approvals.length === 0 ? (
            <div className="py-12 text-center font-mono text-xs text-slate-400">
              Loading approval requests…
            </div>
          ) : approvals.length === 0 ? (
            <EmptyState
              title={
                filter === 'pending'
                  ? 'No Pending Approvals'
                  : 'No Approval Requests Found'
              }
              description={
                filter === 'pending'
                  ? 'All human-in-the-loop gates are clear. Frontier promotions blocked by the integrity linter or high-budget runs will appear here.'
                  : 'No approval requests have been recorded yet for this lab.'
              }
              icon={<Bell className="h-5 w-5" />}
            />
          ) : (
            <div className="space-y-3.5">
              {approvals.map((approval) => {
                const isPending = approval.status === 'pending';
                const isSubmitting = submittingId === approval.approval_id;
                const noteValue = notesById[approval.approval_id] ?? '';
                const openPrChecked = Boolean(openPrById[approval.approval_id]);
                const evidence = approval.evidence_json ?? {};
                const evidenceReason =
                  typeof evidence.reason === 'string' && evidence.reason.trim() !== ''
                    ? evidence.reason.trim()
                    : null;
                const criticalFindings = Array.isArray(evidence.critical_findings)
                  ? evidence.critical_findings.map(formatCriticalFinding)
                  : [];
                const evidenceKeys = Object.keys(evidence);

                return (
                  <div
                    key={approval.approval_id}
                    data-testid={`approval-card-${approval.approval_id}`}
                    className={`rounded-xl border p-4 transition ${
                      approval.integrity_blocked && isPending
                        ? 'border-rose-500/35 bg-[#0c080b]'
                        : 'border-white/[0.085] bg-[#0a0c11]'
                    }`}
                  >
                    {/* Card Metadata Header */}
                    <div className="flex flex-wrap items-start justify-between gap-2">
                      <div className="flex flex-wrap items-center gap-1.5">
                        <Badge tone={requestKindTone(approval.request_kind)}>
                          {approval.request_kind}
                        </Badge>
                        <Badge tone={statusBadgeTone(approval.status)}>
                          {approval.status}
                        </Badge>
                        {approval.experiment_short_code && (
                          <Badge tone="slate">{approval.experiment_short_code}</Badge>
                        )}
                        {approval.run_id && (
                          <span className="rounded-md border border-white/[0.08] bg-black/60 px-2 py-0.5 font-mono text-[10.5px] text-slate-300">
                            {approval.run_id}
                          </span>
                        )}
                        {approval.estimated_gpu_hours !== null && (
                          <Badge tone="blue">
                            {approval.estimated_gpu_hours.toFixed(1)} GPU-h
                          </Badge>
                        )}
                      </div>

                      <div className="flex items-center gap-1 font-mono text-[10px] text-slate-500 tabular-nums">
                        <Clock className="h-3 w-3 shrink-0" />
                        <span>{formatTimestamp(approval.created_at)}</span>
                      </div>
                    </div>

                    {/* Summary */}
                    <p className="mt-2.5 text-xs leading-relaxed text-slate-100">
                      {approval.summary}
                    </p>

                    {/* Integrity Gate Block Callout */}
                    {approval.integrity_blocked && (
                      <div
                        data-testid={`integrity-block-callout-${approval.approval_id}`}
                        className="mt-3 rounded-lg border border-rose-500/40 bg-rose-950/30 p-3 text-xs"
                      >
                        <div className="flex items-center gap-2 font-semibold text-rose-200">
                          <ShieldAlert className="h-4 w-4 shrink-0 text-rose-400" />
                          <span>Integrity Gate Block — Automatic Promotion Paused</span>
                        </div>
                        {evidenceReason && (
                          <p className="mt-1.5 text-[11.5px] leading-relaxed text-rose-100/90">
                            {evidenceReason}
                          </p>
                        )}
                        {criticalFindings.length > 0 && (
                          <ul className="mt-2 space-y-1 border-t border-rose-500/20 pt-2 font-mono text-[11px] text-amber-200">
                            {criticalFindings.map((finding, idx) => (
                              <li key={`${approval.approval_id}-cf-${idx}`} className="flex items-start gap-1.5">
                                <span className="mt-0.5 text-rose-400">•</span>
                                <span className="break-words">{finding}</span>
                              </li>
                            ))}
                          </ul>
                        )}
                        {!evidenceReason && criticalFindings.length === 0 && (
                          <p className="mt-1 text-[11px] text-rose-200/80">
                            Critical integrity findings paused automatic promotion. Inspect evidence below before overriding.
                          </p>
                        )}
                      </div>
                    )}

                    {/* Expandable Raw Evidence JSON */}
                    <details className="group mt-3 rounded-lg border border-white/[0.07] bg-black/45">
                      <summary className="flex cursor-pointer list-none items-center justify-between gap-2 px-3 py-2 font-mono text-[10.5px] text-slate-400 hover:text-slate-200">
                        <span className="inline-flex items-center gap-1.5">
                          <ChevronRight className="h-3.5 w-3.5 transition-transform group-open:rotate-90" />
                          Evidence Details (JSON)
                        </span>
                        <span className="text-[10px] text-slate-500">
                          {evidenceKeys.length} {evidenceKeys.length === 1 ? 'field' : 'fields'}
                        </span>
                      </summary>
                      <pre className="max-h-56 overflow-auto border-t border-white/[0.06] px-3 py-2.5 font-mono text-[10.5px] leading-relaxed text-slate-300">
                        {JSON.stringify(evidence, null, 2)}
                      </pre>
                    </details>

                    {/* Decision Metadata for Decided Requests */}
                    {!isPending && (approval.decided_by || approval.decision_note) && (
                      <div className="mt-3 rounded-lg border border-white/[0.07] bg-white/[0.02] px-3 py-2 text-[11px] text-slate-300">
                        {approval.decided_by && (
                          <span className="font-mono text-slate-400">
                            Decided by <strong className="text-slate-200">{approval.decided_by}</strong>
                          </span>
                        )}
                        {approval.decision_note && (
                          <p className="mt-1 text-slate-300">“{approval.decision_note}”</p>
                        )}
                      </div>
                    )}

                    {/* Pending Human-in-the-Loop Controls */}
                    {isPending && (
                      <div className="mt-3.5 space-y-2.5 border-t border-white/[0.07] pt-3">
                        <input
                          type="text"
                          value={noteValue}
                          onChange={(e) =>
                            setNotesById((prev) => ({
                              ...prev,
                              [approval.approval_id]: e.target.value,
                            }))
                          }
                          aria-label="Decision note"
                          placeholder="Add review note or integrity override rationale…"
                          disabled={isSubmitting}
                          className="telemetry-input w-full text-xs"
                        />

                        {approval.request_kind === 'frontier_promotion' && (
                          <label className="flex cursor-pointer items-center gap-2 text-xs text-slate-300">
                            <input
                              type="checkbox"
                              checked={openPrChecked}
                              disabled={isSubmitting}
                              onChange={(e) =>
                                setOpenPrById((prev) => ({
                                  ...prev,
                                  [approval.approval_id]: e.target.checked,
                                }))
                              }
                              className="accent-[#93b4ff]"
                            />
                            <GitPullRequest className="h-3.5 w-3.5 shrink-0 text-[#93b4ff]" />
                            <span>Also open GitHub Graduation PR</span>
                          </label>
                        )}

                        <div className="flex flex-wrap items-center justify-end gap-2 pt-0.5">
                          <button
                            type="button"
                            disabled={isSubmitting}
                            data-testid={`reject-btn-${approval.approval_id}`}
                            onClick={() => void handleDecide(approval, 'rejected')}
                            className="inline-flex items-center justify-center gap-1.5 rounded-lg border border-rose-500/35 bg-rose-500/10 px-3 py-1.5 text-xs font-medium text-rose-200 transition hover:border-rose-400/55 hover:bg-rose-500/20 disabled:cursor-not-allowed disabled:opacity-45"
                          >
                            <XCircle className="h-3.5 w-3.5" />
                            {isSubmitting ? 'Submitting…' : 'Reject'}
                          </button>

                          <button
                            type="button"
                            disabled={isSubmitting}
                            data-testid={`approve-btn-${approval.approval_id}`}
                            onClick={() => void handleDecide(approval, 'approved')}
                            className="inline-flex items-center justify-center gap-1.5 rounded-lg border border-emerald-400/40 bg-emerald-500/15 px-3.5 py-1.5 text-xs font-semibold text-emerald-200 transition hover:border-emerald-300/60 hover:bg-emerald-500/25 disabled:cursor-not-allowed disabled:opacity-45"
                          >
                            <CheckCircle2 className="h-3.5 w-3.5" />
                            {isSubmitting ? 'Submitting…' : 'Approve'}
                          </button>
                        </div>
                      </div>
                    )}
                  </div>
                );
              })}
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
