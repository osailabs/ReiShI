import { useCallback, useEffect, useState } from 'react';
import {
  AlertTriangle,
  CheckCircle2,
  FileCode2,
  GitBranch,
  GitMerge,
  Lock,
  Play,
  RotateCcw,
  ShieldAlert,
  ShieldCheck,
  Sparkles,
} from 'lucide-react';
import { reishiApi } from '../api/client';
import type {
  GateDirection,
  HarnessBranchItem,
  HarnessScope,
  HarnessStateResponse,
  LookaheadBudgetResponse,
  ProtocolVerificationResponse,
} from '../api/types';
import { EmptyState } from '../components/EmptyState';
import { ErrorBanner } from '../components/ErrorBanner';
import { RecursionControlPanel } from '../components/RecursionControlPanel';
import { Badge } from '../components/StatusBadges';

interface HarnessViewProps {
  refreshToken: number;
}

const SCOPES: HarnessScope[] = ['planning', 'integrity', 'modeling', 'literature', 'all'];

function decisionTone(
  decision: HarnessBranchItem['decision'],
): 'emerald' | 'rose' | 'amber' | 'violet' | 'cyan' {
  if (decision === 'accepted') return 'emerald';
  if (decision === 'rejected') return 'rose';
  if (decision === 'grafted') return 'violet';
  if (decision === 'rolled_back') return 'amber';
  return 'cyan';
}

function parseNumberList(raw: string): number[] {
  return raw
    .split(/[,\s]+/)
    .map((tok) => tok.trim())
    .filter(Boolean)
    .map(Number)
    .filter((v) => Number.isFinite(v));
}

export function HarnessView({ refreshToken }: HarnessViewProps) {
  const [state, setState] = useState<HarnessStateResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);

  // Scoped editor state
  const [selectedFile, setSelectedFile] = useState<string>('');
  const [editorContent, setEditorContent] = useState<string>('');
  const [scope, setScope] = useState<HarnessScope>('planning');
  const [mechanism, setMechanism] = useState('');
  const [changeSummary, setChangeSummary] = useState('');
  const [expectedGate, setExpectedGate] = useState('ranking_concordance');
  const [expectedDir, setExpectedDir] = useState<GateDirection>('raise');
  const [expectedSize, setExpectedSize] = useState('+0.05');
  const [expectedWhy, setExpectedWhy] = useState('');
  const [proposing, setProposing] = useState(false);

  // Branch inspection / actions
  const [expandedBranchId, setExpandedBranchId] = useState<string | null>(null);
  const [graftSelection, setGraftSelection] = useState<string[]>([]);
  const [replayIncScores, setReplayIncScores] = useState('0.60, 0.62, 0.59, 0.61');
  const [replayCandScores, setReplayCandScores] = useState('0.68, 0.71, 0.67, 0.70');
  const [replayGateName, setReplayGateName] = useState('ranking_concordance');
  const [busyAction, setBusyAction] = useState<string | null>(null);

  // Protocol freeze & lookahead budget
  const [campaignId, setCampaignId] = useState('default-campaign');
  const [protocolNotes, setProtocolNotes] = useState('');
  const [verifyResult, setVerifyResult] = useState<ProtocolVerificationResponse | null>(null);
  const [candGpuHrs, setCandGpuHrs] = useState('2.0');
  const [confirmRuns, setConfirmRuns] = useState('2');
  const [apiUsd, setApiUsd] = useState('5.0');
  const [lookaheadResult, setLookaheadResult] = useState<LookaheadBudgetResponse | null>(null);

  const loadState = useCallback(async (fresh = false) => {
    setLoading(true);
    setError(null);
    try {
      const res = await reishiApi.getHarnessState({ branchLimit: 40, fresh });
      setState(res);
      const fileKeys = Object.keys(res.active_version.files).sort();
      setSelectedFile((prev) => {
        const chosen = prev && prev in res.active_version.files ? prev : (fileKeys[0] ?? '');
        if (chosen) {
          setEditorContent(res.active_version.files[chosen] ?? '');
        }
        return chosen;
      });
      setScope((prev) => (prev === 'planning' ? res.bottleneck.recommended_scope : prev));
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void loadState(refreshToken > 0);
  }, [loadState, refreshToken]);

  const handleSelectFile = (path: string) => {
    setSelectedFile(path);
    setEditorContent(state?.active_version.files[path] ?? '');
  };

  const handlePropose = async () => {
    if (!selectedFile) return;
    setProposing(true);
    setError(null);
    setNotice(null);
    try {
      const res = await reishiApi.proposeHarnessEdit({
        scope,
        file_updates: { [selectedFile]: editorContent },
        mechanism:
          mechanism.trim() ||
          `Targeted ${scope} refinement backed by ${state?.bottleneck.binding_signal ?? 'bootstrap'}.`,
        change: changeSummary.trim() || `Update ${selectedFile} inside Zone-B scope ${scope}.`,
        components: [selectedFile],
        expected: {
          [expectedGate.trim() || 'primary']: {
            direction: expectedDir,
            size: expectedSize.trim() || '+0.05',
            why:
              expectedWhy.trim() ||
              `Address ${state?.bottleneck.binding_signal ?? 'observed research bottleneck'}.`,
          },
        },
        created_by: 'human',
      });
      setNotice(
        res.accepted_for_replay
          ? `Branch ${res.branch.branch_id} staged and passed Static Guard + Shuffled-Target Audit.`
          : `Branch ${res.branch.branch_id} blocked: ${res.reason}`,
      );
      setExpandedBranchId(res.branch.branch_id);
      await loadState(true);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setProposing(false);
    }
  };

  const handleReplay = async (branchId: string, useCustomScores: boolean) => {
    setBusyAction(`replay:${branchId}`);
    setError(null);
    setNotice(null);
    try {
      const inc = parseNumberList(replayIncScores);
      const cand = parseNumberList(replayCandScores);
      const res = await reishiApi.replayHarnessBranch(
        branchId,
        useCustomScores && inc.length > 0 && cand.length > 0
          ? {
              observations: [
                {
                  gate: replayGateName.trim() || 'primary',
                  incumbent_scores: inc,
                  candidate_scores: cand,
                  higher_is_better: true,
                  reliable_pass_threshold: 0.5,
                },
              ],
              primary_gate: replayGateName.trim() || 'primary',
            }
          : {},
      );
      setNotice(
        `Replay ${branchId}: ${res.verdict.passed ? 'PASSED' : 'REJECTED'} — ${res.verdict.reason}`,
      );
      setExpandedBranchId(branchId);
      await loadState(true);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusyAction(null);
    }
  };

  const handlePromote = async (branchId: string) => {
    setBusyAction(`promote:${branchId}`);
    setError(null);
    setNotice(null);
    try {
      const res = await reishiApi.promoteHarnessBranch(branchId, 'human', false);
      setNotice(`Promoted ${branchId} → active version ${String(res.version.version_id ?? '')}.`);
      await loadState(true);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusyAction(null);
    }
  };

  const handleRollback = async (versionId: string) => {
    setBusyAction(`rollback:${versionId}`);
    setError(null);
    setNotice(null);
    try {
      await reishiApi.rollbackHarness(versionId, 'Manual operator rollback from dashboard', 'human');
      setNotice(`Rolled back active Zone-B harness to ${versionId}.`);
      await loadState(true);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusyAction(null);
    }
  };

  const handleGraft = async () => {
    if (graftSelection.length !== 2) return;
    setBusyAction('graft');
    setError(null);
    setNotice(null);
    try {
      const res = await reishiApi.graftHarnessBranches(graftSelection[0], graftSelection[1]);
      setNotice(res.reason);
      if (res.branch) {
        setExpandedBranchId(res.branch.branch_id);
      }
      setGraftSelection([]);
      await loadState(true);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusyAction(null);
    }
  };

  const handleFreezeProtocol = async () => {
    setBusyAction('freeze');
    setError(null);
    setNotice(null);
    try {
      const rec = await reishiApi.freezeCampaignProtocol(campaignId.trim(), protocolNotes.trim());
      setNotice(`Frozen protocol.json for '${rec.campaign_id}' (${rec.protocol_digest.slice(0, 12)}).`);
      setVerifyResult(null);
      await loadState(true);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusyAction(null);
    }
  };

  const handleVerifyProtocol = async (cid: string) => {
    setBusyAction(`verify:${cid}`);
    setError(null);
    try {
      const res = await reishiApi.verifyCampaignProtocol(cid, false);
      setVerifyResult(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusyAction(null);
    }
  };

  const handleLookaheadCheck = async () => {
    setBusyAction('lookahead');
    setError(null);
    try {
      const res = await reishiApi.checkLookaheadBudget({
        candidate_gpu_hours: Math.max(0, Number(candGpuHrs) || 0),
        confirmation_runs: Math.max(0, Math.floor(Number(confirmRuns) || 0)),
        estimated_api_cost_usd: Math.max(0, Number(apiUsd) || 0),
      });
      setLookaheadResult(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusyAction(null);
    }
  };

  const toggleGraftPick = (branchId: string) => {
    setGraftSelection((prev) => {
      if (prev.includes(branchId)) return prev.filter((id) => id !== branchId);
      return prev.length >= 2 ? [prev[1], branchId] : [...prev, branchId];
    });
  };

  if (loading && !state) {
    return (
      <div className="rounded-xl border border-white/[0.08] bg-[#11131b] p-8 text-center font-mono text-xs text-slate-400">
        Loading Zone-B self-improving harness state…
      </div>
    );
  }

  if (error && !state) {
    return <ErrorBanner title="Zone-B Harness Error" message={error} onRetry={() => loadState(true)} />;
  }

  if (!state) {
    return (
      <EmptyState
        icon={<GitBranch className="h-6 w-6" />}
        title="No Zone-B harness initialized"
        description="Initialize the Zone-B harness to begin versioned recursive self-improvement."
      />
    );
  }

  const fileList = Object.keys(state.active_version.files).sort();

  return (
    <div className="space-y-6" data-testid="harness-view">
      {error && <ErrorBanner title="Harness Action Error" message={error} onRetry={() => loadState(true)} />}

      {notice && (
        <div className="flex items-center justify-between gap-3 rounded-xl border border-emerald-500/30 bg-emerald-500/[0.07] px-4 py-3 text-xs text-emerald-200">
          <div className="flex items-center gap-2">
            <CheckCircle2 className="h-4 w-4 shrink-0 text-emerald-400" />
            <span>{notice}</span>
          </div>
          <button
            type="button"
            onClick={() => setNotice(null)}
            className="font-mono text-[11px] text-emerald-300/80 hover:text-white"
          >
            Dismiss
          </button>
        </div>
      )}

      {/* Closed-Loop Recursion & Feedback Engine Control Center */}
      <RecursionControlPanel
        refreshToken={refreshToken}
        onCycleComplete={() => {
          void loadState(true);
        }}
      />

      {/* Top KPI Strip */}
      <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
        <div className="telemetry-kpi-card p-4">
          <div className="prime-axis-kicker">ACTIVE ZONE-B HARNESS</div>
          <div className="mt-1.5 flex items-baseline gap-2">
            <span
              data-testid="harness-active-version"
              className="font-mono text-2xl font-semibold text-white"
            >
              {state.active_version.version_id}
            </span>
            <Badge tone="emerald">active</Badge>
          </div>
          <div className="mt-1 font-mono text-[11px] text-slate-400">
            sha256:{state.active_version.digest.slice(0, 12)} · {fileList.length} files
          </div>
        </div>

        <div className="telemetry-kpi-card p-4">
          <div className="prime-axis-kicker">BINDING BOTTLENECK SCOPE</div>
          <div className="mt-1.5 flex items-center gap-2">
            <span className="font-mono text-lg font-semibold text-[#93b4ff]">
              {state.bottleneck.recommended_scope}
            </span>
            <Badge tone="cyan">{state.bottleneck.binding_signal}</Badge>
          </div>
          <p className="mt-1 line-clamp-2 text-[11px] text-slate-400">{state.bottleneck.summary}</p>
        </div>

        <div className="telemetry-kpi-card p-4">
          <div className="prime-axis-kicker">CHANGE.JSON CREDIT ACCURACY</div>
          <div className="mt-1.5 font-mono text-2xl font-semibold text-white tabular-nums">
            {state.credit_calibration_accuracy !== null
              ? `${(state.credit_calibration_accuracy * 100).toFixed(0)}%`
              : '—'}
          </div>
          <div className="mt-1 font-mono text-[11px] text-slate-400">
            {state.credit_outcomes_scored} predicted gate move(s) scored
          </div>
        </div>

        <div className="telemetry-kpi-card p-4">
          <div className="prime-axis-kicker">BRANCH LEDGER</div>
          <div className="mt-1.5 flex flex-wrap items-center gap-1.5 font-mono text-xs">
            <Badge tone="emerald">{state.branch_counts.accepted ?? 0} accepted</Badge>
            <Badge tone="rose">{state.branch_counts.rejected ?? 0} rejected</Badge>
            <Badge tone="cyan">{state.branch_counts.pending ?? 0} pending</Badge>
            <Badge tone="violet">{state.branch_counts.grafted ?? 0} grafted</Badge>
          </div>
          <div className="mt-1.5 font-mono text-[11px] text-slate-400">
            {state.versions.length} snapshot(s) · {state.protocols.length} frozen protocol(s)
          </div>
        </div>
      </div>

      {/* Main Split: Scoped Zone-B Editor + Version Rollback & Protocol Freeze */}
      <div className="grid gap-5 lg:grid-cols-3">
        {/* Scoped Editor & CHANGE.json Propose Form */}
        <div className="space-y-4 rounded-xl border border-white/[0.08] bg-[#11131b] p-5 lg:col-span-2">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <div className="prime-axis-kicker">SCOPED ZONE-B EDITOR + MANDATORY CHANGE.JSON</div>
              <h2 className="mt-0.5 text-sm font-semibold text-white">
                Propose Self-Improvement Edit (Static Guard + Shuffled-Target Audit)
              </h2>
            </div>
            <div className="flex items-center gap-2">
              <span className="font-mono text-[11px] text-slate-400">Scope:</span>
              <select
                aria-label="Harness editor scope"
                value={scope}
                onChange={(e) => setScope(e.target.value as HarnessScope)}
                className="rounded-lg border border-white/10 bg-black/60 px-2.5 py-1 font-mono text-xs text-white"
              >
                {SCOPES.map((sc) => (
                  <option key={sc} value={sc}>
                    {sc}
                  </option>
                ))}
              </select>
            </div>
          </div>

          <div className="flex flex-wrap gap-1.5">
            {fileList.map((path) => (
              <button
                key={path}
                type="button"
                onClick={() => handleSelectFile(path)}
                className={`inline-flex items-center gap-1.5 rounded-lg border px-2.5 py-1 font-mono text-[11px] transition ${
                  selectedFile === path
                    ? 'border-[#93b4ff]/60 bg-[#93b4ff]/15 text-white'
                    : 'border-white/[0.08] bg-black/40 text-slate-400 hover:border-white/20 hover:text-slate-200'
                }`}
              >
                <FileCode2 className="h-3 w-3" />
                {path}
              </button>
            ))}
          </div>

          <textarea
            aria-label="Zone-B harness file editor"
            value={editorContent}
            onChange={(e) => setEditorContent(e.target.value)}
            rows={10}
            className="w-full rounded-xl border border-white/10 bg-black/70 p-3 font-mono text-xs leading-relaxed text-slate-100 focus:border-[#93b4ff]/60 focus:outline-none"
          />

          <div className="grid gap-3 sm:grid-cols-2">
            <div>
              <label className="mb-1 block font-mono text-[10px] uppercase text-slate-400">
                CHANGE.json Mechanism (cite run/exp/finding or bootstrap)
              </label>
              <input
                type="text"
                value={mechanism}
                onChange={(e) => setMechanism(e.target.value)}
                placeholder="e.g. EXP-0014 showed high false-positive rate in ranking..."
                className="w-full rounded-lg border border-white/10 bg-black/60 px-3 py-1.5 text-xs text-white placeholder:text-slate-500"
              />
            </div>
            <div>
              <label className="mb-1 block font-mono text-[10px] uppercase text-slate-400">
                Change Description
              </label>
              <input
                type="text"
                value={changeSummary}
                onChange={(e) => setChangeSummary(e.target.value)}
                placeholder="Concise summary of the Zone-B lever edited"
                className="w-full rounded-lg border border-white/10 bg-black/60 px-3 py-1.5 text-xs text-white placeholder:text-slate-500"
              />
            </div>
          </div>

          <div className="grid gap-3 sm:grid-cols-4">
            <div>
              <label className="mb-1 block font-mono text-[10px] uppercase text-slate-400">
                Expected Gate
              </label>
              <input
                type="text"
                value={expectedGate}
                onChange={(e) => setExpectedGate(e.target.value)}
                className="w-full rounded-lg border border-white/10 bg-black/60 px-2.5 py-1.5 font-mono text-xs text-white"
              />
            </div>
            <div>
              <label className="mb-1 block font-mono text-[10px] uppercase text-slate-400">
                Direction
              </label>
              <select
                value={expectedDir}
                onChange={(e) => setExpectedDir(e.target.value as GateDirection)}
                className="w-full rounded-lg border border-white/10 bg-black/60 px-2.5 py-1.5 font-mono text-xs text-white"
              >
                <option value="raise">raise</option>
                <option value="keep">keep</option>
                <option value="lower">lower</option>
              </select>
            </div>
            <div>
              <label className="mb-1 block font-mono text-[10px] uppercase text-slate-400">
                Expected Size
              </label>
              <input
                type="text"
                value={expectedSize}
                onChange={(e) => setExpectedSize(e.target.value)}
                className="w-full rounded-lg border border-white/10 bg-black/60 px-2.5 py-1.5 font-mono text-xs text-white"
              />
            </div>
            <div>
              <label className="mb-1 block font-mono text-[10px] uppercase text-slate-400">
                Why
              </label>
              <input
                type="text"
                value={expectedWhy}
                onChange={(e) => setExpectedWhy(e.target.value)}
                placeholder="Causal hypothesis"
                className="w-full rounded-lg border border-white/10 bg-black/60 px-2.5 py-1.5 text-xs text-white placeholder:text-slate-500"
              />
            </div>
          </div>

          <div className="flex flex-wrap items-center justify-between gap-2 pt-1">
            <span className="font-mono text-[11px] text-slate-400">
              Out-of-scope paths auto-revert · Zone C &amp; sealed_audit hard-blocked
            </span>
            <button
              type="button"
              disabled={proposing || !selectedFile}
              onClick={handlePropose}
              className="inline-flex items-center gap-1.5 rounded-lg bg-[#93b4ff] px-3.5 py-2 text-xs font-semibold text-black transition hover:bg-[#adc6ff] disabled:opacity-50"
            >
              <Sparkles className="h-3.5 w-3.5" />
              {proposing ? 'Auditing & Staging…' : 'Stage & Run Safety Gates'}
            </button>
          </div>
        </div>

        {/* Right Rail: Snapshots / Rollback + Protocol Freeze + Lookahead Budget */}
        <div className="space-y-4">
          {/* Version History & 1-Click Rollback */}
          <div className="rounded-xl border border-white/[0.08] bg-[#11131b] p-4">
            <div className="prime-axis-kicker">VERSION HISTORY &amp; ROLLBACK</div>
            <div className="mt-3 space-y-2">
              {state.versions.map((ver) => (
                <div
                  key={ver.version_id}
                  className="flex items-center justify-between gap-2 rounded-lg border border-white/[0.06] bg-black/40 px-3 py-2 text-xs"
                >
                  <div>
                    <div className="flex items-center gap-2 font-mono">
                      <strong className="text-white">{ver.version_id}</strong>
                      <Badge tone={ver.status === 'active' ? 'emerald' : 'slate'}>
                        {ver.status}
                      </Badge>
                    </div>
                    <div className="mt-0.5 font-mono text-[10px] text-slate-400">
                      {ver.digest.slice(0, 10)} · {ver.scope}
                    </div>
                  </div>
                  {ver.status !== 'active' && (
                    <button
                      type="button"
                      disabled={busyAction === `rollback:${ver.version_id}`}
                      onClick={() => handleRollback(ver.version_id)}
                      className="inline-flex items-center gap-1 rounded-md border border-amber-500/30 bg-amber-500/10 px-2 py-1 font-mono text-[11px] text-amber-200 hover:bg-amber-500/20"
                    >
                      <RotateCcw className="h-3 w-3" />
                      Rollback
                    </button>
                  )}
                </div>
              ))}
            </div>
          </div>

          {/* Campaign protocol.json Freeze */}
          <div className="rounded-xl border border-white/[0.08] bg-[#11131b] p-4">
            <div className="flex items-center gap-1.5 prime-axis-kicker">
              <Lock className="h-3 w-3" />
              CAMPAIGN PROTOCOL.JSON FREEZE
            </div>
            <div className="mt-3 space-y-2">
              <input
                type="text"
                value={campaignId}
                onChange={(e) => setCampaignId(e.target.value)}
                placeholder="Campaign ID"
                className="w-full rounded-lg border border-white/10 bg-black/60 px-2.5 py-1.5 font-mono text-xs text-white"
              />
              <input
                type="text"
                value={protocolNotes}
                onChange={(e) => setProtocolNotes(e.target.value)}
                placeholder="Optional study notes"
                className="w-full rounded-lg border border-white/10 bg-black/60 px-2.5 py-1.5 text-xs text-white placeholder:text-slate-500"
              />
              <div className="flex gap-2">
                <button
                  type="button"
                  disabled={busyAction === 'freeze' || !campaignId.trim()}
                  onClick={handleFreezeProtocol}
                  className="flex-1 rounded-lg border border-[#93b4ff]/40 bg-[#93b4ff]/15 px-3 py-1.5 font-mono text-xs text-[#c7d8ff] hover:bg-[#93b4ff]/25"
                >
                  Freeze Digest
                </button>
                <button
                  type="button"
                  disabled={!campaignId.trim()}
                  onClick={() => handleVerifyProtocol(campaignId.trim())}
                  className="flex-1 rounded-lg border border-white/15 bg-white/[0.05] px-3 py-1.5 font-mono text-xs text-slate-200 hover:bg-white/[0.1]"
                >
                  Verify Drift
                </button>
              </div>
              {verifyResult && (
                <div
                  className={`rounded-lg border px-2.5 py-2 text-[11px] ${
                    verifyResult.matched
                      ? 'border-emerald-500/30 bg-emerald-500/10 text-emerald-200'
                      : 'border-rose-500/30 bg-rose-500/10 text-rose-200'
                  }`}
                >
                  {verifyResult.detail}
                </div>
              )}
              {state.protocols.length > 0 && (
                <div className="space-y-1 pt-1">
                  {state.protocols.slice(0, 4).map((p) => (
                    <div
                      key={p.campaign_id}
                      className="flex items-center justify-between font-mono text-[10px] text-slate-400"
                    >
                      <span className="truncate text-slate-200">{p.campaign_id}</span>
                      <span>
                        {p.harness_version_id} · {p.protocol_digest.slice(0, 8)}
                      </span>
                    </div>
                  ))}
                </div>
              )}
            </div>
          </div>

          {/* Lookahead Worst-Case Budget Gate */}
          <div className="rounded-xl border border-white/[0.08] bg-[#11131b] p-4">
            <div className="prime-axis-kicker">LOOKAHEAD AFFORDABILITY GATE</div>
            <div className="mt-2.5 grid grid-cols-3 gap-2">
              <div>
                <label className="block font-mono text-[10px] text-slate-400">Cand GPU-h</label>
                <input
                  type="number"
                  step="0.5"
                  value={candGpuHrs}
                  onChange={(e) => setCandGpuHrs(e.target.value)}
                  className="mt-0.5 w-full rounded border border-white/10 bg-black/60 px-2 py-1 font-mono text-xs text-white"
                />
              </div>
              <div>
                <label className="block font-mono text-[10px] text-slate-400">Conf Runs</label>
                <input
                  type="number"
                  value={confirmRuns}
                  onChange={(e) => setConfirmRuns(e.target.value)}
                  className="mt-0.5 w-full rounded border border-white/10 bg-black/60 px-2 py-1 font-mono text-xs text-white"
                />
              </div>
              <div>
                <label className="block font-mono text-[10px] text-slate-400">API USD</label>
                <input
                  type="number"
                  step="1"
                  value={apiUsd}
                  onChange={(e) => setApiUsd(e.target.value)}
                  className="mt-0.5 w-full rounded border border-white/10 bg-black/60 px-2 py-1 font-mono text-xs text-white"
                />
              </div>
            </div>
            <button
              type="button"
              onClick={handleLookaheadCheck}
              className="mt-2.5 w-full rounded-lg border border-white/15 bg-white/[0.05] px-3 py-1.5 font-mono text-xs text-slate-200 hover:bg-white/[0.1]"
            >
              Check Worst-Case Affordability
            </button>
            {lookaheadResult && (
              <div
                className={`mt-2 rounded-lg border px-2.5 py-2 text-[11px] ${
                  lookaheadResult.affordable
                    ? 'border-emerald-500/30 bg-emerald-500/10 text-emerald-200'
                    : 'border-rose-500/30 bg-rose-500/10 text-rose-200'
                }`}
              >
                <div className="font-mono font-semibold">
                  {lookaheadResult.affordable ? 'AFFORDABLE' : 'BLOCKED'} · worst-case{' '}
                  {lookaheadResult.worst_case_gpu_hours.toFixed(1)} GPU-h / $
                  {lookaheadResult.worst_case_api_cost_usd.toFixed(2)}
                </div>
                {lookaheadResult.reasons.map((r, i) => (
                  <div key={i} className="mt-0.5">
                    {r}
                  </div>
                ))}
              </div>
            )}
          </div>
        </div>
      </div>

      {/* Candidate Branches, Paired > 1 SE Replay & Graft Composer */}
      <div className="space-y-4 rounded-xl border border-white/[0.08] bg-[#11131b] p-5">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <div className="prime-axis-kicker">BRANCH ARCHIVE, PAIRED &gt; 1 SE REPLAY &amp; GRAFT COMPOSER</div>
            <h2 className="mt-0.5 text-sm font-semibold text-white">
              Candidate Harness Branches ({state.branches.length})
            </h2>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            {graftSelection.length === 2 && (
              <button
                type="button"
                disabled={busyAction === 'graft'}
                onClick={handleGraft}
                className="inline-flex items-center gap-1.5 rounded-lg bg-violet-400 px-3 py-1.5 text-xs font-semibold text-black hover:bg-violet-300"
              >
                <GitMerge className="h-3.5 w-3.5" />
                Graft {graftSelection[0].slice(0, 8)} + {graftSelection[1].slice(0, 8)}
              </button>
            )}
          </div>
        </div>

        {/* Paired Replay Input Strip */}
        <div className="grid gap-2.5 rounded-lg border border-white/[0.06] bg-black/40 p-3 sm:grid-cols-3">
          <div>
            <label className="block font-mono text-[10px] uppercase text-slate-400">
              Replay Gate Name
            </label>
            <input
              type="text"
              value={replayGateName}
              onChange={(e) => setReplayGateName(e.target.value)}
              className="mt-1 w-full rounded border border-white/10 bg-black/70 px-2.5 py-1 font-mono text-xs text-white"
            />
          </div>
          <div>
            <label className="block font-mono text-[10px] uppercase text-slate-400">
              Incumbent Paired Scores (comma-sep)
            </label>
            <input
              type="text"
              value={replayIncScores}
              onChange={(e) => setReplayIncScores(e.target.value)}
              className="mt-1 w-full rounded border border-white/10 bg-black/70 px-2.5 py-1 font-mono text-xs text-white"
            />
          </div>
          <div>
            <label className="block font-mono text-[10px] uppercase text-slate-400">
              Candidate Paired Scores (comma-sep)
            </label>
            <input
              type="text"
              value={replayCandScores}
              onChange={(e) => setReplayCandScores(e.target.value)}
              className="mt-1 w-full rounded border border-white/10 bg-black/70 px-2.5 py-1 font-mono text-xs text-white"
            />
          </div>
        </div>

        {state.branches.length === 0 ? (
          <EmptyState
            icon={<GitBranch className="h-5 w-5" />}
            title="No candidate branches yet"
            description="Edit any Zone-B file above (or call `propose_harness_edit` over MCP) to stage, guard, and replay your first candidate."
          />
        ) : (
          <div className="space-y-3">
            {state.branches.map((branch) => {
              const expanded = expandedBranchId === branch.branch_id;
              const pickedForGraft = graftSelection.includes(branch.branch_id);
              const guardPassed = branch.guard_report?.passed ?? false;
              const replayPassed = branch.replay_report?.passed ?? false;
              const canPromote =
                guardPassed &&
                replayPassed &&
                !branch.is_duplicate_digest &&
                branch.decision !== 'accepted' &&
                (branch.shuffled_audit === null || branch.shuffled_audit.passed);

              return (
                <div
                  key={branch.branch_id}
                  data-testid={`harness-branch-${branch.branch_id}`}
                  className="rounded-xl border border-white/[0.08] bg-black/45 p-4"
                >
                  <div className="flex flex-wrap items-start justify-between gap-3">
                    <div className="min-w-0 flex-1 space-y-1">
                      <div className="flex flex-wrap items-center gap-2 font-mono text-xs">
                        <strong className="text-white">{branch.branch_id}</strong>
                        <Badge tone={decisionTone(branch.decision)}>{branch.decision}</Badge>
                        <Badge tone="slate">{branch.scope}</Badge>
                        <span className="text-[11px] text-slate-400">
                          {branch.parent_version_id} → {branch.candidate_digest.slice(0, 10)}
                        </span>
                        {branch.promoted_version_id && (
                          <Badge tone="emerald">→ {branch.promoted_version_id}</Badge>
                        )}
                        {branch.is_duplicate_digest && <Badge tone="rose">duplicate digest</Badge>}
                        {branch.guard_report && (
                          <Badge tone={guardPassed ? 'emerald' : 'rose'}>
                            {guardPassed ? 'guard ok' : 'guard failed'}
                          </Badge>
                        )}
                        {branch.shuffled_audit && (
                          <Badge tone={branch.shuffled_audit.passed ? 'emerald' : 'rose'}>
                            {branch.shuffled_audit.passed ? 'shuffled audit ok' : 'leakage caught'}
                          </Badge>
                        )}
                        {branch.replay_report && (
                          <Badge tone={replayPassed ? 'emerald' : 'rose'}>
                            z={branch.replay_report.primary_z.toFixed(2)}{' '}
                            {branch.replay_report.clears_one_se ? '>1 SE' : '<1 SE'}
                          </Badge>
                        )}
                      </div>
                      <p className="text-xs text-slate-200">{branch.change_manifest.change}</p>
                      <p className="text-[11px] text-slate-400">{branch.decision_reason}</p>
                    </div>

                    <div className="flex flex-wrap items-center gap-1.5">
                      <button
                        type="button"
                        onClick={() => toggleGraftPick(branch.branch_id)}
                        className={`rounded-md border px-2 py-1 font-mono text-[11px] ${
                          pickedForGraft
                            ? 'border-violet-400 bg-violet-500/20 text-violet-200'
                            : 'border-white/10 bg-white/[0.04] text-slate-300 hover:bg-white/[0.08]'
                        }`}
                      >
                        {pickedForGraft ? 'Picked for Graft' : 'Select Graft'}
                      </button>
                      {!branch.is_duplicate_digest && guardPassed && branch.decision !== 'accepted' && (
                        <button
                          type="button"
                          disabled={busyAction === `replay:${branch.branch_id}`}
                          onClick={() => handleReplay(branch.branch_id, true)}
                          className="inline-flex items-center gap-1 rounded-md border border-cyan-500/40 bg-cyan-500/15 px-2.5 py-1 font-mono text-[11px] text-cyan-200 hover:bg-cyan-500/25"
                        >
                          <Play className="h-3 w-3" />
                          Paired Replay
                        </button>
                      )}
                      {canPromote && (
                        <button
                          type="button"
                          disabled={busyAction === `promote:${branch.branch_id}`}
                          onClick={() => handlePromote(branch.branch_id)}
                          className="inline-flex items-center gap-1 rounded-md bg-emerald-400 px-2.5 py-1 font-mono text-[11px] font-semibold text-black hover:bg-emerald-300"
                        >
                          <ShieldCheck className="h-3 w-3" />
                          Promote
                        </button>
                      )}
                      <button
                        type="button"
                        onClick={() => setExpandedBranchId(expanded ? null : branch.branch_id)}
                        className="rounded-md border border-white/10 bg-white/[0.04] px-2.5 py-1 font-mono text-[11px] text-slate-300 hover:bg-white/[0.08]"
                      >
                        {expanded ? 'Hide Diff' : 'Inspect Diff'}
                      </button>
                    </div>
                  </div>

                  {expanded && (
                    <div className="mt-4 space-y-3 border-t border-white/[0.08] pt-3">
                      <div className="text-[11px] text-slate-300">
                        <strong className="font-mono text-slate-400">Mechanism:</strong>{' '}
                        {branch.change_manifest.mechanism}
                      </div>

                      {branch.reverted_out_of_scope_files.length > 0 && (
                        <div className="flex items-center gap-2 rounded-lg border border-amber-500/30 bg-amber-500/10 px-3 py-2 text-[11px] text-amber-200">
                          <AlertTriangle className="h-3.5 w-3.5 shrink-0" />
                          Auto-reverted out-of-scope file(s):{' '}
                          {branch.reverted_out_of_scope_files.join(', ')}
                        </div>
                      )}

                      {branch.guard_report && !branch.guard_report.passed && (
                        <div className="rounded-lg border border-rose-500/30 bg-rose-500/10 p-3">
                          <div className="flex items-center gap-1.5 font-mono text-[11px] font-semibold text-rose-200">
                            <ShieldAlert className="h-3.5 w-3.5" />
                            GUARD.md (1-Shot Retry Feedback)
                          </div>
                          <pre className="mt-1.5 whitespace-pre-wrap font-mono text-[11px] text-rose-100/90">
                            {branch.guard_report.guard_markdown}
                          </pre>
                        </div>
                      )}

                      {branch.credit_assignment.length > 0 && (
                        <div className="overflow-x-auto rounded-lg border border-white/[0.08]">
                          <table className="w-full text-left font-mono text-[11px]">
                            <thead className="bg-white/[0.04] text-slate-400">
                              <tr>
                                <th className="px-3 py-1.5">Gate</th>
                                <th className="px-3 py-1.5">Expected</th>
                                <th className="px-3 py-1.5">Observed Δ</th>
                                <th className="px-3 py-1.5">SE</th>
                                <th className="px-3 py-1.5">Credit</th>
                              </tr>
                            </thead>
                            <tbody className="divide-y divide-white/[0.06] text-slate-200">
                              {branch.credit_assignment.map((c) => (
                                <tr key={c.gate}>
                                  <td className="px-3 py-1.5">{c.gate}</td>
                                  <td className="px-3 py-1.5">
                                    {c.expected_direction} ({c.expected_size})
                                  </td>
                                  <td className="px-3 py-1.5">
                                    {c.observed_delta !== null ? c.observed_delta.toFixed(4) : '—'}
                                  </td>
                                  <td className="px-3 py-1.5">
                                    {c.pooled_se !== null ? c.pooled_se.toFixed(4) : '—'}
                                  </td>
                                  <td className="px-3 py-1.5">
                                    {c.matched === null ? (
                                      <Badge tone="slate">n/a</Badge>
                                    ) : (
                                      <Badge tone={c.matched ? 'emerald' : 'rose'}>
                                        {c.matched ? 'matched' : 'missed'}
                                      </Badge>
                                    )}
                                  </td>
                                </tr>
                              ))}
                            </tbody>
                          </table>
                        </div>
                      )}

                      {branch.unified_diff && (
                        <pre className="max-h-64 overflow-auto rounded-lg border border-white/[0.08] bg-black/80 p-3 font-mono text-[11px] leading-relaxed text-slate-200">
                          {branch.unified_diff}
                        </pre>
                      )}
                    </div>
                  )}
                </div>
              );
            })}
          </div>
        )}
      </div>
    </div>
  );
}
