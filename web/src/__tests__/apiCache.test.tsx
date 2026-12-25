import { render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { describe, expect, it, vi } from 'vitest';
import { App } from '../App';
import {
  ACTIVE_TAB_STORAGE_KEY,
  DEFAULT_FRESH_TTL_MS,
  SESSION_STORAGE_PREFIX,
  clearMemoryCache,
  peekCachedJson,
  setCachedJson,
} from '../api/cache';
import { reishiApi } from '../api/client';

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { 'Content-Type': 'application/json' },
  });
}

function makeIntegrityReport(trustScore = 94.5) {
  return {
    generated_at: '2026-12-24T18:00:00Z',
    overall_trust_score: trustScore,
    total_experiments_audited: 2,
    total_runs_audited: 3,
    verified_count: 3,
    flagged_count: 0,
    suspect_count: 0,
    critical_count: 0,
    warning_count: 0,
    info_count: 0,
    dismissed_count: 0,
    counts_by_rule: {},
    counts_by_category: {},
    counts_by_layer: { static: 0, dynamic: 0, learned: 0 },
    persisted_alert_ids: [],
    findings: [],
    run_summaries: {},
    experiment_summaries: {},
    operator_reliability: [],
    learned_model: {
      schema_version: 'reishi.integrity_learner.v1',
      updated_at: '2026-12-24T18:00:00Z',
      total_scans_learned: 1,
      verified_runs_fitted: 3,
      bytes_per_token_profile: null,
      flops_ratio_by_axis: {},
      log_m_flop_by_axis: {},
      mfu_by_sku: {},
      gpu_hr_per_e18_flops_by_sku: {},
      rule_calibrations: {},
      dismissed_finding_ids: {},
      feedback_history: [],
      custom_rules: [],
    },
  };
}

describe('Frontend SWR API Cache, Deduplication & Tab Restoration', () => {
  it('returns in-memory cache HIT on repeated GETs with only 1 fetch call', async () => {
    const fetchSpy = vi.spyOn(globalThis, 'fetch').mockImplementation(async (input) => {
      const url = typeof input === 'string' ? input : input instanceof URL ? input.toString() : input.url;
      if (url === '/api/health') {
        return jsonResponse({
          status: 'ok',
          storage_mode: 'local',
          lab_name: 'Cache Lab',
          autonomous_mode: true,
          human_admin_enabled: false,
          table_row_counts: {},
          experiment_count: 4,
          run_count: 9,
          incident_count: 0,
          notebook_count: 1,
          as_of: '2026-12-24T18:00:00Z',
        });
      }
      return jsonResponse({ detail: `Unexpected: ${url}` }, 404);
    });

    const first = await reishiApi.getHealth();
    const second = await reishiApi.getHealth();
    const third = await reishiApi.getHealth();

    expect(first.lab_name).toBe('Cache Lab');
    expect(second).toEqual(first);
    expect(third).toEqual(first);
    expect(fetchSpy).toHaveBeenCalledTimes(1);
  });

  it('deduplicates concurrent in-flight GET calls into a single fetch', async () => {
    let resolveFetch!: (res: Response) => void;
    const fetchSpy = vi.spyOn(globalThis, 'fetch').mockImplementation(
      () =>
        new Promise<Response>((resolve) => {
          resolveFetch = resolve;
        }),
    );

    const p1 = reishiApi.getIntegrityReport();
    const p2 = reishiApi.getIntegrityReport();
    const p3 = reishiApi.getIntegrityReport();

    expect(fetchSpy).toHaveBeenCalledTimes(1);

    resolveFetch(jsonResponse(makeIntegrityReport(98.2)));

    const [r1, r2, r3] = await Promise.all([p1, p2, p3]);
    expect(r1.overall_trust_score).toBe(98.2);
    expect(r2.overall_trust_score).toBe(98.2);
    expect(r3.overall_trust_score).toBe(98.2);
    expect(fetchSpy).toHaveBeenCalledTimes(1);
  });

  it('hydrates from sessionStorage after an in-memory reset (simulating F5 refresh) with zero network waits', async () => {
    const fetchSpy = vi.spyOn(globalThis, 'fetch').mockImplementation(async (input) => {
      const url = typeof input === 'string' ? input : input instanceof URL ? input.toString() : input.url;
      if (url === '/api/views/monorepo') {
        return jsonResponse({
          points: [
            {
              run_id: 'run_f5',
              experiment_short_code: 'EXP-0099',
              ts: '2026-12-24T18:00:00Z',
              is_pareto_frontier: true,
              pretrain_log_ppl: 1.75,
              eval_log_ppl: 1.84,
              eval_bpb: 0.72,
              generalization_gap_log_ppl: 0.09,
            },
          ],
          capability_thresholds: [],
        });
      }
      return jsonResponse({ detail: `Unexpected: ${url}` }, 404);
    });

    const initial = await reishiApi.getMonorepoView();
    expect(initial.points).toHaveLength(1);
    expect(fetchSpy).toHaveBeenCalledTimes(1);
    expect(window.sessionStorage.getItem(`${SESSION_STORAGE_PREFIX}/api/views/monorepo`)).not.toBeNull();

    // Simulate full browser F5 reload by wiping in-memory cache while preserving sessionStorage
    clearMemoryCache();

    // Synchronous peekCache immediately returns hydrated data
    const peeked = reishiApi.peekCache<typeof initial>('/api/views/monorepo');
    expect(peeked?.points[0]?.run_id).toBe('run_f5');

    // Subsequent GET resolves immediately from sessionStorage hydration without firing fetch
    const hydrated = await reishiApi.getMonorepoView();
    expect(hydrated.points[0]?.run_id).toBe('run_f5');
    expect(fetchSpy).toHaveBeenCalledTimes(1);
  });

  it('serves stale data immediately and revalidates in background after freshTtlMs (SWR)', async () => {
    let callCount = 0;
    const baseNow = 1_700_000_000_000;
    const nowSpy = vi.spyOn(Date, 'now').mockReturnValue(baseNow);

    const fetchSpy = vi.spyOn(globalThis, 'fetch').mockImplementation(async () => {
      callCount += 1;
      return jsonResponse({
        status: 'ok',
        storage_mode: 'local',
        lab_name: `Lab v${callCount}`,
        autonomous_mode: true,
        human_admin_enabled: false,
        table_row_counts: {},
        experiment_count: callCount,
        run_count: callCount,
        incident_count: 0,
        notebook_count: 0,
        as_of: '2026-12-24T18:00:00Z',
      });
    });

    const first = await reishiApi.getHealth();
    expect(first.lab_name).toBe('Lab v1');
    expect(fetchSpy).toHaveBeenCalledTimes(1);

    // Advance clock past freshTtlMs (25s) but within staleTtlMs (5min)
    nowSpy.mockReturnValue(baseNow + DEFAULT_FRESH_TTL_MS + 5_000);

    // Returns stale Lab v1 immediately while triggering background fetch for Lab v2
    const staleHit = await reishiApi.getHealth();
    expect(staleHit.lab_name).toBe('Lab v1');

    await waitFor(() => {
      expect(fetchSpy).toHaveBeenCalledTimes(2);
      expect(reishiApi.peekCache<{ lab_name: string }>('/api/health')?.lab_name).toBe('Lab v2');
    });

    // Next read sees fresh Lab v2 with no extra fetch
    const refreshed = await reishiApi.getHealth();
    expect(refreshed.lab_name).toBe('Lab v2');
    expect(fetchSpy).toHaveBeenCalledTimes(2);
  });

  it('automatically invalidates cache on mutations (createIdea, recordIntegrityFeedback) while preserving cache on read-only prior-art POST', async () => {
    let ideaVersion = 1;
    let trustScore = 70.0;

    const fetchSpy = vi.spyOn(globalThis, 'fetch').mockImplementation(async (input, init) => {
      const url = typeof input === 'string' ? input : input instanceof URL ? input.toString() : input.url;
      const method = (init?.method ?? 'GET').toUpperCase();

      if (url === '/api/idea-inbox' && method === 'GET') {
        return jsonResponse({
          items: [
            {
              idea_id: `idea-v${ideaVersion}`,
              title: `Idea v${ideaVersion}`,
              description: 'desc',
              axis: null,
              source: 'human',
              priority: 50,
              status: 'queued',
              created_at: '2026-12-24T18:00:00Z',
            },
          ],
        });
      }
      if (url === '/api/idea-inbox' && method === 'POST') {
        ideaVersion += 1;
        return jsonResponse(
          {
            idea_id: `idea-v${ideaVersion}`,
            title: `Idea v${ideaVersion}`,
            description: 'new',
            axis: null,
            source: 'human',
            priority: 60,
            status: 'queued',
            created_at: '2026-12-24T18:01:00Z',
          },
          201,
        );
      }
      if (url === '/api/experiments/prior-art' && method === 'POST') {
        return jsonResponse({
          classification: 'novel',
          recommended_novelty_status: 'novel',
          suggested_action: 'Proceed.',
          exact_or_near_duplicate: null,
          closest_precedents: [],
        });
      }
      if (url === '/api/integrity/report' && method === 'GET') {
        return jsonResponse(makeIntegrityReport(trustScore));
      }
      if (url === '/api/integrity/feedback' && method === 'POST') {
        trustScore = 92.5;
        return jsonResponse({
          feedback: {
            feedback_id: 'fb-1',
            finding_id: 'f-1',
            rule_id: 'R1',
            entity_type: 'run',
            entity_id: 'run_1',
            verdict: 'confirmed_catch',
            note: '',
            recorded_by: 'human',
            recorded_at: '2026-12-24T18:02:00Z',
          },
          learned_model: makeIntegrityReport(trustScore).learned_model,
        });
      }
      return jsonResponse({ detail: `Unexpected: ${method} ${url}` }, 404);
    });

    // Populate cache for idea-inbox and integrity report
    const ideas1 = await reishiApi.getIdeaInbox();
    const report1 = await reishiApi.getIntegrityReport();
    expect(ideas1.items[0]?.title).toBe('Idea v1');
    expect(report1.overall_trust_score).toBe(70.0);

    // Read-only prior-art POST must NOT invalidate cached GET entries
    await reishiApi.checkPriorArt({ title: 'Check', hypothesis: 'Check' });
    const ideasStillCached = await reishiApi.getIdeaInbox();
    expect(ideasStillCached.items[0]?.title).toBe('Idea v1');
    const getIdeaCallsBeforeCreate = fetchSpy.mock.calls.filter(
      ([u, i]) => u === '/api/idea-inbox' && ((i?.method ?? 'GET').toUpperCase() === 'GET'),
    ).length;
    expect(getIdeaCallsBeforeCreate).toBe(1);

    // createIdea mutation clears cache -> next getIdeaInbox fetches fresh Idea v2
    await reishiApi.createIdea({ title: 'New Idea', description: 'desc' });
    expect(reishiApi.peekCache('/api/idea-inbox')).toBeNull();
    const ideas2 = await reishiApi.getIdeaInbox();
    expect(ideas2.items[0]?.title).toBe('Idea v2');

    // recordIntegrityFeedback mutation clears cache -> next getIntegrityReport fetches fresh 92.5
    await reishiApi.recordIntegrityFeedback({
      finding_id: 'f-1',
      rule_id: 'R1',
      entity_type: 'run',
      entity_id: 'run_1',
      verdict: 'confirmed_catch',
    });
    expect(reishiApi.peekCache('/api/integrity/report')).toBeNull();
    const report2 = await reishiApi.getIntegrityReport();
    expect(report2.overall_trust_score).toBe(92.5);
  });

  it('NEVER caches /api/sealed-audit/results in memory or sessionStorage', async () => {
    let seq = 0;
    const fetchSpy = vi.spyOn(globalThis, 'fetch').mockImplementation(async (input) => {
      const url = typeof input === 'string' ? input : input instanceof URL ? input.toString() : input.url;
      if (url === '/api/sealed-audit/results') {
        seq += 1;
        return jsonResponse({
          items: [
            {
              audit_id: `aud-${seq}`,
              run_id: `run_${seq}`,
              step: seq * 100,
              sealed_suite_id: 'sealed_holdout_v1',
              bpb: 0.91,
            },
          ],
        });
      }
      return jsonResponse({ detail: `Unexpected: ${url}` }, 404);
    });

    const r1 = await reishiApi.getSealedAuditResults('admin-secret');
    const r2 = await reishiApi.getSealedAuditResults('admin-secret');
    const r3 = await reishiApi.getSealedAuditResults();

    expect(r1.items[0]?.audit_id).toBe('aud-1');
    expect(r2.items[0]?.audit_id).toBe('aud-2');
    expect(r3.items[0]?.audit_id).toBe('aud-3');
    expect(fetchSpy).toHaveBeenCalledTimes(3);
    expect(peekCachedJson('/api/sealed-audit/results')).toBeNull();
    expect(
      window.sessionStorage.getItem(`${SESSION_STORAGE_PREFIX}/api/sealed-audit/results`),
    ).toBeNull();

    // Direct setCachedJson guard also refuses /api/sealed-audit paths
    setCachedJson('/api/sealed-audit/results', { items: [] });
    expect(peekCachedJson('/api/sealed-audit/results')).toBeNull();
  });

  it('NEVER caches responses with oauth_flow_state === "pending_consent"', async () => {
    let calls = 0;
    const fetchSpy = vi.spyOn(globalThis, 'fetch').mockImplementation(async (input) => {
      const url = typeof input === 'string' ? input : input instanceof URL ? input.toString() : input.url;
      if (url === '/api/colab/auth/status') {
        calls += 1;
        if (calls === 1) {
          return jsonResponse({
            cli_installed: true,
            cli_path: '/usr/local/bin/colab',
            cli_version: '0.8.4',
            authenticated: false,
            auth_strategy: 'oauth2',
            email: null,
            scopes: [],
            keychain_backed: false,
            usage_summary: null,
            oauth_flow_state: 'pending_consent',
            oauth_auth_url: 'https://accounts.google.com/o/oauth2/v2/auth?x=1',
            detail: 'Waiting for consent.',
          });
        }
        return jsonResponse({
          cli_installed: true,
          cli_path: '/usr/local/bin/colab',
          cli_version: '0.8.4',
          authenticated: true,
          auth_strategy: 'oauth2',
          email: 'alice@gmail.com',
          scopes: [],
          keychain_backed: true,
          usage_summary: '50 CU',
          oauth_flow_state: 'authenticated',
          oauth_auth_url: null,
          detail: 'Authenticated.',
        });
      }
      return jsonResponse({ detail: `Unexpected: ${url}` }, 404);
    });

    const pending = await reishiApi.getColabAuthStatus();
    expect(pending.oauth_flow_state).toBe('pending_consent');
    expect(peekCachedJson('/api/colab/auth/status')).toBeNull();
    expect(
      window.sessionStorage.getItem(`${SESSION_STORAGE_PREFIX}/api/colab/auth/status`),
    ).toBeNull();

    // Next call hits network immediately and sees authenticated completion
    const completed = await reishiApi.getColabAuthStatus();
    expect(completed.authenticated).toBe(true);
    expect(completed.email).toBe('alice@gmail.com');
    expect(fetchSpy).toHaveBeenCalledTimes(2);
  });

  it('reuses cached responses across Frontier -> Archive -> Frontier tab switches, restores saved tab on F5, and forces fresh fetches on Refresh', async () => {
    let healthVersion = 1;
    let frontierVersion = 1;
    const fetchLog: Array<{ url: string; method: string; noCache: string | null }> = [];

    vi.spyOn(globalThis, 'fetch').mockImplementation(async (input, init) => {
      const url = typeof input === 'string' ? input : input instanceof URL ? input.toString() : input.url;
      const method = (init?.method ?? 'GET').toUpperCase();
      const headers = new Headers(init?.headers);
      fetchLog.push({ url, method, noCache: headers.get('X-Reishi-No-Cache') });

      if (url === '/api/telemetry/refresh' && method === 'POST') {
        healthVersion += 1;
        frontierVersion += 1;
        return jsonResponse({ ok: true });
      }
      if (url === '/api/health') {
        return jsonResponse({
          status: 'ok',
          storage_mode: 'remote',
          lab_name: `OSAI Lab v${healthVersion}`,
          autonomous_mode: true,
          human_admin_enabled: false,
          table_row_counts: {},
          experiment_count: healthVersion,
          run_count: 2,
          incident_count: 0,
          notebook_count: 0,
          as_of: '2026-12-24T18:00:00Z',
        });
      }
      if (url.startsWith('/api/integrity/report')) {
        return jsonResponse(makeIntegrityReport(95.0));
      }
      if (url.startsWith('/api/views/frontier')) {
        return jsonResponse({
          eval_suite_id: `suite_v${frontierVersion}`,
          x_axis: 'direct_flops',
          bootstrap_mode: false,
          active_anchor: null,
          internal_series: [
            {
              run_id: `run_v${frontierVersion}`,
              experiment_short_code: `EXP-000${frontierVersion}`,
              experiment_title: `Run v${frontierVersion}`,
              axis: 'optimizer_schedule',
              tier: 'T1_proxy',
              status: 'completed',
              schedule_phase: 'decayed',
              hardware_sku: '8xB200',
              is_pareto_frontier: true,
              m_flop: 1.2,
              m_wallclock: 1.1,
              points: [
                {
                  step: 100,
                  x: 1e18,
                  bpb: 0.9,
                  direct_flops: 1e18,
                  all_in_flops: 1.1e18,
                  wallclock_gpu_hours: 1.0,
                  tokens_seen: 1e9,
                  ts: '2026-12-24T18:00:00Z',
                },
              ],
            },
          ],
          external_models: [],
          waterfall: [],
        });
      }
      if (url.startsWith('/api/experiments')) {
        return jsonResponse({
          items: [
            {
              experiment_id: 'exp-1',
              short_code: 'EXP-0001',
              title: 'Cached Archive Experiment',
              axis: 'optimizer_schedule',
              hypothesis: 'Faster convergence',
              verdict: 'confirmed',
              novelty_status: 'novel',
              best_m_flop: 1.2,
              best_m_wallclock: 1.1,
              diagnosis: 'Verified.',
              created_at: '2026-12-24T18:00:00Z',
            },
          ],
          total: 1,
        });
      }
      if (url.startsWith('/api/idea-inbox')) {
        return jsonResponse({ items: [] });
      }
      if (url.startsWith('/api/recursion/status')) {
        return jsonResponse({
          as_of: '2026-12-24T18:00:00Z',
          active_harness: {
            version_id: 'k1',
            digest: 'abc1234567890',
            scope: 'planning',
            system_prompt_excerpt: '',
            distilled_memory: [],
            guardrails: [],
            has_idea_ranker: true,
          },
          bottleneck: {
            recommended_scope: 'planning',
            binding_signal: 'exploration_and_planning',
            summary: 'ok',
            metrics: {},
            suggested_evidence_refs: [],
          },
          scheduler: {
            running: false,
            interval_sec: 300,
            cycles_completed: 0,
            last_started_at: null,
            last_completed_at: null,
            last_cycle_id: null,
            last_error: null,
            options: {},
          },
          pending_signals: {
            unaudited_completed_runs: 0,
            queued_ideas: 0,
            open_incidents: 0,
            decided_experiments: 1,
            ranker_training_samples: 1,
            cpt_lineage_pairs: 0,
            distilled_memory_bullets: 0,
            harness_versions_count: 1,
            harness_branches_count: 0,
            integrity_feedback_count: 0,
            custom_integrity_rules: 0,
          },
          cpt_lineage_gains: [],
          dynamic_literature_queries: [],
          recent_cycles: [],
        });
      }
      return jsonResponse({ detail: `Unexpected: ${method} ${url}` }, 404);
    });

    const user = userEvent.setup();
    const { unmount } = render(<App />);

    // 1. Initial load on Frontier populates cache
    await waitFor(() => {
      expect(screen.getByText('OSAI Lab v1')).toBeInTheDocument();
      expect(screen.getByText('suite: suite_v1')).toBeInTheDocument();
      expect(screen.getByTestId('top-trust-pill')).toHaveTextContent('Trust 95%');
    });

    const frontierCallsAfterInit = fetchLog.filter((e) =>
      e.url.startsWith('/api/views/frontier'),
    ).length;
    const integrityCallsAfterInit = fetchLog.filter((e) =>
      e.url.startsWith('/api/integrity/report'),
    ).length;
    expect(frontierCallsAfterInit).toBe(1);
    expect(integrityCallsAfterInit).toBe(1);

    // 2. Switch Frontier -> Archive (Archive reuses cached /api/integrity/report!)
    await user.click(screen.getByRole('tab', { name: /Archive & Ideas/i }));
    await waitFor(() => {
      expect(screen.getByText('Cached Archive Experiment')).toBeInTheDocument();
    });
    expect(window.sessionStorage.getItem(ACTIVE_TAB_STORAGE_KEY)).toBe('archive');
    expect(
      fetchLog.filter((e) => e.url.startsWith('/api/integrity/report')).length,
    ).toBe(1);

    // 3. Switch Archive -> Frontier (0 extra fetches for Frontier!)
    await user.click(screen.getByRole('tab', { name: /Frontier/i }));
    await waitFor(() => {
      expect(screen.getByText('suite: suite_v1')).toBeInTheDocument();
    });
    expect(
      fetchLog.filter((e) => e.url.startsWith('/api/views/frontier')).length,
    ).toBe(1);

    // 4. Switch back to Archive and verify 0 extra fetches for Archive too!
    const expCallsBeforeReturn = fetchLog.filter((e) =>
      e.url.startsWith('/api/experiments'),
    ).length;
    await user.click(screen.getByRole('tab', { name: /Archive & Ideas/i }));
    await waitFor(() => {
      expect(screen.getByText('Cached Archive Experiment')).toBeInTheDocument();
    });
    expect(fetchLog.filter((e) => e.url.startsWith('/api/experiments')).length).toBe(
      expCallsBeforeReturn,
    );

    // 5. Simulate F5 reload while on Archive tab: clear memory cache, remount <App />
    unmount();
    clearMemoryCache();
    const totalFetchesBeforeF5 = fetchLog.length;

    render(<App />);
    // Frame 1 immediately restores Archive tab, counts, Trust pill, and Archive rows from sessionStorage!
    expect(screen.getByRole('tab', { name: /Archive & Ideas/i })).toHaveAttribute(
      'aria-selected',
      'true',
    );
    expect(screen.getByText('OSAI Lab v1')).toBeInTheDocument();
    expect(screen.getByTestId('top-trust-pill')).toHaveTextContent('Trust 95%');
    expect(screen.getByText('Cached Archive Experiment')).toBeInTheDocument();
    expect(fetchLog.length).toBe(totalFetchesBeforeF5);

    // 6. Switch to Frontier and click Refresh -> clears cache, POSTs /api/telemetry/refresh, fetches fresh v2 with X-Reishi-No-Cache: 1
    await user.click(screen.getByRole('tab', { name: /Frontier/i }));
    await waitFor(() => {
      expect(screen.getByText('suite: suite_v1')).toBeInTheDocument();
    });

    await user.click(screen.getByRole('button', { name: /Refresh dashboard/i }));

    await waitFor(() => {
      expect(screen.getByText('OSAI Lab v2')).toBeInTheDocument();
      expect(screen.getByText('suite: suite_v2')).toBeInTheDocument();
    });

    const refreshPost = fetchLog.find(
      (e) => e.url === '/api/telemetry/refresh' && e.method === 'POST',
    );
    expect(refreshPost).toBeDefined();

    const freshFrontierGet = fetchLog
      .filter((e) => e.url.startsWith('/api/views/frontier'))
      .at(-1);
    expect(freshFrontierGet?.noCache).toBe('1');
  });

  it('bounds sessionStorage entries to max 40 and skips oversized payloads (> 400k chars)', () => {
    // Store 45 distinct entries -> sessionStorage must cap at <= 40 reishi_cache_v1:* keys
    for (let i = 0; i < 45; i += 1) {
      setCachedJson(`/api/test-item/${i}`, { index: i });
    }
    let cacheKeyCount = 0;
    for (let i = 0; i < window.sessionStorage.length; i += 1) {
      const k = window.sessionStorage.key(i);
      if (k?.startsWith(SESSION_STORAGE_PREFIX)) {
        cacheKeyCount += 1;
      }
    }
    expect(cacheKeyCount).toBeLessThanOrEqual(40);

    // Oversized payload stays in memory but is NOT persisted to sessionStorage
    const oversized = { blob: 'x'.repeat(410_000) };
    setCachedJson('/api/oversized', oversized);
    expect(peekCachedJson<{ blob: string }>('/api/oversized')?.blob.length).toBe(410_000);
    expect(
      window.sessionStorage.getItem(`${SESSION_STORAGE_PREFIX}/api/oversized`),
    ).toBeNull();
  });
});
