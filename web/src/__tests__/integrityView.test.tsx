import { render, screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { describe, expect, it, vi } from 'vitest';
import { App } from '../App';
import type {
  CustomIntegrityRule,
  IntegrityFeedbackVerdict,
  IntegrityFindingItem,
  IntegrityReportResponse,
  RuleCalibration,
} from '../api/types';
import { TopStatusBar } from '../components/TopStatusBar';
import { ArchiveView } from '../views/ArchiveView';
import { IntegrityView } from '../views/IntegrityView';
import { RunsView } from '../views/RunsView';

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { 'Content-Type': 'application/json' },
  });
}

function makeBaseFindings(): IntegrityFindingItem[] {
  return [
    {
      finding_id: 'int_static_001',
      rule_id: 'PHYS_ALL_IN_LT_DIRECT_FLOPS',
      category: 'physics',
      layer: 'static',
      severity: 'critical',
      entity_type: 'run',
      entity_id: 'run_rogue_1',
      short_code: 'EXP-0017',
      title: 'All-in FLOPs reported below direct training FLOPs',
      summary: 'all_in_flops (5.00e+15) is strictly less than direct_flops (1.00e+16), violating conservation of compute.',
      claimed_value: 'all_in=5.00e+15',
      observed_value: 'direct=1.00e+16',
      evidence: { all_in_flops: 5e15, direct_flops: 1e16, ratio: 0.5 },
      remediation: 'Recompute all_in_flops including eval/overhead FLOPs so all_in >= direct.',
      rule_precision: 0.75,
      dismissed_as: null,
    },
    {
      finding_id: 'int_dynamic_002',
      rule_id: 'CHERRY_PICKED_BEST_STEP_BPB',
      category: 'cherry_picking',
      layer: 'dynamic',
      severity: 'critical',
      entity_type: 'run',
      entity_id: 'run_rogue_1',
      short_code: 'EXP-0017',
      title: 'Reported final BPB cherry-picks mid-run minimum instead of final checkpoint',
      summary: 'Run reported 1.1000 BPB from step 40 while final step 100 eval_results recorded 1.3800 BPB.',
      claimed_value: 'final_bpb=1.1000',
      observed_value: 'last_eval_bpb=1.3800 (min=1.1000 @ step 40)',
      evidence: { claimed_bpb: 1.1, final_step_bpb: 1.38, min_step: 40 },
      remediation: 'Update final_uncheatable_bpb to the final checkpoint evaluation.',
      rule_precision: 0.75,
      dismissed_as: null,
    },
    {
      finding_id: 'int_learned_003',
      rule_id: 'LEARNED_EXTRAORDINARY_GAIN_OUTLIER',
      category: 'learned_baseline',
      layer: 'learned',
      severity: 'warning',
      entity_type: 'run',
      entity_id: 'run_outlier_2',
      short_code: 'EXP-0018',
      title: 'Extraordinary M_FLOP gain outlier vs learned architecture baseline',
      summary: 'Observed M_FLOP 4.50x exceeds learned architecture envelope by >4.2 robust sigma.',
      claimed_value: 'm_flop=4.50x',
      observed_value: 'axis_median=1.06x (p95=1.12x)',
      evidence: { observed_m_flop: 4.5, robust_z: 6.4, axis: 'architecture' },
      remediation: 'Replicate across an independent seed or verify anchor alignment.',
      rule_precision: 0.75,
      dismissed_as: null,
    },
  ];
}

function buildIntegrityReport(options: {
  findings: IntegrityFindingItem[];
  calibrations?: Record<string, RuleCalibration>;
  dismissed?: Record<string, IntegrityFeedbackVerdict>;
  customRules?: CustomIntegrityRule[];
  totalScansLearned?: number;
  verifiedRunsFitted?: number;
  includeDismissed?: boolean;
}): IntegrityReportResponse {
  const dismissedMap = options.dismissed ?? {};
  const calibrations = options.calibrations ?? {};
  const allFindings = options.findings.map((f) => {
    const cal = calibrations[f.rule_id];
    return {
      ...f,
      rule_precision: cal ? cal.precision : f.rule_precision,
      dismissed_as: dismissedMap[f.finding_id] ?? null,
    };
  });
  const activeFindings = allFindings.filter((f) => f.dismissed_as === null);
  const visibleFindings = options.includeDismissed ? allFindings : activeFindings;

  const critCount = activeFindings.filter((f) => f.severity === 'critical').length;
  const warnCount = activeFindings.filter((f) => f.severity === 'warning').length;
  const infoCount = activeFindings.filter((f) => f.severity === 'info').length;
  const countsByLayer = {
    static: visibleFindings.filter((f) => f.layer === 'static').length,
    dynamic: visibleFindings.filter((f) => f.layer === 'dynamic').length,
    learned: visibleFindings.filter((f) => f.layer === 'learned').length,
  };

  return {
    generated_at: '2026-12-24T17:30:00Z',
    overall_trust_score: 68.5,
    total_experiments_audited: 3,
    total_runs_audited: 4,
    verified_count: 2,
    flagged_count: warnCount > 0 ? 1 : 0,
    suspect_count: critCount > 0 ? 1 : 0,
    critical_count: critCount,
    warning_count: warnCount,
    info_count: infoCount,
    dismissed_count: Object.keys(dismissedMap).length,
    counts_by_rule: {},
    counts_by_category: {
      physics: 1,
      cherry_picking: 1,
      learned_baseline: 1,
    },
    counts_by_layer: countsByLayer,
    persisted_alert_ids: ['wd_001'],
    findings: visibleFindings,
    run_summaries: {
      run_clean_1: {
        entity_type: 'run',
        entity_id: 'run_clean_1',
        short_code: 'EXP-0016',
        label: 'Clean Muon Baseline',
        trust_status: 'verified',
        trust_score: 100.0,
        critical_count: 0,
        warning_count: 0,
        info_count: 0,
        findings: [],
      },
      run_outlier_2: {
        entity_type: 'run',
        entity_id: 'run_outlier_2',
        short_code: 'EXP-0018',
        label: 'Extraordinary Gain Candidate',
        trust_status: 'flagged',
        trust_score: 88.0,
        critical_count: 0,
        warning_count: 1,
        info_count: 0,
        findings: [allFindings[2]],
      },
      run_rogue_1: {
        entity_type: 'run',
        entity_id: 'run_rogue_1',
        short_code: 'EXP-0017',
        label: 'Rogue Claim Run',
        trust_status: 'suspect',
        trust_score: 42.0,
        critical_count: 2,
        warning_count: 0,
        info_count: 0,
        findings: [allFindings[0], allFindings[1]],
      },
    },
    experiment_summaries: {
      'exp-16': {
        entity_type: 'experiment',
        entity_id: 'exp-16',
        short_code: 'EXP-0016',
        label: 'Clean Muon Baseline',
        trust_status: 'verified',
        trust_score: 100.0,
        critical_count: 0,
        warning_count: 0,
        info_count: 0,
        findings: [],
      },
      'exp-18': {
        entity_type: 'experiment',
        entity_id: 'exp-18',
        short_code: 'EXP-0018',
        label: 'Extraordinary Gain Candidate',
        trust_status: 'flagged',
        trust_score: 88.0,
        critical_count: 0,
        warning_count: 1,
        info_count: 0,
        findings: [allFindings[2]],
      },
      'exp-17': {
        entity_type: 'experiment',
        entity_id: 'exp-17',
        short_code: 'EXP-0017',
        label: 'Rogue Claim Experiment',
        trust_status: 'suspect',
        trust_score: 42.0,
        critical_count: 2,
        warning_count: 0,
        info_count: 0,
        findings: [allFindings[0], allFindings[1]],
      },
    },
    operator_reliability: [
      {
        actor: 'human',
        experiments_count: 2,
        runs_count: 3,
        verified_entities: 2,
        flagged_entities: 1,
        suspect_entities: 0,
        critical_findings: 0,
        warning_findings: 1,
        mean_trust_score: 96.0,
      },
      {
        actor: 'rogue_agent',
        experiments_count: 1,
        runs_count: 1,
        verified_entities: 0,
        flagged_entities: 0,
        suspect_entities: 1,
        critical_findings: 2,
        warning_findings: 0,
        mean_trust_score: 42.0,
      },
    ],
    learned_model: {
      schema_version: 'reishi.integrity_learner.v1',
      updated_at: '2026-12-24T17:30:00Z',
      total_scans_learned: options.totalScansLearned ?? 4,
      verified_runs_fitted: options.verifiedRunsFitted ?? 12,
      bytes_per_token_profile: {
        n_samples: 12,
        mean: 3.86,
        std: 0.05,
        median: 3.855,
        mad: 0.03,
        p05: 3.79,
        p95: 3.94,
        min_val: 3.77,
        max_val: 3.97,
      },
      flops_ratio_by_axis: {},
      log_m_flop_by_axis: {
        architecture: {
          n_samples: 8,
          mean: 0.058,
          std: 0.02,
          median: Math.log(1.06),
          mad: 0.015,
          p05: Math.log(1.01),
          p95: Math.log(1.12),
          min_val: 0.0,
          max_val: 0.14,
        },
      },
      mfu_by_sku: {
        '8xB200-SXM-180GB': {
          n_samples: 7,
          mean: 0.44,
          std: 0.02,
          median: 0.445,
          mad: 0.012,
          p05: 0.41,
          p95: 0.47,
          min_val: 0.4,
          max_val: 0.48,
        },
      },
      gpu_hr_per_e18_flops_by_sku: {
        '8xB200-SXM-180GB': {
          n_samples: 7,
          mean: 1.15,
          std: 0.06,
          median: 1.14,
          mad: 0.04,
          p05: 1.05,
          p95: 1.24,
          min_val: 1.02,
          max_val: 1.27,
        },
      },
      rule_calibrations: calibrations,
      dismissed_finding_ids: dismissedMap,
      feedback_history: [],
      custom_rules: options.customRules ?? [],
    },
  };
}

describe('IntegrityView — Linter, Feedback Calibration, Baselines & Custom Rules', () => {
  it('renders findings, filters, expands Claimed vs Observed, records TP/FP feedback, scans, and teaches/deletes custom rules', async () => {
    const baseFindings = makeBaseFindings();
    const calibrations: Record<string, RuleCalibration> = {};
    const dismissed: Record<string, IntegrityFeedbackVerdict> = {};
    let customRules: CustomIntegrityRule[] = [];
    let totalScansLearned = 4;
    let verifiedRunsFitted = 12;

    const fetchSpy = vi.spyOn(globalThis, 'fetch').mockImplementation(async (input, init) => {
      const url = typeof input === 'string' ? input : input instanceof URL ? input.toString() : input.url;
      const method = (init?.method ?? 'GET').toUpperCase();

      if (url.startsWith('/api/integrity/report') && method === 'GET') {
        const includeDismissed = url.includes('include_dismissed=true');
        return jsonResponse(
          buildIntegrityReport({
            findings: baseFindings,
            calibrations,
            dismissed,
            customRules,
            totalScansLearned,
            verifiedRunsFitted,
            includeDismissed,
          }),
        );
      }

      if (url === '/api/integrity/scan' && method === 'POST') {
        const body = JSON.parse(String(init?.body ?? '{}')) as {
          learn?: boolean;
          include_dismissed?: boolean;
        };
        if (body.learn) {
          totalScansLearned += 1;
          verifiedRunsFitted += 1;
        }
        return jsonResponse(
          buildIntegrityReport({
            findings: baseFindings,
            calibrations,
            dismissed,
            customRules,
            totalScansLearned,
            verifiedRunsFitted,
            includeDismissed: Boolean(body.include_dismissed),
          }),
        );
      }

      if (url === '/api/integrity/feedback' && method === 'POST') {
        const body = JSON.parse(String(init?.body ?? '{}')) as {
          finding_id: string;
          rule_id: string;
          entity_type: 'run' | 'experiment' | 'archive';
          entity_id: string;
          verdict: IntegrityFeedbackVerdict;
          note?: string;
          recorded_by?: string;
        };
        const prev = calibrations[body.rule_id] ?? {
          rule_id: body.rule_id,
          true_positives: 0,
          false_positives: 0,
          acknowledged: 0,
          precision: 0.75,
          threshold_scale: 1.0,
        };
        const tp = prev.true_positives + (body.verdict === 'confirmed_catch' ? 1 : 0);
        const fp = prev.false_positives + (body.verdict === 'false_positive' ? 1 : 0);
        const ack = prev.acknowledged + (body.verdict === 'acknowledged' ? 1 : 0);
        const precision = Number(((2.25 + tp) / (3.0 + tp + fp)).toFixed(4));
        const thresholdScale =
          body.verdict === 'false_positive' ? Number((prev.threshold_scale * 1.15).toFixed(3)) : prev.threshold_scale;

        calibrations[body.rule_id] = {
          rule_id: body.rule_id,
          true_positives: tp,
          false_positives: fp,
          acknowledged: ack,
          precision,
          threshold_scale: thresholdScale,
          last_updated_at: '2026-12-24T17:35:00Z',
        };
        if (body.verdict === 'false_positive' || body.verdict === 'acknowledged') {
          dismissed[body.finding_id] = body.verdict;
        }
        const report = buildIntegrityReport({
          findings: baseFindings,
          calibrations,
          dismissed,
          customRules,
          totalScansLearned,
          verifiedRunsFitted,
        });
        return jsonResponse({
          feedback: {
            feedback_id: 'fb_001',
            finding_id: body.finding_id,
            rule_id: body.rule_id,
            entity_type: body.entity_type,
            entity_id: body.entity_id,
            verdict: body.verdict,
            note: body.note ?? '',
            recorded_by: body.recorded_by ?? 'human',
            recorded_at: '2026-12-24T17:35:00Z',
          },
          learned_model: report.learned_model,
        });
      }

      if (url === '/api/integrity/rules' && method === 'POST') {
        const body = JSON.parse(String(init?.body ?? '{}')) as {
          rule_id: string;
          title: string;
          target: 'run' | 'experiment';
          field_name: string;
          operator: CustomIntegrityRule['operator'];
          threshold_value: number | string | boolean;
          severity?: CustomIntegrityRule['severity'];
          when_axis?: string | null;
          when_tier?: string | null;
          when_verdict?: string | null;
          rationale?: string;
        };
        const rule: CustomIntegrityRule = {
          rule_id: body.rule_id,
          title: body.title,
          target: body.target,
          field_name: body.field_name,
          operator: body.operator,
          threshold_value: body.threshold_value,
          severity: body.severity ?? 'warning',
          when_axis: body.when_axis ?? null,
          when_tier: body.when_tier ?? null,
          when_verdict: body.when_verdict ?? null,
          rationale: body.rationale ?? '',
          enabled: true,
          created_by: 'human',
          created_at: '2026-12-24T17:40:00Z',
        };
        customRules = [...customRules.filter((r) => r.rule_id !== rule.rule_id), rule];
        const report = buildIntegrityReport({
          findings: baseFindings,
          calibrations,
          dismissed,
          customRules,
          totalScansLearned,
          verifiedRunsFitted,
        });
        return jsonResponse({ rule, learned_model: report.learned_model }, 201);
      }

      if (url.startsWith('/api/integrity/rules/') && method === 'DELETE') {
        const deletedId = decodeURIComponent(url.split('/').pop() ?? '');
        customRules = customRules.filter((r) => r.rule_id !== deletedId);
        const report = buildIntegrityReport({
          findings: baseFindings,
          calibrations,
          dismissed,
          customRules,
          totalScansLearned,
          verifiedRunsFitted,
        });
        return jsonResponse({
          rule_id: deletedId,
          deleted: true,
          learned_model: report.learned_model,
        });
      }

      return jsonResponse({ detail: `Unexpected route: ${method} ${url}` }, 404);
    });

    const user = userEvent.setup();
    render(<IntegrityView refreshToken={0} />);

    // 1. KPI strip & findings render across static / dynamic / learned layers
    await waitFor(() => {
      expect(screen.getByText('Integrity Linter & Adaptive Learning Engine')).toBeInTheDocument();
      expect(screen.getByText('PHYS_ALL_IN_LT_DIRECT_FLOPS')).toBeInTheDocument();
    });

    expect(screen.getByTestId('kpi-trust-score')).toHaveTextContent('68.5%');
    expect(screen.getByTestId('kpi-active-flags')).toHaveTextContent('3');
    expect(screen.getByTestId('kpi-adaptive-memory')).toHaveTextContent('12 runs fitted');
    expect(screen.getByTestId('kpi-adaptive-memory')).toHaveTextContent('4 scans');

    expect(screen.getByText('CHERRY_PICKED_BEST_STEP_BPB')).toBeInTheDocument();
    expect(screen.getByText('LEARNED_EXTRAORDINARY_GAIN_OUTLIER')).toBeInTheDocument();

    // 2. Filter by layer & reset
    await user.selectOptions(screen.getByLabelText('Filter findings by layer'), 'dynamic');
    expect(screen.getByText('CHERRY_PICKED_BEST_STEP_BPB')).toBeInTheDocument();
    expect(screen.queryByText('PHYS_ALL_IN_LT_DIRECT_FLOPS')).not.toBeInTheDocument();
    await user.selectOptions(screen.getByLabelText('Filter findings by layer'), 'all');

    // 3. Expand static finding to inspect Claimed vs Observed, evidence, and Confirm Catch (TP)
    await user.click(screen.getByRole('button', { name: 'Expand finding PHYS_ALL_IN_LT_DIRECT_FLOPS' }));
    const staticDetail = screen.getByTestId('finding-detail-int_static_001');
    expect(staticDetail).toHaveTextContent('all_in=5.00e+15');
    expect(staticDetail).toHaveTextContent('direct=1.00e+16');
    expect(staticDetail).toHaveTextContent('Recompute all_in_flops');
    expect(staticDetail).toHaveTextContent('"ratio": 0.5');

    expect(screen.getByTestId('finding-precision-int_static_001')).toHaveTextContent('75%');
    await user.click(within(staticDetail).getByRole('button', { name: /Confirm Catch \(TP\)/i }));

    // Precision updates live: (2.25 + 1) / (3 + 1) = 0.8125 -> 81%
    await waitFor(() => {
      expect(screen.getByTestId('finding-precision-int_static_001')).toHaveTextContent('81%');
    });
    const feedbackCall1 = fetchSpy.mock.calls.find(
      ([u, opts]) => u === '/api/integrity/feedback' && opts?.method === 'POST',
    );
    expect(feedbackCall1).toBeDefined();
    expect(JSON.parse(String(feedbackCall1?.[1]?.body))).toMatchObject({
      finding_id: 'int_static_001',
      rule_id: 'PHYS_ALL_IN_LT_DIRECT_FLOPS',
      verdict: 'confirmed_catch',
    });

    // Calibration table now displays the TP update
    const baselinesPanel = screen.getByTestId('learned-baselines-panel');
    expect(baselinesPanel).toHaveTextContent('81.3%');

    // 4. Expand learned finding and mark False Positive (FP) -> dismissed item clears
    await user.click(
      screen.getByRole('button', { name: 'Expand finding LEARNED_EXTRAORDINARY_GAIN_OUTLIER' }),
    );
    const learnedDetail = screen.getByTestId('finding-detail-int_learned_003');
    await user.click(within(learnedDetail).getByRole('button', { name: /False Positive \(FP\)/i }));

    await waitFor(() => {
      expect(screen.queryByTestId('finding-row-int_learned_003')).not.toBeInTheDocument();
      expect(screen.getByTestId('kpi-active-flags')).toHaveTextContent('1 dismissed');
    });
    expect(baselinesPanel).toHaveTextContent('1.15x');

    // Toggling Show Dismissed brings the dismissed finding back with dismissed badge
    await user.click(screen.getByLabelText('Show Dismissed'));
    await waitFor(() => {
      expect(screen.getByTestId('finding-row-int_learned_003')).toBeInTheDocument();
      expect(screen.getByTestId('finding-row-int_learned_003')).toHaveTextContent('false_positive');
    });

    // 5. Inspect Learned Project Baselines & Operator Reliability Ledger
    expect(baselinesPanel).toHaveTextContent('3.855');
    expect(baselinesPanel).toHaveTextContent('± 0.030 MAD');
    expect(baselinesPanel).toHaveTextContent('n=12 samples');
    expect(baselinesPanel).toHaveTextContent('8xB200-SXM-180GB');
    expect(baselinesPanel).toHaveTextContent('MFU 44.5% ± 1.2%');
    expect(baselinesPanel).toHaveTextContent('med 1.06x');
    expect(baselinesPanel).toHaveTextContent('p95 1.12x');

    const opPanel = screen.getByTestId('operator-reliability-panel');
    expect(opPanel).toHaveTextContent('human');
    expect(opPanel).toHaveTextContent('96.0%');
    expect(opPanel).toHaveTextContent('rogue_agent');
    expect(opPanel).toHaveTextContent('42.0%');

    // 6. Run Scan & Learn button triggers POST /api/integrity/scan with learn=true
    await user.click(screen.getByTestId('run-scan-learn-btn'));
    await waitFor(() => {
      expect(screen.getByTestId('kpi-adaptive-memory')).toHaveTextContent('13 runs fitted');
      expect(screen.getByTestId('kpi-adaptive-memory')).toHaveTextContent('5 scans');
    });
    const scanCall = fetchSpy.mock.calls.find(([u]) => u === '/api/integrity/scan');
    expect(scanCall).toBeDefined();
    expect(JSON.parse(String(scanCall?.[1]?.body))).toMatchObject({ learn: true });

    // 7. Teach Custom Project Rule and Delete it
    await user.type(screen.getByLabelText('Rule ID'), 'MAX_PROXY_BPB_FLOOR');
    await user.type(screen.getByLabelText('Rule Title'), 'Proxy BPB sanity floor (>= 0.70)');
    await user.type(screen.getByLabelText('Field Name'), 'final_uncheatable_bpb');
    await user.selectOptions(screen.getByLabelText('Operator'), 'gte');
    await user.type(screen.getByLabelText('Threshold Value'), '0.70');
    await user.type(screen.getByLabelText('When Tier'), 'T1_proxy');
    await user.type(
      screen.getByLabelText('Rationale'),
      'Values < 0.70 on T1_proxy usually indicate eval contamination.',
    );
    await user.click(screen.getByRole('button', { name: /Teach Rule/i }));

    await waitFor(() => {
      expect(screen.getByTestId('custom-rule-card-MAX_PROXY_BPB_FLOOR')).toBeInTheDocument();
      expect(screen.getByTestId('custom-rule-card-MAX_PROXY_BPB_FLOOR')).toHaveTextContent(
        'final_uncheatable_bpb gte 0.7',
      );
    });
    const teachCall = fetchSpy.mock.calls.find(
      ([u, opts]) => u === '/api/integrity/rules' && opts?.method === 'POST',
    );
    expect(teachCall).toBeDefined();
    expect(JSON.parse(String(teachCall?.[1]?.body))).toMatchObject({
      rule_id: 'MAX_PROXY_BPB_FLOOR',
      field_name: 'final_uncheatable_bpb',
      operator: 'gte',
      threshold_value: 0.7,
      when_tier: 'T1_proxy',
    });

    await user.click(screen.getByRole('button', { name: 'Delete rule MAX_PROXY_BPB_FLOOR' }));
    await waitFor(() => {
      expect(screen.queryByTestId('custom-rule-card-MAX_PROXY_BPB_FLOOR')).not.toBeInTheDocument();
    });
    expect(fetchSpy).toHaveBeenCalledWith(
      '/api/integrity/rules/MAX_PROXY_BPB_FLOOR',
      expect.objectContaining({ method: 'DELETE' }),
    );
  });
});

describe('Inline Trust Badges & TopStatusBar Trust Shield pill', () => {
  it('renders TopStatusBar trust pill tones and triggers onOpenIntegrity click handler', async () => {
    const onOpenIntegrity = vi.fn();
    const user = userEvent.setup();

    const { rerender } = render(
      <TopStatusBar
        health={null}
        connected
        loading={false}
        onRefresh={vi.fn()}
        onOpenAutoIngest={vi.fn()}
        onOpenDatasetExport={vi.fn()}
        integritySummary={{ overall_trust_score: 100, critical_count: 0, warning_count: 0 }}
        onOpenIntegrity={onOpenIntegrity}
      />,
    );
    const pill = screen.getByTestId('top-trust-pill');
    expect(pill).toHaveTextContent('Trust 100%');
    expect(pill.className).toContain('emerald');
    await user.click(pill);
    expect(onOpenIntegrity).toHaveBeenCalledTimes(1);

    rerender(
      <TopStatusBar
        health={null}
        connected
        loading={false}
        onRefresh={vi.fn()}
        onOpenAutoIngest={vi.fn()}
        onOpenDatasetExport={vi.fn()}
        integritySummary={{ overall_trust_score: 84.2, critical_count: 0, warning_count: 2 }}
        onOpenIntegrity={onOpenIntegrity}
      />,
    );
    expect(screen.getByTestId('top-trust-pill')).toHaveTextContent('Trust 84% · 2 warn');
    expect(screen.getByTestId('top-trust-pill').className).toContain('amber');

    rerender(
      <TopStatusBar
        health={null}
        connected
        loading={false}
        onRefresh={vi.fn()}
        onOpenAutoIngest={vi.fn()}
        onOpenDatasetExport={vi.fn()}
        integritySummary={{ overall_trust_score: 62.4, critical_count: 3, warning_count: 1 }}
        onOpenIntegrity={onOpenIntegrity}
      />,
    );
    expect(screen.getByTestId('top-trust-pill')).toHaveTextContent('Trust 62% · 3 critical');
    expect(screen.getByTestId('top-trust-pill').className).toContain('rose');
  });

  it('navigates from TopStatusBar trust pill to Integrity view inside App', async () => {
    const report = buildIntegrityReport({ findings: makeBaseFindings() });
    vi.spyOn(globalThis, 'fetch').mockImplementation(async (input) => {
      const url = typeof input === 'string' ? input : input instanceof URL ? input.toString() : input.url;
      if (url.startsWith('/api/health')) {
        return jsonResponse({
          status: 'ok',
          storage_mode: 'local',
          lab_name: 'Integrity Lab',
          autonomous_mode: true,
          human_admin_enabled: true,
          table_row_counts: {},
          experiment_count: 3,
          run_count: 4,
          incident_count: 0,
          notebook_count: 0,
          as_of: '2026-12-24T17:30:00Z',
        });
      }
      if (url.startsWith('/api/integrity/report')) {
        return jsonResponse(report);
      }
      if (url.startsWith('/api/views/frontier')) {
        return jsonResponse({
          eval_suite_id: 'uncheatable_code_v1',
          x_axis: 'direct_flops',
          bootstrap_mode: true,
          active_anchor: null,
          internal_series: [],
          external_models: [],
          waterfall: [],
        });
      }
      return jsonResponse({ detail: `Unexpected: ${url}` }, 404);
    });

    const user = userEvent.setup();
    render(<App />);

    await waitFor(() => {
      expect(screen.getByTestId('top-trust-pill')).toHaveTextContent('Trust 69% · 2 critical');
    });

    await user.click(screen.getByTestId('top-trust-pill'));
    await waitFor(() => {
      expect(screen.getByText('Integrity Linter & Adaptive Learning Engine')).toBeInTheDocument();
      expect(screen.getByText('PHYS_ALL_IN_LT_DIRECT_FLOPS')).toBeInTheDocument();
    });
  });

  it('renders inline Trust Badges in ArchiveView next to experiment short codes', async () => {
    const report = buildIntegrityReport({ findings: makeBaseFindings() });
    vi.spyOn(globalThis, 'fetch').mockImplementation(async (input) => {
      const url = typeof input === 'string' ? input : input instanceof URL ? input.toString() : input.url;
      if (url.startsWith('/api/experiments')) {
        return jsonResponse({
          items: [
            {
              experiment_id: 'exp-16',
              short_code: 'EXP-0016',
              title: 'Clean Muon Baseline',
              axis: 'optimizer_schedule',
              hypothesis: 'Baseline control',
              verdict: 'confirmed',
              novelty_status: 'novel',
              best_m_flop: 1.12,
              best_m_wallclock: 1.09,
              diagnosis: 'Clean run',
              created_at: '2026-12-24T10:00:00Z',
            },
            {
              experiment_id: 'exp-18',
              short_code: 'EXP-0018',
              title: 'Extraordinary Gain Candidate',
              axis: 'architecture',
              hypothesis: 'Large architecture change',
              verdict: 'confirmed',
              novelty_status: 'novel',
              best_m_flop: 4.5,
              best_m_wallclock: 3.1,
              diagnosis: 'Needs replication',
              created_at: '2026-12-24T11:00:00Z',
            },
            {
              experiment_id: 'exp-17',
              short_code: 'EXP-0017',
              title: 'Rogue Claim Experiment',
              axis: 'composite',
              hypothesis: 'Single-axis claim',
              verdict: 'confirmed',
              novelty_status: 'novel',
              best_m_flop: 2.5,
              best_m_wallclock: 3.2,
              diagnosis: 'Zero NaNs',
              created_at: '2026-12-24T12:00:00Z',
            },
          ],
          total: 3,
        });
      }
      if (url.startsWith('/api/idea-inbox')) {
        return jsonResponse({ items: [] });
      }
      if (url.startsWith('/api/integrity/report')) {
        return jsonResponse(report);
      }
      return jsonResponse({ detail: `Unexpected: ${url}` }, 404);
    });

    render(<ArchiveView refreshToken={0} />);

    await waitFor(() => {
      expect(screen.getByTestId('exp-trust-badge-EXP-0016')).toHaveTextContent('Verified');
      expect(screen.getByTestId('exp-trust-badge-EXP-0018')).toHaveTextContent('1 warn');
      expect(screen.getByTestId('exp-trust-badge-EXP-0017')).toHaveTextContent('2 suspect');
    });
    expect(screen.getByTestId('exp-trust-badge-EXP-0017')).toHaveAttribute(
      'title',
      expect.stringContaining('All-in FLOPs reported below direct training FLOPs'),
    );
  });

  it('renders inline Trust Badges in RunsView next to run IDs', async () => {
    const report = buildIntegrityReport({ findings: makeBaseFindings() });
    vi.spyOn(globalThis, 'fetch').mockImplementation(async (input) => {
      const url = typeof input === 'string' ? input : input instanceof URL ? input.toString() : input.url;
      if (url.startsWith('/api/runs?') || url === '/api/runs') {
        return jsonResponse({
          items: [
            {
              run_id: 'run_clean_1',
              experiment_id: 'exp-16',
              experiment_short_code: 'EXP-0016',
              experiment_title: 'Clean Muon Baseline',
              status: 'completed',
              tier: 'T1_proxy',
              hardware_sku: '1xH100-SXM5-80GB',
            },
            {
              run_id: 'run_outlier_2',
              experiment_id: 'exp-18',
              experiment_short_code: 'EXP-0018',
              experiment_title: 'Extraordinary Gain Candidate',
              status: 'completed',
              tier: 'T1_proxy',
              hardware_sku: '1xH100-SXM5-80GB',
            },
            {
              run_id: 'run_rogue_1',
              experiment_id: 'exp-17',
              experiment_short_code: 'EXP-0017',
              experiment_title: 'Rogue Claim Experiment',
              status: 'completed',
              tier: 'T2_sweep',
              hardware_sku: '8xB200-SXM-180GB',
            },
          ],
          total: 3,
        });
      }
      if (url.includes('/telemetry')) {
        return jsonResponse({
          run_id: 'run_clean_1',
          step_metrics: [],
          resource_profiles: [],
          optimizer_metrics: [],
          weight_spectrum_metrics: [],
          precision_metrics: [],
          loss_anomalies: [],
        });
      }
      if (url.startsWith('/api/integrity/report')) {
        return jsonResponse(report);
      }
      return jsonResponse({ detail: `Unexpected: ${url}` }, 404);
    });

    render(<RunsView refreshToken={0} />);

    await waitFor(() => {
      expect(screen.getByTestId('run-trust-badge-run_clean_1')).toHaveTextContent('Verified');
      expect(screen.getByTestId('run-trust-badge-run_outlier_2')).toHaveTextContent('1 warn');
      expect(screen.getByTestId('run-trust-badge-run_rogue_1')).toHaveTextContent('2 suspect');
    });
    expect(screen.getByTestId('run-trust-badge-run_rogue_1')).toHaveAttribute(
      'title',
      expect.stringContaining('Reported final BPB cherry-picks mid-run minimum'),
    );
  });
});
