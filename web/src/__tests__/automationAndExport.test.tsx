import { render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { describe, expect, it, vi } from 'vitest';
import { App } from '../App';

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { 'Content-Type': 'application/json' },
  });
}

describe('Auto-Ingest & RSI Dataset Export Modals', () => {
  it('opens Auto-Ingest modal, uploads pasted log, refreshes views, and opens Dataset Export modal with real signal summary + download', async () => {
    const createObjectURLSpy = vi.fn(() => 'blob:reishi-export-test');
    const revokeObjectURLSpy = vi.fn();
    Object.defineProperty(URL, 'createObjectURL', {
      value: createObjectURLSpy,
      configurable: true,
      writable: true,
    });
    Object.defineProperty(URL, 'revokeObjectURL', {
      value: revokeObjectURLSpy,
      configurable: true,
      writable: true,
    });
    const anchorClickSpy = vi
      .spyOn(HTMLAnchorElement.prototype, 'click')
      .mockImplementation(() => {});

    let healthCalls = 0;
    const fetchSpy = vi.spyOn(globalThis, 'fetch').mockImplementation(async (input, init) => {
      const url =
        typeof input === 'string' ? input : input instanceof URL ? input.toString() : input.url;
      const method = (init?.method ?? 'GET').toUpperCase();

      if (url.startsWith('/api/health')) {
        healthCalls += 1;
        return jsonResponse({
          status: 'ok',
          storage_mode: 'remote',
          lab_name: 'OSAI Labs',
          autonomous_mode: true,
          human_admin_enabled: true,
          table_row_counts: {},
          experiment_count: 13,
          run_count: 27,
          incident_count: 2,
          notebook_count: 1,
          as_of: '2026-12-23T12:00:00Z',
        });
      }

      if (url.startsWith('/api/views/frontier')) {
        return jsonResponse({
          eval_suite_id: 'uncheatable_v1',
          x_axis: 'direct_flops',
          bootstrap_mode: true,
          active_anchor: null,
          internal_series: [],
          external_models: [],
          waterfall: [],
        });
      }

      if (url === '/api/ingest/status') {
        return jsonResponse({
          enabled: true,
          watch_dirs: ['./runs'],
          include_extensions: ['.log', '.json', '.jsonl', '.yaml', '.toml', '.csv'],
          default_eval_suite_id: 'uncheatable_v1',
          auto_create_incidents: true,
          tracked_files_count: 4,
          state_file: './data/auto_ingest_state.json',
        });
      }

      if (url === '/api/ingest/upload' && method === 'POST') {
        return jsonResponse({
          dry_run: false,
          files_processed: 1,
          files_skipped_unchanged: 0,
          experiments_created: 1,
          experiments_updated: 0,
          runs_created: 1,
          runs_updated: 0,
          step_metrics_written: 2,
          eval_results_written: 2,
          resource_profiles_written: 2,
          loss_anomalies_written: 1,
          error_events_logged: 1,
          incidents_created_or_linked: 1,
          external_models_upserted: 0,
          parquet_files_flushed: 3,
          affected_run_ids: ['run_auto_ui_01'],
          file_results: [],
          warnings: [],
        });
      }

      if (url.startsWith('/api/export/summary')) {
        return jsonResponse({
          export_schema_version: 'reishi.rsi_dataset.v1',
          lab_name: 'OSAI Labs',
          sealed_audit_excluded: true,
          total_records: 412,
          positive_signals: 28,
          negative_signals: 19,
          neutral_signals: 365,
          sft_examples: 58,
          preference_pairs: 14,
          experiments_count: 13,
          runs_count: 27,
          incidents_count: 2,
          error_events_count: 5,
          anomalies_count: 4,
          journal_entries_count: 4,
          skeptic_reviews_count: 3,
          mcp_tool_traces_count: 6,
          mcp_sessions_count: 2,
          integrity_events_count: 11,
          integrity_findings_count: 8,
          integrity_feedback_count: 2,
          raw_telemetry_rows: 354,
          counts_by_record_type: {
            experiment_outcome: 13,
            incident_resolution: 2,
            integrity_finding: 8,
            loss_anomaly_forensics: 4,
          },
          counts_by_polarity: { positive: 28, negative: 19, neutral: 365 },
          generated_at: '2026-12-23T12:00:00Z',
        });
      }

      if (url.startsWith('/api/export/dataset')) {
        return new Response(new Blob(['zip-bytes'], { type: 'application/zip' }), {
          status: 200,
          headers: {
            'Content-Type': 'application/zip',
            'Content-Disposition': 'attachment; filename="reishi_rsi_dataset_test.zip"',
            'X-Reishi-Export-Records': '412',
            'X-Reishi-Export-Pairs': '14',
            'X-Reishi-Export-Sha256': 'abcdef1234567890abcdef1234567890',
            'X-Reishi-Sealed-Audit-Excluded': 'true',
          },
        });
      }

      return jsonResponse({ detail: `Unexpected: ${url}` }, 404);
    });

    const user = userEvent.setup();
    render(<App />);

    await waitFor(() => {
      expect(screen.getByTestId('open-auto-ingest-btn')).toBeInTheDocument();
      expect(screen.getByTestId('open-dataset-export-btn')).toBeInTheDocument();
    });

    // 1. Open Auto-Ingest modal and paste a raw training log
    const healthBefore = healthCalls;
    await user.click(screen.getByTestId('open-auto-ingest-btn'));
    await waitFor(() => {
      expect(screen.getByTestId('auto-ingest-modal')).toBeInTheDocument();
    });

    await user.type(
      screen.getByLabelText(/OR PASTE RAW LOG/i),
      'step=10 loss=2.1 val_bpb=1.02 tokens=100k flops=3e13 lr=3e-4',
    );
    await user.click(screen.getByTestId('auto-ingest-submit-btn'));

    await waitFor(() => {
      expect(screen.getByTestId('auto-ingest-result')).toBeInTheDocument();
      expect(screen.getByText('run_auto_ui_01')).toBeInTheDocument();
      expect(healthCalls).toBeGreaterThan(healthBefore);
    });
    expect(fetchSpy).toHaveBeenCalledWith(
      '/api/ingest/upload',
      expect.objectContaining({ method: 'POST' }),
    );

    await user.click(screen.getByLabelText('Close auto-ingest dialog'));
    expect(screen.queryByTestId('auto-ingest-modal')).not.toBeInTheDocument();

    // 2. Open Dataset Export modal, inspect real live signal counts, and download dataset
    await user.click(screen.getByTestId('open-dataset-export-btn'));
    await waitFor(() => {
      expect(screen.getByTestId('dataset-export-modal')).toBeInTheDocument();
      expect(screen.getByTestId('export-positive-count')).toHaveTextContent('28');
      expect(screen.getByTestId('export-negative-count')).toHaveTextContent('19');
      expect(screen.getByTestId('export-dpo-count')).toHaveTextContent('14');
      expect(screen.getByText(/11 integrity/i)).toBeInTheDocument();
    });

    await user.click(screen.getByTestId('export-download-btn'));
    await waitFor(() => {
      expect(screen.getByTestId('export-download-receipt')).toBeInTheDocument();
      expect(screen.getByText(/reishi_rsi_dataset_test\.zip/i)).toBeInTheDocument();
    });

    expect(createObjectURLSpy).toHaveBeenCalled();
    expect(anchorClickSpy).toHaveBeenCalled();
    expect(revokeObjectURLSpy).toHaveBeenCalled();
  });
});
