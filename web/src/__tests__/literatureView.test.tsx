import { render, screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { describe, expect, it, vi } from 'vitest';
import { LiteratureView } from '../views/LiteratureView';

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { 'Content-Type': 'application/json' },
  });
}

describe('LiteratureView — arXiv compute-multiplier search, ar5iv sections & cross-paper synthesis', () => {
  it('searches arXiv, selects 2 papers, synthesizes a cross-paper combo, and queues it to Idea Inbox', async () => {
    const papers: Array<Record<string, unknown>> = [];
    const recs: Array<Record<string, unknown>> = [];

    const fetchSpy = vi.spyOn(globalThis, 'fetch').mockImplementation(async (input, init) => {
      const url =
        typeof input === 'string'
          ? input
          : input instanceof URL
            ? input.toString()
            : input.url;
      const method = (init?.method ?? 'GET').toUpperCase();

      if (url === '/api/literature/presets' && method === 'GET') {
        return jsonResponse({
          presets: [
            {
              preset_id: 'compute_multipliers',
              label: 'Compute Multipliers (FLOPs & Sample Efficiency)',
              description: 'Methods that reduce total pretraining FLOPs.',
              categories: ['cs.LG', 'cs.CL'],
            },
          ],
        });
      }
      if (url.startsWith('/api/literature/papers') && method === 'GET') {
        return jsonResponse({ count: papers.length, papers });
      }
      if (url.startsWith('/api/literature/recommendations') && method === 'GET') {
        return jsonResponse({
          count: recs.length,
          recommendations: recs,
          kind_filter: null,
          status_filter: null,
        });
      }
      if (url === '/api/literature/search' && method === 'POST') {
        papers.splice(
          0,
          papers.length,
          {
            paper_id: 'arxiv:2502.11111',
            arxiv_id: '2502.11111',
            source_kind: 'arxiv',
            external_url: 'https://arxiv.org/abs/2502.11111',
            pdf_url: 'https://arxiv.org/pdf/2502.11111.pdf',
            ar5iv_url: 'https://ar5iv.labs.arxiv.org/html/2502.11111',
            title: 'Muon-Scale: 2.3x Compute Multiplier',
            abstract: 'Orthogonalized momentum achieves 2.3x fewer FLOPs.',
            authors: ['Alice Researcher'],
            categories: ['cs.LG'],
            published_at: '2025-02-18',
            axis_tags: ['optimizer_schedule'],
            mechanism_tags: ['muon'],
            compute_multiplier_signals: [],
            compute_multiplier_score: 0.88,
            quantitative_claims: ['2.3x fewer FLOPs'],
            hf_upvotes: 142,
            extracted_sections: [],
            distilled_hypotheses: [],
            search_queries: ['muon'],
            ingested_at: '2026-12-24T16:00:00Z',
            updated_at: '2026-12-24T16:00:00Z',
          },
          {
            paper_id: 'arxiv:2502.22222',
            arxiv_id: '2502.22222',
            source_kind: 'arxiv',
            external_url: 'https://arxiv.org/abs/2502.22222',
            pdf_url: 'https://arxiv.org/pdf/2502.22222.pdf',
            ar5iv_url: 'https://ar5iv.labs.arxiv.org/html/2502.22222',
            title: 'Gated DeltaNet-FP8',
            abstract: 'Linear attention with MXFP8 delivers 1.9x throughput speedup.',
            authors: ['Carol Kernel'],
            categories: ['cs.LG'],
            published_at: '2025-02-19',
            axis_tags: ['attention', 'precision_stability'],
            mechanism_tags: ['deltanet', 'fp8'],
            compute_multiplier_signals: [],
            compute_multiplier_score: 0.81,
            quantitative_claims: ['1.9x throughput speedup'],
            hf_upvotes: null,
            extracted_sections: [],
            distilled_hypotheses: [],
            search_queries: ['muon'],
            ingested_at: '2026-12-24T16:00:00Z',
            updated_at: '2026-12-24T16:00:00Z',
          },
        );
        return jsonResponse({
          arxiv_query: 'all:muon',
          focus: 'compute_multipliers',
          source: 'arxiv',
          fetched_count: 2,
          stored_new_count: 2,
          updated_count: 0,
          papers,
        });
      }
      if (url === '/api/literature/synthesize' && method === 'POST') {
        const combo = {
          recommendation_id: 'prec_combo_1',
          kind: 'cross_paper_combo',
          source_paper_ids: ['arxiv:2502.11111', 'arxiv:2502.22222'],
          source_paper_titles: ['Muon-Scale: 2.3x Compute Multiplier', 'Gated DeltaNet-FP8'],
          source_experiment_ids: [],
          title: 'Cross-Paper Mix: Muon-Scale + Gated DeltaNet-FP8',
          hypothesis: 'Combine orthogonalized momentum with FP8 linear attention.',
          target_axis: 'optimizer_schedule',
          diff_categories: ['optimizer_schedule', 'attention', 'muon', 'fp8'],
          multiplier_mechanism: 'slope',
          synergy_rationale: 'Orthogonal sequence-mixer FLOP reduction compounded with faster optimizer steps.',
          interaction_risks: ['Keep preconditioner state in FP32 when training in FP8.'],
          expected_multiplier_hint: 'Combined paper claims: 2.3x fewer FLOPs; 1.9x throughput speedup',
          compute_multiplier_score: 0.92,
          headroom_alignment_score: 0.85,
          novelty_score: 1.0,
          overall_score: 0.91,
          prior_art_classification: 'genuinely_novel',
          closest_experiment_short_code: null,
          linked_idea_id: null,
          linked_experiment_id: null,
          status: 'proposed',
          created_by: 'web_synthesizer',
          created_at: '2026-12-24T16:05:00Z',
          updated_at: '2026-12-24T16:05:00Z',
        };
        recs.splice(0, recs.length, combo);
        return jsonResponse({
          goal: '',
          focus: null,
          top_headroom_axes: ['optimizer_schedule'],
          saturated_axes: [],
          candidate_papers_evaluated: 2,
          recommendations: [combo],
        });
      }
      if (url === '/api/literature/recommendations/prec_combo_1/queue' && method === 'POST') {
        const queued = { ...recs[0], status: 'queued', linked_idea_id: 'idea-42' };
        recs[0] = queued;
        return jsonResponse(queued);
      }

      return jsonResponse({ detail: `Unexpected route ${method} ${url}` }, 404);
    });

    const user = userEvent.setup();
    render(<LiteratureView refreshToken={0} />);

    await waitFor(() => {
      expect(screen.getByTestId('arxiv-search-input')).toBeInTheDocument();
    });

    await user.type(screen.getByTestId('arxiv-search-input'), 'muon');
    await user.click(screen.getByTestId('arxiv-search-submit'));

    const card1 = await screen.findByTestId('paper-card-arxiv:2502.11111');
    const card2 = await screen.findByTestId('paper-card-arxiv:2502.22222');
    expect(within(card1).getByText('2.3x fewer FLOPs')).toBeInTheDocument();
    expect(within(card1).getByText('HF ▲ 142')).toBeInTheDocument();

    // Select both papers & synthesize combo
    await user.click(within(card1).getByRole('checkbox'));
    await user.click(within(card2).getByRole('checkbox'));
    const synBtn = screen.getByTestId('synthesize-combo-btn');
    expect(synBtn).toHaveTextContent('Mix 2 Selected');
    await user.click(synBtn);

    const recCard = await screen.findByTestId('rec-card-prec_combo_1');
    expect(within(recCard).getByText('Cross-Paper Mix')).toBeInTheDocument();
    expect(
      within(recCard).getByText(/Keep preconditioner state in FP32/i),
    ).toBeInTheDocument();

    // Verify POST /api/literature/synthesize received both selected paper_ids
    const synCall = fetchSpy.mock.calls.find(([reqUrl]) => reqUrl === '/api/literature/synthesize');
    expect(JSON.parse(String(synCall?.[1]?.body ?? '{}')).paper_ids).toEqual([
      'arxiv:2502.11111',
      'arxiv:2502.22222',
    ]);

    // Queue combo to Idea Inbox
    await user.click(within(recCard).getByTestId('queue-rec-prec_combo_1'));
    await waitFor(() => {
      expect(within(recCard).getByText('Queued to Inbox')).toBeInTheDocument();
    });
  });
});
