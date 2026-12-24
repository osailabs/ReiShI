# Contributing to ReiShI

Thank you for your interest in contributing to **ReiShI**. This guide covers local setup, architectural boundaries, verification gates, security and scientific-integrity invariants, and pull request expectations. See also [AGENTS.md](./AGENTS.md) for the core engineering rules shared by human contributors and autonomous coding agents.

---

## 1. Local Development Setup

ReiShI is designed to develop and test cleanly on **Linux, macOS, and Windows** with zero GPUs, zero Docker, and zero C compilers.

### Prerequisites

* **Python 3.12+** and [`uv`](https://docs.astral.sh/uv/)
* **Node.js 22+** and `npm` (for the `web/` SPA)
* **Git**

### Setup Commands

```bash
# 1. Install the full Python workspace and optional extras
uv sync --all-packages --all-extras
# (Or `uv sync --all-packages --extra dev` for lightweight cross-OS dev installs)

# 2. Initialize local-first config (`config/reishi.toml`, gitignored) and data directories
uv run reishi init --mode local
uv run reishi doctor

# 3. Install Web SPA dependencies
cd web && npm install
```

To run the local stack during development:

```bash
# Backend API + static web dashboard (when `web/dist` is built)
uv run reishi serve --port 8080

# Frontend dev server with HMR (in a second terminal)
cd web && npm run dev
```

---

## 2. Workspace Architecture & Portability Rules

ReiShI is organized as a strict **bottom-up 5-layer `uv` workspace** (levels `L0`–`L5`) enforced statically by [`tools/check_layering.py`](./tools/check_layering.py):

```text
L0  common
     └─▶ L1  storage
              └─▶ L2  sdk | eval | corpus | connectors
                       └─▶ L3  orchestrator
                                └─▶ L4  mcp | api
                                         └─▶ L5  cli  (+ web/ SPA)
```

| Layer | Packages (`packages/<name>/src/reishi/<name>/`) | Role |
| :---: | :--- | :--- |
| **L0** | `common` | Pure Python + Pydantic config, enums, provenance, canonical FLOPs, paths, local auth |
| **L1** | `storage` | Dual SQLite/PostgreSQL DB with role isolation, Archive/Incident repos, Parquet/DuckDB analytics, artifacts, embeddings |
| **L2** | `sdk`, `eval`, `corpus`, `connectors` | Training telemetry/probes & lazy ML hooks, BPB/monorepo/sealed evaluators, corpus analytics & flywheel guards, external connectors |
| **L3** | `orchestrator` | `RunnerAdapter`, Pre-Flight Verification Gate, budgets, scoring, Headroom, `T0_kernel_bench`, portfolios, promotion, multi-agent RSI, daemon |
| **L4** | `mcp`, `api` | MCP v2 operator server & headless chart renderer; FastAPI REST/SSE backend, relay & admin routes |
| **L5** | `cli` (and `web/`) | `reishi` Typer CLI (`init`, `doctor`, `check`, `ingest`, `serve`, `mcp`, `daemon`, `auto-ingest`) and React/TypeScript/ECharts SPA |

### Enforced Architectural Constraints

1. **Strict DAG (no upward or same-layer imports):** A package at layer `L` may only import `reishi.*` packages at layer `< L`. Same-layer sibling imports (e.g., `eval` importing `sdk`, or `api` importing `mcp`) are disallowed to keep packages decoupled.
2. **Lightweight-package dependency isolation:** `common`, `storage`, `orchestrator`, `mcp`, `api`, and `cli` must **never** top-level import heavy accelerator or ML runtime packages (`torch`, `jax`, `triton`, `pynvml`, `nvidia_ml_py`, `ttnn`, `vllm`). When optional framework/GPU integrations are needed in Layer 2 packages, import them lazily inside functions.
3. **Cross-OS portability & signal hygiene:**
   * Always use `pathlib.Path` (never hardcoded `/tmp`, `/home`, or OS-specific path separators).
   * Never reference POSIX-only signals unconditionally (`signal.SIGUSR1`, `signal.SIGUSR2`, `signal.SIGHUP`). Use `getattr(signal, "SIGUSR1", None)` and prefer cross-OS IPC (files, HTTP, `psutil`).
   * Keep repository helper scripts in pure Python under `tools/` so they behave identically in bash, zsh, and PowerShell.
4. **Adding a new package:** Use a PEP 420 namespace layout under `packages/<name>/src/reishi/<name>/` with a `py.typed` marker and `pyproject.toml`, register it in root `pyproject.toml` and `PACKAGE_LAYERS` in `tools/check_layering.py`, and add CPU-runnable tests under `tests/`.

---

## 3. Strict Verification Gate

Every change must pass the full Python and Web verification suites before opening or merging a PR.

### Python Verification

Run the unified CLI check:

```bash
uv run reishi check
```

Or run each gate individually (matching `.github/workflows/ci.yml`):

```bash
uv run --no-sync python tools/check_layering.py
uv run --no-sync ruff check .
uv run --no-sync mypy packages tools
uv run --no-sync pytest
```

* `mypy` runs with `strict = true` across `packages/` and `tools/` (configured in `pyproject.toml`).
* All tests under `tests/` must pass on CPU without GPUs, Docker, or live external network access.

### Web SPA Verification

When modifying anything under `web/`:

```bash
cd web
npm run typecheck
npm test
npm run build
```

---

## 4. Security & Scientific Integrity Invariants

ReiShI is a scientific measurement and autonomous research harness. The following invariants are non-negotiable:

* **Zero secrets or private lab data in commits:** Never commit `config/reishi.toml`, `config/*.local.toml`, `config/.reishi.secrets.json`, `.env*`, Tailnet hostnames/IPs, API tokens, SQLite/DuckDB/Parquet files, or model checkpoints (all gitignored). Put only sanitized, secret-free defaults in `config/reishi.example.toml`.
* **Three-tier (+ human admin) database role isolation:** Preserve the role separation defined in `schemas/postgres/001_research_archive.sql` and enforced at runtime by `DatabaseRole` in `reishi.storage.database`:
  1. `mcp_readonly` (`reishi_mcp_reader`): read-only access to `reishi.*`.
  2. `mcp_operator` (`reishi_mcp_operator`): scoped experiment/archive/review/incident writes—no deletes on `experiments`/`runs`, no direct writes to `frontier_anchors` or `multiplier_waterfall`.
  3. `orchestrator` (`reishi_orchestrator_svc`): internal orchestrator, Zone-B replay, and promotion pipeline writes to `reishi.*`.
  4. `human_admin` (`reishi_human_admin`): human dashboard and sealed-audit administration only.
* **Hard `sealed_audit` isolation:** No MCP tool, orchestrator routine, SQL view, or operator-facing API endpoint may ever query, mutate, or leak `sealed_audit.*`. Access to `sealed_audit` is strictly gated to `HUMAN_ADMIN` (`reishi serve --admin` with verified admin credentials).
* **Zone C TCB protection:** Canonical FLOP accounting (`packages/common/src/reishi/common/flops.py`), pre-flight verification gates (`preflight.py`), layering enforcement (`tools/check_layering.py`), evaluators (`packages/eval/` and pinned `evals/{pretrain,general,sft}-eval/` submodules), and database schemas (`schemas/`) constitute the immutable **Zone C Trusted Computing Base (TCB)**. Changes to Zone C require careful human review and explicit unit tests verifying mathematical and backward-compatibility invariants.
* **Honest empty states & zero fabricated telemetry:** Never inject simulated curves, fake metrics, or hardcoded telemetry into any production module (`sdk`, `mcp`, `api`, or `web`). When no experiments or runs exist, return and render an honest empty state. Mocks are permitted **only** inside `tests/`. Never mark an item `[x]` in `docs/CHECKLIST.md` until implemented end-to-end and verified by real tests.

---

## 5. Pull Requests & Issue Reporting

### Pull Request Expectations

* **Focused & strictly typed:** Keep diffs scoped to a single concern, follow Ruff formatting/lint rules, and satisfy `mypy --strict`.
* **Tests required:** Add or update CPU-runnable unit/integration tests in `tests/` (and Vitest tests in `web/src/` for frontend behavior) covering both happy paths and failure/boundary conditions.
* **Green CI:** CI runs `python-checks` (Ubuntu), `web-checks` (Ubuntu, Node 22), and `cross-os-smoke` (macOS & Windows). Run `uv run reishi check` and the `web/` verification commands locally before requesting review.
* **Clear PR description:** Summarize the problem, which architectural layers are affected, any Zone C or schema migration impacts, and the verification commands executed.

### Reporting Issues

* **Bug reports:** Include your OS, Python and Node versions, redacted output of `uv run reishi doctor --json`, minimal reproduction steps, and full tracebacks or logs.
* **Feature requests:** Describe the research or workflow bottleneck you are solving, which workspace layer(s) the change belongs in, and how it preserves local-first and cross-OS compatibility.
* **Security or audit-isolation issues:** Do not post live credentials, private Tailnet addresses, or unpatched exploit details in public issues; contact the repository maintainers privately to coordinate a fix.

---

## License

By contributing to ReiShI, you agree that your contributions will be licensed under the [Apache License 2.0](./LICENSE).
