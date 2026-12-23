# AGENTS.md — ReiShI Engineering & Autonomy Manual

This file defines the non-negotiable engineering rules for human contributors and autonomous coding agents working on `osailabs/ReiShI`.

---

## Non-Negotiable Rules

### 1. Strict Completion Honesty (No Fake Data, No Half-Baked Modules)
* **Never check off `[x]` in `docs/CHECKLIST.md`** until the feature is **100% implemented end-to-end and verified by real tests**. A math helper or partial stub does **not** complete a feature.
* **No simulated graphs, fake metrics, or hardcoded telemetry** in any production path (SDK, MCP, API, or Web UI). If no runs exist yet, render an honest empty state.
* **No placeholder `NotImplementedError` or stub modules** committed as "working" packages. Only register a package in the `uv` workspace once it contains real, tested implementation code.
* Mocks are permitted **only** inside `tests/` for isolated unit tests—never inside production modules.

### 2. Strict Bottom-Up Package DAG (Enforced by `tools/check_layering.py`)
Lower layers must **never** import higher layers. Heavy optional accelerators (`torch`, `jax`, `triton`, `pynvml`, `nvidia_ml_py`, `ttnn`) must **never** be top-level imported in core packages (`common`, `storage`, `mcp`, `api`, `cli`).

| Layer | Packages | Allowed Workspace Imports |
| :---: | :--- | :--- |
| **0** | `packages/common` | None (pure Python + Pydantic) |
| **1** | `packages/storage` | `common` |
| **2** | `packages/sdk`, `packages/eval`, `packages/corpus`, `packages/connectors` | `common`, `storage` |
| **3** | `packages/orchestrator`, `packages/mcp`, `packages/api` | `common`, `storage`, Layer 2 packages |
| **4** | `packages/cli`, `web/` | Any lower layer |

### 3. Cross-OS Portability (Linux, macOS, Windows, Colab, Kaggle)
* Use `uv` (Python 3.12+) with binary/pure-Python core dependencies so `uv sync --extra dev && uv run pytest` works out of the box on **Linux, macOS, and Windows** with zero GPUs, zero Docker, and zero C compilers.
* Always use `pathlib.Path` (never hardcoded `/tmp`, `/home`, or OS-specific separators).
* Never rely unconditionally on POSIX-only APIs (`signal.SIGUSR1`, `os.killpg`) without an explicit cross-OS fallback (`hasattr(signal, ...)` / `psutil` / file or HTTP IPC).
* Keep dev/CI scripts in pure Python (`tools/`) so they run identically in bash, zsh, and PowerShell.

### 4. Three-Zone Governance & Security Hygiene
* **Never commit secrets or private lab data:** `config/reishi.toml`, `.env*`, Tailnet hostnames/tokens, `.db`/`.duckdb`/`.parquet` files, and model checkpoints are strictly gitignored.
* **Respect `sealed_audit` isolation:** No MCP tool, SQL view, or operator-facing API endpoint may ever read from `sealed_audit.*`.
* **Zone C TCB caution:** Changes to canonical FLOP math (`reishi.common.flops`), pre-flight verification gates, causality tests, or schema migrations require explicit unit tests verifying backward/mathematical invariants.

---

## Adding a New Package or Feature

1. Place source under `packages/<name>/src/reishi/<name>/` (PEP 420 namespace package `reishi.*` with a `py.typed` marker) and add its `packages/<name>/pyproject.toml`.
2. Register the package in root `pyproject.toml` (`[tool.uv.workspace].members` and `[tool.uv.sources]`) and in `tools/check_layering.py`.
3. Add thorough CPU-runnable tests under `tests/`.
4. Keep files small, focused, and strictly typed (`mypy --strict` compatible).

---

## Mandatory Verification Before Committing

Run all four checks on every change (must exit `0` cleanly):

```bash
uv run python tools/check_layering.py
uv run ruff check .
uv run mypy packages tools
uv run pytest
```
