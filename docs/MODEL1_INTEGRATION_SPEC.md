# ReiShI × `osailabs/model1-recipe` & Hugging Face Integration Spec

ReiShI is built as an open-source, recipe-agnostic RSI harness that integrates **natively** with [`osailabs/model1-recipe`](https://github.com/osailabs/model1-recipe), its pinned evaluation submodules (`evals/{pretrain-eval, general-eval, sft-eval}`), and [`https://huggingface.co/OSAILABS`](https://huggingface.co/OSAILABS)—so OSAI Labs starts with a **warm, populated Research Archive** rather than a blank slate.

---

## 1. Repository & Ownership Boundary (`ReiShI` vs. `model1-recipe`)

ReiShI **orchestrates, instruments, vets, archives, evaluates, and visualizes** `model1-recipe` without polluting the training monorepo with database/MCP/UI infrastructure:

| Concern | Lives In | How ReiShI Connects |
| :--- | :--- | :--- |
| **Model code, kernels, optimizers, stages, recipes** | `osailabs/model1-recipe` (`packages/`, `stages/`, `recipes/`, `experiments/`) | Mounted/cloned per experiment in isolated git worktrees; candidate ideas develop inside `experiments/<handle>/` and graduate cleanly into `packages/`, `stages/`, or `recipes/` upon autonomous Frontier Promotion. |
| **Eval suites & BPB runner** | `model1-recipe/evals/{pretrain-eval, general-eval, sft-eval}` | Treated as **Zone C (Immutable TCB)**. ReiShI invokes `pretrain-eval` (`CustomModelAdapter`, `bpb_domains`, `pretrain_fast`, checkpoint sweeps), `general-eval`, and `sft-eval` directly and ingests their canonical JSON outputs into Parquet + Postgres. |
| **Published weights, classifiers & datasets** | `https://huggingface.co/OSAILABS` (and private S3/MinIO over Tailscale) | Indexed in `reishi.hf_assets` & `reishi.dataset_snapshots` (`hf_repo_id`, `hf_revision_sha`) with automated backfill + `hf_publish` sync hooks. |
| **Research Archive, MCP, Telemetry, Orchestrator, Dual UI** | `osailabs/ReiShI` | Points at `model1-recipe` via `[target_repo]` in `config/reishi.toml` (gitignored). |

---

## 2. Warm-Start Archive Backfill (`reishi-ingest` — No Blank Slate)

Before launching autonomous iteration 1, the idempotent backfill pipeline seeds the Research Archive from all existing OSAI Labs work so `check_idea_prior_art()` immediately understands the lab's full history:

### A. `model1-recipe` Experiment & RFC Backfill
Ingests existing directories, configs, RFCs, git commit history, and `architecture.png` diagrams into `reishi.experiments` (`source_origin = 'recipe_backfill'`) with generated `idea_embedding` vectors:
* `experiments/arch_v1` (Engram, Growth, Latent Head, MoE, MTP, Muon/Optim)
* `experiments/arch_v2` (Engram, JEPA, MoE, Optim)
* `experiments/byte_patch_ncm` & `experiments/ncm_hazy` (RVQ tokenizer, Byte NCM)
* `experiments/primer_v2` (Grokking circuits, `thought_modes`, `frontier_math`, developmental curriculum `RFC-0001`)
* `experiments/seed_v0_cpt` (`SeedV0Model`, Orbital Covalent Attention, Omni-JEPA, Vision-JEPA, PLE, Engram, MTP, Base RL, Grokking Radar)
* `packages/kernels/src/model1/kernels/triton/*` (`fp8_linear`, `muon`, `cut_cross_entropy`, `grouped_gemm`, `moe`, `engram`, `rope`, `ring_rmsnorm`, `block_attn_res`, `sigreg`, `spin4`, `spin_delta`)
* `recipes/{model1_nano_p150a, model1_small_blackwell, model1_small_tpu}` & `recipes/data/*`

### B. Hugging Face Hub Backfill (`https://huggingface.co/OSAILABS`)
Queries the Hugging Face Hub API (`author=OSAILABS`) and records exact revision SHAs, model cards, tags, and artifact metadata into `reishi.hf_assets` and `reishi.dataset_snapshots`:
* **Models / Classifiers / Vision:** `OSAILABS/model1-quality-classifier-v1` (pretraining quality classifier integrated into Corpus Analytics), `OSAILABS/SIAN` (vision JEPA / LeJEPA / SIGReg), plus any future published base/midtrain/RL checkpoints.
* **Pretraining & Curriculum Datasets:** `OSAILABS/model1-pretrain-code`, `OSAILABS/model1-pretrain-web`, `OSAILABS/model1-pretrain-math`, `OSAILABS/model1-pretrain-science`, `OSAILABS/model1-primer-v1`.

### C. Historical Evaluation Backfill (`evals/pretrain-eval/results/`)
Imports existing canonical JSON files from `evals/pretrain-eval/results/baselines/` into `reishi.external_reference_models` and `results/runs/` into `eval_results` + initial `frontier_anchors`, immediately populating Centerpiece View 1 (`BPB vs. Log FLOPs`).

---

## 3. Native Enforcement of `model1-recipe` Contracts in Pre-Flight

ReiShI's Pre-Flight Gate executes `model1-recipe`'s exact non-negotiable rules automatically on every candidate worktree:
1. **Dependency DAG & PyTorch Isolation:** `uv run python tools/check_layering.py` (experiments may import `packages/*` and `stages/*`, never the reverse; `torch` stays isolated to `torch_bridge`, `kernels`, `inference`, `rl`).
2. **Static & Unit Suite:** `uv run pytest`, `uv run ruff check .`, `uv run mypy packages stages tools`.
3. **Kernel Parity Oracle (`T0_kernel_bench`):** Any custom kernel (`cuda`, `triton`, `pallas`, `tt_metal`) MUST supply a pure mathematical reference under `packages/kernels/src/model1/kernels/reference/` and pass `model1.kernels.parity.assert_parity` plus `bench_kernels` roofline checks.
4. **Canonical Checkpoints & Zero Blobs in Git:** Checkpoints follow `model1.common.checkpoint` canonical keys (portable across TPU, Blackwell, and Tenstorrent via `packages/torch_bridge`) and are written strictly to object storage / Hugging Face—never committed to Git.
5. **Eval Submodule Immutability (Zone C):** `evals/pretrain-eval`, `evals/general-eval`, and `evals/sft-eval` are enforced read-only for autonomous runs.
6. **Architecture Diagram Convention:** Promoted architectural experiments under `experiments/<arch>/` preserve the single `architecture.png` convention alongside their `README.md`.

---

## 4. Multi-Backend & Multi-Modality Alignment

Because `model1-recipe` is **JAX-first with first-class PyTorch support** across three accelerator families and supports **multimodal/JEPA + looped/progressive-growth models**:
* **Supported Frameworks & Backends:**
  * **NVIDIA Blackwell / Hopper GPUs:** JAX (`XLA:GPU` + Pallas/Triton/CUDA FFI) and PyTorch (`torchrun` + Triton + `NVFP4` / `MXFP8` / `BF16`), profiled via NVML + CUDA events.
  * **Google TPUs:** JAX (`XLA:TPU` + Pallas), profiled via XProf / TPU runtime metrics (via future TPU-VM `RunnerAdapter`).
  * **Tenstorrent (`p150a` / `tt_metal`):** TT-XLA + TT-Metalium (`BFP8_B`), profiled via `tt-smi` / TT-Metal perf counters (via future Tenstorrent `RunnerAdapter`).
* **Native Alignment with `GROKKING_RADAR_SPEC.md`:** `weight_spectrum_metrics` stores the exact 20 width- and permutation-invariant module features (`||W||_F`, velocity, $\Delta^2\|W\|_F$, $\sigma_1$, $\sigma_1/\|W\|_F$, $\text{srank}$, $\Delta\text{srank}$, $\sigma_1/\sigma_2$, $\sigma_4/\sigma_{16}$, spectral entropy, weight kurtosis, near-zero fraction, $g_{\text{slow}}/g_{\text{fast}}$ ratio, $\cos(g_{\text{fast}}, g_{\text{slow}})$, $\cos(W, g_{\text{slow}})$, $\cos(W, g_{\text{fast}})$, adjacent-layer subspace alignment $\|U_{\ell+1,1:4}^\top V_{\ell,1:4}\|_F/2$, and attention/MoE routing entropy) supporting both **read-only Analytical Grokking Radar + surgical CPT steering** and rollback-guarded weight interventions.
* **Canonical FLOP Support for Looped Depth & Growth:** Canonical FLOP accounting accounts explicitly for looped trunk passes (e.g., `R = 4` loop passes running `12.6×` effective depth per token in `SeedV0Model`), progressive width/depth growth (`growth.py`), and multimodal vision-JEPA encoders (`SIAN` / `omni_jepa`).
