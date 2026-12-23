"""Optimizer preconditioner, GNS, orthogonality, and layer-wise telemetry probes.

Implements `optimizer_metrics` and `layer_metrics` from
`schemas/analytics/001_telemetry_tables.sql` using pure vectorized NumPy.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict

from reishi.sdk.precision_probe import outlier_kurtosis as _outlier_kurtosis

_EPS = 1e-12


class OptimizerMetricSnapshot(BaseModel):
    """Telemetry row matching `optimizer_metrics` columns 1-to-1."""

    model_config = ConfigDict(extra="forbid")

    run_id: str
    step: int
    param_group: str
    optimizer_name: str
    effective_lr: float
    rms_update_norm: float | None = None
    update_to_weight_ratio: float | None = None
    update_effective_rank: float | None = None
    grad_update_cos_sim: float | None = None
    momentum_sign_agreement: float | None = None
    grad_noise_scale_b_simple: float | None = None
    batch_to_gns_ratio: float | None = None
    precond_cond_p99_p50: float | None = None
    ortho_residual_err: float | None = None
    opt_step_ms: float | None = None
    opt_vram_gb: float | None = None
    opt_flops_per_step: float | None = None

    def to_telemetry_row(self) -> dict[str, Any]:
        """Serialize to a Parquet/DuckDB-ready dict matching `optimizer_metrics`."""
        return self.model_dump()


class LayerMetricSnapshot(BaseModel):
    """Telemetry row matching `layer_metrics` columns 1-to-1."""

    model_config = ConfigDict(extra="forbid")

    run_id: str
    step: int
    layer_idx: int
    component: str
    grad_norm: float | None = None
    param_norm: float | None = None
    update_to_weight_ratio: float | None = None
    act_max: float | None = None
    outlier_kurtosis: float | None = None
    max_attn_logit: float | None = None
    dead_unit_frac: float | None = None
    repr_rank_proxy: float | None = None
    residual_branch_ratio: float | None = None
    layer_delta_cos_sim: float | None = None
    attn_sink_mass: float | None = None
    attn_head_entropy: float | None = None
    mean_attended_dist: float | None = None
    router_flip_rate: float | None = None
    loop_pass_idx: int | None = None
    loop_residual_delta: float | None = None
    loop_exit_nll: float | None = None
    adam_v_mean: float | None = None
    grad_cos_sim: float | None = None

    def to_telemetry_row(self) -> dict[str, Any]:
        """Serialize to a Parquet/DuckDB-ready dict matching `layer_metrics`."""
        return self.model_dump()


def _as_float64(tensor: NDArray[Any], name: str) -> NDArray[np.float64]:
    arr = np.asarray(tensor, dtype=np.float64)
    if arr.size == 0:
        raise ValueError(f"{name} must be non-empty")
    return arr


def _as_2d_float64(tensor: NDArray[Any], name: str) -> NDArray[np.float64]:
    arr = _as_float64(tensor, name)
    if arr.ndim == 0:
        return arr.reshape(1, 1)
    if arr.ndim == 1:
        return arr.reshape(1, -1)
    if arr.ndim == 2:
        return arr
    return arr.reshape(arr.shape[0], -1)


def _cosine_sim(a: NDArray[np.float64], b: NDArray[np.float64], name: str) -> float | None:
    if a.shape != b.shape:
        raise ValueError(f"{name} shape mismatch: {a.shape} vs {b.shape}")
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na <= _EPS or nb <= _EPS:
        return None
    raw = float(np.sum(a * b) / (na * nb))
    return float(np.clip(raw, -1.0, 1.0))


def _effective_rank_2d(mat_2d: NDArray[np.float64]) -> float | None:
    """Compute exp(H(sigma_i^2 / sum sigma_j^2)) for a 2D matrix."""
    s = np.linalg.svd(mat_2d, compute_uv=False)
    eigs = s * s
    total = float(np.sum(eigs))
    if total <= _EPS or not math.isfinite(total):
        return None
    probs = eigs / total
    with np.errstate(divide="ignore", invalid="ignore"):
        terms = np.where(probs > 0.0, probs * np.log(probs), 0.0)
    entropy = max(0.0, float(-np.sum(terms)))
    return float(math.exp(entropy))


def _ratio_frobenius(
    num: NDArray[np.float64],
    den: NDArray[np.float64],
    name: str,
) -> float | None:
    if num.shape != den.shape:
        raise ValueError(f"{name} shape mismatch: {num.shape} vs {den.shape}")
    den_norm = float(np.linalg.norm(den))
    if den_norm <= _EPS:
        return None
    return float(np.linalg.norm(num) / den_norm)


def _estimate_gns_b_simple(
    microbatch_grads: NDArray[Any],
    microbatch_tokens: int | None,
) -> float | None:
    """Unbiased McCandlish et al. Gradient Noise Scale estimator B_simple.

    Given M >= 2 microbatch gradients g_m of per-microbatch token count B_micro:
        S_hat = (1 / (M - 1)) * sum_m ||g_m - g_bar||^2 * B_micro
        G_hat^2 = ||g_bar||^2 - (1 / (M * (M - 1))) * sum_m ||g_m - g_bar||^2
        B_simple = S_hat / G_hat^2
    """
    arr = _as_float64(microbatch_grads, "microbatch_grads")
    if arr.ndim < 1:
        raise ValueError("microbatch_grads must have shape (M, ...)")
    m = int(arr.shape[0])
    if m < 2:
        return None

    if microbatch_tokens is None:
        b_micro = 1.0
    else:
        if microbatch_tokens <= 0:
            raise ValueError("microbatch_tokens must be positive")
        b_micro = float(microbatch_tokens)

    flat = arr.reshape(m, -1)
    g_bar = np.mean(flat, axis=0)
    diffs = flat - g_bar[None, :]
    sum_sq_dev = float(np.sum(diffs * diffs))

    var_trace = sum_sq_dev / float(m - 1)
    g_bar_sq = float(np.sum(g_bar * g_bar))
    g_true_sq = g_bar_sq - var_trace / float(m)
    if not math.isfinite(g_true_sq) or g_true_sq <= _EPS:
        return None

    s_hat = var_trace * b_micro
    b_simple = s_hat / g_true_sq
    if not math.isfinite(b_simple) or b_simple < 0.0:
        return None
    return float(b_simple)


def analyze_optimizer_step(
    run_id: str,
    step: int,
    param_group: str,
    optimizer_name: str,
    effective_lr: float,
    weight: NDArray[Any] | None = None,
    grad: NDArray[Any] | None = None,
    update: NDArray[Any] | None = None,
    *,
    momentum: NDArray[Any] | None = None,
    second_moment: NDArray[Any] | None = None,
    microbatch_grads: NDArray[Any] | None = None,
    microbatch_tokens: int | None = None,
    realized_batch_tokens: int | None = None,
    ortho_update_matrix: NDArray[Any] | None = None,
    opt_step_ms: float | None = None,
    opt_vram_gb: float | None = None,
    opt_flops_per_step: float | None = None,
) -> OptimizerMetricSnapshot:
    """Compute optimizer conditioning, orthogonality, alignment, and GNS telemetry."""
    w_arr = _as_float64(weight, "weight") if weight is not None else None
    g_arr = _as_float64(grad, "grad") if grad is not None else None
    u_arr = _as_float64(update, "update") if update is not None else None

    rms_update_norm: float | None = None
    update_effective_rank: float | None = None
    if u_arr is not None:
        rms_update_norm = float(np.sqrt(np.mean(u_arr * u_arr)))
        update_effective_rank = _effective_rank_2d(_as_2d_float64(u_arr, "update"))

    update_to_weight_ratio: float | None = None
    if u_arr is not None and w_arr is not None:
        update_to_weight_ratio = _ratio_frobenius(u_arr, w_arr, "update/weight")

    grad_update_cos_sim: float | None = None
    if g_arr is not None and u_arr is not None:
        grad_update_cos_sim = _cosine_sim(g_arr, u_arr, "grad/update")

    momentum_sign_agreement: float | None = None
    if g_arr is not None and momentum is not None:
        m_arr = _as_float64(momentum, "momentum")
        if g_arr.shape != m_arr.shape:
            raise ValueError(f"grad/momentum shape mismatch: {g_arr.shape} vs {m_arr.shape}")
        active = (g_arr != 0.0) & (m_arr != 0.0)
        if np.any(active):
            momentum_sign_agreement = float(np.mean(np.sign(g_arr[active]) == np.sign(m_arr[active])))

    grad_noise_scale_b_simple: float | None = None
    batch_to_gns_ratio: float | None = None
    if microbatch_grads is not None:
        grad_noise_scale_b_simple = _estimate_gns_b_simple(microbatch_grads, microbatch_tokens)
        if realized_batch_tokens is not None and grad_noise_scale_b_simple is not None:
            if realized_batch_tokens < 0:
                raise ValueError("realized_batch_tokens must be non-negative")
            if grad_noise_scale_b_simple > _EPS:
                batch_to_gns_ratio = float(realized_batch_tokens) / grad_noise_scale_b_simple

    precond_cond_p99_p50: float | None = None
    if second_moment is not None:
        v_arr = _as_float64(second_moment, "second_moment").ravel()
        pos = v_arr[np.isfinite(v_arr) & (v_arr > 0.0)]
        if pos.size > 0:
            p50, p99 = np.percentile(pos, [50.0, 99.0])
            precond_cond_p99_p50 = float(p99 / max(float(p50), _EPS))

    ortho_residual_err: float | None = None
    if ortho_update_matrix is not None:
        o_mat = _as_2d_float64(ortho_update_matrix, "ortho_update_matrix")
        m_dim, n_dim = o_mat.shape
        if m_dim >= n_dim:
            gram = o_mat.T @ o_mat
            eye = np.eye(n_dim, dtype=np.float64)
        else:
            gram = o_mat @ o_mat.T
            eye = np.eye(m_dim, dtype=np.float64)
        ortho_residual_err = float(np.linalg.norm(gram - eye, ord="fro"))

    return OptimizerMetricSnapshot(
        run_id=run_id,
        step=step,
        param_group=param_group,
        optimizer_name=optimizer_name,
        effective_lr=float(effective_lr),
        rms_update_norm=rms_update_norm,
        update_to_weight_ratio=update_to_weight_ratio,
        update_effective_rank=update_effective_rank,
        grad_update_cos_sim=grad_update_cos_sim,
        momentum_sign_agreement=momentum_sign_agreement,
        grad_noise_scale_b_simple=grad_noise_scale_b_simple,
        batch_to_gns_ratio=batch_to_gns_ratio,
        precond_cond_p99_p50=precond_cond_p99_p50,
        ortho_residual_err=ortho_residual_err,
        opt_step_ms=opt_step_ms,
        opt_vram_gb=opt_vram_gb,
        opt_flops_per_step=opt_flops_per_step,
    )


def analyze_layer_step(
    run_id: str,
    step: int,
    layer_idx: int,
    component: str,
    *,
    weight: NDArray[Any] | None = None,
    grad: NDArray[Any] | None = None,
    update: NDArray[Any] | None = None,
    activations: NDArray[Any] | None = None,
    residual_in: NDArray[Any] | None = None,
    branch_out: NDArray[Any] | None = None,
    prev_layer_hidden: NDArray[Any] | None = None,
    attn_probs: NDArray[Any] | None = None,
    attn_logits: NDArray[Any] | None = None,
    router_assignments: NDArray[Any] | None = None,
    prev_router_assignments: NDArray[Any] | None = None,
    loop_pass_idx: int | None = None,
    loop_prev_hidden: NDArray[Any] | None = None,
    loop_curr_hidden: NDArray[Any] | None = None,
    loop_exit_nll: float | None = None,
    adam_v: NDArray[Any] | None = None,
    prev_grad: NDArray[Any] | None = None,
    dead_unit_eps: float = 1e-8,
) -> LayerMetricSnapshot:
    """Compute layer- and component-wise optimization, activation, attention, MoE, and loop metrics."""
    if dead_unit_eps < 0.0:
        raise ValueError("dead_unit_eps must be non-negative")

    w_arr = _as_float64(weight, "weight") if weight is not None else None
    g_arr = _as_float64(grad, "grad") if grad is not None else None
    u_arr = _as_float64(update, "update") if update is not None else None
    act_arr = _as_float64(activations, "activations") if activations is not None else None
    res_arr = _as_float64(residual_in, "residual_in") if residual_in is not None else None
    br_arr = _as_float64(branch_out, "branch_out") if branch_out is not None else None

    grad_norm = float(np.linalg.norm(g_arr)) if g_arr is not None else None
    param_norm = float(np.linalg.norm(w_arr)) if w_arr is not None else None

    update_to_weight_ratio: float | None = None
    if u_arr is not None and w_arr is not None:
        update_to_weight_ratio = _ratio_frobenius(u_arr, w_arr, "update/weight")

    act_max: float | None = None
    outlier_kurt: float | None = None
    dead_unit_frac: float | None = None
    repr_rank_proxy: float | None = None
    if act_arr is not None:
        act_max = float(np.max(np.abs(act_arr)))
        outlier_kurt = _outlier_kurtosis(act_arr)
        if act_arr.ndim >= 2:
            unit_max = np.max(np.abs(act_arr), axis=tuple(range(act_arr.ndim - 1)))
            dead_unit_frac = float(np.mean(unit_max <= dead_unit_eps))
            act_2d = act_arr.reshape(-1, act_arr.shape[-1])
        else:
            dead_unit_frac = float(np.mean(np.abs(act_arr) <= dead_unit_eps))
            act_2d = act_arr.reshape(1, -1)
        repr_rank_proxy = _effective_rank_2d(act_2d)

    max_attn_logit: float | None = None
    if attn_logits is not None:
        max_attn_logit = float(np.max(_as_float64(attn_logits, "attn_logits")))

    residual_branch_ratio: float | None = None
    if res_arr is not None and br_arr is not None:
        residual_branch_ratio = _ratio_frobenius(br_arr, res_arr, "branch_out/residual_in")

    layer_delta_cos_sim: float | None = None
    if prev_layer_hidden is not None:
        prev_h = _as_float64(prev_layer_hidden, "prev_layer_hidden")
        curr_h: NDArray[np.float64] | None = None
        if act_arr is not None and act_arr.shape == prev_h.shape:
            curr_h = act_arr
        elif res_arr is not None and br_arr is not None:
            if res_arr.shape != br_arr.shape:
                raise ValueError(
                    f"residual_in/branch_out shape mismatch: {res_arr.shape} vs {br_arr.shape}"
                )
            curr_h = res_arr + br_arr
        elif act_arr is not None:
            curr_h = act_arr
        if curr_h is not None:
            layer_delta_cos_sim = _cosine_sim(curr_h, prev_h, "layer_hidden/prev_layer_hidden")

    attn_sink_mass: float | None = None
    attn_head_entropy: float | None = None
    mean_attended_dist: float | None = None
    if attn_probs is not None:
        a = _as_float64(attn_probs, "attn_probs")
        if a.ndim < 2:
            raise ValueError(
                f"attn_probs must have at least 2 dimensions (..., q_len, k_len), got ndim={a.ndim}"
            )
        if np.any(a < 0.0):
            raise ValueError("attn_probs must be non-negative")
        attn_sink_mass = float(np.mean(a[..., :, 0]))
        with np.errstate(divide="ignore", invalid="ignore"):
            ent_terms = np.where(a > 0.0, a * np.log(a), 0.0)
        per_query_ent = np.maximum(-np.sum(ent_terms, axis=-1), 0.0)
        attn_head_entropy = float(np.mean(per_query_ent))

        q_len = int(a.shape[-2])
        k_len = int(a.shape[-1])
        offset = max(0, k_len - q_len)
        q_idx = np.arange(offset, offset + q_len, dtype=np.float64)[:, None]
        k_idx = np.arange(k_len, dtype=np.float64)[None, :]
        dist = np.abs(q_idx - k_idx)
        mean_attended_dist = float(np.mean(np.sum(a * dist, axis=-1)))

    router_flip_rate: float | None = None
    if router_assignments is not None and prev_router_assignments is not None:
        curr_r = np.asarray(router_assignments)
        prev_r = np.asarray(prev_router_assignments)
        if curr_r.size == 0 or prev_r.size == 0:
            raise ValueError("router assignments must be non-empty")
        if curr_r.shape != prev_r.shape:
            raise ValueError(
                f"router_assignments shape mismatch: {curr_r.shape} vs {prev_r.shape}"
            )
        router_flip_rate = float(np.mean(curr_r != prev_r))

    loop_residual_delta: float | None = None
    if loop_prev_hidden is not None and loop_curr_hidden is not None:
        lp = _as_float64(loop_prev_hidden, "loop_prev_hidden")
        lc = _as_float64(loop_curr_hidden, "loop_curr_hidden")
        if lp.shape != lc.shape:
            raise ValueError(f"loop hidden shape mismatch: {lc.shape} vs {lp.shape}")
        loop_residual_delta = _ratio_frobenius(lc - lp, lp, "loop_delta/loop_prev")

    adam_v_mean: float | None = None
    if adam_v is not None:
        adam_v_mean = float(np.mean(_as_float64(adam_v, "adam_v")))

    grad_cos_sim: float | None = None
    if g_arr is not None and prev_grad is not None:
        pg = _as_float64(prev_grad, "prev_grad")
        grad_cos_sim = _cosine_sim(g_arr, pg, "grad/prev_grad")

    return LayerMetricSnapshot(
        run_id=run_id,
        step=step,
        layer_idx=layer_idx,
        component=component,
        grad_norm=grad_norm,
        param_norm=param_norm,
        update_to_weight_ratio=update_to_weight_ratio,
        act_max=act_max,
        outlier_kurtosis=outlier_kurt,
        max_attn_logit=max_attn_logit,
        dead_unit_frac=dead_unit_frac,
        repr_rank_proxy=repr_rank_proxy,
        residual_branch_ratio=residual_branch_ratio,
        layer_delta_cos_sim=layer_delta_cos_sim,
        attn_sink_mass=attn_sink_mass,
        attn_head_entropy=attn_head_entropy,
        mean_attended_dist=mean_attended_dist,
        router_flip_rate=router_flip_rate,
        loop_pass_idx=loop_pass_idx,
        loop_residual_delta=loop_residual_delta,
        loop_exit_nll=loop_exit_nll,
        adam_v_mean=adam_v_mean,
        grad_cos_sim=grad_cos_sim,
    )
