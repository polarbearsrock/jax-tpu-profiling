#!/usr/bin/env python3
"""Kimi-K3 KDA (Kimi Delta Attention) prefill block, as a JAX reference.

This mirrors one KDA layer of Kimi-K3 at the architectural level, for
profiling on TPU. 69 of the model's 93 layers are KDA; the rest are Gated MLA.

Layer structure, following moonshotai/Kimi-K3 `modeling_kimi_linear.py`:

    q, k, v = short_conv_silu(x @ W_{q,k,v})      7168 -> 12288
    q, k    = l2_normalize(q), l2_normalize(k)
    g       = (x @ W_fa) @ W_fb                   7168 -> 128 -> 12288
    alpha   = exp(lower_bound * sigmoid(exp(A_log) * (g + dt_bias)))
    beta    = sigmoid(x @ W_beta)                 7168 -> 96
    o       = kda_recurrence(q, k, v, alpha, beta)
    o       = gated_rms_norm(o, x @ W_g)          full-rank gate, 7168 -> 12288
    y       = o @ W_o                             12288 -> 7168

IMPORTANT: `kda_recurrence` is a per-token `lax.scan` — the textbook
recurrence, not Moonshot/FLA's 64-token chunked WY implementation. It is
correct, but its cost profile is not representative: the [B, H, 128, 128] fp32
carry makes it HBM-bound, and its einsums are batched matrix-vector products
that use roughly 1/128 of the MXU. Latency reported by this script is an upper
bound on a real KDA layer, not an estimate of one.
"""

from __future__ import annotations

import argparse
import csv
import functools
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

# ============================================================================
# Configuration
# ============================================================================


@dataclass(frozen=True)
class KDAConfig:
    """Shape and dtype configuration for a single KDA layer.

    Defaults are Kimi-K3's, taken from its published `config.json`.
    """

    hidden_size: int = 7168
    num_heads: int = 96
    head_dim: int = 128
    conv_size: int = 4
    gate_lower_bound: float = -5.0
    rms_norm_eps: float = 1e-5
    l2_norm_eps: float = 1e-6
    dtype: Any = jnp.bfloat16
    state_dtype: Any = jnp.float32

    @property
    def projection_size(self) -> int:
        """Width of the q/k/v/gate projections: 96 * 128 = 12288."""
        return self.num_heads * self.head_dim

    @property
    def scale(self) -> float:
        """Output scale. FLA's `chunk_kda` default, which Kimi does not override."""
        return self.head_dim**-0.5


KIMI_K3 = KDAConfig()


# ============================================================================
# Primitive ops
# ============================================================================


def l2_normalize(x, eps):
    """Unit-normalize the last axis, matching `use_qk_l2norm_in_kernel=True`.

    Normalization is computed in fp32 and cast back to `x`'s dtype.
    """
    x32 = x.astype(jnp.float32)
    inv_norm = lax.rsqrt(jnp.sum(x32 * x32, axis=-1, keepdims=True) + eps)
    return (x32 * inv_norm).astype(x.dtype)


def causal_short_conv_silu(x, weight):
    """Depthwise causal convolution over time, followed by SiLU.

    Reproduces `ShortConvolution(kernel_size=4, activation='silu', bias=False)`.

    Args:
        x: [B, S, C] activations.
        weight: [K, C] taps, laid out like `nn.Conv1d`: `weight[K - 1]`
            multiplies the current token and `weight[0]` the oldest one.

    Returns:
        [B, S, C]
    """
    kernel_size = weight.shape[0]
    seq_len = x.shape[1]

    # Left-pad with K-1 zeros so tap k reads a plain slice of the padded input.
    padded = jnp.pad(x, ((0, 0), (kernel_size - 1, 0), (0, 0)))

    y = jnp.zeros_like(x)
    for tap in range(kernel_size):
        y += padded[:, tap : tap + seq_len, :] * weight[tap]

    return jax.nn.silu(y)


def kda_log_decay(g, A_log, dt_bias, lower_bound):
    """Per-channel forget gate, in FLA's lower-bounded ("safe gate") form.

        log_alpha = lower_bound * sigmoid(exp(A_log) * (g + dt_bias))

    Kimi-K3 sets `gate_lower_bound = -5.0`, so log_alpha lands in (-5, 0).

    The chunked kernel works in log space throughout, hence this split; see
    `kda_decay` for the alpha the per-token recurrence wants.

    Args:
        g: [B, S, H, D] raw gate, the output of the f_a/f_b bottleneck.
        A_log: [H] per-head log decay rate.
        dt_bias: [H, D] per-channel bias.
        lower_bound: scalar, the most negative value log_alpha may take.

    Returns:
        log_alpha as [B, S, H, D] fp32.
    """
    a = jnp.exp(A_log.astype(jnp.float32))[None, None, :, None]
    bias = dt_bias.astype(jnp.float32)[None, None]

    return lower_bound * jax.nn.sigmoid(a * (g.astype(jnp.float32) + bias))


def kda_decay(g, A_log, dt_bias, lower_bound):
    """alpha = exp(log_alpha), as [B, S, H, D] fp32 in [exp(lower_bound), 1)."""
    return jnp.exp(kda_log_decay(g, A_log, dt_bias, lower_bound))


def gated_rms_norm(x, gate, weight, eps):
    """`FusedRMSNormGated(head_dim, activation='sigmoid')`.

    Note the ordering: normalize, scale by `weight`, *then* gate. (Mamba-2's
    `RMSNormGated` gates first; FLA's does not.)

    Args:
        x: [B, S, H, D] values to normalize over D.
        gate: [B, S, H, D] pre-sigmoid gate.
        weight: [D] learned scale.
        eps: variance epsilon.

    Returns:
        [B, S, H, D] in `x`'s dtype.
    """
    x32 = x.astype(jnp.float32)

    inv_rms = lax.rsqrt(jnp.mean(x32 * x32, axis=-1, keepdims=True) + eps)
    normed = x32 * inv_rms * weight.astype(jnp.float32)

    gated = normed * jax.nn.sigmoid(gate.astype(jnp.float32))
    return gated.astype(x.dtype)


# ============================================================================
# KDA recurrence
# ============================================================================


def kda_recurrence(q, k, v, alpha, beta, *, scale, state_dtype, out_dtype):
    """Delta-rule linear attention with a diagonal (per-channel) forget gate.

    With state S_t of shape [D_k, D_v], carried in `state_dtype`:

        S_decay = Diag(alpha_t) @ S_{t-1}
        pred    = S_decay^T @ k_t
        S_t     = S_decay + beta_t * k_t (v_t - pred)^T
        o_t     = scale * S_t^T @ q_t

    Note that `o_t` reads the *updated* state, and that `alpha` decays the key
    axis of the state. Both match FLA.

    This is the reference formulation, one step per token. It is not the
    64-token chunked WY form the production kernel uses — see the module
    docstring for why that matters when reading a profile.

    Args:
        q, k, v: [B, S, H, D]
        alpha: [B, S, H, D] per-channel decay.
        beta: [B, S, H] delta-rule step size.
        scale: output scale.
        state_dtype: dtype of the recurrent state.
        out_dtype: dtype of the returned outputs.

    Returns:
        (outputs [B, S, H, D], final_state [B, H, D, D])
    """
    batch, _, heads, head_dim = q.shape

    def step(state, xs):
        # Work in the state's dtype so `state_dtype` can widen as well as narrow.
        q_t, k_t, v_t, alpha_t, beta_t = (a.astype(state_dtype) for a in xs)

        # Diag(alpha) @ S. alpha indexes the key axis, i.e. axis -2 of the state.
        decayed = state * alpha_t[..., :, None]

        # What the decayed state currently predicts for v: [B,H,D] x [B,H,D,D].
        predicted = jnp.einsum(
            "bhd,bhdv->bhv", k_t, decayed, precision=lax.Precision.HIGHEST
        )

        # Rank-1 delta-rule correction toward the true v.
        delta = beta_t[..., None] * (v_t - predicted)
        updated = decayed + k_t[..., :, None] * delta[..., None, :]

        output = jnp.einsum(
            "bhd,bhdv->bhv", q_t, updated, precision=lax.Precision.HIGHEST
        )
        # Cast the carry back so it matches state0 even if state_dtype != fp32.
        return updated.astype(state_dtype), (output * scale).astype(out_dtype)

    state0 = jnp.zeros((batch, heads, head_dim, head_dim), dtype=state_dtype)

    # scan wants time leading: [B,S,...] -> [S,B,...].
    xs = tuple(jnp.swapaxes(a, 0, 1) for a in (q, k, v, alpha, beta))
    final_state, outputs = lax.scan(step, state0, xs)

    return jnp.swapaxes(outputs, 0, 1), final_state


# ============================================================================
# Layer
# ============================================================================


def _project_and_conv(x, weight, conv_weight, name):
    """Linear projection followed by the causal short conv, under named scopes."""
    with jax.named_scope(f"kda/{name}_projection"):
        projected = x @ weight

    with jax.named_scope(f"kda/{name}_short_conv"):
        return causal_short_conv_silu(projected, conv_weight)


def kimi_kda_prefill(x, params, *, config):
    """One KDA layer, prefill path: no cache, no padding mask.

    Args:
        x: [B, S, hidden_size] activations.
        params: parameter dict from `allocate_parameters`.
        config: the `KDAConfig` this layer was built for.

    Returns:
        [B, S, hidden_size]
    """
    batch, seq_len, _ = x.shape
    head_shape = (batch, seq_len, config.num_heads, config.head_dim)

    q = _project_and_conv(x, params["w_q"], params["conv_q"], "q")
    k = _project_and_conv(x, params["w_k"], params["conv_k"], "k")
    v = _project_and_conv(x, params["w_v"], params["conv_v"], "v")

    q = q.reshape(head_shape)
    k = k.reshape(head_shape)
    v = v.reshape(head_shape)

    with jax.named_scope("kda/qk_l2norm"):
        q = l2_normalize(q, config.l2_norm_eps)
        k = l2_normalize(k, config.l2_norm_eps)

    # Forget gate, through a low-rank bottleneck: 7168 -> 128 -> 12288.
    with jax.named_scope("kda/forget_gate_projection"):
        g_raw = ((x @ params["w_f_a"]) @ params["w_f_b"]).reshape(head_shape)

    with jax.named_scope("kda/decay_gate"):
        alpha = kda_decay(
            g_raw, params["A_log"], params["dt_bias"], config.gate_lower_bound
        )

    # Delta-rule step size, one scalar per head: 7168 -> 96.
    with jax.named_scope("kda/beta_projection"):
        beta = jax.nn.sigmoid((x @ params["w_beta"]).astype(jnp.float32))

    with jax.named_scope("kda/core_reference_scan"):
        o, _ = kda_recurrence(
            q,
            k,
            v,
            alpha,
            beta,
            scale=config.scale,
            state_dtype=config.state_dtype,
            out_dtype=config.dtype,
        )

    # Kimi-K3 sets use_full_rank_gate=true: a dense 7168 -> 12288 gate.
    with jax.named_scope("kda/output_gate_projection"):
        o_gate = (x @ params["w_output_gate"]).reshape(head_shape)

    with jax.named_scope("kda/output_gated_rmsnorm"):
        o = gated_rms_norm(o, o_gate, params["norm_weight"], config.rms_norm_eps)

    with jax.named_scope("kda/output_projection"):
        return o.reshape(batch, seq_len, config.projection_size) @ params["w_o"]


def build_kda_fn(config):
    """Return `kimi_kda_prefill` jitted with `config` baked in."""
    return jax.jit(functools.partial(kimi_kda_prefill, config=config))


# ============================================================================
# Parameters
# ============================================================================


def allocate_parameters(config):
    """Synthetic parameters with Kimi-K3's exact shapes.

    Values are arbitrary constants; only the shapes matter for profiling. They
    are returned as arrays rather than baked into the traced function so XLA
    cannot fold them into compile-time constants.

    Note that A_log and dt_bias are zeros here, whereas Kimi initializes
    A_log from log(U[1, 16]) and dt_bias from the Mamba-style inverse-softplus
    scheme. That choice is numerically visible but performance-neutral.
    """
    print("Allocating Kimi-K3 KDA parameters...")

    hidden = config.hidden_size
    proj = config.projection_size
    heads = config.num_heads
    head_dim = config.head_dim

    def const(shape, value):
        return jnp.full(shape, value, dtype=config.dtype)

    params = {
        # q/k/v projections: 7168 -> 12288.
        "w_q": const((hidden, proj), 0.0010),
        "w_k": const((hidden, proj), 0.0011),
        "w_v": const((hidden, proj), 0.0012),
        # Causal depthwise conv taps.
        "conv_q": const((config.conv_size, proj), 0.20),
        "conv_k": const((config.conv_size, proj), 0.21),
        "conv_v": const((config.conv_size, proj), 0.22),
        # Forget gate bottleneck: 7168 -> 128 -> 12288.
        "w_f_a": const((hidden, head_dim), 0.0010),
        "w_f_b": const((head_dim, proj), 0.0010),
        # Delta-rule step size: 7168 -> 96.
        "w_beta": const((hidden, heads), 0.0010),
        # Full-rank output gate: 7168 -> 12288.
        "w_output_gate": const((hidden, proj), 0.0010),
        # Output projection: 12288 -> 7168.
        "w_o": const((proj, hidden), 0.0010),
        # Decay and norm parameters stay in fp32.
        # Kimi stores dt_bias flat as [12288]; [H, D] is the same thing.
        "A_log": jnp.zeros((heads,), dtype=jnp.float32),
        "dt_bias": jnp.zeros((heads, head_dim), dtype=jnp.float32),
        "norm_weight": jnp.ones((head_dim,), dtype=jnp.float32),
    }

    jax.block_until_ready(params)
    print("Parameters ready.")

    return params


# ============================================================================
# Benchmark harness
# ============================================================================


def compile_and_dump_hlo(kda_fn, x, params, outdir, seq_len, name="kda_prefill"):
    """AOT-compile the layer and write StableHLO plus optimized HLO to `outdir`."""
    print("\nCompiling...")
    start = time.perf_counter()

    lowered = kda_fn.lower(x, params)
    compiled = lowered.compile()

    print(f"Compile time: {time.perf_counter() - start:.3f} s")

    stablehlo_path = outdir / f"{name}_s{seq_len}.stablehlo.txt"
    stablehlo_path.write_text(lowered.as_text())
    print("StableHLO:", stablehlo_path)

    try:
        optimized = compiled.as_text()
    except Exception as e:  # not all backends expose the optimized module
        print("Optimized HLO unavailable:", repr(e))
    else:
        if optimized:
            optimized_path = outdir / f"{name}_s{seq_len}.optimized_hlo.txt"
            optimized_path.write_text(optimized)
            print("Optimized HLO:", optimized_path)

    return compiled


def measure_latency(compiled, x, params, warmup, iters):
    """Return per-iteration wall-clock latencies in ms, blocking on each call."""
    print(f"\nWarming up: {warmup} iterations")
    for _ in range(warmup):
        compiled(x, params).block_until_ready()

    print(f"Timing: {iters} iterations")
    times_ms = []
    for _ in range(iters):
        start = time.perf_counter_ns()
        compiled(x, params).block_until_ready()
        times_ms.append((time.perf_counter_ns() - start) / 1e6)

    return times_ms


def report_latency(times_ms, batch, seq_len):
    """Print latency statistics and return the median in ms."""
    median_ms = float(np.median(times_ms))
    stats = [
        ("Median latency", f"{median_ms:10.3f} ms"),
        ("Mean latency", f"{float(np.mean(times_ms)):10.3f} ms"),
        ("P95 latency", f"{float(np.percentile(times_ms, 95)):10.3f} ms"),
        ("Token rate", f"{batch * seq_len / (median_ms * 1e-3):10.1f} tokens/s"),
    ]

    print("\n" + "=" * 50)
    print("Results")
    print("=" * 50)
    for label, value in stats:
        print(f"{label + ':':<17}{value}")

    return median_ms


def write_latency_csv(path, times_ms):
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["iteration", "latency_ms"])
        writer.writerows(enumerate(times_ms))
    print("Latency CSV:", path)


def run_profile(
    compiled, x, params, outdir, seq_len, batch, profile_iters, name="kda_prefill"
):
    """Capture an XProf trace over `profile_iters` pipelined executions."""
    print("\nProfile iterations:", profile_iters)

    profile_dir = outdir / f"xprof_{name}_s{seq_len}"
    profile_dir.mkdir(parents=True, exist_ok=True)

    options = jax.profiler.ProfileOptions()
    options.python_tracer_level = 0
    options.host_tracer_level = 1
    options.device_tracer_level = 1
    if jax.default_backend() == "tpu":
        options.advanced_configuration = {
            "tpu_trace_mode": "TRACE_ONLY_XLA",
            "tpu_perf_counters": True,
        }

    with (
        jax.profiler.trace(str(profile_dir), profiler_options=options),
        jax.profiler.TraceAnnotation(f"{name}_B{batch}_S{seq_len}"),
    ):
        # Dispatch is async, so this keeps the device saturated.
        for _ in range(profile_iters):
            y = compiled(x, params)
        y.block_until_ready()

    print("XProf profile:", profile_dir)


def run_experiment(
    config,
    kda_fn,
    batch,
    seq_len,
    warmup,
    iters,
    profile,
    requested_profile_iters,
    outdir,
    title="Kimi-K3 KDA Prefill — JAX Reference",
    name="kda_prefill",
    extra_settings=(),
):
    """Compile, time and optionally profile `kda_fn`, writing artifacts to `outdir`.

    `name` prefixes every artifact so variants of the layer can be profiled into
    the same directory without clobbering each other. `extra_settings` is a list
    of (label, value) pairs appended to the banner.
    """
    print("\n" + "=" * 72)
    print(title)
    print("=" * 72)

    settings = [
        ("Batch size", batch),
        ("Sequence length", seq_len),
        ("Hidden size", config.hidden_size),
        ("Heads", config.num_heads),
        ("Head dimension", config.head_dim),
        ("Projection size", config.projection_size),
        ("Short conv size", config.conv_size),
        ("Gate lower bound", config.gate_lower_bound),
        ("Input dtype", config.dtype.__name__),
        ("State dtype", config.state_dtype.__name__),
        *extra_settings,
    ]
    for label, value in settings:
        print(f"{label + ':':<20}{value}")

    params = allocate_parameters(config)

    x = jnp.full((batch, seq_len, config.hidden_size), 0.01, dtype=config.dtype)
    x.block_until_ready()
    print("Input:", x.shape)

    compiled = compile_and_dump_hlo(kda_fn, x, params, outdir, seq_len, name)

    times_ms = measure_latency(compiled, x, params, warmup, iters)
    median_ms = report_latency(times_ms, batch, seq_len)
    write_latency_csv(outdir / f"{name}_s{seq_len}_latency.csv", times_ms)

    if not profile:
        return

    # Default to roughly one second of device work.
    profile_iters = requested_profile_iters or max(20, round(1000.0 / median_ms))
    print(f"Expected profiled compute: {profile_iters * median_ms / 1000:.2f} s")

    run_profile(compiled, x, params, outdir, seq_len, batch, profile_iters, name)


# ============================================================================
# CLI
# ============================================================================


def build_arg_parser(description, default_outdir):
    """Argument parser shared by every KDA benchmark variant."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--seq", type=int, default=256)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iters", type=int, default=50)
    parser.add_argument("--profile", action="store_true")
    parser.add_argument(
        "--profile-iters",
        type=int,
        default=0,
        help="0 = choose enough iterations for about one second of device work.",
    )
    parser.add_argument("--outdir", type=str, default=default_outdir)
    parser.add_argument(
        "--allow-cpu",
        action="store_true",
        help=(
            "Run on a non-TPU backend. For correctness work only — latency and "
            "profile output from a CPU/GPU run say nothing about TPU behavior."
        ),
    )
    return parser


def check_backend(allow_cpu):
    """Print the JAX environment and enforce the TPU requirement."""
    backend = jax.default_backend()
    print("JAX:", jax.__version__)
    print("Backend:", backend)
    print("Devices:", jax.devices())

    if backend == "tpu":
        return

    if not allow_cpu:
        raise RuntimeError(
            f"Backend is {backend!r}, not 'tpu'. This benchmark targets TPU; "
            "pass --allow-cpu to run anyway (correctness checks only)."
        )
    print(
        f"\nWARNING: running on {backend!r}. Reported latency is meaningless.\n"
        "         Full Kimi-K3 shapes are slow off-TPU; try a short --seq."
    )


def main():
    parser = build_arg_parser(
        __doc__.splitlines()[0], default_outdir="kimi_kda_prefill_reference"
    )
    args = parser.parse_args()

    check_backend(args.allow_cpu)

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    run_experiment(
        config=KIMI_K3,
        kda_fn=build_kda_fn(KIMI_K3),
        batch=args.batch,
        seq_len=args.seq,
        warmup=args.warmup,
        iters=args.iters,
        profile=args.profile,
        requested_profile_iters=args.profile_iters,
        outdir=outdir,
    )


if __name__ == "__main__":
    main()
