#!/usr/bin/env python3
"""Kimi-K3 KDA prefill, chunked (WY / UT transform) — JAX reference.

Same layer as `kimi_kda_prefill_reference.py`, but the core recurrence runs
chunk-wise instead of token-wise. This is the formulation Moonshot/FLA's
production kernel uses, and the one worth profiling: sequential depth drops
from S to S/64, and the state update becomes matmuls the MXU can actually use.

Everything outside the core — projections, short conv, L2 norm, gate, gated
RMSNorm, output projection — is imported unchanged from the reference module,
as is the whole profiling harness.

Derivation
----------
Per-token, with state S_t of shape [D_k, D_v] and alpha_t a per-channel decay:

    S_t = Diag(alpha_t) S_{t-1} + beta_t k_t (v_t - (Diag(alpha_t) S_{t-1})^T k_t)^T

Write g_i for the cumulative log decay from the chunk start, inclusive of i, and
work in the frame S~_i = Diag(exp(g_i))^-1 S_i. The decay drops out and what is
left is a plain delta rule, so the whole chunk collapses to one triangular
solve. With S0 the state entering the chunk, per chunk of length C:

    W[i]   = k_i * exp(g_i)                              read key,  <= |k|
    M[i,j] = <q_i or k_i, k_j> weighted by exp(g_i-g_j)  j < i  (strictly lower)
    T      = (I + Diag(beta) M)^-1 Diag(beta) (V - W S0)  the WY transform
    O[i]   = q_i exp(g_i) S0 + sum_{j<=i} N[i,j] T[j]
    S_next = S0 * exp(g_{C-1}) + sum_i (k_i exp(g_{C-1}-g_i)) T[i]^T

Numerics
--------
Every exponent above has the form g_i - g_j with i >= j, hence <= 0. The catch
is that M and N do not factor into a single matmul: the weight exp(g_i - g_j)
depends on the channel d, so pulling it apart needs exp(g_i) * exp(-g_j), and
exp(-g_j) reaches exp(64 * 5) = exp(320) over a chunk — far past fp32's exp
limit of ~88. FLA never forms exp(-g) for this reason.

The fix here is a second level of blocking. Rows of sub-chunk p are referenced
to g at the *start* of that sub-chunk, which bounds both factors by
exp(sub_chunk * |gate_lower_bound|) = exp(80), inside fp32 range, while columns
in earlier sub-chunks stay <= 1. Everything remains a matmul. `SUB_CHUNK = 16`
is the largest value that fits; see `_check_exponent_range`.
"""

from __future__ import annotations

import functools
from pathlib import Path

import jax
import jax.numpy as jnp
from jax import lax
from kimi_kda_prefill_reference import (
    KIMI_K3,
    build_arg_parser,
    causal_short_conv_silu,
    check_backend,
    gated_rms_norm,
    kda_log_decay,
    l2_normalize,
    run_experiment,
)

# Chunk length of the outer recurrence. 64 matches FLA's `BT`.
CHUNK_SIZE = 64

# Inner blocking used only to keep exponents in range; see the module docstring.
SUB_CHUNK = 16

# jnp.exp overflows fp32 a little above this.
FP32_EXP_LIMIT = 88.0


def _check_exponent_range(sub_chunk, chunk_size, lower_bound):
    """Reject configurations where the intra-chunk exponentials would overflow.

    Worst case a channel decays at `lower_bound` every token, so within a
    sub-chunk the cumulative log decay spans `sub_chunk * |lower_bound|`. Both
    the row and column rescalings are bounded by exp of that.
    """
    if chunk_size % sub_chunk:
        raise ValueError(
            f"chunk_size {chunk_size} must be a multiple of sub_chunk {sub_chunk}"
        )

    span = sub_chunk * abs(lower_bound)
    if span >= FP32_EXP_LIMIT:
        raise ValueError(
            f"sub_chunk {sub_chunk} with gate lower bound {lower_bound} spans "
            f"exp({span:.0f}), which overflows fp32 (limit exp({FP32_EXP_LIMIT:.0f})). "
            f"Use sub_chunk <= {int(FP32_EXP_LIMIT // abs(lower_bound))}."
        )


# ============================================================================
# Intra-chunk pairwise scores
# ============================================================================


def _decayed_pairwise(row_x, col_k, g, g_ref, sub_chunk):
    """P[i, j] = sum_d row_x[i,d] * col_k[j,d] * exp(g[i,d] - g[j,d]).

    Valid for j <= i, which is all the caller ever masks in. Entries with j past
    the end of i's sub-chunk are returned as zero; the rest of the upper
    triangle is finite but meaningless and must be masked by the caller.

    Args:
        row_x: [B, H, C, D] left factor (q for the output matrix, k for WY).
        col_k: [B, H, C, D] right factor, always k.
        g: [B, H, C, D] cumulative log decay within the chunk, inclusive, <= 0.
        g_ref: [B, H, P, D] cumulative log decay at each sub-chunk start.
        sub_chunk: rows per block, P = C // sub_chunk blocks.

    Returns:
        [B, H, C, C]
    """
    batch, heads, chunk, dim = col_k.shape
    blocks = chunk // sub_chunk

    # Rows of block p referenced to that block's start: exponent in [-span, 0].
    rows = row_x.reshape(batch, heads, blocks, sub_chunk, dim) * jnp.exp(
        g.reshape(batch, heads, blocks, sub_chunk, dim) - g_ref[:, :, :, None, :]
    )

    # Columns rescaled once per row-block. Columns past the block end can carry
    # an arbitrarily large exponent, so drop them before exp() rather than
    # masking inf afterwards, which would give inf * 0 = NaN.
    block_end = (jnp.arange(blocks) + 1) * sub_chunk
    visible = jnp.arange(chunk)[None, :] < block_end[:, None]  # [P, C]

    col_arg = jnp.where(
        visible[None, None, :, :, None],
        g_ref[:, :, :, None, :] - g[:, :, None, :, :],
        -jnp.inf,
    )
    cols = col_k[:, :, None, :, :] * jnp.exp(col_arg)  # [B, H, P, C, D]

    scores = jnp.einsum(
        "bhpid,bhpjd->bhpij", rows, cols, precision=lax.Precision.HIGHEST
    )
    return scores.reshape(batch, heads, chunk, chunk)


# ============================================================================
# Chunked KDA recurrence
# ============================================================================


def kda_chunked(
    q, k, v, log_alpha, beta, *, scale, chunk_size, sub_chunk, state_dtype, out_dtype
):
    """Chunk-wise delta-rule linear attention with a diagonal forget gate.

    Mathematically identical to `kimi_kda_prefill_reference.kda_recurrence`, but
    scans over S/chunk_size chunks instead of S tokens.

    Args:
        q, k, v: [B, S, H, D]
        log_alpha: [B, S, H, D] per-channel log decay, <= 0.
        beta: [B, S, H] delta-rule step size.
        scale: output scale.
        chunk_size: tokens per chunk.
        sub_chunk: inner blocking for the pairwise matrices.
        state_dtype: dtype of the carried state.
        out_dtype: dtype of the returned outputs.

    Returns:
        (outputs [B, S, H, D], final_state [B, H, D, D])
    """
    batch, seq_len, heads, head_dim = q.shape

    if seq_len % chunk_size:
        raise ValueError(
            f"sequence length {seq_len} must be a multiple of chunk size "
            f"{chunk_size}; pad the input or pass a different --chunk."
        )
    n_chunks = seq_len // chunk_size

    def to_chunks(a):
        """[B, S, H, ...] -> [n_chunks, B, H, C, ...] so scan can walk chunks."""
        if a.ndim == 4:
            reshaped = a.reshape(batch, n_chunks, chunk_size, heads, a.shape[-1])
            return jnp.transpose(reshaped, (1, 0, 3, 2, 4))
        reshaped = a.reshape(batch, n_chunks, chunk_size, heads)
        return jnp.transpose(reshaped, (1, 0, 3, 2))

    # Causal masks over the chunk. M excludes the diagonal because t_i is built
    # from the state *before* i; N includes it because o_i reads the state after.
    rows = jnp.arange(chunk_size)[:, None]
    cols = jnp.arange(chunk_size)[None, :]
    strictly_lower = cols < rows
    lower = cols <= rows
    # The chunk math runs in the state's dtype throughout, so the triangular
    # solve sees a single dtype and `state_dtype` can widen as well as narrow.
    identity = jnp.eye(chunk_size, dtype=state_dtype)

    def step(state, xs):
        q_c, k_c, v_c, log_alpha_c, beta_c = (a.astype(state_dtype) for a in xs)

        # Cumulative log decay within the chunk, inclusive of each position.
        g = jnp.cumsum(log_alpha_c, axis=-2)
        g_ref = (g - log_alpha_c)[:, :, ::sub_chunk, :]  # exclusive, at block starts
        decay = jnp.exp(g)

        # Pairwise matrices. Both are bounded because every exponent is <= 0.
        kk = _decayed_pairwise(k_c, k_c, g, g_ref, sub_chunk)
        qk = _decayed_pairwise(q_c, k_c, g, g_ref, sub_chunk)
        wy = jnp.where(strictly_lower, kk, 0.0)
        qk = jnp.where(lower, qk, 0.0)

        # What the incoming state already predicts, read with the decayed keys.
        w = k_c * decay
        predicted = jnp.einsum(
            "bhck,bhkv->bhcv", w, state, precision=lax.Precision.HIGHEST
        )

        # WY transform: one unit-lower-triangular solve replaces C sequential
        # delta-rule steps. T[i] is the rank-1 update token i contributes.
        rhs = beta_c[..., None] * (v_c - predicted)
        tri = identity + beta_c[..., None] * wy
        t = lax.linalg.triangular_solve(
            tri, rhs, left_side=True, lower=True, unit_diagonal=True
        )

        # Output: the carried state read with decayed queries, plus the
        # intra-chunk contributions of every token up to and including i.
        o = jnp.einsum(
            "bhck,bhkv->bhcv", q_c * decay, state, precision=lax.Precision.HIGHEST
        ) + jnp.einsum("bhcj,bhjv->bhcv", qk, t, precision=lax.Precision.HIGHEST)

        # Carry the state to the chunk end. exp(g_last - g) <= 1 by construction.
        g_last = g[:, :, -1:, :]
        u = k_c * jnp.exp(g_last - g)
        new_state = jnp.exp(g_last)[:, :, 0][..., :, None] * state + jnp.einsum(
            "bhck,bhcv->bhkv", u, t, precision=lax.Precision.HIGHEST
        )

        return new_state.astype(state_dtype), (o * scale).astype(out_dtype)

    state0 = jnp.zeros((batch, heads, head_dim, head_dim), dtype=state_dtype)
    xs = tuple(to_chunks(a) for a in (q, k, v, log_alpha, beta))
    final_state, outputs = lax.scan(step, state0, xs)

    # [n_chunks, B, H, C, D] -> [B, S, H, D]
    outputs = jnp.transpose(outputs, (1, 0, 3, 2, 4))
    return outputs.reshape(batch, seq_len, heads, head_dim), final_state


# ============================================================================
# Layer
# ============================================================================


def _project_and_conv(x, weight, conv_weight, name):
    """Linear projection followed by the causal short conv, under named scopes."""
    with jax.named_scope(f"kda/{name}_projection"):
        projected = x @ weight

    with jax.named_scope(f"kda/{name}_short_conv"):
        return causal_short_conv_silu(projected, conv_weight)


def kimi_kda_prefill_chunked(x, params, *, config, chunk_size, sub_chunk):
    """One KDA layer with the chunked core. Prefill path: no cache, no mask.

    Args:
        x: [B, S, hidden_size] activations.
        params: parameter dict from `allocate_parameters`.
        config: the `KDAConfig` this layer was built for.
        chunk_size: tokens per chunk of the outer recurrence.
        sub_chunk: inner blocking for the intra-chunk pairwise matrices.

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
        log_alpha = kda_log_decay(
            g_raw, params["A_log"], params["dt_bias"], config.gate_lower_bound
        )

    # Delta-rule step size, one scalar per head: 7168 -> 96.
    with jax.named_scope("kda/beta_projection"):
        beta = jax.nn.sigmoid((x @ params["w_beta"]).astype(jnp.float32))

    with jax.named_scope("kda/core_chunked_scan"):
        o, _ = kda_chunked(
            q,
            k,
            v,
            log_alpha,
            beta,
            scale=config.scale,
            chunk_size=chunk_size,
            sub_chunk=sub_chunk,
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


def build_chunked_kda_fn(config, chunk_size=CHUNK_SIZE, sub_chunk=SUB_CHUNK):
    """Return `kimi_kda_prefill_chunked` jitted with its static config baked in."""
    _check_exponent_range(sub_chunk, chunk_size, config.gate_lower_bound)
    return jax.jit(
        functools.partial(
            kimi_kda_prefill_chunked,
            config=config,
            chunk_size=chunk_size,
            sub_chunk=sub_chunk,
        )
    )


# ============================================================================
# CLI
# ============================================================================


def main():
    parser = build_arg_parser(
        __doc__.splitlines()[0], default_outdir="kimi_kda_prefill_chunked"
    )
    parser.add_argument(
        "--chunk",
        type=int,
        default=CHUNK_SIZE,
        help=f"Tokens per chunk of the outer recurrence (default {CHUNK_SIZE}).",
    )
    parser.add_argument(
        "--sub-chunk",
        type=int,
        default=SUB_CHUNK,
        help=(
            "Inner blocking for the intra-chunk matrices. Only affects numerics "
            f"and matmul shapes, not results (default {SUB_CHUNK})."
        ),
    )
    args = parser.parse_args()

    check_backend(args.allow_cpu)

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    run_experiment(
        config=KIMI_K3,
        kda_fn=build_chunked_kda_fn(KIMI_K3, args.chunk, args.sub_chunk),
        batch=args.batch,
        seq_len=args.seq,
        warmup=args.warmup,
        iters=args.iters,
        profile=args.profile,
        requested_profile_iters=args.profile_iters,
        outdir=outdir,
        title="Kimi-K3 KDA Prefill (chunked WY) — JAX Reference",
        name="kda_prefill_chunked",
        extra_settings=[
            ("Chunk size", args.chunk),
            ("Sub-chunk size", args.sub_chunk),
            ("Chunks", f"{args.seq // args.chunk} sequential steps"),
        ],
    )


if __name__ == "__main__":
    main()
