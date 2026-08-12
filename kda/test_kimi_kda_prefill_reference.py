"""Correctness tests for the Kimi-K3 KDA prefill reference.

These run on CPU in a few seconds at a small config. They exist because the
benchmark's `allocate_parameters` uses constant weights, under which whole
classes of bug — decaying the wrong state axis, transposing a head reshape —
produce bit-identical output. Every test here uses random weights instead, and
`test_oracle_is_sensitive_to_channel_permutation` proves the comparison would
actually notice.

The oracle below is a deliberately independent float64 transcription of the
layer: plain numpy, plain Python loop over time, no shared helpers with the
implementation. Agreement between the two is evidence; sharing code would not be.

Run:  .venv/bin/python -m pytest kda/ -q
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

# Comparing an fp32 implementation against an fp64 oracle needs x64 enabled.
# This is process-global, so it must happen before any array is created.
jax.config.update("jax_enable_x64", True)

from kimi_kda_prefill_reference import (  # noqa: E402
    KIMI_K3,
    KDAConfig,
    build_kda_fn,
    causal_short_conv_silu,
    gated_rms_norm,
    kda_decay,
    kda_recurrence,
    l2_normalize,
)

# The recurrence follows `state_dtype`, but the surrounding ops (l2_normalize,
# kda_log_decay, gated_rms_norm) cast to fp32 regardless of the config dtype.
# fp32 eps is ~1.2e-7, so that is the floor for any comparison against fp64.
FP32_TOL = 1e-6


# ============================================================================
# float64 numpy oracle
# ============================================================================


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def _silu(x):
    return x * _sigmoid(x)


def numpy_kda_prefill(x, p, cfg):
    """Independent float64 transcription of one KDA layer."""
    heads, dim, conv = cfg.num_heads, cfg.head_dim, cfg.conv_size
    batch, seq, _ = x.shape
    shape = (batch, seq, heads, dim)

    def short_conv(h, w):
        padded = np.pad(h, ((0, 0), (conv - 1, 0), (0, 0)))
        return _silu(sum(padded[:, t : t + seq, :] * w[t] for t in range(conv)))

    def l2(z):
        return z / np.sqrt((z * z).sum(-1, keepdims=True) + cfg.l2_norm_eps)

    q = l2(short_conv(x @ p["w_q"], p["conv_q"]).reshape(shape))
    k = l2(short_conv(x @ p["w_k"], p["conv_k"]).reshape(shape))
    v = short_conv(x @ p["w_v"], p["conv_v"]).reshape(shape)

    g = ((x @ p["w_f_a"]) @ p["w_f_b"]).reshape(shape)
    rate = np.exp(p["A_log"])[None, None, :, None]
    alpha = np.exp(
        cfg.gate_lower_bound * _sigmoid(rate * (g + p["dt_bias"][None, None]))
    )
    beta = _sigmoid(x @ p["w_beta"])

    state = np.zeros((batch, heads, dim, dim))
    outputs = []
    for t in range(seq):
        decayed = state * alpha[:, t][..., :, None]
        predicted = np.einsum("bhd,bhdv->bhv", k[:, t], decayed)
        delta = beta[:, t][..., None] * (v[:, t] - predicted)
        state = decayed + k[:, t][..., :, None] * delta[..., None, :]
        outputs.append(np.einsum("bhd,bhdv->bhv", q[:, t], state) * cfg.scale)
    o = np.stack(outputs, 1)

    gate = (x @ p["w_output_gate"]).reshape(shape)
    inv_rms = 1.0 / np.sqrt((o * o).mean(-1, keepdims=True) + cfg.rms_norm_eps)
    o = o * inv_rms * p["norm_weight"] * _sigmoid(gate)

    return o.reshape(batch, seq, heads * dim) @ p["w_o"]


# ============================================================================
# Fixtures
# ============================================================================

BATCH, SEQ = 2, 12


@pytest.fixture(scope="module")
def config():
    """Kimi-K3's structure at a size that runs on CPU in milliseconds."""
    return KDAConfig(
        hidden_size=64,
        num_heads=3,
        head_dim=8,
        dtype=jnp.float64,
        state_dtype=jnp.float64,
    )


@pytest.fixture(scope="module")
def params(config):
    rng = np.random.default_rng(0)
    hidden, proj = config.hidden_size, config.projection_size
    heads, dim = config.num_heads, config.head_dim

    def r(*shape):
        return rng.standard_normal(shape) * 0.5

    return {
        "w_q": r(hidden, proj),
        "w_k": r(hidden, proj),
        "w_v": r(hidden, proj),
        "conv_q": r(config.conv_size, proj),
        "conv_k": r(config.conv_size, proj),
        "conv_v": r(config.conv_size, proj),
        "w_f_a": r(hidden, dim),
        "w_f_b": r(dim, proj),
        "w_beta": r(hidden, heads),
        "w_output_gate": r(hidden, proj),
        "w_o": r(proj, hidden),
        "A_log": r(heads),
        "dt_bias": r(heads, dim),
        "norm_weight": r(dim),
    }


@pytest.fixture(scope="module")
def x(config):
    rng = np.random.default_rng(1)
    return rng.standard_normal((BATCH, SEQ, config.hidden_size)) * 0.5


def rel_err(actual, expected):
    return float(
        np.max(np.abs(np.asarray(actual, np.float64) - expected))
        / max(np.max(np.abs(expected)), 1e-30)
    )


# ============================================================================
# End-to-end
# ============================================================================


def test_matches_numpy_oracle(config, params, x):
    """The whole layer agrees with an independent float64 transcription."""
    actual = build_kda_fn(config)(jnp.asarray(x), _to_jax(params))
    assert rel_err(actual, numpy_kda_prefill(x, params, config)) < FP32_TOL


def test_oracle_is_sensitive_to_channel_permutation(config, params, x, monkeypatch):
    """Guard against a vacuous oracle comparison.

    Permuting which alpha channel decays which state row is a no-op under the
    benchmark's constant weights. With random weights it must be caught, or
    `test_matches_numpy_oracle` proves nothing.
    """
    import kimi_kda_prefill_reference as module

    original = module.kda_recurrence

    def permuted_decay(q, k, v, alpha, beta, **kwargs):
        return original(q, k, v, alpha[..., ::-1], beta, **kwargs)

    monkeypatch.setattr(module, "kda_recurrence", permuted_decay)
    # Rebuild so jit retraces against the patched global.
    corrupted = build_kda_fn(config)(jnp.asarray(x), _to_jax(params))

    assert rel_err(corrupted, numpy_kda_prefill(x, params, config)) > 1e-3


def test_aot_compile_matches_eager(config, params, x):
    """The benchmark runs the AOT path, so it must agree with the jit path."""
    fn = build_kda_fn(config)
    jx, jp = jnp.asarray(x), _to_jax(params)

    eager = fn(jx, jp)
    compiled = fn.lower(jx, jp).compile()

    assert np.array_equal(np.asarray(compiled(jx, jp)), np.asarray(eager))


def test_bfloat16_config_runs_and_is_finite(params, x):
    """Default dtypes: bf16 activations over an fp32 state."""
    config = KDAConfig(hidden_size=64, num_heads=3, head_dim=8)
    fp32_params = {"A_log", "dt_bias", "norm_weight"}
    jp = {
        name: jnp.asarray(v, jnp.float32 if name in fp32_params else jnp.bfloat16)
        for name, v in params.items()
    }

    y = build_kda_fn(config)(jnp.asarray(x, jnp.bfloat16), jp)

    assert y.dtype == jnp.bfloat16
    assert y.shape == (BATCH, SEQ, config.hidden_size)
    assert bool(jnp.isfinite(y).all())


# ============================================================================
# Components
# ============================================================================


def test_l2_normalize_gives_unit_rows():
    rng = np.random.default_rng(2)
    z = rng.standard_normal((4, 5, 16))

    norms = np.linalg.norm(np.asarray(l2_normalize(jnp.asarray(z), 1e-12)), axis=-1)

    assert np.allclose(norms, 1.0, atol=FP32_TOL)


def test_short_conv_tap_order_matches_conv1d():
    """`weight[K-1]` must multiply the current token, as in `nn.Conv1d`.

    A single-token sequence sees only the last tap; the earlier ones land on
    the zero padding.
    """
    channels, kernel = 6, 4
    taps = np.arange(1, kernel + 1, dtype=float)[:, None]
    weight = jnp.asarray(taps * np.ones(channels))

    y = causal_short_conv_silu(jnp.ones((1, 1, channels)), weight)

    expected = float(kernel) / (1.0 + np.exp(-float(kernel)))  # silu(4)
    assert np.allclose(np.asarray(y), expected, atol=FP32_TOL)


def test_short_conv_is_causal():
    """Changing token t must not alter any output before t."""
    rng = np.random.default_rng(3)
    z = rng.standard_normal((1, 7, 5))
    weight = jnp.asarray(rng.standard_normal((4, 5)))

    baseline = np.asarray(causal_short_conv_silu(jnp.asarray(z), weight))
    z[:, 4, :] += 10.0
    perturbed = np.asarray(causal_short_conv_silu(jnp.asarray(z), weight))

    assert np.allclose(baseline[:, :4], perturbed[:, :4], atol=FP32_TOL)
    assert not np.allclose(baseline[:, 4], perturbed[:, 4])


def test_kda_decay_respects_lower_bound():
    """alpha = exp(log_alpha) with log_alpha in (lower_bound, 0)."""
    rng = np.random.default_rng(4)
    g = jnp.asarray(rng.standard_normal((2, 6, 3, 8)) * 20.0)  # saturate sigmoid
    A_log = jnp.asarray(rng.standard_normal(3))
    dt_bias = jnp.asarray(rng.standard_normal((3, 8)))

    alpha = np.asarray(kda_decay(g, A_log, dt_bias, KIMI_K3.gate_lower_bound))

    assert alpha.min() >= np.exp(KIMI_K3.gate_lower_bound) - FP32_TOL
    assert alpha.max() <= 1.0


def test_gated_rms_norm_normalizes_before_gating():
    """FLA's FusedRMSNormGated gates *after* normalizing.

    Mamba-2's RMSNormGated does the opposite, and the two are easy to confuse
    when porting. Check against both orderings explicitly: one must match and
    the other must not.
    """
    rng = np.random.default_rng(5)
    z = rng.standard_normal((2, 3, 4, 8))
    gate = rng.standard_normal((2, 3, 4, 8))
    weight = rng.standard_normal(8)
    eps = 1e-12

    def rms_normalize(u):
        return u / np.sqrt((u * u).mean(-1, keepdims=True) + eps)

    norm_then_gate = rms_normalize(z) * weight * _sigmoid(gate)
    gate_then_norm = rms_normalize(z * _sigmoid(gate)) * weight

    actual = gated_rms_norm(jnp.asarray(z), jnp.asarray(gate), jnp.asarray(weight), eps)

    assert rel_err(actual, norm_then_gate) < FP32_TOL
    assert rel_err(actual, gate_then_norm) > 1e-3


def test_recurrence_writes_then_reads_a_single_pair():
    """With alpha=1 and beta=1 the delta rule stores v exactly at unit q=k.

    One token, so there is nothing to interfere: the state becomes k v^T and
    reading it with q = k returns v, up to the 1/sqrt(D) output scale.
    """
    dim = 8
    k = np.zeros((1, 1, 1, dim))
    k[..., 0] = 1.0  # unit key, so k^T k = 1
    v = np.arange(1, dim + 1, dtype=float).reshape(1, 1, 1, dim)

    o, state = kda_recurrence(
        jnp.asarray(k),
        jnp.asarray(k),
        jnp.asarray(v),
        jnp.ones((1, 1, 1, dim)),
        jnp.ones((1, 1, 1)),
        scale=1.0,
        state_dtype=jnp.float64,
        out_dtype=jnp.float64,
    )

    assert np.allclose(np.asarray(o), v, atol=FP32_TOL)
    assert state.shape == (1, 1, dim, dim)


def test_alpha_decays_the_key_axis_of_the_state():
    """alpha must scale the state's key axis, not its value axis.

    Write a single k/v pair, then decay for one more step with a per-channel
    alpha. The stored state is k v^T, so decaying the key axis scales row j by
    alpha[j]; decaying the value axis would scale column j instead. Those give
    different states whenever alpha varies across channels.
    """
    dim = 4
    k = np.zeros((1, 2, 1, dim))
    k[:, 0, :, 0] = 1.0  # write with e_0 at t=0
    v = np.zeros((1, 2, 1, dim))
    v[:, 0] = np.arange(1, dim + 1)

    alpha = np.ones((1, 2, 1, dim))
    alpha[:, 1] = np.array([0.1, 0.2, 0.3, 0.4])  # decay-only step at t=1
    beta = np.zeros((1, 2, 1))
    beta[:, 0] = 1.0  # write at t=0, write nothing at t=1

    _, state = kda_recurrence(
        jnp.asarray(k),
        jnp.asarray(k),
        jnp.asarray(v),
        jnp.asarray(alpha),
        jnp.asarray(beta),
        scale=1.0,
        state_dtype=jnp.float64,
        out_dtype=jnp.float64,
    )

    expected = np.zeros((dim, dim))
    expected[0] = np.arange(1, dim + 1) * 0.1  # row 0 scaled by alpha[0]
    assert np.allclose(np.asarray(state)[0, 0], expected, atol=FP32_TOL)


def test_zero_beta_writes_nothing_into_the_state():
    """beta=0 disables the delta-rule write, leaving the state untouched."""
    rng = np.random.default_rng(6)
    shape = (1, 5, 2, 4)
    q = k = jnp.asarray(rng.standard_normal(shape))
    v = jnp.asarray(rng.standard_normal(shape))

    o, state = kda_recurrence(
        q,
        k,
        v,
        jnp.full(shape, 0.5),
        jnp.zeros(shape[:3]),  # beta = 0
        scale=1.0,
        state_dtype=jnp.float64,
        out_dtype=jnp.float64,
    )

    assert np.allclose(np.asarray(state), 0.0)
    assert np.allclose(np.asarray(o), 0.0)


# ============================================================================
# Shapes
# ============================================================================


def test_kimi_k3_config_matches_published_values():
    """Regression guard on the numbers taken from Kimi-K3's config.json."""
    assert (KIMI_K3.hidden_size, KIMI_K3.num_heads, KIMI_K3.head_dim) == (7168, 96, 128)
    assert KIMI_K3.projection_size == 12288
    assert KIMI_K3.conv_size == 4
    assert KIMI_K3.gate_lower_bound == -5.0
    assert KIMI_K3.rms_norm_eps == 1e-5


def _to_jax(params):
    return {name: jnp.asarray(v) for name, v in params.items()}
