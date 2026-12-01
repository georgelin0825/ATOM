# SPDX-License-Identifier: MIT
"""Fused history snapshot, RoPE/quantization and SWA commit for native prefill.

Requires contiguous positions per request, unique valid slots for live requests,
and a fixed-address cached boundary published before launch. Query and KV math
comes directly from the current source's RoPE helpers.
"""

import torch
import triton
import triton.language as tl

from atom.model_ops.blockscale_kernels.quantization import FP8_DTYPE
from atom.model_ops.deepseek_v41.rope_window import (
    _fp8_heads,
    _quantize_heads,
    _quantized_row,
    _snapshot_commit_prefill_row,
)


@triton.jit
def _prefill_stage_rope_commit(
    query,
    kv,
    cos,
    sin,
    positions,
    query_values,
    query_scales,
    history,
    history_scale,
    staged,
    staged_scale,
    current,
    current_scale,
    current_stride,
    current_scale_stride,
    batches,
    cu,
    slots,
    cached,
    kv_stride,
    tokens,
    HEADS: tl.constexpr,
    D: tl.constexpr,
    ROPE: tl.constexpr,
    RING: tl.constexpr,
    STAGE_ROWS: tl.constexpr,
    FP8_HEADS: tl.constexpr,
):
    pid = tl.program_id(0)
    QUERY_PROGRAMS: tl.constexpr = HEADS // FP8_HEADS
    query_end = tokens * QUERY_PROGRAMS
    is_query = pid < query_end
    token = tl.where(is_query, pid // QUERY_PROGRAMS, pid - query_end)
    position = tl.load(positions + token)
    if is_query:
        head_group = pid % QUERY_PROGRAMS
        row0 = token * HEADS + head_group * FP8_HEADS
        if FP8_HEADS > 1:
            _quantize_heads(
                query,
                query_values,
                query_scales,
                row0,
                position,
                cos,
                sin,
                FP8_HEADS,
                D,
                ROPE,
            )
        else:
            quantized, code, _ = _quantized_row(
                query + row0 * D, position, cos, sin, D, ROPE
            )
            tl.store(
                query_values + row0 * D + tl.arange(0, D), tl.reshape(quantized, (D,))
            )
            tl.store(query_scales + row0 * (D // 32) + tl.arange(0, D // 32), code)
    else:
        d = tl.arange(0, D)
        g = tl.arange(0, D // 32)
        quantized, code, _ = _quantized_row(
            kv + token * kv_stride, position, cos, sin, D, ROPE
        )
        tl.store(current + token * current_stride + d, tl.reshape(quantized, (D,)))
        tl.store(current_scale + token * current_scale_stride + g, code)
        _snapshot_commit_prefill_row(
            token,
            position,
            quantized,
            code,
            history,
            history_scale,
            staged,
            staged_scale,
            positions,
            batches,
            cu,
            slots,
            cached,
            D,
            RING,
            STAGE_ROWS,
        )


def prefill_rope_window(
    query,
    kv,
    cos,
    sin,
    positions,
    query_fp8,
    history,
    staged,
    batch_ids,
    cu,
    slots,
    cached_until,
    *,
    ring,
    rope_dim,
    stage_rows=16,
):
    """Produce all staged operands and commit final ring rows in one launch.

    All tensors and metadata are caller-owned. No allocation or H2D publication is
    performed here. The current KV starts after the full captured request capacity.
    This producer supports only the quantized native prefill path.
    """
    tokens, heads, dim = query.shape
    capacity = cu.numel() - 1
    assert tokens > 0 and heads > 0 and dim % 32 == 0
    assert slots.numel() >= capacity and cached_until.numel() >= capacity
    assert positions.numel() >= tokens and batch_ids.numel() >= tokens
    assert kv.shape == (tokens, dim) and kv.stride(-1) == 1
    assert query.is_contiguous() and stage_rows in (4, 8, 16)
    assert all(p.is_contiguous() for p in (*history, *staged, *query_fp8))
    assert all(p.dtype == torch.uint8 for p in (*history, *staged))
    assert query_fp8[0].dtype == FP8_DTYPE
    assert staged[0].shape == (capacity * ring + tokens, dim)
    assert staged[1].shape == (capacity * ring + tokens, dim // 32)
    fp8_heads = _fp8_heads(tokens, heads, query.device)
    current = staged[0][capacity * ring :].view(FP8_DTYPE)
    current_scale = staged[1][capacity * ring :]
    grid = tokens * (heads // fp8_heads + 1)
    return _prefill_stage_rope_commit[(grid,)](
        query,
        kv,
        cos,
        sin,
        positions,
        query_fp8[0],
        query_fp8[1].view(torch.uint8),
        *history,
        *staged,
        current,
        current_scale,
        current.stride(0),
        current_scale.stride(0),
        batch_ids,
        cu,
        slots,
        cached_until,
        kv.stride(0),
        tokens,
        HEADS=heads,
        D=dim,
        ROPE=rope_dim,
        RING=ring,
        STAGE_ROWS=stage_rows,
        FP8_HEADS=fp8_heads,
        num_warps=(
            2 if fp8_heads > 1 else max(1, dim * query.element_size() // (64 * 16))
        ),
    )
