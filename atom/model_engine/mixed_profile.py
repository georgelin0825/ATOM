# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Startup profiling of real V4 attention with a small, temporary KV pool."""

import logging
import math
from array import array

import numpy as np
import torch

from atom.model_engine.block_manager import draft_kv_lookahead
from atom.model_engine.kv_block import STATE_SLOT_CLASS
from atom.model_engine.mixed_budget import decode_seats, prefill_floor
from atom.model_engine.scheduler import ScheduledBatch
from atom.model_engine.sequence import Sequence, SequenceType

logger = logging.getLogger("atom")


class _ProfileTokens:
    """Read-only zero history; materialize only the scheduled token window."""

    def __init__(self, length):
        self.length = length

    def __len__(self):
        return self.length

    def __getitem__(self, index):
        if isinstance(index, slice):
            return array("i", [0]) * len(range(*index.indices(self.length)))
        if not -self.length <= index < self.length:
            raise IndexError(index)
        return 0


def mixed_profile_shapes(
    token_budget: int, max_seqs: int, width: int, max_model_len: int
):
    """Cover prefill-heavy, balanced and decode-heavy token layouts."""
    if max_seqs < 2 or token_budget <= width:
        return []
    floor = prefill_floor(token_budget)
    decodes = {
        1,
        min(max_seqs - 1, max(1, token_budget // (2 * width))),
        decode_seats(token_budget, max_seqs, width, prefill=floor),
        # A short prefill leaves its unused token budget to more decode rows.
        decode_seats(token_budget, max_seqs, width),
    }
    return [
        (min(token_budget - n * width, (max_seqs - n) * max_model_len), n, width)
        for n in sorted(decodes)
        if n > 0
    ]


def _profile_spec_tokens(runner):
    drafter = getattr(runner, "drafter", None)
    return 0 if drafter is None else drafter.mtp_k


def mixed_profile_growth_shapes(token_budget, max_seqs, width, max_model_len):
    """Grow mixed outputs near the token limit without exceeding scheduling limits."""
    if max_seqs < 2 or token_budget <= width or max_model_len < 1:
        return []
    # Sixteen small increases exercise allocation history rather than only the
    # largest live shape. Charge every decode request its full draft width.
    stride = max(1, 16 // width)
    max_decode = min(max_seqs - 1, (token_budget - 1) // width, 16 * stride)
    prefill = min(
        token_budget - max_decode * width,
        (max_seqs - max_decode) * max_model_len,
    )
    counts = sorted({*range(stride, max_decode + 1, stride), max_decode})
    return [(prefill, 0, width)] + [(prefill, n, width) for n in counts]


def _profile_lookahead(runner):
    spec = runner.config.speculative_config
    return draft_kv_lookahead(
        _profile_spec_tokens(runner),
        block_drafter=spec is not None and spec.use_dspark(),
    )


def _batch(runner, prefill_tokens, decode_seqs, width, *, long_context):
    """Valid addresses, with shared read-only zero pages for old KV history.

    Current writes receive private pages and state slots. History values do
    not affect allocation sizes, so they need no model-length KV allocation.
    """
    config = runner.config
    block = runner.block_size
    full_q = _profile_spec_tokens(runner) + 1
    lookahead = _profile_lookahead(runner)
    max_len = config.max_model_len - lookahead
    prefill_lens = []
    while prefill_tokens:
        n = min(prefill_tokens, max_len)
        prefill_lens.append(n)
        prefill_tokens -= n
    lengths = prefill_lens + [width] * decode_seqs
    if len(lengths) > config.max_num_seqs:
        raise ValueError("mixed profile exceeds max_num_seqs")
    seqs = {}
    next_page = 1
    slots_per_req = runner.pool_plan.entries_per_req[STATE_SLOT_CLASS]
    for row, n in enumerate(lengths):
        prefill = row < len(prefill_lens)
        # One row in each segment reaches the context limit. Keep the other
        # histories short: replaying max_seqs * max_model_len keys is needless
        # work for a profile. Query/sequence counts stay at their full shapes;
        # the decode logits plane is already persistent and in the baseline.
        long_row = long_context and row in (0, len(prefill_lens))
        context = max_len if long_row else min(max_len, max(n, 8192))
        seq = Sequence([0], block_size=block, has_per_req_cache=True)
        seq.token_ids = _ProfileTokens(context)
        seq.num_tokens = seq.num_prompt_tokens = seq.num_finalized_tokens = context
        seq.type = SequenceType.PREFILL if prefill else SequenceType.DECODE
        seq.num_cached_tokens = context - n if prefill else context - full_q
        seq.state_slots = list(range(row * slots_per_req, (row + 1) * slots_per_req))
        n_pages = math.ceil((context + lookahead) / block)
        # At most n + width tokens can write, including a partial first page.
        write_tokens = n if prefill else full_q
        write_pages = min(n_pages, math.ceil((write_tokens + lookahead) / block) + 1)
        seq.block_table = [0] * (n_pages - write_pages) + list(
            range(next_page, next_page + write_pages)
        )
        next_page += write_pages
        seqs[seq.id] = seq
    batch = ScheduledBatch(
        seqs,
        lengths,
        sum(lengths),
        total_tokens_num_prefill=sum(prefill_lens),
        total_tokens_num_decode=decode_seqs * width,
        total_seqs_num=len(lengths),
        total_seqs_num_prefill=len(prefill_lens),
        total_seqs_num_decode=decode_seqs,
        num_spec_step=full_q - 1 if decode_seqs else 0,
        scheduled_spec_decode_tokens={
            s.id: np.zeros(full_q - 1, dtype=np.int32)
            for s in seqs.values()
            if s.type is SequenceType.DECODE
        },
        is_final_chunk=[True] * len(prefill_lens) + [False] * decode_seqs,
    )
    return batch, next_page


@torch.inference_mode()
def profile_mixed_memory(runner) -> tuple[int, int]:
    """Return (torch peak excluding scratch KV, non-torch peak) in bytes.

    This runs before graph capture or request admission, on every TP/DP rank.
    Unlike dummy warmup it executes attention, compressors, MoE and the draft.
    """
    width = _profile_spec_tokens(runner) + 1
    # q=1 can fit more requests than full-width verification. DSpark still
    # proposes K drafts per request, so that is a different workspace maximum.
    shapes = [
        shape
        for q in sorted({1, width}, reverse=True)
        for shape in mixed_profile_shapes(
            runner.warmup_max_tokens(),
            runner.config.max_num_seqs,
            q,
            runner.config.max_model_len - _profile_lookahead(runner),
        )
    ]
    if runner.config.enable_dp_attention:
        # Only a DP-unified decode enters the sharded logits head. Mixed
        # steps above cannot measure its full-vocabulary collective buffers.
        # Scheduling charges the full draft width even for a shorter verify.
        decode_bs = min(runner.config.max_num_seqs, runner.warmup_max_tokens() // width)
        if decode_bs:
            shapes.extend((0, decode_bs, q) for q in sorted({1, width}))
    if not shapes:
        return torch.cuda.max_memory_allocated(), 0
    sequences = [("short_extrema", False, shapes), ("long_extrema", True, shapes)]
    if runner.config.enable_dp_attention:
        growth = mixed_profile_growth_shapes(
            runner.warmup_max_tokens(),
            runner.config.max_num_seqs,
            width,
            runner.config.max_model_len - _profile_lookahead(runner),
        )
        if growth:
            alternating = [growth[0]]
            for shape in growth[1:]:
                alternating.extend((shape, (0, shape[1], width)))
            sequences.extend(
                (("growth", False, growth), ("alternating", False, alternating))
            )
    # Enough private pages for all current writes plus shared zero history.
    pages = (
        math.ceil(
            (runner.warmup_max_tokens() + runner.max_bs * width) / runner.block_size
        )
        + 2 * runner.max_bs
        + 1
    )
    baseline_peak = torch.cuda.max_memory_allocated()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    baseline = torch.cuda.memory_allocated()
    max_workspace = 0
    max_reserved_workspace = 0
    max_non_torch = 0
    with runner.attn_metadata_builder.temporary_profile_cache(pages):
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        fixed = torch.cuda.memory_allocated()
        metrics = runner.gpu_forward_metrics
        runner.gpu_forward_metrics = None
        try:
            for phase, long_context, sequence in sequences:
                if phase in ("growth", "alternating"):
                    # Start each allocation history from an empty free cache,
                    # then retain cached blocks throughout that sequence.
                    torch.cuda.synchronize()
                    torch.cuda.empty_cache()
                logger.info(
                    "mixed allocation profile: phase=%s steps=%d", phase, len(sequence)
                )
                for prefill, n_decode, q in sequence:
                    batch, needed = _batch(
                        runner, prefill, n_decode, q, long_context=long_context
                    )
                    if needed > pages:
                        raise RuntimeError(
                            f"mixed profile needs {needed} pages, allocated {pages}"
                        )
                    runner.tokenID_processor.clean()
                    torch.cuda.reset_peak_memory_stats()
                    # Fresh IDs have no confidence history to select q. Keep
                    # full-K verification outputs/KV/draft metadata and pass
                    # only the pure-decode forward width separately.
                    runner.forward(
                        batch, profile_query_width=q if prefill == 0 else None
                    )
                    torch.cuda.synchronize()
                    allocated = torch.cuda.max_memory_allocated()
                    reserved = torch.cuda.max_memory_reserved()
                    free, total = torch.cuda.mem_get_info()
                    max_non_torch = max(
                        max_non_torch,
                        total - free - torch.cuda.memory_reserved(),
                    )
                    # Budget live allocations, excluding the synthetic KV pool.
                    # Cached blocks left by previous shapes are diagnostic data;
                    # they are released below, not persistent model storage.
                    max_workspace = max(max_workspace, allocated - fixed)
                    max_reserved_workspace = max(
                        max_reserved_workspace, reserved - fixed
                    )
                    logger.info(
                        "mixed memory profile: prefill=%d decode=%dx%d "
                        "long_context=%s max_context=%d "
                        "total_context=%d "
                        "workspace_peak=%.2f GiB reserved_workspace=%.2f GiB",
                        prefill,
                        n_decode,
                        q,
                        long_context,
                        max(batch.context_lens),
                        sum(batch.context_lens),
                        (allocated - fixed) / (1 << 30),
                        (reserved - fixed) / (1 << 30),
                    )
                    del batch
        finally:
            runner.gpu_forward_metrics = metrics
            # Profiling uses synthetic request IDs. Drain their copies before
            # dropping the confidence generations the first real decode reads.
            torch.cuda.synchronize()
            runner.tokenID_processor.clean()
            drafter = getattr(runner, "drafter", None)
            if drafter is not None and drafter.verify_scheduler is not None:
                drafter.verify_scheduler.ell_by_req = {}
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    logger.info(
        "mixed memory profile complete: temporary KV released; "
        "resident_delta=%.2f GiB workspace_budget=%.2f GiB non_torch_peak=%.2f GiB "
        "reserved_workspace_peak=%.2f GiB (diagnostic only)",
        (torch.cuda.memory_allocated() - baseline) / (1 << 30),
        max_workspace / (1 << 30),
        max_non_torch / (1 << 30),
        max_reserved_workspace / (1 << 30),
    )
    return max(baseline_peak, baseline + max_workspace), max_non_torch


@torch.inference_mode()
def warmup_mixed_cache(runner):
    """Prime eager allocation shapes after serving KV and graphs are allocated.

    Retain the allocator cache for requests. Synthetic writes are cleared in
    place, so both KV capacity and graph-captured addresses remain unchanged.
    """
    if not runner.config.enable_mixed_prefill_decode:
        return
    pages = runner.pool_plan.paged_entries
    width = _profile_spec_tokens(runner) + 1
    growth = mixed_profile_growth_shapes(
        runner.warmup_max_tokens(),
        runner.config.max_num_seqs,
        width,
        runner.config.max_model_len - _profile_lookahead(runner),
    )
    if not growth:
        return
    # All ranks either prime or skip: a rank-local pool limit must not leave
    # its peers entering a forward collective alone. The last growth shape
    # needs the most private write pages; all pure decodes are smaller.
    _, needed = _batch(runner, *growth[-1], long_context=False)
    available = pages
    if torch.distributed.is_initialized():
        capacity = torch.tensor([pages], dtype=torch.int64, device=runner.device)
        torch.distributed.all_reduce(capacity, op=torch.distributed.ReduceOp.MIN)
        available = int(capacity.item())
    if needed > available:
        logger.warning(
            "Skipping mixed cache warmup: maximum-token shape needs %d KV "
            "pages, but the smallest serving pool has %d",
            needed,
            available,
        )
        return
    alternating = [growth[0]]
    for shape in growth[1:]:
        alternating.extend((shape, (0, shape[1], width)))
    metrics = runner.gpu_forward_metrics
    runner.gpu_forward_metrics = None
    # PP may already have fitted chunk overhead. Synthetic prefills must not
    # become runtime calibration samples or consume its first-request discard.
    chunking = runner._dynamic_chunking
    calibrator = chunking._calibrator
    chunking._calibrator = None
    cuda = torch.cuda
    cuda.synchronize()
    cuda.reset_peak_memory_stats()
    before = cuda.memory_stats()
    logger.info(
        "Post-KV cache warmup start: blocks=%d allocated=%.4f GiB "
        "reserved=%.4f GiB free=%.4f GiB retries=%d",
        pages,
        cuda.memory_allocated() / (1 << 30),
        cuda.memory_reserved() / (1 << 30),
        cuda.mem_get_info()[0] / (1 << 30),
        before["num_alloc_retries"],
    )
    try:
        # Prime the largest token-shaped allocations before the ascending sweep.
        # Smaller forwards can reuse those blocks instead of retaining a new
        # pair of projection/output blocks at every increase in token count.
        for phase, shapes in (
            ("largest_first", [growth[-1]]),
            ("growth", growth),
            ("alternating", alternating),
        ):
            for i, (prefill, n_decode, q) in enumerate(shapes):
                batch, _ = _batch(runner, prefill, n_decode, q, long_context=False)
                runner.tokenID_processor.clean()
                runner.forward(batch, profile_query_width=q if prefill == 0 else None)
                cuda.synchronize()
                stats = cuda.memory_stats()
                logger.info(
                    "Post-KV cache warmup step: phase=%s step=%d prefill=%d "
                    "decode=%dx%d allocated=%.4f GiB reserved=%.4f GiB "
                    "free=%.4f GiB retries=%d ooms=%d",
                    phase,
                    i,
                    prefill,
                    n_decode,
                    q,
                    cuda.memory_allocated() / (1 << 30),
                    cuda.memory_reserved() / (1 << 30),
                    cuda.mem_get_info()[0] / (1 << 30),
                    stats["num_alloc_retries"],
                    stats["num_ooms"],
                )
                del batch
    finally:
        cuda.synchronize()
        runner.tokenID_processor.clean()
        drafter = getattr(runner, "drafter", None)
        if drafter is not None and drafter.verify_scheduler is not None:
            drafter.verify_scheduler.ell_by_req = {}
        runner.attn_metadata_builder.reset_cache_after_capture()
        cuda.synchronize()
        runner.gpu_forward_metrics = metrics
        chunking._calibrator = calibrator
    after = cuda.memory_stats()
    logger.info(
        "Post-KV cache warmup complete: blocks=%d allocated=%.4f GiB "
        "reserved=%.4f GiB free=%.4f GiB retries_delta=%d ooms_delta=%d; "
        "allocator cache retained",
        runner.pool_plan.paged_entries,
        cuda.memory_allocated() / (1 << 30),
        cuda.memory_reserved() / (1 << 30),
        cuda.mem_get_info()[0] / (1 << 30),
        after["num_alloc_retries"] - before["num_alloc_retries"],
        after["num_ooms"] - before["num_ooms"],
    )
