# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""CPU routing contracts for the layer-major SGLang ReplaySSM ring."""

from types import SimpleNamespace

import pytest
import torch

from atom.plugin.sglang.attention_backend import gdn_replayssm as plugin


class Pool:
    def __init__(self):
        # Model layer IDs and pool indices intentionally have different orders.
        self.mamba_map = {17: 2, 3: 0, 8: 1}
        self.reads = []
        self.mamba_pool = SimpleNamespace(
            mamba_cache=SimpleNamespace(temporal=torch.zeros(3, 5, 2, 3, 4))
        )

    def mamba2_layer_index(self, layer):
        self.reads.append(layer)
        return self.mamba_map[layer]


@pytest.fixture
def routing(monkeypatch):
    calls = []
    ops = SimpleNamespace(
        flush_threshold_ok=lambda cap, window: cap >= 2 * window,
        replayssm_flush_wait=lambda: "wait",
        replayssm_materialize=lambda *args: calls.append(args),
    )
    monkeypatch.setattr(plugin, "_replay_ops", lambda: ops)
    monkeypatch.setattr(plugin, "install_sglang_replayssm_commit", lambda: None)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setenv("ATOM_REPLAYSSM_CACHE_LEN", "8")
    plugin.reset_replay_runtime_for_tests()
    yield calls
    plugin.reset_replay_runtime_for_tests()


def prepare(pool, layer=17):
    return plugin.prepare_layer(
        layer,
        pool,
        num_v_heads=2,
        head_k_dim=3,
        head_v_dim=4,
        max_query_len=4,
        activation=torch.empty(1, dtype=torch.bfloat16),
    )


def test_layer_views_follow_pool_index_and_stay_stable(routing, monkeypatch):
    pool = Pool()
    first, second = prepare(pool, 17), prepare(pool, 3)
    runtime = plugin.replay_runtime()
    assert runtime.layer_major_bufs[0].shape == (3, 5, 2, 8, 3)
    assert runtime.layer_major_bufs[1].shape == (3, 5, 2, 8, 4)
    assert first[0].data_ptr() == runtime.layer_major_bufs[0][2].data_ptr()
    assert second[0].data_ptr() == runtime.layer_major_bufs[0][0].data_ptr()
    first[3][0, 0] = 1
    assert second[3][0, 0] == 0
    assert first[4] is second[4] is runtime.write_pos
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    with monkeypatch.context() as capture:
        capture.setattr(
            torch, "zeros", lambda *a, **kw: pytest.fail("capture allocated")
        )
        again = prepare(pool, 17)
    assert all(a is b for a, b in zip(first[:5], again[:5]))
    assert not pool.reads  # The caller already waited on its layer cache.


@pytest.mark.parametrize("capturing", [False, True])
def test_materialize_rows_offsets_padding_and_readiness(
    routing, monkeypatch, capturing
):
    pool = Pool()
    for layer in pool.mamba_map:
        prepare(pool, layer)
    runtime = plugin.replay_runtime()
    runtime.write_pos.copy_(torch.tensor([0, 1, 2, 3, 4]))
    pool.reads.clear()
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: capturing)
    # Strided metadata and negative pad IDs must survive the layer offsets.
    src = torch.tensor([2, 99, -1, 99, 0, 99], dtype=torch.int32)[::2]
    dst = torch.tensor([4, 99, 1, 99, -1, 99], dtype=torch.int64)[::2]
    steps = torch.tensor([1, 99, 2, 99, -1, 99], dtype=torch.int32)[::2]
    plugin._materialize_track_states(
        SimpleNamespace(req_to_token_pool=pool), src, dst, steps
    )
    assert len(routing) == 1
    assert pool.reads == [17, 3, 8]
    ckpt, bk, bu, bg, cursor, got_src, got_dst, got_steps, window = routing[0]
    assert ckpt.shape == (15, 2, 3, 4)
    assert bk.shape == (15, 2, 8, 3)
    assert bu.shape == (15, 2, 8, 4)
    assert bg.shape == (15, 2, 8)
    for flat, full in zip(
        (ckpt, bk, bu, bg),
        (pool.mamba_pool.mamba_cache.temporal, *runtime.layer_major_bufs[:3]),
    ):
        assert flat.data_ptr() == full.data_ptr()
    assert cursor.tolist() == [0, 1, 2, 3, 4, 0, 1, 2, 3, 4, 0, 1, 2, 3, 4]
    assert got_src.tolist() == [2, -1, 0, 7, -1, 5, 12, -1, 10]
    assert got_dst.tolist() == [4, 1, -1, 9, 6, -1, 14, 11, -1]
    assert got_steps.tolist() == [1, 2, -1, 1, 2, -1, 1, 2, -1]
    assert window == 4
    assert all(t.is_contiguous() for t in (cursor, got_src, got_dst, got_steps))
    # A live state replacement must be read from the pool at the next commit.
    replacement = torch.ones_like(pool.mamba_pool.mamba_cache.temporal)
    pool.mamba_pool.mamba_cache.temporal = replacement
    plugin._materialize_track_states(
        SimpleNamespace(req_to_token_pool=pool), src, dst, steps
    )
    assert routing[1][0].data_ptr() == replacement.data_ptr()


def test_empty_or_unallocated_ring_does_not_launch(routing):
    pool = Pool()
    linear = SimpleNamespace(req_to_token_pool=pool)
    ids = torch.tensor([0], dtype=torch.int32)
    plugin._materialize_track_states(linear, ids, ids, ids)
    prepare(pool)
    pool.reads.clear()
    plugin._materialize_track_states(linear, ids[:0], ids[:0], ids[:0])
    assert not routing
    assert not pool.reads


def test_changed_layout_is_rejected_after_allocation(routing):
    pool = Pool()
    prepare(pool)
    pool.mamba_pool.mamba_cache.temporal = torch.zeros(3, 6, 2, 3, 4)
    with pytest.raises(RuntimeError, match="layout changed"):
        prepare(pool)
