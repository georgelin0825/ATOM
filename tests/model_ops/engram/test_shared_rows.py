# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Rows one process holds for others (`host_memory.share_rows`), and an Engram
table that reaches its runtime through the model's load."""

import itertools
import logging
import pickle
import subprocess
import sys
from types import SimpleNamespace
from typing import ClassVar

import numpy as np
import pytest
import torch
from aiter_stub import atom_without_aiter

from atom.model_ops.engram import host_memory, mapping
from atom.model_ops.engram.tables import HostEmbeddingTable


@pytest.fixture(autouse=True)
def _own_registries(monkeypatch):
    monkeypatch.setattr(host_memory, "_PAGE_RUNS", host_memory._PageRuns())
    monkeypatch.setattr(host_memory, "_SHARED", {})
    # registration through `torch.cuda.cudart` (scripted), not ROCr's lock
    monkeypatch.setattr(host_memory, "_device_lock", lambda: None)


class FakeCudart:
    def __init__(self, refuse=False):
        self.refuse, self.registered = refuse, []

    def cudaHostRegister(self, ptr, size, flags):
        if self.refuse:
            return 1
        self.registered.append((ptr, size))
        return 0

    def cudaHostUnregister(self, ptr):
        self.registered = [r for r in self.registered if r[0] != ptr]
        return 0


def rows_and_scales(n=300, dim=8):
    values = torch.arange(n * dim, dtype=torch.float32).view(n, dim)
    scales = (torch.arange(n * 2, dtype=torch.uint8) % 7 + 120).view(n, 2)
    return values, scales.view(torch.float8_e8m0fnu)


def bytes_of(t):
    return t.contiguous().view(-1).view(torch.uint8).clone()


def test_shared_rows_hold_what_they_were_given():
    values, scales = rows_and_scales()
    held = host_memory.share_rows([values, scales])
    assert [h.dtype for h in held] == [values.dtype, scales.dtype]
    assert torch.equal(held[0], values)
    assert torch.equal(bytes_of(held[1]), bytes_of(scales))
    handle, offset = host_memory.shared_rows(held[1])
    assert handle is host_memory.shared_rows(held[0])[0]
    # Each tensor starts on a page of the one layout.
    assert offset % host_memory._PAGE == 0 and offset >= values.numel() * 4
    assert host_memory.shared_rows(values) is None


def test_a_large_table_is_shared_in_a_segment_a_copy_thread(monkeypatch):
    monkeypatch.setattr(host_memory, "_BYTES_PER_THREAD", 1 << 12)
    monkeypatch.setattr(host_memory, "_CHUNK_BYTES", 1 << 12)
    monkeypatch.setattr(host_memory.os, "sched_getaffinity", lambda pid: set(range(8)))
    values = torch.randn(4096, 64)
    (held,) = host_memory.share_rows([values])
    handle, _ = host_memory.shared_rows(held)
    assert sum(fd >= 0 for _, fd in handle.owners) == 8
    assert torch.equal(held, values)


def test_another_mapping_reads_the_rows_and_what_is_written_after():
    values, scales = rows_and_scales()
    held = host_memory.share_rows([values, scales])
    handle, offset = host_memory.shared_rows(held[1])
    mapped = host_memory.map_rows(pickle.loads(pickle.dumps(handle)))
    assert mapped.data_ptr() != held[0].data_ptr()
    assert torch.equal(
        mapped[: values.numel() * 4].view(torch.float32), values.view(-1)
    )
    assert torch.equal(mapped[offset : offset + scales.numel()], bytes_of(scales))
    host_memory.copy_rows(held[0], values + 1)  # a `load`: in place
    assert torch.equal(
        mapped[: values.numel() * 4].view(torch.float32), (values + 1).view(-1)
    )


_HOLDER = """
import pickle, sys, torch
from atom.model_ops.engram import host_memory
values = torch.arange(2400, dtype=torch.float32).view(300, 8)
(held,) = host_memory.share_rows([values])
print(pickle.dumps(host_memory.shared_rows(held)[0]).hex(), flush=True)
sys.stdin.readline()
"""


def test_a_process_maps_anothers_rows_and_keeps_them_past_its_exit():
    values, _ = rows_and_scales()
    holder = subprocess.Popen(
        [sys.executable, "-c", _HOLDER],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    handle = pickle.loads(bytes.fromhex(holder.stdout.readline().strip()))
    mapped = host_memory.map_rows(handle)
    holder.communicate("\n")
    assert torch.equal(
        mapped[: values.numel() * 4].view(torch.float32), values.view(-1)
    )
    # Not from an owner that is gone, nor from another node or container.
    assert host_memory.map_rows(handle) is None
    elsewhere = host_memory.RowsHandle(("boot", 0), handle.owners, handle.bounds)
    assert host_memory.map_rows(elsewhere) is None


def test_shared_rows_are_page_locked_in_one_registration(monkeypatch):
    cudart = FakeCudart()
    monkeypatch.setattr(torch.cuda, "cudart", lambda: cudart)
    values, scales = rows_and_scales()
    held = host_memory.share_rows([values, scales])
    assert host_memory.lock_rows(held[1]) and host_memory.lock_rows(held[0])
    (run,) = cudart.registered
    assert run[0] == held[0].data_ptr() and run[1] % host_memory._PAGE == 0
    assert host_memory._PAGE_RUNS.containing(held[1].data_ptr()) is not None
    del held
    assert cudart.registered == [] and len(host_memory._PAGE_RUNS) == 0
    assert not host_memory.lock_rows(values)  # not shared rows


def table(n=300, dim=8):
    values, scales = rows_and_scales(n, dim)
    return HostEmbeddingTable(values.clone(), n, dim, scale=scales), values, scales


def test_a_table_keeps_only_its_rows_for_others_and_they_lock_where_they_are(
    monkeypatch,
):
    cudart = FakeCudart()
    monkeypatch.setattr(torch.cuda, "cudart", lambda: cudart)
    whole, values, scales = table()
    assert whole.hold_shared(100, 250, None)
    with pytest.raises(RuntimeError, match="no host gather"):
        whole.gather(np.array([0]))
    with pytest.raises(RuntimeError, match="enable_uva"):
        whole.registered_shard()
    # A server: the table's attributes as they travel, its rows the same ones
    # through the handle, page-locked by itself.
    handle, offset = host_memory.shared_rows(whole._shard[1])
    mapped = host_memory.map_rows(handle)
    rows = mapped[: 150 * 8 * 4].view(torch.float32).view(150, 8)
    codes = mapped[offset : offset + 150 * 2].view(torch.float8_e8m0fnu).view(150, 2)
    served = object.__new__(HostEmbeddingTable)
    vars(served).update(vars(whole), _shard=(rows, codes))
    assert served.enable_uva(100, 250) and len(cudart.registered) == 1
    weight, scale_bytes, lo, hi = served.registered_shard()
    assert (lo, hi) == (100, 250) and torch.equal(weight, values[100:250])
    assert torch.equal(scale_bytes.view(-1), bytes_of(scales[100:250]))
    with pytest.raises(RuntimeError, match="already holds"):
        served.enable_uva(0, 150)


def test_a_refused_lock_leaves_shared_rows_unbound(monkeypatch):
    monkeypatch.setattr(torch.cuda, "cudart", lambda: FakeCudart(refuse=True))
    whole, _, _ = table()
    whole.hold_shared(0, 300, None)
    assert whole.enable_uva(0, 300) is False


def test_a_row_range_let_go_cannot_be_locked_again():
    whole, _, _ = table()
    whole.hold_shared(100, 250, None)
    whole.disable_uva()
    with pytest.raises(RuntimeError, match="let go of it"):
        whole.enable_uva(100, 250)


def test_a_row_range_let_go_is_left_whatever_still_refers_to_it():
    # A server that reads the table's files instead: a `load` must not take
    # it for one that still reads the rows it was given.
    ranged, _, _ = table()
    ranged.hold_shared(100, 250, None)
    kept = ranged._shard[0]  # e.g. a lookup's, kept alive under a graph capture
    handle = host_memory.shared_rows(kept)[0]
    assert host_memory.rows_mapped(handle)
    ranged.disable_uva()
    assert host_memory.shared_rows(kept) is not None  # still mapped
    assert not host_memory.rows_mapped(handle)
    # A whole table is read on, by the host gather.
    whole, _, _ = table()
    whole.hold_shared(0, 300, None)
    handle = host_memory.shared_rows(whole._shard[0])[0]
    whole.disable_uva()
    assert host_memory.rows_mapped(handle)


def test_a_whole_shared_table_let_go_gives_its_lock_back_and_stays_mapped(monkeypatch):
    cudart = FakeCudart()
    monkeypatch.setattr(torch.cuda, "cudart", lambda: cudart)
    whole, _, _ = table()
    rows = np.array([3, 299])
    want = whole.gather(rows)
    whole.hold_shared(0, 300, None)
    assert whole.enable_uva(0, 300) and len(cudart.registered) == 1
    whole.disable_uva()  # its group fell back to the host gather
    assert cudart.registered == [] and len(host_memory._PAGE_RUNS) == 0
    assert torch.equal(whole.gather(rows), want)
    del whole  # the mapping goes with no run left to release


def test_another_checkpoints_scales_are_written_as_its_values_are():
    def other(scales):
        return (scales.view(torch.uint8) + 1).view(torch.float8_e8m0fnu)

    # A held range: in place.
    ranged, _, scales = table()
    ranged.hold_shared(100, 250, None)
    where = ranged._shard[1].data_ptr()
    ranged.load(1, other(scales))
    assert ranged._shard[1].data_ptr() == where
    assert torch.equal(bytes_of(ranged._shard[1]), bytes_of(other(scales)[100:250]))
    # A held whole table: in place, and what the host gather reads.
    whole, _, scales = table()
    whole.hold_shared(0, 300, None)
    whole.load(1, other(scales))
    assert whole._scale is whole._shard[1]
    assert torch.equal(bytes_of(whole._scale), bytes_of(other(scales)))
    # A table not held: replaced.
    plain, values, scales = table()
    plain.load(1, other(scales))
    want = HostEmbeddingTable(values, 300, 8, scale=other(scales))
    assert torch.equal(plain.gather(np.array([5])), want.gather(np.array([5])))


def test_another_checkpoint_is_written_over_the_held_rows(monkeypatch):
    monkeypatch.setattr(torch.cuda, "cudart", lambda: FakeCudart())
    whole, values, _ = table()
    whole.hold_shared(100, 250, None)
    where = whole._shard[0].data_ptr()
    whole.load(0, values * 2)
    assert whole._shard[0].data_ptr() == where
    assert torch.equal(whole._shard[0], values[100:250] * 2)
    # A whole table another process sent: two tensors over the one memory,
    # written once and still the whole table.
    sent, values, _ = table()
    sent.hold_shared(0, 300, None)
    sent._tensor = sent._shard[0][:]
    sent.load(0, values * 3)
    assert sent.whole and sent._tensor.data_ptr() == sent._shard[0].data_ptr()
    assert torch.equal(sent._shard[0], values * 3)


def test_rows_several_processes_load_are_held_once(tmp_path):
    values, scales = rows_and_scales()
    once = str(tmp_path / "rows")
    first = host_memory.share_rows([values, scales], once)
    # A peer that loaded the same rows gets the first one's, mapped.
    second = host_memory.share_rows([values + 1, scales], once)
    assert torch.equal(second[0], values)
    assert second[0].data_ptr() != first[0].data_ptr()
    handle = host_memory.shared_rows(first[1])[0]
    assert host_memory.shared_rows(second[1])[0] == handle
    host_memory.copy_rows(first[0], values + 2)
    assert torch.equal(second[0], values + 2)
    assert host_memory.rows_mapped(handle)
    del first, second
    assert not host_memory.rows_mapped(handle)
    # A first one that could hold none leaves its peers none either.
    (tmp_path / "none.owner").touch()
    (tmp_path / "none").write_bytes(pickle.dumps(None))
    assert host_memory.share_rows([values], str(tmp_path / "none")) is None


def test_a_first_one_that_fails_tells_its_peers_at_once(tmp_path, monkeypatch):
    values, _ = rows_and_scales()

    def fails(sources, domain):
        raise OSError("no memory")

    monkeypatch.setattr(host_memory, "_share_rows", fails)
    with pytest.raises(OSError, match="no memory"):
        host_memory.share_rows([values], str(tmp_path / "rows"))
    # Its peers do not wait for rows that will not come.
    assert pickle.loads((tmp_path / "rows").read_bytes()) is None
    assert host_memory.share_rows([values], str(tmp_path / "rows")) is None


def test_a_table_not_held_is_replaced_whole():
    whole, values, scales = table()
    whole.load(0, values + 3)
    want = HostEmbeddingTable(values + 3, 300, 8, scale=scales).gather(np.array([5]))
    assert torch.equal(whole.gather(np.array([5])), want)


def engram_config(layers=(0, 2), n_heads=2, max_ngram=3, vocab=1024, head_dim=64):
    seen, totals = set(), []
    for _ in layers:
        total = 0
        for _ in range(2, max_ngram + 1):
            start = vocab - 1
            for _ in range(n_heads):
                prime = mapping._next_prime(start, seen)
                seen.add(prime)
                total, start = total + prime, prime
        totals.append(total)
    fields = {
        "engram_layer_ids": list(layers),
        "engram_num_embeddings": totals,
        "engram_max_ngram_size": max_ngram,
        "engram_vocab_size": vocab,
        "engram_n_heads": n_heads,
        "engram_head_dim": head_dim,
        "engram_pad_token_id": 0,
        "engram_compressed_vocab_size": 512,
    }
    return SimpleNamespace(**fields, to_dict=lambda: fields)


@pytest.mark.parametrize("shards", [1, 2, 3, 4])
def test_a_ranks_rows_are_its_whole_heads(shards):
    config = mapping.EngramConfig.from_hf(engram_config().to_dict())
    sizes = mapping.head_vocab_sizes(config)[2]
    offsets = np.concatenate([[0], np.cumsum(sizes)])
    covered = []
    for rank in range(shards):
        start, heads = mapping.shard_heads(config.num_hash_heads, shards, rank)
        lo, hi = mapping.shard_rows(sizes, start, heads)
        assert (lo, hi) == (offsets[start], offsets[start + heads])
        covered.append((lo, hi))
    assert covered[0][0] == 0 and covered[-1][1] == sizes.sum()
    assert all(a[1] == b[0] for a, b in itertools.pairwise(covered))


def make_embed(monkeypatch, rank=0, world=1, layer=2):
    # `device/` reaches AITER and Triton; `EngramEmbed` runs neither.
    with atom_without_aiter() as load_module:
        engram_layer = load_module("atom.model_ops.engram.device.layer")

    group = SimpleNamespace(rank_in_group=rank, world_size=world)
    monkeypatch.setattr(engram_layer, "get_tp_group", lambda: group)
    config = engram_config()
    embed = engram_layer.EngramEmbed(config, layer)
    n = embed.num_rows
    values = (torch.arange(n * 64, dtype=torch.int64) % 251).to(torch.uint8)
    values = values.view(torch.float8_e4m3fn).view(n, 64)
    scales = (torch.arange(n * 2, dtype=torch.int64) % 5 + 124).to(torch.uint8)
    return embed, values, scales.view(torch.float8_e8m0fnu).view(n, 2)


def load(model, tensors):
    """`tensors` through the loader, as a checkpoint's."""
    from atom.model_loader.loading_core import load_weights_into_model

    return load_weights_into_model(
        model=model,
        model_name_or_path="unused",
        hf_config=SimpleNamespace(num_hidden_layers=4),
        default_weight_loader=lambda param, w: param.data.copy_(w),
        fuse_shared_expert=lambda *a: False,
        is_rank0=lambda: True,
        weights_iterator=lambda path, disable_mmap, wants, mapped: (
            (name, t) for name, t in tensors.items() if wants(name)
        ),
    )


class _Model(torch.nn.Module):
    weights_mapping: ClassVar[dict] = {".scale": ".weight_scale_inv"}

    def __init__(self, embed):
        super().__init__()
        holder = torch.nn.Module()
        holder.engram = torch.nn.Module()
        holder.engram.embed = embed
        self.layers = torch.nn.ModuleList(
            [torch.nn.Module(), torch.nn.Module(), holder]
        )


def test_the_tables_rows_reach_the_table_through_the_loader(monkeypatch):
    embed, values, scales = make_embed(monkeypatch)
    names = ("layers.2.engram.embed.weight", "layers.2.engram.embed.scale")
    with atom_without_aiter() as load_module:
        rules = load_module("atom.models.deepseek_v41.model").DeepseekV41ForCausalLM
    model = _Model(embed)
    # By the model's own name rules: none of them drops a table's tensors.
    model.weights_mapper = rules.weights_mapper
    model.weights_mapping = rules.weights_mapping
    model.packed_modules_mapping = rules.packed_modules_mapping
    loaded = load(model, dict(zip(names, (values, scales), strict=True)))
    assert {n.replace("scale", "weight_scale") for n in names} <= set(loaded)
    # Rowless parameters; the rows are the checkpoint's own, not a copy.
    assert embed.weight.numel() == 0 and embed.weight_scale.numel() == 0
    assert embed.table._tensor.data_ptr() == values.data_ptr()
    rows = np.array([0, 7, embed.num_rows - 1])
    want = HostEmbeddingTable(values, embed.num_rows, 64, scale=scales).gather(rows)
    assert torch.equal(embed.table.gather(rows), want)


@pytest.mark.parametrize("mode", ["zero", "xavier"])
def test_dummy_weights_leave_a_tables_rowless_parameters_as_they_are(monkeypatch, mode):
    with atom_without_aiter() as load_module:
        loader = load_module("atom.model_loader.loader")
    embed, _, _ = make_embed(monkeypatch)
    loader.initialize_dummy_weights(_Model(embed), mode)
    assert embed.weight.numel() == 0 and embed.weight_scale.numel() == 0
    assert embed.table is None


def test_a_table_tensor_of_another_shape_is_refused(monkeypatch):
    embed, values, _ = make_embed(monkeypatch)
    with pytest.raises(ValueError, match="engram layer 2"):
        embed._load_rows(embed.weight, values[:-1])


def test_a_loading_process_holds_its_ranks_rows_for_the_others(monkeypatch, tmp_path):
    monkeypatch.setattr(torch.cuda, "cudart", lambda: FakeCudart())
    embed, values, scales = make_embed(monkeypatch, rank=1, world=2)
    embed._load_rows(embed.weight, values)
    embed._load_rows(embed.weight_scale, scales)
    lo, hi = embed.shard_rows()
    assert 0 < lo < hi == embed.num_rows
    embed.hold_shared(str(tmp_path))
    assert (tmp_path / f"engram_2_{lo}_{hi}").exists()  # where its peers look
    weight = embed.table._shard[0]
    assert host_memory.shared_rows(weight) is not None
    assert torch.equal(bytes_of(weight), bytes_of(values[lo:hi]))
    # Another checkpoint through the same loader: in place.
    where = weight.data_ptr()
    other = (values.view(torch.uint8) ^ 1).view(torch.float8_e4m3fn)
    embed._load_rows(embed.weight, other)
    assert embed.table._shard[0].data_ptr() == where
    assert torch.equal(bytes_of(weight), bytes_of(other[lo:hi]))


def test_a_whole_table_held_for_others_still_gathers_on_the_host():
    whole, values, _ = table()
    rows = np.array([3, 299])
    want = whole.gather(rows)
    assert whole.hold_shared(0, 300, None)
    assert torch.equal(whole.gather(rows), want)
    # Another checkpoint: in place, and the gather reads the held rows still.
    whole.load(0, values * 2)
    assert whole._tensor is whole._shard[0]
    assert torch.equal(whole._shard[0], values * 2)


def test_a_tables_rows_stay_mapped_where_other_tensors_are_read(tmp_path, monkeypatch):
    """ATOM_DISABLE_MMAP reads a shard's tensors into memory; a table's
    values and scales would be whole in every rank."""
    from safetensors.torch import save_file

    from atom.model_loader.loading_core import load_weights_into_model
    from atom.model_loader.weight_iterator import safetensors_weights_iterator

    monkeypatch.setenv("ATOM_DISABLE_MMAP", "true")
    embed, values, scales = make_embed(monkeypatch)
    model = _Model(embed)
    model.head = torch.nn.Linear(4, 4, bias=False)
    head = torch.randn(4, 4)
    tensors = {
        "layers.2.engram.embed.weight": values,
        "layers.2.engram.embed.scale": scales,
        "head.weight": head,
    }
    save_file(tensors, str(tmp_path / "model.safetensors"))
    load_weights_into_model(
        model=model,
        model_name_or_path=str(tmp_path),
        hf_config=SimpleNamespace(num_hidden_layers=4),
        default_weight_loader=lambda param, w: param.data.copy_(w),
        fuse_shared_expert=lambda *a: False,
        is_rank0=lambda: True,
        weights_iterator=safetensors_weights_iterator,
    )
    assert torch.equal(model.head.weight, head)
    for kept, source in ((embed.table._tensor, values), (embed.table._scale, scales)):
        assert torch.equal(bytes_of(kept), bytes_of(source))
        assert host_memory._file_mapped(kept.data_ptr(), source.numel())


def test_the_builder_finds_the_tables_the_load_left():
    with atom_without_aiter() as load_module:
        backend = load_module("atom.model_ops.attentions.deepseek_v41.backend")

    def layer(layer_id, table):
        embed = SimpleNamespace(table=table)
        return SimpleNamespace(engram=SimpleNamespace(layer_id=layer_id, embed=embed))

    first, second = object(), object()
    context = {
        "plain": layer(1, first),
        "with_rope": (layer(3, second), "rope"),
        "no_engram": SimpleNamespace(engram=None),
        "another_module": SimpleNamespace(),
        "not_loaded": layer(5, None),
        "no_table": SimpleNamespace(engram=SimpleNamespace(layer_id=7, embed=None)),
    }
    config = SimpleNamespace(
        compilation_config=SimpleNamespace(static_forward_context=context)
    )
    assert backend._loaded_engram_tables(config) == {1: first, 3: second}


def test_the_builder_binds_the_tables_once_after_the_load(monkeypatch):
    with atom_without_aiter() as load_module:
        backend = load_module("atom.model_ops.attentions.deepseek_v41.backend")
    bound = []
    monkeypatch.setattr(
        backend.EngramInputPreparer,
        "from_tables",
        lambda *args: bound.append(args) or "engram",
    )
    monkeypatch.setattr(backend, "_loaded_engram_tables", lambda config: "tables")
    monkeypatch.setattr(backend, "local_model_dir", lambda model: "dir")
    assert backend.DeepseekV41MetadataBuilder.binds_engram_at_build

    def builder(dummy=False, layers=(1,)):
        made = object.__new__(backend.DeepseekV41MetadataBuilder)
        made.engram, made.dummy_weights = None, dummy
        made.config = SimpleNamespace(engram_layer_ids=list(layers))
        made.model_runner = SimpleNamespace(config=SimpleNamespace(model="m"))
        made.max_num_batched_tokens, made.device = 8, "device"
        return made

    made = builder()
    made.bind_engram()
    made.bind_engram()  # a second load of the wrapper's
    assert made.engram == "engram"
    assert bound == [("tables", "dir", made.config, 8, "device")]
    for other in (builder(dummy=True), builder(layers=())):
        other.bind_engram()
        assert other.engram is None
    assert len(bound) == 1


@pytest.mark.parametrize(
    "dummy_weights, dummy_step, layers, raises",
    [
        (False, False, (1,), True),  # a real step of a host that never bound
        (True, False, (1,), False),  # --load_dummy has no table
        (False, True, (1,), False),  # a warmup or capture step before the bind
        (False, False, (), False),  # a model without Engram layers
    ],
)
def test_a_real_step_without_bound_tables_is_an_error_not_zeros(
    dummy_weights, dummy_step, layers, raises
):
    with atom_without_aiter() as load_module:
        backend = load_module("atom.model_ops.attentions.deepseek_v41.backend")
    made = object.__new__(backend.DeepseekV41MetadataBuilder)
    made.engram, made.dummy_weights, made.device = None, dummy_weights, "cpu"
    made.config = SimpleNamespace(
        engram_layer_ids=list(layers),
        engram_max_ngram_size=3,
        engram_n_heads=2,
        engram_head_dim=4,
    )
    made._unsettled = None
    made._engram_step = made._engram_batch = made._prepare_state = lambda *a: None
    step = SimpleNamespace(
        scheduled_tokens=2, running_tokens=2, requests=[], tentative=False
    )
    metadata = SimpleNamespace(
        step=step,
        cache=SimpleNamespace(pending=None, advance_cursor=lambda *a: None),
        served_by_round=False,
        dummy=dummy_step,
        token_mask=None,
        ubatches=None,
    )
    ids = torch.zeros(2, dtype=torch.long)
    if raises:
        with pytest.raises(RuntimeError, match=r"bind_engram\(\)"):
            made.prepare_model_inputs(ids, metadata)
        return
    made.prepare_model_inputs(ids, metadata)
    assert sorted(metadata.engram_embeddings) == list(layers)
    assert all(not rows.any() for rows in metadata.engram_embeddings.values())


class _Held:
    """A table as a server has it: a row range (not `whole`) or the table."""

    def __init__(self, whole):
        self.whole, self.let_go = whole, False

    def disable_uva(self):
        self.let_go = True


@pytest.fixture
def runtime(monkeypatch):
    """`engram.device.runtime` with what `from_tables` builds on stood in."""
    with atom_without_aiter() as load_module:
        runtime = load_module("atom.model_ops.engram.device.runtime")
    checked = []
    monkeypatch.setattr(runtime, "check_checkpoint", lambda *a: checked.append(a))
    monkeypatch.setattr(
        runtime, "AutoTokenizer", SimpleNamespace(from_pretrained=lambda *a, **k: None)
    )
    monkeypatch.setattr(
        runtime.EngramConfig,
        "from_hf",
        lambda fields: SimpleNamespace(
            compressed_vocab_size=1, num_hash_heads=2, head_dim=4
        ),
    )
    monkeypatch.setattr(runtime, "CompressedTokenizer", lambda *a, **k: None)
    monkeypatch.setattr(runtime, "NgramHashMapping", lambda *a: "mapping")
    monkeypatch.setattr(runtime, "EngramPrefetcher", lambda mapping, tables: tables)
    monkeypatch.setattr(runtime, "file_tables", lambda *a: {1: "file 1", 2: "file 2"})
    runtime.checked = checked
    return runtime


def test_a_load_that_left_no_table_for_a_layer_is_refused(runtime):
    config = SimpleNamespace(engram_layer_ids=[1, 2], to_dict=dict)
    with pytest.raises(RuntimeError, match=r"no Engram table for layers \[2\]"):
        runtime.EngramInputPreparer.from_tables({1: _Held(True)}, "dir", config, 8, "d")
    assert runtime.checked == []  # before anything is opened


@pytest.mark.parametrize(
    "uva, whole, reads_files",
    [(False, False, True), (True, False, False), (False, True, False)],
)
def test_a_server_without_the_lookup_reads_row_ranges_from_the_files(
    runtime, monkeypatch, caplog, uva, whole, reads_files
):
    host, gathers_from = SimpleNamespace(uva=uva, shutdown=lambda: None), []
    monkeypatch.setattr(
        runtime,
        "EngramHost",
        # The prefetcher stands in as the dict it gathers from.
        lambda prefetcher, *a, **k: gathers_from.append(prefetcher) or host,
    )
    config = SimpleNamespace(engram_layer_ids=[1, 2], to_dict=dict)
    held = {2: _Held(whole), 1: _Held(whole)}
    with caplog.at_level(logging.INFO, logger=runtime.logger.name):
        made = runtime.EngramInputPreparer.from_tables(held, "dir", config, 8, "d")
    assert made.host is host and len(runtime.checked) == 1
    want = {1: "file 1", 2: "file 2"} if reads_files else {1: held[1], 2: held[2]}
    assert gathers_from == [want]
    said = [r for r in caplog.records if "checkpoint's files" in r.getMessage()]
    assert len(said) == reads_files
    assert all(t.let_go == reads_files for t in held.values())
