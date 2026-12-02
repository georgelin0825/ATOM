# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The vLLM wrapper builds the V4.1 metadata builder in its constructor,
before vLLM loads the weights; the Engram tables are what that load leaves,
so they are bound in `load_weights`, after it.

The builder's side runs through its real `__init__`. The wrapper's side is
read from the source: both vLLM modules import vLLM, which the CPU job lacks,
and that job collects nothing under tests/plugin.
"""

import ast
import sys
from collections.abc import Iterable
from pathlib import Path
from types import ModuleType, SimpleNamespace

import torch
from aiter_stub import atom_without_aiter

ROOT = Path(__file__).resolve().parents[1]
WRAPPER = "atom/plugin/vllm/model_wrapper.py"


def _class(relpath: str, name: str) -> ast.ClassDef:
    body = ast.parse((ROOT / relpath).read_text()).body
    return next(n for n in body if isinstance(n, ast.ClassDef) and n.name == name)


def test_the_tables_are_bound_once_the_wrappers_load_is_done(monkeypatch):
    node = next(
        n
        for n in _class(WRAPPER, "ATOMModelBase").body
        if isinstance(n, ast.FunctionDef) and n.name == "load_weights"
    )
    scope = {"Iterable": Iterable, "torch": torch, "_MTP_DRAFT_MODEL_ARCHES": set()}
    exec(  # noqa: S102 - one function of this repository's source
        compile(ast.Module(body=[node], type_ignores=[]), WRAPPER, "exec"), scope
    )
    order = []
    loader = ModuleType("atom.model_loader.loader")
    loader.load_model_in_plugin_mode = lambda **kwargs: order.append("load") or {"w"}
    monkeypatch.setitem(sys.modules, "atom.model_loader.loader", loader)
    wrapper = SimpleNamespace(
        model_arch="DeepseekV41ForCausalLM",
        atom_config=None,
        vllm_config=None,
        model=None,
        _is_standalone_draft=False,
        is_eagle3_draft_model=False,
        _is_deepseek_v41=True,
        _deepseek_v41_builder=SimpleNamespace(bind_engram=lambda: order.append("bind")),
    )
    assert scope["load_weights"](wrapper, iter(())) == {"w"}
    assert order == ["load", "bind"]


def test_the_vllm_builder_leaves_the_bind_to_the_wrapper():
    cls = _class(
        "atom/plugin/vllm/v41_core_overrides.py", "VllmDeepseekV41MetadataBuilder"
    )
    flags = [
        ast.literal_eval(n.value)
        for n in cls.body
        if isinstance(n, ast.Assign)
        and [t.id for t in n.targets] == ["binds_engram_at_build"]
    ]
    assert flags == [False]


def test_a_builder_binds_at_build_unless_its_host_loads_later(monkeypatch):
    with atom_without_aiter() as load_module:
        backend = load_module("atom.model_ops.attentions.deepseek_v41.backend")
    cls = backend.DeepseekV41MetadataBuilder

    def common(self, runner):
        vars(self).update(model_runner=runner, max_bs=2, device="cpu")
        self.max_num_batched_tokens, self.block_table_cols = 8, 4

    def nothing(*args, **kwargs):
        return {}

    # What `__init__` allocates and plans, stood in: its Engram bind is real.
    monkeypatch.setattr(backend.CommonAttentionBuilder, "__init__", common)
    monkeypatch.setattr(
        backend.DeepseekV4AttentionMetadataBuilder, "_state_slot_buffers", nothing
    )
    geometry = SimpleNamespace(index_fp4=False, window_fp8=False)
    monkeypatch.setattr(backend, "build_v41_pool_geometry", lambda *a, **k: geometry)
    for name in ("_compress_plan_buffers", "_visible_buffers", "_engram_rows_buffer"):
        monkeypatch.setattr(cls, name, nothing)
    monkeypatch.setattr(cls, "_page_bound", lambda self, share: 0)
    workspace = SimpleNamespace(packed=False, capacity=0)
    monkeypatch.setattr(backend, "ScoreWorkspace", lambda *a, **k: workspace)
    bound = []
    monkeypatch.setattr(
        backend.EngramInputPreparer,
        "from_tables",
        lambda *args: bound.append(args) or "engram",
    )
    monkeypatch.setattr(backend, "_loaded_engram_tables", lambda config: "tables")
    monkeypatch.setattr(backend, "local_model_dir", lambda model: "dir")
    config = SimpleNamespace(
        hf_config=SimpleNamespace(engram_layer_ids=[1]),
        speculative_config=None,
        kv_cache_dtype="bf16",
        index_cache_dtype=None,
        index_cache_layout=None,
        enable_tbo=False,
        gpu_memory_utilization=0.9,
        load_dummy=None,
        model="m",
    )

    def runner():
        positions = SimpleNamespace()
        return SimpleNamespace(
            block_size=32, config=config, forward_vars={"positions": positions}
        )

    # Native ATOM builds it once the weights are in: bound at build.
    assert cls(runner()).engram == "engram" and len(bound) == 1
    # A host that builds it before its load says so, and binds after it.
    later = type("Later", (cls,), {"binds_engram_at_build": False})(runner())
    assert later.engram is None and len(bound) == 1
    later.bind_engram()
    assert later.engram == "engram" and len(bound) == 2
