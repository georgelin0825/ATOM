# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""A runner beside a weight cache daemon: where its model and drafter come
from, and what it answers the daemon's `stop`, `load` and `restore`
(`EngineUtilityHandler._handle_weights_stopped`, `_handle_weights_in_use`)."""

from types import SimpleNamespace

import pytest
import torch
from aiter_stub import atom_without_aiter


@pytest.fixture
def stack():
    with atom_without_aiter() as load:
        yield load


@pytest.fixture
def module(stack, monkeypatch):
    module = stack("atom.model_engine.model_runner")
    # A runner all of whose weights are its daemon's, and no mono path.
    monkeypatch.setattr(module, "held_weights_refusal", lambda: None)
    monkeypatch.setattr(module, "mono_serves", lambda: False)
    return module


def _runner():
    return SimpleNamespace(device=0)


def test_a_model_is_its_daemons_or_else_read_from_the_checkpoint(module, monkeypatch):
    load = module.ModelRunner._build_and_load_model
    runner = SimpleNamespace(rank=0, rank_name="rank 0")
    config = SimpleNamespace(model="m", load_dummy=None)
    cached, built, read = object(), object(), []
    monkeypatch.setattr(module, "build_model", lambda *a: built)
    monkeypatch.setattr(module, "load_weights", lambda m, c: read.append(m) or {"w"})
    monkeypatch.setattr(module, "load_from_cache", lambda *a, rank: cached)
    monkeypatch.setenv("ATOM_PRELOAD", "1")
    assert load(runner, config, None, "cpu") is cached and not read
    # None it can use: read from the checkpoint, whose names are kept.
    monkeypatch.setattr(module, "load_from_cache", lambda *a, rank: None)
    assert load(runner, config, None, "cpu") is built and read == [built]
    assert runner._checkpoint_param_names == {"w"}
    # Without ATOM_PRELOAD no daemon is looked for.
    monkeypatch.delenv("ATOM_PRELOAD")
    monkeypatch.setattr(module, "load_from_cache", lambda *a, rank: 1 / 0)
    assert load(runner, config, None, "cpu") is built


def test_a_drafter_is_its_daemons_or_else_read_from_the_checkpoint(module, monkeypatch):
    load = module.ModelRunner._build_and_load_drafter
    method = SimpleNamespace(method="mtp")
    runner = SimpleNamespace(
        rank=0,
        rank_name="rank 0",
        device="cpu",
        model="target",
        config=SimpleNamespace(speculative_config=method),
    )
    cached, read = object(), []
    built = SimpleNamespace(load_model=read.append)
    monkeypatch.setattr(module, "construct_drafter", lambda *a: built)
    monkeypatch.setattr(module, "load_drafter_from_cache", lambda *a, rank: cached)
    monkeypatch.setenv("ATOM_PRELOAD", "1")
    assert load(runner) is cached and not read
    monkeypatch.setattr(module, "load_drafter_from_cache", lambda *a, rank: None)
    assert load(runner) is built and read == ["target"]
    monkeypatch.delenv("ATOM_PRELOAD")
    monkeypatch.setattr(module, "load_drafter_from_cache", lambda *a, rank: 1 / 0)
    assert load(runner) is built


def test_a_runner_that_has_only_its_daemons_weights_takes_others(module):
    assert module.ModelRunner.other_weights_refusal(_runner()) is None


def test_mono_kernels_take_no_other_weights(module, monkeypatch):
    # Asked of the mono package (`route.serves`): it knows what it bound.
    monkeypatch.setattr(module, "mono_serves", lambda: True)
    assert "mono kernels" in module.ModelRunner.other_weights_refusal(_runner())


def test_what_is_not_the_daemons_would_stay_as_it_is(module, monkeypatch):
    # The weight cache's own reason (its drafter, a host table it left).
    monkeypatch.setattr(module, "held_weights_refusal", lambda: "its drafter ...")
    assert module.ModelRunner.other_weights_refusal(_runner()) == "its drafter ..."


def test_a_stop_waits_for_what_the_rank_sent_to_its_device(module, monkeypatch):
    waited = []
    monkeypatch.setattr(module.torch.cuda, "synchronize", waited.append)
    # Asked of every runner, also one that could take no other weights.
    module.ModelRunner.await_forwards(_runner())
    assert waited == [0]


def test_a_restore_and_a_load_reach_eplb(module, monkeypatch):
    did = []
    monkeypatch.setattr(module, "restore_eplb_placement", lambda: ["EPLB: back"])
    monkeypatch.setattr(module, "reset_eplb_placement", lambda: did.append("reset"))
    assert module.ModelRunner.undo_weight_changes(_runner()) == ["EPLB: back"]
    module.ModelRunner.weights_changed(_runner())
    assert did == ["reset"]


class _Wrapped(torch.nn.Module):
    """What wraps a runner's model (TBO, a mono installer): it holds it as
    ``model``."""

    def __init__(self, model, **kw):
        super().__init__()
        self.model = model


def _built(module, stack, monkeypatch, tbo=False, installer=None):
    """A `ModelRunner` built up to its warmup, with what it builds on stood
    in: (the runner, the model its load returned, what `daemon_experts` and
    `initialize_eplb_runtime` were given). ``installer``: its architecture's
    mono installer."""
    from unittest.mock import Mock

    sp_mega_moe = stack("atom.model_ops.fused_moe.sp_mega_moe")
    debug_helper = stack("atom.utils.debug_helper")

    class WarmupReached(Exception):
        pass

    cfg = SimpleNamespace(
        hf_config=SimpleNamespace(model_type="test", architectures=["test"]),
        kv_cache_block_size=4,
        kv_cache_dtype="bf16",
        enforce_eager=True,
        tensor_parallel_size=1,
        tp_world_size=1,
        torch_dtype=torch.bfloat16,
        parallel_config=SimpleNamespace(
            data_parallel_rank_local=0, data_parallel_size=1
        ),
        torch_profiler_dir=None,
        speculative_config=None,
        max_num_batched_tokens=8,
        max_num_seqs=4,
        max_model_len=16,
        quant_config=Mock(),
        enable_tbo=tbo,
        enable_dp_attention=False,
        enable_expert_parallel=False,
        enable_mixed_prefill_decode=False,
    )
    builder = lambda model_runner=None: SimpleNamespace(model_runner=model_runner)
    for name, value in {
        "set_current_atom_config": lambda _: None,
        "DynamicChunkingWorker": lambda _: None,
        "attn_family": lambda _: None,
        "has_mla_indexer": lambda _: False,
        "get_attn_backend": lambda _: SimpleNamespace(get_builder_cls=lambda: builder),
        "init_exit_handler": lambda _: None,
        "tokenIDProcessor": lambda *a: None,
        "sampler_from_config": lambda _: None,
        "sp_is_enabled": lambda: False,
        "get_model": lambda config, device, build: build(config, None, device),
        "UBatchWrapper": _Wrapped,
        "argmax_lm_head": lambda model: None,
        "mono_decode_installers": {"test": "its.installer"} if installer else {},
    }.items():
        monkeypatch.setattr(module, name, value)
    if installer:
        monkeypatch.setattr(module, "resolve_obj_by_qualname", lambda _: installer)
    monkeypatch.setattr(module.PPAuxRelay, "build", lambda *a: None)
    monkeypatch.setattr(sp_mega_moe, "initialize_sp_mega_moe", lambda *a: None)
    monkeypatch.setattr(debug_helper, "install_block_forward_hooks", lambda _: 0)
    monkeypatch.setattr(debug_helper, "maybe_dump_weights_and_exit", lambda _: None)
    monkeypatch.setattr(torch, "set_default_dtype", lambda _: None)
    monkeypatch.setattr(torch, "set_default_device", lambda _: None)
    monkeypatch.setattr(torch.cuda, "Stream", lambda *a: None)
    monkeypatch.setattr(torch.cuda, "Event", lambda *a: None)
    seen = SimpleNamespace(loaded=torch.nn.Identity(), experts=[], eplb=[])
    monkeypatch.setattr(
        module, "daemon_experts", lambda model: seen.experts.append(model) or "held"
    )
    monkeypatch.setattr(
        module, "initialize_eplb_runtime", lambda *told: seen.eplb.append(told)
    )

    class Runner(module.ModelRunner):
        def _setup_device_and_distributed(self, *args):
            self.device = torch.device("cpu")

        def _build_and_load_model(self, config, model_class, device):
            return seen.loaded

        def allocate_forward_vars(self):
            self.forward_vars = {}

        def _arm_lossless(self, _):
            pass

        def _state_pool_names(self):
            return []

        def _refuse_unrelayed_pp_taps(self, _):
            pass

        def _init_dp_argmax_head(self):
            pass

        def _init_forward_vars_ring(self):
            pass

        def _init_h2d_publication(self):
            pass

        def _maybe_warmup(self):
            seen.runner = self
            raise WarmupReached

    with pytest.raises(WarmupReached):
        Runner(0, cfg)
    return seen


def test_a_daemon_names_the_experts_by_the_model_as_it_loaded(
    module, stack, monkeypatch
):
    seen = _built(module, stack, monkeypatch, tbo=True)
    # Wrapped by now, yet the daemon's side was made from the model its load
    # returned, and is what EPLB starts with.
    assert isinstance(seen.runner.model, _Wrapped)
    assert seen.experts == [seen.loaded]
    assert seen.eplb == [(seen.runner, "held")]


@pytest.mark.parametrize("wraps", [True, False])
def test_a_model_its_mono_installer_wrapped_is_one_mono_serves(
    module, stack, monkeypatch, wraps
):
    # Whatever the wrapper is and says later; one that declines returns the
    # model it was given, and mono serves nothing of it.
    said = []
    monkeypatch.setattr(module, "mono_wrapped", said.append)
    installer = lambda model, *a, **kw: _Wrapped(model) if wraps else model
    seen = _built(module, stack, monkeypatch, installer=installer)
    assert isinstance(seen.runner.model, _Wrapped) == wraps
    assert said == ([seen.runner.model] if wraps else [])
