# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""CPU tests for how the SimWAM NAVSIM example reads its switches (options.py) and Lumen flags."""

import logging
from pathlib import Path

import pytest
import torch
from examples.SimWAM_NAVSIM import options, plugin

CONFIGS = Path(options.__file__).resolve().parent / "configs"
BITEXACT = CONFIGS / "optimizations_bitexact.yaml"
# bit-identical switches that are off by default
OFF_BY_DEFAULT = (
    "kv_slot_shared_nograd",
    "kv_slot_step_shared",
    "expand_view",
    "vis_background",
    "eval_empty_cache",
)
# switches whose results differ from the unpatched run
NOT_BITEXACT = (
    "drop_masks",
    "batched_gemm",
    "batched_logp_nograd",
    "prefill_graph",
    "xattn_kv",
    "aiter_rmsnorm",
    "aiter_layernorm",
)


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    monkeypatch.setattr(options, "_RESOLVED", {})
    for key in ("OPT_CONFIG", "LUMEN_ENABLE"):
        monkeypatch.delenv(key, raising=False)


def _resolve(overlay=None, environ=None):
    defaults = options._read(options.DEFAULT_CONFIG)
    overlay = {"lumen": {}, "simwam": {}} if overlay is None else options._read(overlay)
    return options.resolve(defaults, overlay, environ or {})


def test_defaults():
    out = _resolve()
    assert out["lumen"] == ["hf_attn_patch", "aiter_conv", "hf_attn_mask_fallback"]
    for key in OFF_BY_DEFAULT:
        assert out["simwam"][key] == "0", key
    for key in NOT_BITEXACT:
        assert out["simwam"][key] == "1", key
    assert out["simwam"]["lora_seed"] == "42"
    assert out["simwam"]["xattn_grouped"] == "nograd"
    assert set(out["source"].values()) == {"default"}


def test_bitexact_config_changes_only_the_not_bitexact_switches():
    default, bitexact = _resolve(), _resolve(BITEXACT)
    changed = {
        k for k in default["simwam"] if default["simwam"][k] != bitexact["simwam"][k]
    }
    assert changed == set(NOT_BITEXACT)
    assert all(bitexact["simwam"][k] == "0" for k in NOT_BITEXACT)
    assert bitexact["lumen"] == ["hf_attn_patch", "hf_attn_mask_fallback"]


def test_environment_overrides():
    out = _resolve(
        BITEXACT,
        {"SIMWAM_GRPO_EXPAND_VIEW": "1", "SIMWAM_GRPO_DROP_MASKS": "On"},
    )
    assert out["simwam"]["expand_view"] == "1"
    assert out["simwam"]["drop_masks"] == "on"
    assert out["source"]["expand_view"] == "env"
    assert out["source"]["aiter_rmsnorm"] == "config"


def test_lumen_enable_keeps_the_mask_fallback():
    assert _resolve(environ={"LUMEN_ENABLE": "hf_attn_patch"})["lumen"] == [
        "hf_attn_patch",
        "hf_attn_mask_fallback",
    ]
    assert _resolve(environ={"LUMEN_ENABLE": "off"})["lumen"] == [
        "hf_attn_mask_fallback"
    ]


def test_unknown_switches_are_rejected(tmp_path):
    bad = tmp_path / "bad.yaml"
    bad.write_text("simwam:\n  capture_oplog: true\n")
    with pytest.raises(ValueError, match="capture_oplog"):
        _resolve(bad)


def test_opt_config_and_env_are_read_once(monkeypatch):
    monkeypatch.setenv("OPT_CONFIG", str(BITEXACT))
    monkeypatch.setenv("SIMWAM_GRPO_PDM_WORKERS", "2")
    assert options.text("pdm_workers") == "2"
    assert not options.on("drop_masks")
    assert options.lumen_flags() == "hf_attn_patch,hf_attn_mask_fallback"


def test_lumen_linear_and_unknown_flags_are_ignored(caplog):
    model = torch.nn.Linear(4, 4)
    forward = model.forward
    with caplog.at_level(logging.WARNING, logger=plugin.__name__):
        out = plugin.enable_lumen(model, "lumen_linear, nope")
    assert out is model
    assert model.forward == forward
    assert "lumen_linear is not supported" in caplog.text
    assert "Unknown LUMEN_ENABLE flag 'nope'" in caplog.text


def test_off_values_apply_nothing():
    model = torch.nn.Linear(4, 4)
    for spec in ("", "0", "off", "none, false", "hf_attn_mask_fallback"):
        assert plugin.enable_lumen(model, spec) is model


def test_mask_fallback_goes_with_hf_attn_patch(monkeypatch):
    from atomrl.lumen import config

    seen = []

    class FakeConfig:
        def __init__(self, scaling, **flags):
            seen.append(flags)

        def enable(self, model):
            return None, model

    monkeypatch.setattr(config, "LumenConfig", FakeConfig)
    model = torch.nn.Linear(4, 4)
    plugin.enable_lumen(model, "hf_attn_patch,aiter_conv,hf_attn_mask_fallback")
    assert seen == [
        {"hf_attn_patch": True, "hf_attn_mask_fallback": True},
        {"aiter_conv": True},
    ]
    seen.clear()
    plugin.enable_lumen(model, "hf_attn_patch")
    assert seen == [{"hf_attn_patch": True}]


def test_train_graphs_off_installs_nothing(monkeypatch):
    monkeypatch.setenv("SIMWAM_GRPO_TRAIN_GRAPH", "0")
    from examples.SimWAM_NAVSIM import train_graphs

    # off: returns before importing SimWAM
    assert train_graphs.install_train_graphs() is None
