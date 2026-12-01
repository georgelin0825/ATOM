# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""LumenConfig defaults: existing fields keep the defaults they had, new switches are off."""

import dataclasses

from atomrl.lumen.config import LumenConfig

# Defaults of the fields LumenConfig had before the SimWAM NAVSIM switches were added.
EXISTING_DEFAULTS = {
    "format": "fp8_e4m3",
    "scaling": "delayed",
    "block_size": None,
    "amax_algo": "max",
    "margin": 0,
    "reduce_amax": False,
    "history_len": 16,
    "quantize_activation": True,
    "fp8_wgrad": True,
    "cache_frozen_weight": False,
    "bpreshuffle_gemm": False,
    "quantize_grad": None,
    "quantize_output_layer": False,
    "first_last_layers_bf16": False,
    "num_layers_at_start_in_bf16": 1,
    "num_layers_at_end_in_bf16": 1,
    "num_layers": 0,
    "use_sdma": False,
    "fp8_attn": "none",
    "attn_backend": "auto",
    "attn_quant_type": "blockwise",
    "lumen_norm": False,
    "hf_attn_patch": False,
    "lumen_linear": False,
    "aiter_conv": False,
    "dit_sdpa_efficient": False,
    "dit_sdpa_triton_forward": False,
    "diffusers_rmsnorm_fuse": False,
    "local_shard_adamw": False,
    "fused_mlp": False,
    "fp8_activation_store": False,
    "cpu_offload": False,
    "delay_wgrad": False,
    "gradient_accumulation_fusion": False,
    "fp8_param_gather": False,
    "fp8_weight_cache": False,
    "fused_rope": False,
    "hip_graphs": False,
    "fp8_checkpoint": False,
    "fp8_param_manager": False,
    "lora_rank": 0,
    "lora_alpha": 32.0,
    "lora_dropout": 0.1,
    "use_8bit_adam": False,
}

NEW_SWITCHES = (
    "hf_attn_mask_fallback",
    "sdpa_drop_true_masks",
    "sdpa_aiter_backward",
    "sdpa_aiter_backward_deterministic",
    "aiter_layernorm",
)


def _defaults():
    return {
        f.name: f.default
        for f in dataclasses.fields(LumenConfig)
        if f.default is not dataclasses.MISSING
    }


def test_existing_defaults_are_unchanged():
    defaults = _defaults()
    assert {
        k: defaults.get(k, "<missing>") for k in EXISTING_DEFAULTS
    } == EXISTING_DEFAULTS


def test_new_switches_default_off():
    defaults = _defaults()
    assert {k: defaults[k] for k in NEW_SWITCHES} == dict.fromkeys(NEW_SWITCHES, False)


def test_every_new_field_is_listed():
    added = set(_defaults()) - set(EXISTING_DEFAULTS)
    assert added == set(NEW_SWITCHES)
