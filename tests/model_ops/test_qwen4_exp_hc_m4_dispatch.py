# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""M4 must not broaden HC row dispatch to unmeasured shapes or quantized callers."""

from types import SimpleNamespace as NS

import pytest
import torch
from aiter_stub import atom_under_stubs


@pytest.fixture(scope="module")
def hc_module():
    with atom_under_stubs() as load:
        yield load("atom.model_ops.qwen4_exp.hyperconnection")


@pytest.fixture
def case(hc_module, monkeypatch):
    monkeypatch.setattr(hc_module, "get_gfx_runtime", lambda: "gfx942")
    # The gate reads weight dtype/layout only, so these metadata fixtures are small.
    layer = NS(
        hidden_size=2560,
        hc_count=4,
        fused_rank=320,
        fused_w_cat=torch.empty(4, 4, dtype=torch.bfloat16),
        input_mix_weight_up=NS(weight=torch.empty(4, 4, dtype=torch.bfloat16)),
        hc_norm=NS(weight=torch.empty(4, dtype=torch.bfloat16)),
    )
    return layer, torch.empty(4, 10240, dtype=torch.bfloat16)


@pytest.mark.parametrize("norm_dtype", [torch.bfloat16, torch.float32])
def test_measured_m4(case, hc_module, norm_dtype):
    layer, x = case
    layer.hc_norm.weight = layer.hc_norm.weight.to(norm_dtype)
    assert hc_module._hc_rows_m4_supported(layer, x, None)


@pytest.mark.parametrize("arch", ["gfx90a", "gfx950", "gfx1250"])
def test_other_architecture(case, hc_module, monkeypatch, arch):
    monkeypatch.setattr(hc_module, "get_gfx_runtime", lambda: arch)
    assert not hc_module._hc_rows_m4_supported(*case, None)


@pytest.mark.parametrize(
    "shape", [(1, 10240), (2, 10240), (3, 10240), (8, 10240), (4, 1024)]
)
def test_other_shape(case, hc_module, shape):
    layer, _ = case
    assert not hc_module._hc_rows_m4_supported(
        layer, torch.empty(shape, dtype=torch.bfloat16), None
    )


def test_quantized_consumer(case, hc_module):
    assert not hc_module._hc_rows_m4_supported(*case, torch.float8_e4m3fnuz)


@pytest.mark.parametrize(
    "field,value", [("hidden_size", 1280), ("hc_count", 2), ("fused_rank", 128)]
)
def test_other_geometry(case, hc_module, field, value):
    layer, x = case
    setattr(layer, field, value)
    assert not hc_module._hc_rows_m4_supported(layer, x, None)


@pytest.mark.parametrize("field", ["x", "cat", "up", "norm"])
@pytest.mark.parametrize("change", ["dtype", "stride"])
def test_unsupported_tensor(case, hc_module, field, change):
    layer, x = case
    obj, attr = {
        "x": (NS(x=x), "x"),
        "cat": (layer, "fused_w_cat"),
        "up": (layer.input_mix_weight_up, "weight"),
        "norm": (layer.hc_norm, "weight"),
    }[field]
    tensor = getattr(obj, attr)
    if change == "dtype":
        replacement = tensor.to(torch.float16)
    else:
        backing = torch.empty((*tensor.shape, 2), dtype=tensor.dtype)
        replacement = backing[..., 0]
        assert not replacement.is_contiguous()
    setattr(obj, attr, replacement)
    assert not hc_module._hc_rows_m4_supported(
        layer, obj.x if field == "x" else x, None
    )
