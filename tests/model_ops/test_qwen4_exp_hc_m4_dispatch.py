# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Exercise HC dispatch through weight preparation and the actual mix methods."""

from types import MethodType
from types import SimpleNamespace as NS

import pytest
import torch
from aiter_stub import atom_under_stubs


@pytest.fixture(scope="module")
def hc_module():
    with atom_under_stubs() as load:
        yield load("atom.model_ops.qwen4_exp.hyperconnection")


@pytest.fixture
def make_layer(hc_module, monkeypatch):
    def make(
        *,
        arch="gfx942",
        hidden=2560,
        count=4,
        rank=320,
        inject=True,
        norm_dtype=torch.bfloat16,
        up_dtype=torch.bfloat16,
        strided_up=False,
    ):
        dim = hidden * count
        up = torch.empty(dim, rank * (2 if strided_up else 1), dtype=up_dtype)
        if strided_up:
            up = up[:, ::2]
        layer = NS(
            hidden_size=hidden,
            hc_count=count,
            hc_dim=dim,
            input_mix_weight_down=NS(
                weight=torch.empty(rank, dim, dtype=torch.bfloat16)
            ),
            input_mix_weight_up=NS(weight=up),
            block_inject_weight=(
                NS(weight=torch.empty(count, dim, dtype=torch.bfloat16))
                if inject
                else None
            ),
            hc_norm=NS(
                weight=torch.empty(dim, dtype=norm_dtype), variance_epsilon=1e-6
            ),
        )
        monkeypatch.setattr(hc_module, "get_gfx_runtime", lambda: arch)
        hc_module.Qwen4ExpHyperConnection.process_weights_after_loading(layer)
        layer._mix_fused = MethodType(
            hc_module.Qwen4ExpHyperConnection._mix_fused, layer
        )

        def unexpected_arch_probe():
            pytest.fail("mix must use eligibility cached after weight loading")

        monkeypatch.setattr(hc_module, "get_gfx_runtime", unexpected_arch_probe)
        return layer

    return make


@pytest.fixture
def install_ops(hc_module, monkeypatch):
    def install(layer, x):
        rows = x.shape[0]
        result = NS(
            calls=[],
            h=torch.full_like(x, 11),
            normed=torch.full_like(x, 13),
            mixed=torch.full((rows, layer.hidden_size), 17, dtype=x.dtype),
            raw=(
                torch.full((rows, layer.hc_count), 23, dtype=x.dtype)
                if layer.block_inject_weight is not None
                else None
            ),
            down=torch.full((rows, layer.fused_w_cat.shape[0]), 29, dtype=x.dtype),
            gate=torch.full((rows, layer.fused_rank), 31, dtype=x.dtype),
            up=torch.full_like(x, 37),
            q=torch.empty(rows, layer.hidden_size, dtype=torch.float8_e4m3fnuz),
            scale=torch.ones(rows, 1, dtype=torch.float32),
        )

        def hc_rows(*args):
            result.calls.append(("hc_rows", args, {}))
            return result.h, result.mixed, result.raw

        def combine(*args, **kwargs):
            result.calls.append(("hc_combine_norm", args, kwargs))
            h_out = kwargs["h_out"]
            return result.h if h_out is None else h_out, result.normed

        def mm(x, weight, **kwargs):
            result.calls.append(("tgemm", (x, weight), kwargs))
            return result.down if weight is layer.fused_w_cat else result.up

        def silu(*args):
            result.calls.append(("scaled_silu", args, {}))
            return result.gate

        def mean(*args, out):
            result.calls.append(("hc_gated_mean", args, {"out": out}))
            return result.mixed if out is None else out

        def mean_quant(*args):
            result.calls.append(("hc_gated_mean_quant", args, {}))
            return result.mixed, result.q, result.scale

        for name, fn in (
            ("hc_rows", hc_rows),
            ("hc_combine_norm", combine),
            ("scaled_silu", silu),
            ("hc_gated_mean", mean),
            ("hc_gated_mean_quant", mean_quant),
        ):
            monkeypatch.setattr(hc_module, name, fn)
        # Replace the binding, not a lazy MagicMock child removed by pytest teardown.
        monkeypatch.setattr(hc_module, "tgemm", NS(mm=mm))
        return result

    return install


@pytest.mark.parametrize("norm_dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("inject", [False, True])
def test_m4_routes_through_hc_rows(make_layer, install_ops, norm_dtype, inject):
    layer = make_layer(norm_dtype=norm_dtype, inject=inject)
    x = torch.empty(4, layer.hc_dim, dtype=torch.bfloat16)
    ops = install_ops(layer, x)
    pending = (torch.empty(4, layer.hidden_size), torch.empty(4, layer.hc_count))
    mixed, quantized, residuals = layer._mix_fused(x, pending, None)
    assert [call[0] for call in ops.calls] == ["hc_rows"]
    args = ops.calls[0][1]
    assert args[0] is x and args[1] is layer.hc_norm.weight
    assert args[2] is layer.fused_w_cat
    assert args[3] is layer.input_mix_weight_up.weight
    assert args[6] is inject
    assert args[7] is pending[0] and args[8] is pending[1]
    assert mixed is ops.mixed and quantized is None
    assert residuals[0] is ops.h and residuals[1] is ops.raw


@pytest.mark.parametrize("rows", [1, 2])
@pytest.mark.parametrize("arch", ["gfx942", "gfx950", "gfx1250"])
def test_existing_small_row_route_is_unchanged(make_layer, install_ops, rows, arch):
    layer = make_layer(arch=arch)
    x = torch.empty(rows, layer.hc_dim, dtype=torch.bfloat16)
    ops = install_ops(layer, x)
    _, quantized, _ = layer._mix_fused(x, None, torch.float8_e4m3fnuz)
    assert [call[0] for call in ops.calls] == ["hc_rows"]
    assert quantized is None
    assert ops.calls[0][1][7:] == (None, None)


@pytest.mark.parametrize(
    "options,rows",
    [
        ({}, 3),
        ({}, 5),
        ({}, 8),
        ({"arch": "gfx90a"}, 4),
        ({"arch": "gfx950"}, 4),
        ({"arch": "gfx1250"}, 4),
        ({"hidden": 1280}, 4),
        ({"count": 2}, 4),
        ({"rank": 128}, 4),
        ({"norm_dtype": torch.float16}, 4),
        ({"up_dtype": torch.float16}, 4),
        ({"strided_up": True}, 4),
    ],
)
def test_excluded_cases_run_the_gemm_route(make_layer, install_ops, options, rows):
    layer = make_layer(**options)
    x = torch.empty(rows, layer.hc_dim, dtype=torch.bfloat16)
    ops = install_ops(layer, x)
    mixed, quantized, (h, raw) = layer._mix_fused(x, None, None)
    assert [call[0] for call in ops.calls] == [
        "hc_combine_norm",
        "tgemm",
        "scaled_silu",
        "tgemm",
        "hc_gated_mean",
    ]
    assert ops.calls[0][1][4:] == (None, None)
    assert ops.calls[1][1][0] is ops.normed
    assert ops.calls[1][1][1] is layer.fused_w_cat
    assert ops.calls[3][1][0] is ops.gate
    assert ops.calls[3][1][1] is layer.input_mix_weight_up.weight
    assert mixed is ops.mixed and quantized is None and h is ops.h
    assert torch.equal(raw, ops.down[:, layer.fused_rank :])


@pytest.mark.parametrize("change", ["dtype", "stride", "width"])
def test_m4_input_contract_still_selects_gemm(make_layer, install_ops, change):
    layer = make_layer()
    width = 1024 if change == "width" else layer.hc_dim
    dtype = torch.float16 if change == "dtype" else torch.bfloat16
    x = torch.empty(4, width * (2 if change == "stride" else 1), dtype=dtype)
    if change == "stride":
        x = x[:, ::2]
    ops = install_ops(layer, x)
    layer._mix_fused(x, None, None)
    assert [call[0] for call in ops.calls] == [
        "hc_combine_norm",
        "tgemm",
        "scaled_silu",
        "tgemm",
        "hc_gated_mean",
    ]


@pytest.mark.parametrize("inject", [False, True])
@pytest.mark.parametrize("quantized_consumer", [False, True])
def test_gemm_pending_buffers_and_quantized_consumer(
    make_layer, install_ops, inject, quantized_consumer
):
    # M4 with a quantized consumer must use GEMMs; M3 checks the nonquantized
    # fallback's caller-owned output path as well.
    layer = make_layer(inject=inject)
    rows = 4 if quantized_consumer else 3
    x = torch.empty(rows, layer.hc_dim, dtype=torch.bfloat16)
    ops = install_ops(layer, x)
    pending = (torch.empty(rows, layer.hidden_size), torch.empty(rows, layer.hc_count))
    h_out = torch.empty_like(x)
    mixed_out = torch.empty(rows, layer.hidden_size, dtype=x.dtype)
    quant_dtype = torch.float8_e4m3fnuz if quantized_consumer else None
    mixed, quantized, (h, raw) = layer._mix_fused(
        x, pending, quant_dtype, h_out=h_out, mixed_out=mixed_out
    )
    assert [call[0] for call in ops.calls] == [
        "hc_combine_norm",
        "tgemm",
        "scaled_silu",
        "tgemm",
        "hc_gated_mean_quant" if quantized_consumer else "hc_gated_mean",
    ]
    combine = ops.calls[0]
    assert combine[1][4] is pending[0] and combine[1][5] is pending[1]
    assert combine[2]["h_out"] is h_out and h is h_out
    if quantized_consumer:
        assert mixed is ops.mixed
        assert quantized[0] is ops.q and quantized[1] is ops.scale
        assert ops.calls[-1][1][-1] is quant_dtype
    else:
        assert mixed is mixed_out and quantized is None
        assert ops.calls[-1][2]["out"] is mixed_out
    if inject:
        assert torch.equal(raw, ops.down[:, layer.fused_rank :])
    else:
        assert raw is None


def test_m4_rows_copy_into_caller_owned_buffers(hc_module, make_layer, install_ops):
    layer = make_layer()
    x = torch.empty(6, layer.hc_dim, dtype=torch.bfloat16)
    selected = slice(1, 5)
    ops = install_ops(layer, x[selected])
    pending = (torch.empty(4, layer.hidden_size), torch.zeros(6, layer.hc_count))
    mixed_out = torch.full((4, layer.hidden_size), -5, dtype=x.dtype)
    h_out = torch.full_like(x, -5)
    raw_out = torch.full((6, layer.hc_count), -5, dtype=x.dtype)
    hc_module.Qwen4ExpHyperConnection.mix_fused_rows(
        layer,
        x,
        pending,
        selected,
        mixed_out=mixed_out,
        h_out=h_out,
        raw_out=raw_out,
    )
    assert [call[0] for call in ops.calls] == ["hc_rows"]
    assert ops.calls[0][1][7] is pending[0]
    assert torch.equal(ops.calls[0][1][8], pending[1][selected])
    assert torch.equal(mixed_out, ops.mixed)
    assert torch.equal(h_out[selected], ops.h)
    assert torch.equal(raw_out[selected], ops.raw)
    assert torch.all(h_out[[0, 5]] == -5)
    assert torch.all(raw_out[[0, 5]] == -5)
