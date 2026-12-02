# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Whether mono kernels may serve a process (`route.serves`): what a writer of
weights in place asks before it writes, since mono may read copies of them."""

import gc
import weakref

import pytest
import torch
from aiter_stub import atom_without_aiter

from atom.mono.runtime import route


@pytest.fixture(autouse=True)
def paths(monkeypatch):
    """This test's mono paths and wrapped models alone."""
    monkeypatch.setattr(route, "_paths", weakref.WeakSet())
    monkeypatch.setattr(route, "_wrapped", weakref.WeakSet())


class _Path:
    def __init__(self, enabled: bool):
        self.enabled = enabled


def test_no_mono_path_serves_nothing():
    assert not route.serves()


def test_a_lazy_runner_serves_until_it_is_off_or_gone():
    # An in-model router's: on from the start, off for good once its
    # deployment or its `create()` refuses.
    mono = route.LazyRunner(lambda: None, "test")
    assert route.serves()
    mono.enabled = False
    assert not route.serves()
    mono.enabled = True
    del mono
    gc.collect()
    assert not route.serves()


def test_any_path_that_says_enabled_can_join():
    off, on = _Path(False), _Path(True)
    route.register(off)
    assert not route.serves()
    route.register(on)
    assert route.serves()


def test_a_model_an_installer_wrapped_serves_for_as_long_as_it_lives():
    # Whatever of it turns off later: its kernels may have copies by then.
    model = torch.nn.Identity()
    mono = route.LazyRunner(lambda: None, "the wrapper's own")
    route.wrapped(model)
    mono.enabled = False
    assert route.serves()
    del model
    gc.collect()
    assert not route.serves()


def test_a_bound_mono_lm_head_joins():
    with atom_without_aiter() as load:
        head = load("atom.mono.lm_head.head")
        bound = head.MonoArgmaxVerifyHead(None, None)
        assert route.serves() and bound.enabled
