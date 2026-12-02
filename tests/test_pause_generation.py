# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Pausing generation around a weight update, and resuming after it.

A pause only stops scheduling; what runs waits. The weight update that follows
preempts it (see test_kv_change.py), and after the resume it recomputes its
context on the new weights.
"""

import contextlib
import queue
import time
from collections import deque
from types import SimpleNamespace

import pytest
from aiter_stub import stubbed_aiter
from conftest import MockConfig

with stubbed_aiter():
    from atom.model_engine import llm_engine
    from atom.model_engine.engine_core import DPEngineCoreProc, EngineCore
    from atom.model_engine.pp_engine_core import PPEngineCoreProc
from atom.kv_transfer.disaggregation.base import KVConnectorSchedulerBase
from atom.model_engine.collective_rpc import (
    COLLECTIVE_RPC_METHODS,
    UTILITY_MANAGED_RUNNER_METHODS,
    RpcResult,
)
from atom.model_engine.engine_utility import (
    PAUSE_GENERATION_CMD,
    RESUME_GENERATION_CMD,
    WEIGHTS_IN_USE_CMD,
    WEIGHTS_STOPPED_CMD,
    EngineUtilityHandler,
)
from atom.model_engine.scheduler import ScheduledBatchOutput, Scheduler
from atom.model_engine.sequence import Sequence
from atom.rollout.async_engine import AsyncLLMEngine
from atom.sampling_params import SamplingParams


def _running(n):
    sched = Scheduler(MockConfig(num_kvcache_blocks=64))
    seqs = [
        Sequence([10 + i, 11, 12, 13, 14], 4, SamplingParams(max_tokens=40))
        for i in range(n)
    ]
    for seq in seqs:
        sched.add(seq)
    batch, active = sched.schedule()
    sched.postprocess(
        list(active.values()),
        ScheduledBatchOutput([], [], None, None, None, is_deferred_out=True),
        batch=batch,
    )
    return sched, seqs


def _engine(scheduler, cls=EngineCore):
    engine = cls.__new__(cls)
    engine.scheduler = scheduler
    engine.kv_transfer_enabled = False
    engine._next_idle_kv_drain = 0.0
    engine._has_pending_utility = True
    engine._is_rl_weights_offloaded = False
    engine._weight_sync_fenced = False
    engine._rl_weights_inconsistent = False
    engine._generation_paused = False
    return engine


def _run(engine, cmd, args=None, runners=None):
    out = queue.Queue()
    handler = EngineUtilityHandler(
        runners, out, label="test", scheduler=engine.scheduler
    )
    pending = queue.Queue()
    pending.put_nowait((cmd, {} if args is None else args))
    engine._has_pending_utility = True
    handler.process_queue(pending, engine)
    kind, reply = out.get_nowait()
    assert kind == "UTILITY_RESPONSE"
    assert out.empty(), "one answer per command"
    return reply


# ── the commands ───────────────────────────────────────────────────────────


def test_pause_stops_scheduling_and_leaves_what_runs():
    sched, seqs = _running(2)
    engine = _engine(sched)

    reply = _run(engine, PAUSE_GENERATION_CMD, {"mode": "keep"})

    assert reply == {"cmd": PAUSE_GENERATION_CMD}
    assert engine._generation_paused
    assert list(sched.running) == seqs


def test_pause_defaults_to_keep_and_refuses_any_other_mode():
    engine = _engine(Scheduler(MockConfig(num_kvcache_blocks=64)))

    assert "error" not in _run(engine, PAUSE_GENERATION_CMD)
    engine._generation_paused = False

    reply = _run(engine, PAUSE_GENERATION_CMD, {"mode": "abort"})
    assert "unsupported pause mode" in reply["error"]
    assert not engine._generation_paused


def test_resume_lets_the_engine_schedule_again():
    engine = _engine(Scheduler(MockConfig(num_kvcache_blocks=64)))
    _run(engine, PAUSE_GENERATION_CMD)

    reply = _run(engine, RESUME_GENERATION_CMD)

    assert reply == {"cmd": RESUME_GENERATION_CMD}
    assert not engine._generation_paused


def test_paused_update_resumed_recomputes_on_the_new_weights():
    sched, seqs = _running(2)
    engine = _engine(sched)
    handler_runs = []

    _run(engine, PAUSE_GENERATION_CMD)
    out = queue.Queue()
    handler = EngineUtilityHandler(None, out, label="test", scheduler=sched)
    handler._execute_utility_command = lambda cmd, args: handler_runs.append(cmd)
    pending = queue.Queue()
    pending.put_nowait(("update_weights", {"sync_id": None}))
    engine._has_pending_utility = True
    handler.process_queue(pending, engine)
    _run(engine, RESUME_GENERATION_CMD)

    assert handler_runs == ["update_weights"]
    batch, active = sched.schedule()
    assert batch.total_seqs_num_prefill == 2
    assert sorted(active) == sorted(seq.id for seq in seqs)


def test_stopped_weights_hold_the_engine_until_they_are_in_use_again():
    # A weight cache daemon's `stop` and `load`, for the engine that maps its
    # weights.
    sched, seqs = _running(2)
    engine = _engine(sched)
    asked = []

    def utility_rpc(method, payload, timeout):
        asked.append((method, payload.args))
        return [RpcResult(payload.request_id, 0)]

    runners = SimpleNamespace(utility_rpc=utility_rpc)
    reply = _run(engine, WEIGHTS_STOPPED_CMD, {"rewrite": True}, runners)

    assert "error" not in reply and engine._generation_paused
    # Every rank let what it had sent to its device finish, and was asked
    # whether it could go on with other values.
    assert asked == [("await_forwards", ()), ("other_weights_refusal", ())]
    # Unchanged, what was running goes on where it was...
    _run(engine, WEIGHTS_IN_USE_CMD, {"changed": False})
    assert not engine._generation_paused and list(sched.running) == seqs
    # ...and on other values it recomputes its context, once the runners
    # have started again from them.
    _run(engine, WEIGHTS_STOPPED_CMD, {}, runners)
    _run(engine, WEIGHTS_IN_USE_CMD, {"changed": True}, runners)
    assert asked[-1][0] == "weights_changed" and not engine._generation_paused
    batch, active = sched.schedule()
    assert batch.total_seqs_num_prefill == 2
    assert sorted(active) == sorted(seq.id for seq in seqs)


def test_other_weights_have_the_runners_start_again_from_them():
    sched, _ = _running(1)
    engine = _engine(sched)
    asked, fails = [], []

    def utility_rpc(method, payload, timeout):
        asked.append(method)
        error = fails[0] if fails else None
        return [RpcResult(payload.request_id, 0, error=error)]

    runners = SimpleNamespace(utility_rpc=utility_rpc)
    args = {"changed": True}
    _run(engine, WEIGHTS_STOPPED_CMD, {}, runners)
    # A rank that could not: the engine is not resumed (its launch is told).
    fails.append("no EP group")
    reply = _run(engine, WEIGHTS_IN_USE_CMD, args, runners)
    assert "no EP group" in reply["error"] and engine._generation_paused
    fails.clear()
    reply = _run(engine, WEIGHTS_IN_USE_CMD, args, runners)
    assert asked[-2:] == ["weights_changed"] * 2
    assert "error" not in reply and not engine._generation_paused


def _answering_runners():
    return SimpleNamespace(
        utility_rpc=lambda method, payload, timeout: [RpcResult(payload.request_id, 0)]
    )


def test_a_stop_ends_every_request_the_engine_has_and_later_ones_wait():
    sched, seqs = _running(2)
    queued = Sequence([20, 21, 22], 4, SamplingParams(max_tokens=40))
    sched.add(queued)
    engine = _engine(sched)
    engine.output_queue = queue.Queue()
    why = "server_abort: other weights are loaded"

    reply = _run(engine, WEIGHTS_STOPPED_CMD, {"abort": why}, _answering_runners())

    # Two ran and one waited; each is answered now, while the engine is held.
    assert reply["aborted"] == (2, 1) and engine._generation_paused
    ended = engine.output_queue.get_nowait()
    assert {seq.id for seq in ended} == {seq.id for seq in (*seqs, queued)}
    assert all(seq.leave_reason == why for seq in ended)
    assert not sched.running and not sched.waiting
    # One that comes during the stop waits, and runs on the weights after it.
    later = Sequence([30, 31, 32], 4, SamplingParams(max_tokens=40))
    sched.add(later)
    _run(engine, WEIGHTS_IN_USE_CMD, {"changed": True}, _answering_runners())
    _, active = sched.schedule()
    assert list(active) == [later.id]


def test_a_stop_that_cannot_end_what_runs_is_refused_and_ends_nothing():
    sched, seqs = _running(2)
    engine = _engine(sched)

    def held(**kw):
        raise RuntimeError("KV transfers are still in flight")

    engine.prepare_kv_change = held
    reply = _run(
        engine, WEIGHTS_STOPPED_CMD, {"abort": "server_abort: x"}, _answering_runners()
    )

    assert "still in flight" in reply["error"] and list(sched.running) == seqs
    # Without a reason no request ends: a launch asking whether it could stop.
    del engine.prepare_kv_change
    reply = _run(engine, WEIGHTS_STOPPED_CMD, {"rewrite": True}, _answering_runners())
    assert "aborted" not in reply and list(sched.running) == seqs


def test_runners_that_take_no_other_weights_refuse_a_rewrite_and_say_why_once():
    sched, seqs = _running(1)
    engine = _engine(sched)
    asked = []

    def utility_rpc(method, payload, timeout):
        asked.append(method)
        why = "mono kernels" if method == "other_weights_refusal" else None
        return [RpcResult(payload.request_id, rank, value=why) for rank in range(4)]

    runners = SimpleNamespace(utility_rpc=utility_rpc)
    reply = _run(engine, WEIGHTS_STOPPED_CMD, {"rewrite": True}, runners)
    assert reply["error"] == "mono kernels"  # not once per TP rank
    # A stop rewrites nothing: they are not asked, and it is not refused.
    del asked[:]
    assert "error" not in _run(engine, WEIGHTS_STOPPED_CMD, {}, runners)
    assert asked == ["await_forwards"] and list(sched.running) == seqs


def test_a_rank_that_cannot_say_whether_it_takes_other_weights_refuses_them():
    engine = _engine(_running(1)[0])

    def utility_rpc(method, payload, timeout):
        error = "rank gone" if method == "other_weights_refusal" else None
        return [RpcResult(payload.request_id, 0, error=error)]

    runners = SimpleNamespace(utility_rpc=utility_rpc)
    reply = _run(engine, WEIGHTS_STOPPED_CMD, {"rewrite": True}, runners)
    assert "rank gone" in reply["error"]


def test_a_stop_gives_back_what_an_ended_request_held_on_the_workers():
    sched, (seq,) = _running(1)
    seq.cache_seed = 7  # a multimodal request: the workers keep its media
    engine = _engine(sched)
    engine.output_queue = queue.Queue()
    released = []
    engine.runner_mgr = SimpleNamespace(
        call_func=lambda name, ids: released.append((name, ids))
    )

    stop = {"abort": "server_abort: other weights are loaded"}
    _run(engine, WEIGHTS_STOPPED_CMD, stop, _answering_runners())

    assert released == [("release_multimodal_requests", [seq.id])]


def test_what_a_stop_runs_on_the_workers_is_the_engines_alone_to_run():
    # Valid on a held engine only (two are collective on the EP group): none
    # is open to the public collective_rpc.
    engine = _engine(_running(1)[0])
    asked = []

    def utility_rpc(method, payload, timeout):
        asked.append(method)
        return [RpcResult(payload.request_id, 0)]

    runners = SimpleNamespace(utility_rpc=utility_rpc)
    _run(engine, WEIGHTS_STOPPED_CMD, {"rewrite": True, "undo": True}, runners)
    _run(engine, WEIGHTS_IN_USE_CMD, {"changed": True}, runners)

    assert set(asked) == {
        "await_forwards",
        "other_weights_refusal",
        "undo_weight_changes",
        "weights_changed",
    }
    assert set(asked) <= UTILITY_MANAGED_RUNNER_METHODS
    assert not set(asked) & COLLECTIVE_RPC_METHODS


def test_a_stop_of_the_weights_reaches_the_pp_head_before_the_later_stages():
    # As a pause: the head empties its pipeline before a later stage says
    # nothing runs on it.
    mgr = object.__new__(llm_engine.CoreManager)
    mgr.control_sockets = [object()] * 3
    mgr.pp_size = 2
    assert mgr._utility_phases(WEIGHTS_STOPPED_CMD, {}) == [range(1), range(1, 3)]
    assert mgr._utility_phases(WEIGHTS_IN_USE_CMD, {"changed": False}) == [range(3)]
    mgr.pp_size = 1
    assert mgr._utility_phases(WEIGHTS_STOPPED_CMD, {}) == [range(3)]


def _connector(is_offload, dropped=None):
    """A scheduler's KV connector: an offload tier keeps KV for later
    requests, any other keeps none past a request."""
    hooks = dict.fromkeys(
        KVConnectorSchedulerBase.__abstractmethods__, lambda *a, **k: None
    )

    def drop_cached_kv(self):
        if dropped is not None:
            dropped.append(1)
        return KVConnectorSchedulerBase.drop_cached_kv(self)

    hooks.update(is_offload=is_offload, drop_cached_kv=drop_cached_kv)
    return type("Tier", (KVConnectorSchedulerBase,), hooks)()


@pytest.mark.parametrize("is_offload", [True, False])
def test_an_engine_with_a_kv_connector_takes_no_other_weights(is_offload):
    # Asked when its launch starts to serve, before any load: the write would
    # not reach the node it exchanges KV with, and an offload tier could not
    # forget what it keeps, so at the resume it could only stay stopped.
    sched, seqs = _running(2)
    engine, dropped = _engine(sched), []
    sched.kv_connector = _connector(is_offload, dropped)

    reply = _run(engine, WEIGHTS_STOPPED_CMD, {"rewrite": True}, _answering_runners())

    assert "(Tier) exchanges or keeps KV" in reply["error"]
    # The question drops nothing and ends no request; its launch has it go on.
    assert not dropped and "aborted" not in reply
    _run(engine, WEIGHTS_IN_USE_CMD, {"changed": False})
    assert not engine._generation_paused and list(sched.running) == seqs
    # Stopping the weights it has rewrites nothing: not refused.
    assert "error" not in _run(engine, WEIGHTS_STOPPED_CMD, {}, _answering_runners())
    # An engine without one takes them.
    sched.kv_connector = None
    assert engine.other_weights_refusal() is None


def test_a_launch_tells_its_engines_why_and_logs_how_many_requests_ended(monkeypatch):
    sent, logged = [], []

    def tell(cmd, **kw):
        sent.append((cmd, kw))
        return [{"aborted": (2, 1)}, {"aborted": (0, 3)}]  # two DP engines

    llm = SimpleNamespace(core_mgr=SimpleNamespace(broadcast_utility_command_sync=tell))
    monkeypatch.setattr(llm_engine.logger, "warning", logged.append)
    llm_engine.LLMEngine._weights_stopped(llm, False, "other weights are loaded")

    reason = "server_abort: other weights are loaded"
    told = {"rewrite": False, "abort": reason, "undo": False}
    assert sent == [(WEIGHTS_STOPPED_CMD, told)]
    assert "ended 6 request(s) (2 running, 4 waiting)" in logged[0]
    # Only asked whether it could stop: no request ends, nothing to say.
    llm_engine.LLMEngine._weights_stopped(llm, True)
    assert sent[-1][1] == {"rewrite": True, "abort": None, "undo": False}
    assert len(logged) == 1


def test_a_restore_has_the_runners_undo_what_they_did_and_ends_no_request():
    sched, seqs = _running(2)
    engine = _engine(sched)
    asked = []

    def utility_rpc(method, payload, timeout):
        asked.append(method)
        return [RpcResult(payload.request_id, 0, value=["EPLB: back"])]

    runners = SimpleNamespace(utility_rpc=utility_rpc)
    reply = _run(engine, WEIGHTS_STOPPED_CMD, {"undo": True}, runners)
    # Once nothing runs on the weights; held until they are in use again.
    assert asked == ["await_forwards", "undo_weight_changes"]
    assert reply["result"] == ["EPLB: back"] and engine._generation_paused
    assert list(sched.running) == seqs
    # A launch gets what its engines undid (they all say the same).
    tell = lambda cmd, **kw: [reply, reply]
    llm = SimpleNamespace(core_mgr=SimpleNamespace(broadcast_utility_command_sync=tell))
    undone = llm_engine.LLMEngine._weights_stopped(llm, False, None, True)
    assert undone == ["EPLB: back"]


def test_a_dp_engine_syncs_its_state_while_its_runners_work_with_other_engines():
    # What the runners of every engine do together starts on a peer only once
    # that peer's state sync, which waits for this engine's, has returned.
    engine = _engine(Scheduler(MockConfig(num_kvcache_blocks=64)), DPEngineCoreProc)
    synced = []
    engine._sync_dp_state = lambda *flags: synced.append(flags)

    def utility_rpc(method, payload, timeout):
        deadline = time.monotonic() + 5
        while method == "weights_changed" and len(synced) < 2:
            assert time.monotonic() < deadline, "the engine does not sync"
            time.sleep(0.01)
        return [RpcResult(payload.request_id, 0)]

    runners = SimpleNamespace(utility_rpc=utility_rpc)
    reply = _run(engine, WEIGHTS_IN_USE_CMD, {"changed": True}, runners)
    # As a held rank does: no work of its own, not shutting down, held.
    assert "error" not in reply and synced[0] == (False, False, True)


@pytest.fixture
def launch(monkeypatch):
    """`LLMEngine` built with its engines and its weight cache session stood
    in: (order of what it did, commands sent to the engines, what its session
    was told)."""
    session = llm_engine.weight_session
    config = SimpleNamespace(
        parallel_config=SimpleNamespace(data_parallel_size=1),
        kv_cache_block_size=4,
        enable_rapidserve=False,
    )
    order, sent, served = [], [], []

    class Core:
        def __init__(self, config):
            order.append("engines")

        def broadcast_utility_command_sync(self, cmd, **kw):
            sent.append((cmd, kw))

        def close(self):
            order.append("engines closed")

    prepared = lambda model, tokenizer=None, **kw: (config, "tokenizer")
    monkeypatch.setattr(llm_engine, "prepare_config", prepared)
    monkeypatch.setattr(
        llm_engine, "InputOutputProcessor", lambda *a: SimpleNamespace()
    )
    monkeypatch.setattr(llm_engine, "CoreManager", Core)
    monkeypatch.setattr(llm_engine, "WorkerGrammarPreflight", lambda *a: None)
    serve = lambda *told: served.append(told) or True  # the session stays its own
    monkeypatch.setattr(session, "serve_notices", serve)
    monkeypatch.setattr(session, "close_session", lambda: order.append("closed"))
    return SimpleNamespace(order=order, sent=sent, served=served, session=session)


@pytest.mark.parametrize("preload", ["1", "0", "daemon"])
def test_an_engine_finds_its_daemon_first_and_hears_it_once_it_serves(
    monkeypatch, launch, preload
):
    opened = lambda config, model, kwargs: (
        launch.order.append(("session", model, kwargs)) or True
    )
    warned = []
    monkeypatch.setattr(launch.session, "open_session", opened)
    monkeypatch.setattr(llm_engine.logger, "warning", warned.append)
    monkeypatch.setenv("ATOM_PRELOAD", preload)

    engine = llm_engine.LLMEngine("m", max_num_seqs=3)

    if preload != "1":
        assert launch.order == ["engines"] and not launch.served
        # A daemon is started by the API server alone: said, not silent.
        said = any("ATOM_PRELOAD=daemon" in line for line in warned)
        assert said == (preload == "daemon")
        engine.close()
        assert launch.order == ["engines", "engines closed"]
        return
    # Its ranks map the weights of the daemon the session finds or starts.
    assert launch.order == [("session", "m", {"max_num_seqs": 3}), "engines"]
    ((stop, use),) = launch.served
    assert stop == engine._weights_stopped
    use(True)
    use(False)
    assert launch.sent == [
        (WEIGHTS_IN_USE_CMD, {"changed": True}),
        (WEIGHTS_IN_USE_CMD, {"changed": False}),
    ]
    # Closed, it is none of its daemon's servers any more.
    engine.close()
    assert launch.order[-2:] == ["closed", "engines closed"]


def test_generate_raises_for_a_request_the_server_ended():
    # Offline, there is no status to answer: its text is cut short.
    outputs = {2: {"finish_reason": "eos"}, 1: {"finish_reason": "max_tokens"}}
    engine, steps = object.__new__(llm_engine.LLMEngine), []
    engine.core_mgr = SimpleNamespace(
        reset_dp_router=lambda: None,
        offline_backpressure_batch=contextlib.nullcontext,
        is_alive=lambda: True,
    )
    engine.add_request = lambda *args, **kwargs: steps.clear()
    engine.is_finished = lambda: bool(steps)
    engine.step = lambda: steps.append(1)
    engine.io_processor = SimpleNamespace(postprocess=lambda seqs: outputs)
    assert engine.generate(["a", "b"], None) == [outputs[1], outputs[2]]
    outputs[2]["finish_reason"] = "server_abort: other weights are loaded"
    with pytest.raises(RuntimeError, match="other weights are loaded"):
        engine.generate(["a", "b"], None)
    with pytest.raises(RuntimeError, match="other weights are loaded"):
        engine.generate_multimodal([[1], [2]], None, [{}, {}])


def test_an_engine_without_a_session_leaves_anothers_alone(monkeypatch, launch):
    # The second engine of a process (or a launch that goes without the
    # cache): the session is the first one's to serve and to close.
    answers = iter([True, False])
    monkeypatch.setattr(launch.session, "open_session", lambda *a: next(answers))
    monkeypatch.setenv("ATOM_PRELOAD", "1")

    first = llm_engine.LLMEngine("m")
    second = llm_engine.LLMEngine("m")

    assert len(launch.served) == 1 and launch.served[0][0] == first._weights_stopped
    second.close()
    assert "closed" not in launch.order
    first.close()
    assert launch.order.count("closed") == 1


def test_an_engine_whose_session_closed_as_it_came_up_leaves_a_later_ones_alone(
    monkeypatch, launch
):
    # Its ranks loaded from disk, or its daemon did not take its main process:
    # the session is closed by then, and the next engine may have opened one.
    monkeypatch.setenv("ATOM_PRELOAD", "1")
    monkeypatch.setattr(launch.session, "open_session", lambda *a: True)
    answers = iter([False, True])
    monkeypatch.setattr(launch.session, "serve_notices", lambda *told: next(answers))

    first = llm_engine.LLMEngine("m")
    second = llm_engine.LLMEngine("m")

    first.close()
    assert "closed" not in launch.order
    second.close()
    assert launch.order.count("closed") == 1


def test_an_engine_that_does_not_come_up_gives_its_session_back(monkeypatch, launch):
    # Else the next engine of the process would be told another one has it.
    monkeypatch.setenv("ATOM_PRELOAD", "1")
    monkeypatch.setattr(launch.session, "open_session", lambda *a: True)

    def dies(*told):
        raise RuntimeError("a rank died")

    monkeypatch.setattr(launch.session, "serve_notices", dies)
    with pytest.raises(RuntimeError, match="a rank died"):
        llm_engine.LLMEngine("m")
    # And the engines it had started are closed, not left beside the next.
    assert launch.order == ["engines", "closed", "engines closed"]
    del launch.order[:]
    monkeypatch.setattr(llm_engine, "CoreManager", dies)
    with pytest.raises(RuntimeError, match="a rank died"):
        llm_engine.LLMEngine("m")
    assert launch.order == ["closed"]
    # One that went without the cache has no session to give back.
    del launch.order[:]
    monkeypatch.setattr(launch.session, "open_session", lambda *a: False)
    with pytest.raises(RuntimeError, match="a rank died"):
        llm_engine.LLMEngine("m")
    assert launch.order == []


# ── the busy loops ─────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "flag",
    ["_is_rl_weights_offloaded", "_weight_sync_fenced", "_generation_paused"],
)
def test_each_flag_alone_holds_the_engine(flag):
    engine = _engine(Scheduler(MockConfig(num_kvcache_blocks=64)))
    assert not engine._is_engine_held()

    setattr(engine, flag, True)

    assert engine._is_engine_held()


@pytest.mark.parametrize("offloaded, reported", [(False, [False]), (True, [])])
def test_a_held_engine_reports_kv_transfers_back_but_starts_none(offloaded, reported):
    engine = _engine(Scheduler(MockConfig(num_kvcache_blocks=64)))
    engine._is_rl_weights_offloaded = offloaded
    engine.has_pending_kv_work = lambda: True
    calls = []
    engine._advance_idle_kv_transfer = lambda dispatch_new=True: calls.append(
        dispatch_new
    )

    engine._report_held_kv_work()

    assert calls == reported, "nothing runs while the KV pool may be released"


def test_one_held_dp_rank_holds_every_rank():
    reported = []
    closed = []

    def sync_dp_state(local_unfinished, shutdown, held, hidden=False):
        reported.append((local_unfinished, held))
        return False, True, held  # everyone agrees to stop

    proc = SimpleNamespace(
        label="test",
        utility_queue=None,
        _is_rl_weights_offloaded=False,
        _weight_sync_fenced=False,
        _generation_paused=True,
        _report_backlog=False,
        _idle_when_blocked=False,
        _dp_group_hidden_work=False,
        pull_and_process_input_queue=lambda: True,
        _sync_dp_state=sync_dp_state,
        _validate_dp_sync_interval=lambda interval: interval,
        _drain_kv_work_at_exit=lambda: None,
        scheduler=SimpleNamespace(
            heartbeat_throughput=lambda _: None,
            is_finished=lambda: False,  # requests are waiting
            publish_kv_events=lambda: None,
            shutdown_kv_events=lambda: None,
            close_kv_connector=lambda: closed.append(True),
        ),
        utility_handler=SimpleNamespace(
            process_queue=lambda *args: None, push_metrics=lambda **kw: None
        ),
    )

    DPEngineCoreProc.busy_loop(proc)

    # It offers no work and asks to be held; the MAX reduction holds the group.
    assert reported == [(False, True)]
    assert closed == [True]


# ── pipeline parallelism ───────────────────────────────────────────────────


def _pp_engine(is_head, in_flight, completes):
    engine = _engine(Scheduler(MockConfig(num_kvcache_blocks=64)), PPEngineCoreProc)
    engine.is_head = is_head
    engine._in_flight = deque(in_flight)

    def collect(poll_ms):
        if completes and engine._in_flight:
            engine._in_flight.popleft()

    engine._collect_pp_completions = collect
    return engine


def test_the_pp_head_pauses_once_its_batches_are_retired():
    engine = _pp_engine(True, ["batch 1", "middle chunk"], completes=True)

    reply = _run(engine, PAUSE_GENERATION_CMD)

    assert "error" not in reply and engine._generation_paused
    assert not engine._in_flight


def test_the_pp_head_refuses_a_pause_its_pipeline_does_not_empty_for():
    engine = _pp_engine(True, ["middle chunk"], completes=False)

    reply = _run(engine, PAUSE_GENERATION_CMD, {"timeout": 0.05})

    assert "still in the pipeline" in reply["error"]
    assert not engine._generation_paused, "paused or not, never half"
    # A weight cache daemon's stop is refused the same way: the engine lives.
    stop = {"timeout": 0.05, "abort": "server_abort: x"}
    reply = _run(engine, WEIGHTS_STOPPED_CMD, stop, _answering_runners())
    assert "still in the pipeline" in reply["error"]
    assert not engine._generation_paused


def test_a_later_pp_stage_keeps_forwarding_what_the_head_sent():
    engine = _pp_engine(False, ["batch 1"], completes=False)

    reply = _run(engine, PAUSE_GENERATION_CMD)

    assert "error" not in reply
    assert not engine._generation_paused and not engine._is_engine_held()


@pytest.mark.parametrize("is_head", [True, False])
def test_a_pp_stage_takes_no_other_weights(is_head):
    # A later stage goes on forwarding while they would be written.
    engine = _pp_engine(is_head, [], completes=True)

    rewrite = {"rewrite": True}
    reply = _run(engine, WEIGHTS_STOPPED_CMD, rewrite, _answering_runners())

    assert reply["error"] == "pipeline stages do not stop and go on together"
    # A stop alone rewrites nothing: not refused.
    assert "error" not in _run(engine, WEIGHTS_STOPPED_CMD, {}, _answering_runners())


# ── the API ────────────────────────────────────────────────────────────────


def test_async_llm_engine_pauses_and_resumes_every_engine():
    sent = []
    engine = AsyncLLMEngine.__new__(AsyncLLMEngine)
    engine.core_mgr = SimpleNamespace(
        broadcast_utility_command_sync=lambda cmd, **kw: sent.append((cmd, kw))
    )

    engine.pause_generation()
    engine.resume_generation()

    assert [cmd for cmd, _ in sent] == [PAUSE_GENERATION_CMD, RESUME_GENERATION_CMD]
    assert sent[0][1]["mode"] == "keep"
