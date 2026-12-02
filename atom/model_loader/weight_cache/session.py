# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A server launch's side of the weight cache, in its main process: find the
daemon that serves the launch, or start or replace one. Once, and before any
rank process runs: the ranks map what this found (their Config carries it),
or, where they cannot use it after all, stop it (client)."""

from __future__ import annotations

import contextlib
import copy
import os
import socket
import threading
import time
from typing import NamedTuple

from atom.config import local_device_index
from atom.model_loader.weight_cache.key import compute_key
from atom.model_loader.weight_cache.preload import (
    _detail,
    _fail,
    _hold_unused,
    _InUse,
    _off,
    _spawn_daemon,
    await_freed,
    gpu_identities,
    launch_ranks,
    record_launch,
    session_holds,
    stop_daemon,
    uncacheable,
    unsupported,
    vram_used,
)
from atom.model_loader.weight_cache.transport import (
    PROTOCOL,
    _recv,
    _send,
    daemon_alive,
    daemon_socket,
    daemon_state,
    gpu_path,
)
from atom.model_loader.weight_cache.values import _TAG, _Miss, logger

# The launch's connection to its daemon's socket: open, the launch uses the
# daemon, from before its ranks take their weights.
_control: socket.socket | None = None
# What this process's launch decided (_find_or_start), while it uses a
# daemon: its ranks have it in their Config (weight_cache_session).
_session: dict | None = None
# The launch's servers are stopped by its daemon, and not resumed (_listen).
_stopped = False
# The launch's ranks (_Rank), kept for serve_notices.
_mine: list = []
# Where the daemon says the launch before left the experts it moved
# (_Server._placement), for the launch's ranks.
_placement: dict = {}


class _Rank(NamedTuple):
    """One rank process of the launch, before it runs."""

    path: str  # its GPU's name (gpu_path)
    gpu: str  # gpu_identity
    key: dict  # its cache key, as a daemon's main process has its ranks'


def _ranks(config) -> list[_Rank]:
    gpus = gpu_identities()
    ranks = []
    # A copy: laying the ranks out is the engine's to do to the Config.
    for rank, cfg in launch_ranks(copy.deepcopy(config)):
        gpu = gpus[local_device_index(cfg, rank)]
        key = compute_key(cfg, rank)
        ranks.append(_Rank(gpu_path(gpu), gpu, key))
    return ranks


def open_session(config, model: str, kwargs: dict) -> bool:
    """Called once by an engine's main process (ATOM_PRELOAD=1) with its
    Config and the engine arguments it comes from (LLMEngine's), before it
    starts its ranks. True: its launch uses a daemon, which its ranks find in
    their Config (``weight_cache_session``), and the session is this engine's
    to serve (`serve_notices`) and to close (`close_session`). False: it goes
    without the cache, and calls neither. Raises when the daemon on the
    launch's GPUs would have to be replaced and other servers use it."""
    global _session
    if _session is not None:
        # One launch a process: this engine's ranks must not take, or stop,
        # the daemon of the one that has it, whose session stays as it is.
        _off("another engine of this process already uses a weight cache daemon")
        return False
    launch = record_launch(model, kwargs)
    if launch is None:
        return False
    why = unsupported(config)
    if why:
        _off(f"the weight cache does not support {', '.join(why)}")
        return False
    try:
        session = _find_or_start(_ranks(config), launch)
    except _Miss as e:
        _off(str(e))
        return False
    except _InUse:
        raise
    except Exception as e:  # noqa: BLE001 - the launch runs all the same
        _off(f"no weight cache daemon could be looked for or started ({e!r})")
        return False
    config.weight_cache_session = _session = session
    return True


def close_session() -> None:
    """The launch uses its daemon no more: the engine whose session it is
    closes, or its ranks load from disk."""
    global _control, _session, _stopped
    _session, _stopped = None, False
    conn, _control = _control, None
    if conn is not None:
        with contextlib.suppress(OSError):
            conn.shutdown(socket.SHUT_RDWR)  # wakes the thread that listens
        conn.close()


def _find_or_start(ranks: list[_Rank], launch: str) -> dict:
    """The session of ``launch``: the daemon its ranks take their weights
    from (client.load_from_cache). One on the launch's GPUs that does not
    serve it is stopped first. Raises _Miss: the launch loads from disk."""
    paths = [r.path for r in ranks]
    _mine[:] = ranks
    session = {"launch": launch, "paths": paths}
    held = {p: daemon_state(p) or {} for p in paths if daemon_alive(p)}
    if held:
        daemons = {(s.get("daemon_pid"), s.get("socket")) for s in held.values()}
        pid, sock = next(iter(daemons))
        if len(daemons) > 1:
            pid, reasons = None, ["daemons of several launches hold its GPUs"]
        elif len(held) < len(paths):
            reasons = ["it holds only some of this launch's GPUs"]
        elif sock is None:
            reasons = ["another version of ATOM started it"]
        else:
            reasons = _attach(sock, ranks, launch)
            if not reasons:
                log = next(iter(held.values())).get("log")
                return {
                    **session,
                    "socket": sock,
                    "pid": pid,
                    "log": log,
                    "placement": dict(_placement),
                }
        logger.warning(
            f"{_TAG} stopping the weight cache daemon{f' (pid {pid})' if pid else ''}, "
            f"it cannot be used here:\n  {_detail(reasons)}"
        )
        _stop_daemon([r for r in ranks if r.path in held], held, reasons, pid, launch)
    marked = next((m for m in map(uncacheable, (r.key for r in ranks)) if m), None)
    if marked is not None:
        raise _Miss(
            "a daemon found that this load leaves state the cache cannot share "
            "(python -m atom.model_loader.weight_cache stop forgets this):\n  "
            + _detail(marked)
        )
    started = _spawn_daemon(launch)
    logger.info(
        f"{_TAG} started weight cache daemon pid {started['pid']} (log "
        f"{started['log']}); the ranks wait for it to load"
    )
    return {
        **session,
        **started,
        "socket": daemon_socket(started["pid"]),
        "started": True,
    }


def serve_notices(stop, use) -> bool:
    """Called by the engine whose session this is (`open_session` True) once
    its ranks serve: from here on it does what the daemon's `stop` and `load`
    ask of the servers that have its weights. ``stop(rewrite, why,
    undo=False)``: return once
    nothing of them runs on the weights, and nothing does until
    ``use(changed)`` (``changed``: they hold other values now); with ``why``
    every request they have ends first, told that; with ``undo`` what they
    did to the weights since their load is undone (returned, for a
    `restore`); raise if they cannot, or, with ``rewrite``, could not go on
    with other values. False: the session is closed, no longer that
    engine's to close (the process's next engine may open one)."""
    if _session is None:
        return False  # the launch loaded from disk
    if not all(session_holds(_session, p) for p in _session["paths"]):
        # No daemon to ask from here: its ranks could not use its weights and
        # stopped it (client), or it has gone since they took them.
        logger.warning(
            f"{_TAG} this launch's weight cache daemon (pid {_session['pid']}) "
            "holds its GPUs no more: its ranks stopped it and loaded from disk "
            "(their logs say why), or it has gone since they took its weights, "
            "which they keep. Its weights cannot be stopped or loaded from here"
        )
        close_session()
        return False
    # The launch started the daemon: its ranks have its weights by now.
    why = (
        []
        if _control is not None
        else _attach(_session["socket"], _mine, _session["launch"])
    )
    if why:
        # Its ranks keep the weights they mapped; nothing here can change them.
        logger.warning(
            f"{_TAG} this launch's weight cache daemon does not take its main "
            f"process, so its weights cannot be stopped or loaded from here:\n  "
            f"{_detail(why)}"
        )
        close_session()
        return False
    try:
        stop(True, None)  # only asked whether it could: no request ends
        why = None
    except Exception as e:  # noqa: BLE001 - told to whoever asks for a load
        why = str(e) or repr(e)
    use(False)
    with contextlib.suppress(OSError):  # the daemon may have gone
        _send(_control, {"serves": True, "rewrite": why})
    threading.Thread(
        target=_listen, args=(_control, stop, use), name="weight-cache", daemon=True
    ).start()
    return True


def _held() -> dict | None:
    """This launch's session while it has its daemon's weights (None: not)."""
    return _session if _control is not None else None


class _Unanswered(ConnectionError):
    """The daemon took a request and went before it answered."""


def _ask(session: dict, request: dict, timeout: float | None = 10) -> dict:
    """What the launch's own daemon answers: another one may hold its GPUs
    by now, and is not this launch's to change."""
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
        sock.settimeout(30)
        sock.connect(session["socket"])
        sock.settimeout(timeout)
        _send(sock, {"v": PROTOCOL, **request})
        try:
            return _recv(sock)
        except Exception as e:  # noqa: BLE001 - it had the request by then
            raise _Unanswered(repr(e)) from None


def change_weights(cmd: str, model: str | None, said: dict) -> list[str]:
    """Have this launch's daemon `stop` its weights, `load` the checkpoint at
    ``model`` into them, or `restore` them as their load left them (the API
    server's /model_weight routes): for every server that has them. Returns
    why it did not ([]: it did); ``said``: what else the daemon answered
    (`_Server._change`: what a restore did, whether the servers are stopped,
    ``failed`` for one not done after it began, ``busy`` while another one is
    under way), or ``unreachable``: it could not be asked."""
    session = _held()
    if session is None:
        return ["no weight cache daemon holds this server's weights (ATOM_PRELOAD)"]
    request = {"cmd": cmd, **({"model": model} if model else {})}
    try:
        reply = _ask(session, request, None)  # a load takes as long as loading
    except _Unanswered as e:
        # It may have stopped the servers, or begun to write: not a refusal.
        said.update(failed=True, stopped=_stopped, unfollowed=False)
        left = ": this server serves nothing more, restart it" if _stopped else ""
        return [f"the daemon has gone before it answered ({e}){left}"]
    except Exception as e:  # noqa: BLE001
        said["unreachable"] = True
        return [f"the daemon does not answer: {e!r}"]
    said.update(reply)
    return reply.get("why") or ([reply["error"]] if "error" in reply else [])


def server_state(said: dict) -> dict:
    """What a daemon says of the servers that have its weights (a ping's or
    a change's answer), under the names the routes give it."""
    return {
        "stopped": bool(said.get("stopped")),
        # A server could not go on with the weights as loaded and is stopped:
        # a load of that checkpoint has it try again.
        "server_not_resumed": bool(said.get("unfollowed")),
    }


def weights_status() -> dict | None:
    """What this launch's daemon holds (``error``: it does not answer); None:
    the launch has no daemon's."""
    session = _held()
    if session is None:
        return None
    path = session["paths"][0]
    try:
        said = _ask(session, {"cmd": "ping"})
    except Exception as e:  # noqa: BLE001 - gone, e.g. stopped with --force
        return {"error": f"the daemon does not answer: {e!r}"}
    state = daemon_state(path) or {}
    return {
        "model_path": state.get("model"),
        **server_state(said),
        "servers": said.get("clients", {}).get(os.path.basename(path), 0),
        "daemon_pid": state.get("daemon_pid"),
    }


# What a client whose request a stop ended is told.
_ENDED_BY_LOAD = "the server is loading other model weights, send the request again"
_ENDED_BY_RESTORE = "the server is restoring its model weights, send the request again"
_ENDED_BY_STOP = "the server's model weights are stopped until a load or a restore"


def _listen(conn: socket.socket, stop, use) -> None:
    """Do what the daemon tells this launch, and answer why it could not."""
    global _stopped
    # Weights that changed, which its engines could not go on with: they are
    # told so again at the next `use`, whatever that one says.
    owed = False
    while True:
        try:
            told = _recv(conn, limit=1 << 20)
        except Exception:  # noqa: BLE001 - the daemon has gone
            if _stopped and conn is _control:
                # Not resumed: a load may have written part of the weights.
                logger.error(
                    f"{_TAG} the weight cache daemon has gone while this server "
                    "was stopped: it serves nothing more, restart it"
                )
            return
        stops, undone = told["event"] != "use", None
        # The checkpoint a stop is for, or the one the weights now are.
        model = told.get("load" if stops else "model")
        if told["event"] == "stop":
            what = f"a load of {model} starts" if model else "the weights are stopped"
            if told["restore"]:
                what = "a restore writes the weights again"
            logger.warning(
                f"{_TAG} {what}: this server ends the requests it has, and new "
                "ones wait until the weights are in use again"
            )
        try:
            if told["event"] == "undo":
                # A restore: held, with every request kept, and what its
                # engines did to the weights since their load undone.
                _stopped = True
                undone = stop(False, None, True)
            elif stops:
                _stopped = True  # until a `use` its engines follow
                ended = _ENDED_BY_LOAD if model else _ENDED_BY_STOP
                stop(False, _ENDED_BY_RESTORE if told["restore"] else ended)
            else:
                owed = owed or told["changed"]
                use(owed)
                owed = _stopped = False
            why = None
        except Exception as e:  # noqa: BLE001 - told to the daemon
            why = str(e) or repr(e)  # never empty: that reads as done
        if why:
            logger.error(
                f"{_TAG} this server could not {'stop' if stops else 'go on'}: {why}"
            )
        elif not stops:
            logger.info(
                f"{_TAG} this server goes on"
                f"{f' with the weights of {model}' if model else ''}"
            )
        with contextlib.suppress(OSError):
            _send(conn, {"why": why, "undone": undone})


def _attach(sock: str, ranks: list[_Rank], launch: str) -> list[str]:
    """Ask the daemon at ``sock`` whether it serves ``launch``, and stay
    connected if it does. Returns why it does not ([]: it does)."""
    global _control
    request = {
        "cmd": "attach",
        "v": PROTOCOL,
        "launch": launch,
        "who": f"pid {os.getpid()}",
        "keys": {os.path.basename(r.path): r.key for r in ranks},
    }
    t0, said = time.monotonic(), False
    while True:
        conn = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            conn.settimeout(30)
            conn.connect(sock)
            _send(conn, request)
            reply = _recv(conn)
            conn.settimeout(None)
        except Exception as e:  # noqa: BLE001
            conn.close()
            return [f"it does not answer: {e!r}"]
        if reply.get("fits"):
            _control = conn
            _placement.clear()
            _placement.update(reply.get("placement") or {})
            return []
        conn.close()
        # Its ranks have not all taken their GPUs yet (they do in seconds), the
        # launch that had its weights is going (so are its ranks), or a load
        # is writing them (as long as a load takes).
        soon = reply.get("starting") or reply.get("leaving")
        wait = 900 if reply.get("changing") else 60 * bool(soon)
        if time.monotonic() - t0 >= wait:
            return reply.get("why") or [reply.get("error") or "it does not start"]
        if not said and (reply.get("changing") or reply.get("leaving")):
            what = "is loading" if reply.get("changing") else "has a launch that leaves"
            logger.info(f"{_TAG} the weight cache daemon {what}: waiting for it")
            said = True
        time.sleep(0.5)


def _stop_daemon(
    ranks: list[_Rank], held: dict, reasons: list[str], pid, launch: str
) -> None:
    """Stop what holds these GPUs and wait until their memory is free. Raises
    (_fail) when another launch's servers use it: they keep its weights in
    memory, so nothing else would fit."""
    holds = []
    try:
        for r in ranks:
            # Held: no server takes the weights between this and the stop.
            hold, why = _hold_unused(r.path, launch)
            holds.append(hold)
            if why:
                why = [why, "it would need a restart, since it cannot be used here:"]
                raise _fail("the launch", why + reasons, pid)
        try:
            # Read before any stop: one stop takes a daemon off all its GPUs.
            used = [vram_used(r.gpu) for r in ranks]
            stopped = [stop_daemon(r.path) for r in ranks]
            if any(stopped):  # else none held them any more: nothing to wait for
                for r, used0 in zip(ranks, used):
                    size = held[r.path].get("bytes") or 0
                    await_freed(lambda r=r: vram_used(r.gpu), used0, size, r.gpu)
        except Exception as e:  # noqa: BLE001 - it still holds the GPUs
            raise _fail(
                "the launch", [f"could not stop the daemon: {e}"], pid
            ) from None
    finally:
        for hold in holds:
            if hold is not None:
                hold.close()
