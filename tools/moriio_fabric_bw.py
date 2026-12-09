# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""P->D write bandwidth of MoRIIO over the UALink fabric, without a server
(LLM-Booster #716, 12-07: the K3 path against the raw fabric).

G writer GPUs on tray A each push into their pair on tray B, laid out like one
Kimi-K3 PP stage: ``--mla-layers`` PAGE regions of ``--block-bytes`` a block in
one fabric pool (one batch, one segment per region per contiguous block run),
then per-request KDA state, one write per state tensor (``--kda-layers`` x
``--state-tensor-bytes``), each from its own registration, as the connector
does (`_write_pages` + `_state_writes`).

    # tray A (writers)                          # tray B (receivers)
    torchrun --nnodes 2 --nproc_per_node 1 --node_rank 0 \\
        --master_addr <A> --master_port 29561 tools/moriio_fabric_bw.py
    torchrun --nnodes 2 --nproc_per_node 1 --node_rank 1 \\
        --master_addr <A> --master_port 29561 tools/moriio_fabric_bw.py

``--nproc_per_node 4`` on both runs four pairs at once (one tray's four PP
stages writing to four D GPUs). Rank r of node 0 writes to rank r + G.

Modes, each a table of push size x pushes in flight:
- raw    one contiguous segment per push: the fabric's own rate.
- kv     the PAGE batch alone, blocks in runs of ``--run-blocks`` (1 = every
         block its own run, as on a long-running pool; 0 = one run).
- state  the KDA state writes alone (fixed bytes a push).
- push   kv + state, as one hand-off.
The gap between raw and kv / push at equal bytes is the software path: segments
per batch, posts per push, and how many pushes are kept in flight.

SAFETY. Cross-tray fabric writes have reset trays booted in different batches
(LLM-Booster #813; tools/pp_fabric_probe.py). Run only on idle trays booted
together, with the owners' agreement. The tool writes one small checked batch
first and stops every rank at the first failure.
"""

import argparse
import os
import statistics
import time
import uuid
import warnings

import torch
import torch.distributed as dist

MB = 1 << 20


def say(rank, msg):
    print(f"[moriio_fabric_bw rank {rank}] {msg}", flush=True)


def agree(ok: bool) -> bool:
    t = torch.tensor([int(ok)], dtype=torch.int32)
    dist.all_reduce(t, op=dist.ReduceOp.MIN)
    return bool(t.item())


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--modes", default="raw,kv,state,push")
    p.add_argument("--sizes-mb", default="1,4,16,64,128,256", help="KV bytes a push")
    p.add_argument("--inflight", default="1,2,4,8", help="pushes posted at once")
    p.add_argument("--mla-layers", type=int, default=3, help="PAGE regions a stage")
    p.add_argument(
        "--block-bytes", type=int, default=128 * 576, help="a region's block"
    )
    p.add_argument(
        "--run-blocks", type=int, default=1, help="blocks a run; 0 = one run"
    )
    p.add_argument("--kda-layers", type=int, default=9)
    p.add_argument(
        "--state-tensor-bytes",
        default="393216,3145728,524288,524288,524288",
        help="one slot of each KDA layer's state tensors (conv, ssm, replay k/u/g)",
    )
    p.add_argument("--state-slots", type=int, default=16)
    p.add_argument("--pool-gb", type=float, default=6.0, help="fabric pool a GPU")
    p.add_argument("--reps", type=int, default=5)
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--streams", type=int, default=64, help="FabricBackendConfig")
    p.add_argument("--events", type=int, default=64, help="FabricBackendConfig")
    p.add_argument("--timeout-s", type=float, default=60.0)
    return p.parse_args()


class Side:
    """One GPU's engine, fabric pool and state tensors, registered."""

    def __init__(self, args, rank, device):
        from mori.io import (
            BackendType,
            FabricBackendConfig,
            IOEngine,
            IOEngineConfig,
            MemoryLocationType,
        )

        from atom.kv_transfer.disaggregation.moriio.fabric import (
            allocate_fabric_pool,
            desc_fabric_info,
            fabric_state_pool,
        )
        from atom.utils.network import get_ip

        self.device = device
        self.engine = IOEngine(
            f"fabric_bw:{get_ip()}:{rank}:{uuid.uuid4().hex[:8]}",
            IOEngineConfig(host=str(get_ip()), port=0),
        )
        # As the connector: a fabric copy kernel that fails to load only warns.
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            self.engine.create_backend(
                BackendType.FABRIC, FabricBackendConfig(args.streams, args.events)
            )
        loc = MemoryLocationType.GPU
        nbytes = int(args.pool_gb * (1 << 30))
        self.pool = allocate_fabric_pool(nbytes, device)
        self.pool_desc = self.engine.register_memory(
            self.pool.data_ptr(), nbytes, device.index, loc
        )
        has_handle, self.vpod = desc_fabric_info(self.pool_desc.pack())
        if not has_handle:
            raise RuntimeError("the pool has no fabric handle")
        # Pattern the pool so a checked write has something to compare.
        g = torch.Generator(device=device).manual_seed(rank)
        self.pool.view(torch.uint8)[: 64 * MB].copy_(
            torch.randint(
                0, 256, (64 * MB,), dtype=torch.uint8, device=device, generator=g
            )
        )
        self.state = []
        sizes = [int(s) for s in args.state_tensor_bytes.split(",") if s]
        with fabric_state_pool():
            for layer in range(args.kda_layers):
                for i, slot_bytes in enumerate(sizes):
                    t = torch.empty(
                        args.state_slots * slot_bytes, dtype=torch.uint8, device=device
                    )
                    t.fill_((layer * 7 + i) % 251)
                    desc = self.engine.register_memory(
                        t.data_ptr(), t.numel(), device.index, loc
                    )
                    self.state.append((f"l{layer}.{i}", t, desc, slot_bytes))
        torch.cuda.synchronize(device)

    def published(self):
        return {
            "engine": self.engine.get_engine_desc().pack(),
            "pool": self.pool_desc.pack(),
            "state": [d.pack() for _, _, d, _ in self.state],
        }


class Writer:
    """Sessions from a writer's side to its pair's pool and state tensors."""

    def __init__(self, side, peer):
        from mori.io import EngineDesc, MemoryDesc

        self.side = side
        side.engine.register_remote_engine(EngineDesc.unpack(peer["engine"]))
        self.page = side.engine.create_session(
            side.pool_desc, MemoryDesc.unpack(peer["pool"])
        )
        self.state = [
            (side.engine.create_session(desc, MemoryDesc.unpack(remote)), slot_bytes)
            for (_, _, desc, slot_bytes), remote in zip(side.state, peer["state"])
        ]

    def post(self, session, l_offs, r_offs, sizes):
        uid = self.side.engine.allocate_transfer_uid()
        return session.batch_write(l_offs, r_offs, sizes, uid)


def kv_batch(args, push_index, kv_bytes, pool_bytes, contiguous):
    """(local offsets, remote offsets, sizes) of one push's PAGE batch.

    Regions sit one after another in the pool, each ``blocks_per_region``
    blocks; a push takes its own block range, laid out in runs of
    ``--run-blocks`` with a one-block hole between runs (so runs do not merge),
    the same block ids on both ends. ``contiguous`` packs the bytes as one
    segment instead (raw)."""
    unit = args.block_bytes
    regions = args.mla_layers
    blocks = max(1, kv_bytes // (unit * regions))
    if contiguous:
        size = blocks * unit * regions
        off = push_index * size
        if off + size > pool_bytes:
            raise ValueError("pool too small for raw pushes; raise --pool-gb")
        return [off], [off], [size], blocks
    run = blocks if args.run_blocks <= 0 else args.run_blocks
    span = blocks + (blocks + run - 1) // run  # blocks plus a hole after each run
    blocks_per_region = pool_bytes // (unit * regions)
    first = push_index * span
    if first + span > blocks_per_region:
        raise ValueError(
            "pool too small for this push size x in flight; raise --pool-gb"
        )
    ids, b = [], first
    while len(ids) < blocks:
        take = min(run, blocks - len(ids))
        ids.extend(range(b, b + take))
        b += take + 1
    l_offs, r_offs, sizes = [], [], []
    for region in range(regions):
        base = region * blocks_per_region * unit
        start = prev = None
        for blk in ids + [None]:
            if blk is not None and prev is not None and blk == prev + 1:
                prev = blk
                continue
            if start is not None:
                l_offs.append(base + start * unit)
                r_offs.append(base + start * unit)
                sizes.append((prev - start + 1) * unit)
            start = prev = blk
    return l_offs, r_offs, sizes, blocks


def run_case(w, args, mode, kv_bytes, inflight):
    """Post ``inflight`` pushes back to back, wait for all; return timings."""
    pool_bytes = w.side.pool.numel()
    batches = []
    for i in range(inflight):
        if mode in ("raw", "kv", "push"):
            batches.append(
                ("page", kv_batch(args, i, kv_bytes, pool_bytes, mode == "raw"))
            )
        if mode in ("state", "push"):
            slot = i % args.state_slots
            for session, slot_bytes in w.state:
                off = slot * slot_bytes
                batches.append(("state", (session, [off], [off], [slot_bytes])))
    nbytes = segments = 0
    for kind, b in batches:
        sizes = b[2] if kind == "page" else b[3]
        nbytes += sum(sizes)
        segments += len(sizes)
    dist.barrier(group=args.writers)
    t0 = time.perf_counter()
    statuses = []
    for kind, b in batches:
        if kind == "page":
            statuses.append(w.post(w.page, b[0], b[1], b[2]))
        else:
            statuses.append(w.post(*b))
    t_post = time.perf_counter()
    deadline = t0 + args.timeout_s
    while not all(s.Succeeded() or s.Failed() for s in statuses):
        if time.perf_counter() > deadline:
            raise TimeoutError(
                f"{mode} {kv_bytes} x{inflight}: writes not done in {args.timeout_s}s"
            )
    t_done = time.perf_counter()
    failed = [s for s in statuses if s.Failed()]
    if failed:
        raise RuntimeError(
            f"{mode}: {len(failed)} writes failed: {failed[0].Message()}"
        )
    return {
        "bytes": nbytes,
        "segments": segments,
        "posts": len(statuses),
        "post_ms": (t_post - t0) * 1e3,
        "total_ms": (t_done - t0) * 1e3,
    }


def checked_write(w, peer_rank, args):
    """One small PAGE batch, then the receiver compares bytes (stops at a mismatch)."""
    l_offs, r_offs, sizes, _ = kv_batch(args, 0, 4 * MB, w.side.pool.numel(), False)
    s = w.post(w.page, l_offs, r_offs, sizes)
    s.Wait()
    return s.Succeeded(), (l_offs, sizes)


def main():
    args = parse_args()
    dist.init_process_group("gloo")
    rank, world = dist.get_rank(), dist.get_world_size()
    local = int(os.environ.get("LOCAL_RANK", "0"))
    pairs = world // 2
    is_writer = rank < pairs
    device = torch.device("cuda", local)
    torch.cuda.set_device(device)
    args.writers = dist.new_group(list(range(pairs)), backend="gloo")

    try:
        side = Side(args, rank, device)
        ok = True
    except Exception as e:  # noqa: BLE001
        say(rank, f"setup failed: {e!r}")
        ok, side = False, None
    if not agree(ok):
        return
    say(
        rank,
        f"fabric pool {args.pool_gb:.1f} GiB and {len(side.state)} state tensors registered",
    )
    vpods = [None] * world
    dist.all_gather_object(vpods, side.vpod)
    if rank == 0:
        say(rank, f"vPOD per rank: {vpods}")
    if len(set(vpods)) != 1:
        say(rank, "stopping: the GPUs are not in one vPOD")
        return
    pubs = [None] * world
    dist.all_gather_object(pubs, side.published())
    peer_rank = rank + pairs if is_writer else rank - pairs
    peer = pubs[peer_rank]

    w = None
    if is_writer:
        try:
            w = Writer(side, peer)
            ok, (offs, sizes) = checked_write(w, peer_rank, args)
        except Exception as e:  # noqa: BLE001
            say(rank, f"first write failed: {e!r}")
            ok, offs, sizes = False, [], []
        meta = [offs, sizes]
    else:
        from mori.io import EngineDesc

        side.engine.register_remote_engine(EngineDesc.unpack(peer["engine"]))
        meta = None
    if not agree(ok):
        say(rank, "stopping: the first write did not succeed on every pair")
        return
    # The receiver checks the checked batch against its writer's bytes.
    metas = [None] * world
    dist.all_gather_object(metas, meta)
    if not is_writer:
        offs, sizes = metas[peer_rank]
        got = torch.cat([side.pool[o : o + n] for o, n in zip(offs, sizes)]).cpu()
        mine = None
    else:
        got = None
        mine = torch.cat([side.pool[o : o + n] for o, n in zip(offs, sizes)]).cpu()
    blobs = [None] * world
    dist.all_gather_object(blobs, mine)
    ok = True
    if not is_writer:
        ok = bool(torch.equal(got, blobs[peer_rank]))
        say(
            rank,
            f"checked write from rank {peer_rank}: {'bytes match' if ok else 'MISMATCH'}",
        )
    if not agree(ok):
        return

    modes = [m for m in args.modes.split(",") if m]
    sizes_mb = [float(s) for s in args.sizes_mb.split(",") if s]
    inflights = [int(s) for s in args.inflight.split(",") if s]
    rows = []
    for mode in modes:
        for size in sizes_mb if mode != "state" else [0.0]:
            for inflight in inflights:
                result = None
                err = None
                if is_writer:
                    try:
                        runs = []
                        for i in range(args.warmup + args.reps):
                            r = run_case(w, args, mode, int(size * MB), inflight)
                            if i >= args.warmup:
                                runs.append(r)
                        med = statistics.median(r["total_ms"] for r in runs)
                        result = dict(
                            runs[0],
                            total_ms=med,
                            post_ms=statistics.median(r["post_ms"] for r in runs),
                        )
                    except Exception as e:  # noqa: BLE001
                        err = repr(e)
                else:
                    # Receivers mirror the writers' barriers only through `agree`.
                    pass
                if not agree(err is None):
                    if err:
                        say(rank, f"{mode} {size} MB x{inflight}: {err}")
                    say(rank, "stopping at the first failure")
                    return _report(rank, rows)
                out = [None] * world
                dist.all_gather_object(out, result)
                if rank == 0:
                    res = [r for r in out[:pairs] if r]
                    gbps = [r["bytes"] / r["total_ms"] / 1e6 for r in res]
                    row = {
                        "mode": mode,
                        "kv_mb": size,
                        "inflight": inflight,
                        "segments": res[0]["segments"],
                        "posts": res[0]["posts"],
                        "bytes_mb": res[0]["bytes"] / MB,
                        "post_ms": statistics.median(r["post_ms"] for r in res),
                        "total_ms": statistics.median(r["total_ms"] for r in res),
                        "gbps_pair_min": min(gbps),
                        "gbps_all_pairs": sum(gbps),
                    }
                    rows.append(row)
                    say(
                        rank,
                        f"{mode:<5} {size:7.1f} MB x{inflight:<2}  "
                        f"{row['bytes_mb']:8.1f} MB  {row['segments']:5d} seg "
                        f"{row['posts']:4d} posts  post {row['post_ms']:7.3f} ms  "
                        f"total {row['total_ms']:8.3f} ms  "
                        f"{row['gbps_pair_min']:7.1f} GB/s a pair (min), "
                        f"{row['gbps_all_pairs']:7.1f} GB/s all pairs",
                    )
    _report(rank, rows)
    dist.barrier()


def _report(rank, rows):
    if rank != 0 or not rows:
        return
    print("\n" + ",".join(rows[0]))
    for r in rows:
        print(
            ",".join(f"{v:.3f}" if isinstance(v, float) else str(v) for v in r.values())
        )


if __name__ == "__main__":
    main()
