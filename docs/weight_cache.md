# Weight cache

Experimental, off by default. With `ATOM_PRELOAD=1` a daemon keeps a launch's
loaded weights (and its drafter's) on the GPUs:

- A restart of the server maps them over CUDA IPC instead of reading the
  checkpoint.
- A server that has them can write another checkpoint of the same model into
  them without a restart (`POST /model_weight/load`).

Checked on:

- DeepSeek-V4.1-Flash, TP4 with DSpark: restart, also with two API server
  processes (`--api-server-count 2`); with `ATOM_MONO_ENABLE=0` (a `load` is
  refused with its mono kernels on) also `load` of another checkpoint and
  back, `restore`, `stop`;
- DeepSeek-V4.1-Flash, DP attention + EP with DSpark, `ATOM_MONO_ENABLE=0`:
  restart, `load` and back, also with `ATOM_ENGRAM_UVA=0`;
- DeepSeek-V4.1-Flash, TP4 with `ATOM_ENGRAM_UVA=0`: restart (a `load` is
  refused there);
- DeepSeek-V4-Flash, DP attention + EP with EPLB and TBO, default flags (no
  mono path is installed in that layout): a restart keeps the expert
  placement, `load` and back, `restore`;
- Qwen3-0.6B, TP2 with streaming online quantization: restart, `load`;
- Llama-3.1-8B, TP2 x PP2 (`--enforce-eager`, which PP needs): restart,
  `stop`, `restore` (a `load` is refused there).

The restart path alone was checked before on Qwen3-14B, Qwen3.5-35B-A3B and
the DeepSeek-V4.1-Flash FP4PTPC checkpoint with online-quantized experts.

Not run: a `stop` on a server with a KV connector; DeepSeek-V4.1 with EPLB;
the FP4PTPC checkpoint on this version. Other models and settings are
untested. The server's log says when a daemon's weights cannot be used, and
why.

## Switching it on

| `ATOM_PRELOAD` | Effect |
| --- | --- |
| `1` (or `true`, `yes`, `on`) | The launch starts a daemon with its engine's arguments if there is none, and maps its weights when the [cache key](#cache-key) matches. A daemon whose key does not match is replaced once; if that one cannot be used either, the launch loads from disk. |
| `daemon` | An API server launched so only loads the weights and serves them to `ATOM_PRELOAD=1` servers; it takes no requests. Only the API server reads this value: an engine built elsewhere runs as usual. |
| unset, `0`, `false`, `no`, `off` | Off. |

- The first launch waits for the daemon's load. The restarts are what it
  speeds up.
- The daemon exits after an hour without a connected server.
- `python -m atom.model_loader.weight_cache status|stop [--force]` shows or
  stops this user's daemons. Their sockets and logs are in
  `/tmp/atom_weight_cache_<uid>`.
- Every ATOM launch, with `ATOM_PRELOAD` or without, needs an AITER build with
  [ROCm/aiter#8333](https://github.com/ROCm/aiter/pull/8333): ATOM passes
  AITER's `ensure_model_parallel_initialized` its `device_communicators`
  option.

## What goes through the daemon

The daemon holds what a model's load leaves, and the servers map it:

- The weights on the GPUs, after their post-load processing, and the
  drafter's.
- What a module computes from weight values, when its load makes it (its
  post-load processing, or a draft's `derive_from_weights` once all its
  modules have loaded).
- A table a model keeps in host memory (see [Host tables](#host-tables)).

A launch goes without the cache, with a warning, and loads from disk:

- with `--fake-eplb`, sequence parallelism, pipeline parallelism together
  with a drafter or with EPLB, multi-node DP or TP, or a custom runner
  (`ATOM_PRELOAD=daemon` fails instead; a daemon already on those GPUs stays
  until it is stopped by hand);
- when the server is its container's PID 1, whose exit stops the container and
  the daemon in it (give the container a long-lived command and start, or
  restart, the server inside it);
- when it cannot record its launch;
- for a second engine built in a process whose first one uses a daemon.

The server also falls back to a disk load:

- when no daemon can be started;
- when a daemon's weights turn out not to fit the server's model (the daemon
  is stopped, and the next launch starts its own);
- for a drafter the cache cannot give (if the daemon cached that drafter but a
  server cannot use it, the daemon keeps those weights on the GPU meanwhile);
- when a daemon found that the load leaves state the cache cannot share. The
  daemon records that and exits, and later launches with the same key load
  from disk at once, until `stop`.

Any other configuration whose launches all end on a disk load pays the
daemon's load before its own: run it without `ATOM_PRELOAD`.

The launch fails instead, with the reason:

- when a daemon that would have to be replaced has other servers connected or
  cannot be stopped;
- when applying the process state the daemon's load recorded, or setting up
  the model's MoE communication, fails after its weights were mapped;
- when the daemon was started by an ATOM whose weight cache speaks another
  version of its messages (stop that daemon by hand: `stop --force`).

A server's KV budget counts the daemon's weights as a disk load counts its
own. It leaves out what the daemon's process holds beside them (about 1 GiB on
DeepSeek-V4.1-Flash TP4); the `--gpu-memory-utilization` headroom holds that.

## Cache key

A server uses a daemon's weights when the cache key matches:

- the files loading reads from the checkpoint and the drafter's
  (`*.safetensors`, their index, `config.json`);
- the model's HF config (with `--hf-overrides`), without the fields that
  only say where and how its file was saved (`_name_or_path`, `_commit_hash`,
  `transformers_version`, `use_cache`);
- the rank and parallel layout, and the quantization config;
- the launch options and environment variables listed in
  `atom/model_loader/weight_cache/key.py` (`_CONFIG_FIELDS`, `_ENV_VARS`).

What the key does not see:

- Code. After a change to weight-loading code (ATOM's or a kernel library's),
  or to a setting that is not on those lists, stop the daemon by hand. Add a
  setting to the list when loading starts to depend on it.
- Files that change during a load. They are taken as they are before it, so
  the launch that downloads a hub model, or the next one, loads from disk or
  replaces the daemon once.

## Routes

An API server that has a daemon's weights takes requests about them. They
act on every server that has those weights.

| Route | Body | What it does |
| --- | --- | --- |
| `POST /model_weight/load` | `{"model_path": <checkpoint>}` | Writes another checkpoint of the same model into the weights. Answers once the servers serve it. |
| `POST /model_weight/stop` | none | The servers run nothing on the weights until a `load` or a `restore`. |
| `POST /model_weight/restore` | none | Gives the weights back as their load left them. |
| `GET /model_weight/status` | none | What the daemon holds. |

Answers of the three POSTs:

| Status | Body | Meaning |
| --- | --- | --- |
| 200 | `{"success": true, "message"}`; `restore` adds `undone`, `storages_differed`, `bytes_rewritten` | Done. |
| 400 | `{"success": false, "message", "stopped", "server_not_resumed"}` | Refused. Nothing was written and the servers are as they were (`stopped`: they were stopped before); `message` is the reason. |
| 409 | `{"success": false, "message"}` | Another `stop`, `load` or `restore` is under way: ask again. |
| 503 | `{"success": false, "message"}` | The daemon cannot be reached; nothing was asked of it. |
| 500 | as 400 | Failed after it began. `stopped` / `server_not_resumed` say which servers serve nothing until another `load`. |

A 400 has only `success` and `message` when no daemon holds the server's
weights, and for a `load` without `model_path`.

Three cases to know:

- A refusal can come after some servers ended their requests: a `stop` or
  `load` that one engine, or one launch, refuses while another had already
  stopped. Those clients were told why (to send the request again, for a
  `load`; that the weights are stopped, for a `stop`), and every server goes
  on.
- A daemon that goes away after it took the request answers nothing: that is
  a 500, with `server_not_resumed` false. A server it had stopped (`stopped`)
  serves nothing more and has to be restarted.
- A `restore` whose undo fails on a server and whose rewrite is then refused
  is a 500 too: the weights are not known to be as their load left them, so
  the servers stay stopped until a `load` has written a checkpoint (also the
  one held), or a restart.

Answers of `status`:

| Status | Body |
| --- | --- |
| 200 | `model_path` (the checkpoint held), `stopped`, `server_not_resumed` (a server could not go on with it), `servers` (how many have it), `daemon_pid` |
| 404 | No daemon holds this server's weights: it loaded them from disk, or its daemon had gone before it began to serve (it keeps the weights it took; its log says which). |
| 503 | `error`: the daemon has gone since. |

## `load`

1. The daemon checks the checkpoint, and one process a GPU gets ready to write
   it. The servers serve on meanwhile.
2. The servers stop (see [Requests](#requests)).
3. The checkpoint is written into the weights in place, a group of modules at
   a time: each large child of the model's outermost module lists by itself.
   The model's weights are never there twice; a group takes memory of its own
   only for what loading reshapes, and a drafter until it is written. The
   servers are stopped for the whole write. With `ATOM_DISABLE_MMAP=true`
   the write reads the checkpoint with `read()` instead of mapping it, and
   they stay stopped longer.
4. The servers go on with the new weights, and the next launch of that
   checkpoint finds them.

A `load` of the checkpoint the daemon holds writes nothing. It has stopped
servers serve again. After a `restore` that failed as above it writes that
checkpoint whole instead.

A server that cannot go on after a load stays stopped; `load` says so, and a
`load` of the same checkpoint has it try again.

A `load` is refused:

- when `model_path` is not a directory on the daemon's machine (a Hub name
  is not looked up: a `load` downloads nothing), unless it is the name the
  daemon was started with;
- when its `config.json` differs in a field other than those that only say how
  the file was saved (`_name_or_path`, `_commit_hash`, `transformers_version`,
  `use_cache`); the refusal names the fields, the dtype the model is built in
  among them. The servers keep what they built from the `config.json` they
  started with, so a fine-tuned checkpoint should keep the original one apart
  from such metadata;
- when the model it builds is not the one held (another architecture);
- when the checkpoint's weight files are not all there;
- for a model whose modules combine each other's weights while loading,
  whose load creates tensors outside the model, or whose load creates an
  object that two groups of modules hold (a group is written by itself), and
  for dummy weights (`--load_dummy`);
- when a GPU has too little free memory for the largest group of modules, or
  for the drafter;
- while the daemon, or a server that has the weights, is still starting;
- for a server on which mono kernels may serve: a mono decode path installed
  around the model, one inside the model that has not turned itself off, or
  the mono LM head. They may keep copies of the weights
  (`ATOM_MONO_ENABLE=0` serves without them);
- for a server with pipeline parallelism (its stages do not stop and go on
  together);
- for a server with a KV connector: a `load` here does not reach the node it
  exchanges KV with, and an offload tier cannot forget the KV of other
  weights;
- for a server that loaded its drafter from disk itself, or that reads a host
  table from the checkpoint's file (a `load` would leave that as it is), and
  for a drafter the daemon does not hold.

A server that takes no other weights still takes a `stop`, a `load` of the
checkpoint held, and a `restore` that writes nothing.

## Requests

- A server ends the requests it has when the weights stop: for a `stop`, for
  a `load` (once the checkpoint is ready to be written, not before) and for a
  `restore` that has to write. It finishes the forward step it is in first.
- Each ended request is answered 503 and which of the three ended it; a
  stream gets an error event in its API's form. Behind the Atomesh frontend
  it is answered as an engine error (500). Nothing a client got is continued
  on other weights. The server logs how many it ended.
- Requests that come while the weights are stopped wait, and run once they
  are in use again.
- After a `load` the server has forgotten its cached prefixes.

## `stop` and `restore`

`stop` takes the weights out of use without ending the servers or the
daemon, for whoever is about to change what they serve or wants them idle.
The servers run nothing until a `load` (one of the checkpoint held is enough)
or a `restore`. The daemon exits once no server is connected.

`restore` puts the weights back as their load left them without reading the
whole checkpoint again, for whatever was done to them since (experts EPLB
moved, a write that should not have happened):

1. The servers hold their engines. No request ends.
2. Each undoes what its components did (EPLB moves every expert back to its
   initial placement and forgets the load it has seen).
3. The daemon compares every storage with the checksum it took at the load.
4. The groups of modules that hold a storage that still differs are written
   again from the checkpoint held, in place, as a `load` writes (everything,
   if a server could not undo; and if that write is refused, the servers stay
   stopped): the requests end first, as for a `load`. If nothing differs,
   nothing is written and no request ends.

It answers what was undone (`undone`), how many storages differed
(`storages_differed`) and how many bytes were written (`bytes_rewritten`).

## EPLB

With EPLB the servers move the expert weights they map.

- The daemon of such a launch serves that launch alone. Another launch on its
  GPUs fails, as with any daemon it cannot use; one that comes while the
  launch before is still going, or during a `load`, waits for it.
- The servers tell the daemon which layers' experts they are moving and where
  they have put them. The next launch starts EPLB from the placement the last
  one left; only layers that were being moved when it died are written again
  from the checkpoint, at their initial placement. If that write fails, or a
  `stop` was under way when the launch went, the daemon gives its weights to
  no launch: the next one replaces it.
- After a `load` the servers start EPLB again from the placement a load
  leaves. A `load` of the checkpoint held changes nothing and keeps the
  placement.

## Host tables

A table a model keeps in host memory is a weight like the others
(DeepSeek-V4.1's Engram tables):

- Its rows come through the model's load into shared memory. The daemon holds
  them and the servers map them, so a `load` writes them too. A rank holds its
  own rows; under DP attention a node holds one whole table.
- A server that cannot page-lock its rows for its GPU, or that runs with
  `ATOM_ENGRAM_UVA=0`, gathers on the host, which reads a whole table. Where
  the daemon's rows are a whole table (DP attention, or one rank) it reads
  those, and takes other weights like any server. Where they are a rank's
  range it reads the tables from the checkpoint's files instead, and then
  takes no other weights.

## Known limits

- **No rollback.** A `load` that fails after the servers stopped leaves
  weights of neither checkpoint, and the servers stopped until another `load`
  (status 500).
- **What shows only while it is written.** A checkpoint of the same
  `config.json` whose tensors have another shape or dtype (another
  quantization), whose load leaves another value in a host tensor or a plain
  attribute of a module, or changes other globals than the held one's did or
  an environment variable, is not refused: the write fails after the stop,
  as above. A load that unties a parameter two groups of modules share is
  not looked for.
- **Host tables held twice.** Where a server reads the tables from the
  checkpoint's files ([Host tables](#host-tables)), the daemon still holds
  the rows it loaded, which no server maps: the node holds the tables twice
  until the daemon exits.
- **The Atomesh frontend.** A launch behind it follows a `stop` or a `load`
  asked of another server on its daemon, but has no `/model_weight/*` routes
  of its own.
- **Stopped servers look healthy.** Requests wait while the weights are
  stopped, and `/health` reports the engine processes, not the weights. Poll
  `GET /model_weight/status` (`stopped`, `server_not_resumed`).
- **A checkpoint that lacks tensors.** Parameters a checkpoint has no tensor
  for keep the values of the checkpoint before (zeros where loading reshapes
  them), and the `load` succeeds. Only the loader's warning in the daemon's
  log says so.
- **Copies made after the load.** A copy of a weight that a module makes
  later, in a forward, stays the old checkpoint's, and nothing detects it.
  DeepSeek-V4.1's DSpark draft keeps none; other models' modules have not been
  looked through.
- **Tokenizer and templates.** The tokenizer, chat template and generation
  config stay those of the checkpoint the server started with.
- **No authentication**, as on ATOM's other routes: whoever reaches the port
  can stop the weights or load any directory the daemon can read (a
  `model_path` that is no directory there is refused).
- **One container.** A daemon and the servers that use it run in one
  container: its sockets are in that container's `/tmp`, and it is stopped by
  process id.
- **Two launches seconds apart.** A daemon is seen once it holds its GPUs. A
  second launch on the same GPUs that starts before that starts a daemon of
  its own, and one of the two launches then gets no daemon's weights (it
  loads from disk, or fails with the reason). Start the second once `status`
  shows the daemon.
- **The idle hour.** The daemon keeps its GPU and host memory for an hour
  after the last server has gone; the time is fixed. `stop` (the command)
  frees it at once.
