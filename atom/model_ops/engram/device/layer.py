# SPDX-License-Identifier: MIT
"""Engram projection and FP32 residual gating, derived from PR #2185.

Table lookups and request staging are owned by separate modules; `EngramEmbed`
is where a load leaves a table's rows, and where a process that loads them
for others keeps its rank's range of them (`hold_shared`).
"""

import os
import threading

import torch
from aiter.dist.parallel_state import get_tp_group
from torch import nn

from atom.config import QuantizationConfig
from atom.model_ops.engram import mapping
from atom.model_ops.engram.device.gate import engram_post_wkv
from atom.model_ops.engram.tables import HostEmbeddingTable
from atom.model_ops.linear import ReplicatedLinear
from atom.model_ops.utils import atom_parameter

# A table's values and scales arrive on two loader threads.
_ROWS_LOCK = threading.Lock()


class EngramEmbed(nn.Module):
    """An Engram layer's table as the model's load takes it.

    `weight` and `weight_scale` hold no rows: they carry the dtype and the
    row loader. The rows stay where the checkpoint has them mapped, as `table`
    (`HostEmbeddingTable`), until the Engram runtime binds them in the process
    that serves (`EngramInputPreparer.from_tables`). Nothing here page-locks
    or keeps an address, so a load may run in another process than the one
    that serves, which then keeps only this rank's rows, shared
    (`hold_shared`).
    """

    def __init__(self, config, layer_id: int):
        super().__init__()
        self.layer_id, self._config = layer_id, config
        index = list(config.engram_layer_ids).index(layer_id)
        self.num_rows = config.engram_num_embeddings[index]
        self.head_dim = config.engram_head_dim
        # As the checkpoint's files store a table on any device
        # (`weights.checkpoint_schema`): FP8 values, and one E8M0 scale to
        # every 32 of a row.
        self.weight = atom_parameter(
            torch.empty(0, self.head_dim, dtype=torch.float8_e4m3fn, device="cpu")
        )
        self.weight_scale = atom_parameter(
            torch.empty(
                0, self.head_dim // 32, dtype=torch.float8_e8m0fnu, device="cpu"
            )
        )
        self.weight.weight_loader = self.weight_scale.weight_loader = self._load_rows
        # The rows are kept where the checkpoint's file has them: the loader
        # maps them, whatever ATOM_DISABLE_MMAP says.
        self.weight.stays_mapped = self.weight_scale.stays_mapped = True
        self.table: HostEmbeddingTable | None = None
        self._arrived: dict[int, torch.Tensor] = {}

    def _load_rows(self, param: nn.Parameter, rows: torch.Tensor) -> None:
        """A checkpoint's whole table, values or scales; a table already held
        is written in place (`HostEmbeddingTable.load`)."""
        want = (self.num_rows, param.shape[1])
        if tuple(rows.shape) != want or rows.dtype != param.dtype:
            raise ValueError(
                f"engram layer {self.layer_id}: table tensor {rows.dtype} "
                f"{tuple(rows.shape)}, expected {param.dtype} {want}"
            )
        index = 0 if param is self.weight else 1
        with _ROWS_LOCK:
            if self.table is not None:
                self.table.load(index, rows)
                return
            self._arrived[index] = rows
            if len(self._arrived) == 2:
                self.table = HostEmbeddingTable(
                    self._arrived[0],
                    self.num_rows,
                    self.head_dim,
                    scale=self._arrived[1],
                )
                self._arrived = {}

    def shard_rows(self) -> tuple[int, int]:
        """This TP rank's rows of the table: its whole hash heads, the range
        `EngramHost` reads on this rank."""
        config = mapping.EngramConfig.from_hf(self._config.to_dict())
        group = get_tp_group()
        head_start, heads = mapping.shard_heads(
            config.num_hash_heads, group.world_size, group.rank_in_group
        )
        sizes = mapping.head_vocab_sizes(config)[self.layer_id]
        return mapping.shard_rows(sizes, head_start, heads)

    def hold_shared(self, shared_dir: str) -> None:
        """For a process that loads the table for others (a weight cache
        daemon's rank): keep this rank's rows alone, in memory they map.
        `shared_dir`: where the ranks that hold the same rows (the whole
        table, under DP attention) find the one copy of them."""
        if self.table is None:
            return
        lo, hi = self.shard_rows()
        once = os.path.join(shared_dir, f"engram_{self.layer_id}_{lo}_{hi}")
        if not self.table.hold_shared(lo, hi, once):
            raise RuntimeError(
                f"engram layer {self.layer_id}: its rows cannot be held for "
                "other processes"
            )


class EngramOp(nn.Module):
    """One Engram module: gate a host-supplied memory read into the residual.

    `forward` consumes provider-supplied embeddings and returns the complete
    updated residual: it reads no table. `embed` only keeps the layer's table
    where the model's load leaves it.
    """

    def __init__(
        self,
        layer_id: int,
        hidden_size: int = 5120,
        engram_hidden_size: int = 6144,
        hc_mult: int = 4,
        norm_eps: float = 1e-20,
        quant_config: QuantizationConfig | None = None,
    ):
        super().__init__()
        self.layer_id = layer_id
        self.hidden_size = hidden_size
        self.engram_hidden_size = engram_hidden_size
        self.hc_mult = hc_mult
        self.norm_eps = norm_eps

        # One fused projection, laid out as the checkpoint stores it: the
        # hc_mult key projections first, the single shared value projection
        # last. Built here, not taken as a module, so the shape is derived
        # once from the arguments that already fix it.
        self.wkv = ReplicatedLinear(
            engram_hidden_size,
            (hc_mult + 1) * hidden_size,
            bias=False,
            quant_config=quant_config,
        )
        self.register_buffer("gate_weight", None, persistent=False)
        # The layer's table (`EngramEmbed`), where the model loads one.
        self.embed = None
        self.k_weight = atom_parameter(torch.ones(hc_mult, hidden_size))
        self.q_weight = atom_parameter(torch.ones(hc_mult, hidden_size))

    @property
    def key_rows(self) -> int:
        return self.hc_mult * self.hidden_size

    def forward(
        self,
        hidden_states: torch.Tensor,
        embeddings: torch.Tensor,
        token_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return the updated residual, with no BF16 gate or intermediate addition.

        The token dimension is flat, matching the rest of ATOM: a model's
        residual stream is [num_tokens, hc, dim], not [batch, seq, ...]. Leading
        dimensions are otherwise free, so a [B, T, hc, H] caller also works.

        Context-aware gating: each branch scores its own key against its own
        slice of the residual, and the shared value is admitted in proportion to
        that score.
        """
        if embeddings.shape[-1] != self.engram_hidden_size:
            raise ValueError(
                f"engram embeddings are {embeddings.shape[-1]} wide, expected "
                f"{self.engram_hidden_size}"
            )
        if hidden_states.shape[-2] != self.hc_mult:
            raise ValueError(
                f"hidden states carry {hidden_states.shape[-2]} branches, "
                f"expected hc_mult={self.hc_mult}"
            )
        if hidden_states.shape[:-2] != embeddings.shape[:-1]:
            raise ValueError(
                f"hidden states cover {tuple(hidden_states.shape[:-2])} tokens "
                f"but embeddings cover {tuple(embeddings.shape[:-1])}"
            )
        kv = self.wkv(embeddings)
        return engram_post_wkv(
            hidden_states, kv, self.gate_weight, token_mask, self.norm_eps
        )

    @torch.no_grad()
    def process_weights_after_loading(self):
        self.gate_weight = self.q_weight.float() * self.k_weight.float()

    @torch.no_grad()
    def load_checkpoint_weights(
        self,
        wkv: torch.Tensor,
        k_weight: torch.Tensor,
        q_weight: torch.Tensor,
        wkv_scale: torch.Tensor | None = None,
        block: int = 32,
    ) -> None:
        """Copy projection/gate tensors, preserving an injected native projection.

        Shapes are checked rather than reshaped into submission: a silently
        transposed or mis-split wkv produces plausible numbers and a wrong model.
        """
        expected = ((self.hc_mult + 1) * self.hidden_size, self.engram_hidden_size)
        if tuple(wkv.shape) != expected:
            raise ValueError(f"wkv is {tuple(wkv.shape)}, expected {expected}")
        for name, tensor in (("k_weight", k_weight), ("q_weight", q_weight)):
            if tuple(tensor.shape) != (self.hc_mult, self.hidden_size):
                raise ValueError(
                    f"{name} is {tuple(tensor.shape)}, expected "
                    f"{(self.hc_mult, self.hidden_size)}"
                )
        native_scale = getattr(self.wkv, "weight_scale", None)
        if native_scale is not None:
            if (
                wkv_scale is None
                or wkv.dtype != self.wkv.weight.dtype
                or wkv_scale.dtype != native_scale.dtype
                or wkv_scale.shape != native_scale.shape
            ):
                raise ValueError(
                    "Native Engram projection requires matching weight and scale layout"
                )
            self.wkv.weight.copy_(wkv)
            native_scale.copy_(wkv_scale)
            self.k_weight.copy_(k_weight)
            self.q_weight.copy_(q_weight)
            self.process_weights_after_loading()
            return
        if wkv_scale is not None:
            # `.float()` decodes 2**(code-127) only for a float8 E8M0 dtype; a
            # raw uint8 exponent-code table would multiply by ~127 instead. Fail
            # loud rather than silently mis-scale the projection.
            if not wkv_scale.is_floating_point():
                raise ValueError(
                    f"wkv scale must be a float8 (E8M0) dtype, got {wkv_scale.dtype}"
                )
            rows, cols = wkv.shape
            if tuple(wkv_scale.shape) != (rows // block, cols // block):
                raise ValueError(
                    f"wkv scale is {tuple(wkv_scale.shape)}, expected "
                    f"{(rows // block, cols // block)} for {block}x{block} blocks"
                )
            wkv = (
                wkv.float().reshape(rows // block, block, cols // block, block)
                * wkv_scale.float().reshape(rows // block, 1, cols // block, 1)
            ).reshape(rows, cols)
        self.wkv.weight.copy_(wkv.to(self.wkv.weight.dtype))
        self.k_weight.copy_(k_weight.to(self.k_weight.dtype))
        self.q_weight.copy_(q_weight.to(self.q_weight.dtype))
        self.process_weights_after_loading()
