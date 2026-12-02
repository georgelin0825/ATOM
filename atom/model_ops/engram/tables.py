# SPDX-License-Identifier: MIT
"""Native host table provider from ROCm/ATOM PR #2185; no request scheduling.

Host-side throughout, including the page-locking: the kernel that reads a
registered shard lives in `device.uva`, so that the prefetch runtime can import
this module on a machine with no Triton.
"""

import numpy as np
import torch

from atom.model_ops.engram import host_memory


class HostEmbeddingTable:
    """One engram layer's table, memory-mapped and gathered row-wise.

    The reference keeps the table as a float32 numpy array, which for this model
    would be 393 GB per layer -- 786 GB of host RAM for the pair, before any
    staging buffer. Rows are kept in their stored dtype and converted only after
    the gather, so the resident cost is the page cache the OS chooses to keep.
    """

    def __init__(
        self,
        tensor: torch.Tensor,
        num_rows: int,
        head_dim: int,
        scale: torch.Tensor | None = None,
    ):
        if tensor.shape[0] != num_rows:
            raise ValueError(f"table has {tensor.shape[0]} rows, expected {num_rows}")
        if tensor.shape[1] != head_dim:
            raise ValueError(
                f"table row is {tensor.shape[1]} wide, expected {head_dim}"
            )
        # None once only a row range is kept (`hold_shared`): no host gather.
        self._tensor = tensor
        self.num_rows = num_rows
        self.head_dim = head_dim
        self._scale = scale
        self._dtype, self._quantized = tensor.dtype, scale is not None
        self.block_size = 0
        # The row range held for the device and its rows (values, then
        # scales): `host_memory.pin_rows`'s copy, or shared rows; the tensors
        # own the memory. `_locked`: page-locked in this process.
        self._uva: tuple[int, int] | None = None
        self._shard: tuple[torch.Tensor, ...] = ()
        self._locked = False
        if scale is not None:
            # gather() does `scale.to(float32)`; that decodes 2**(code-127) only
            # for a float8 E8M0 dtype. A raw uint8 exponent-code table would be
            # read as plain magnitudes (~127x off), so fail loud instead.
            if not scale.is_floating_point():
                raise ValueError(
                    f"engram block scale must be a float8 (E8M0) dtype, got "
                    f"{scale.dtype}"
                )
            if scale.shape[0] != num_rows:
                raise ValueError(
                    f"scale has {scale.shape[0]} rows, expected {num_rows}"
                )
            if head_dim % scale.shape[1]:
                raise ValueError(
                    f"head_dim {head_dim} is not divisible by {scale.shape[1]} "
                    f"scale blocks"
                )
            self.block_size = head_dim // scale.shape[1]

    @property
    def dtype(self) -> torch.dtype:
        return self._dtype

    @property
    def quantized(self) -> bool:
        """Whether rows carry a block scale, and so need decoding after a gather."""
        return self._quantized

    def load(self, index: int, rows: torch.Tensor) -> None:
        """Another checkpoint's whole table (`index` 0: its values, 1: its
        scales): the held range is written where it is, so the addresses a
        kernel or a captured graph has stay valid, and what the host gather
        reads is replaced. The caller makes sure no lookup reads meanwhile."""
        held = None if self._uva is None else self._shard[index]
        if held is not None:
            host_memory.copy_rows(held, rows[slice(*self._uva)])
        whole = self._scale if index else self._tensor
        # The held range is the whole table: just written (by its address, a
        # table another process sent has two tensors over the one memory).
        if whole is None or (held is not None and whole.data_ptr() == held.data_ptr()):
            return
        if index:
            self._scale = rows
        else:
            self._tensor = rows

    @property
    def whole(self) -> bool:
        """Whether this is the whole table (it has a host gather), not a row
        range alone."""
        return self._tensor is not None

    def hold_shared(self, row_start: int, row_end: int, once: str | None) -> bool:
        """Keep rows `[row_start, row_end)` alone, in memory other processes
        map (`host_memory.share_rows`, with its `once`): a process that loads
        the table for others, which reads no row itself. False, the table as
        it was, where they cannot be held."""
        if self._uva is not None:  # held already: only as the same range
            return self._uva == (row_start, row_end)
        sources = [self._tensor[row_start:row_end]]
        if self._quantized:
            sources.append(self._scale[row_start:row_end])
        held = host_memory.share_rows(sources, once)
        if held is None:
            return False
        self._shard, self._uva = tuple(held), (row_start, row_end)
        whole = row_end - row_start == self.num_rows
        self._tensor = held[0] if whole else None
        self._scale = held[1] if whole and self._quantized else None
        return True

    def gather(
        self, row_indices: np.ndarray, out_dtype: torch.dtype = torch.float32
    ) -> torch.Tensor:
        """Gather rows named by `row_indices` ([...] ints) -> [..., head_dim].

        Out-of-range indices are a bug in the hash layout rather than something
        to clamp away quietly: a clamp turns a wrong table into plausible
        numbers, which is far harder to notice than an exception.
        """
        if self._tensor is None:
            raise RuntimeError(
                "engram table holds a row range, not the whole table: no host gather"
            )
        flat = np.ascontiguousarray(row_indices.reshape(-1))
        if flat.size and (flat.min() < 0 or flat.max() >= self.num_rows):
            raise IndexError(
                f"engram row index out of range: [{flat.min()}, {flat.max()}] "
                f"not within [0, {self.num_rows})"
            )
        index = torch.from_numpy(flat)
        # Gather the selected rows together.
        # PyTorch 2.9 has no CPU advanced-index kernel for float8. Gather the
        # stored bytes first, then reinterpret only the selected rows.
        rows = self._gather_rows(self._tensor, index).to(out_dtype)
        if self._scale is not None:
            # Block-quantized: each scale covers `block_size` consecutive values
            # of a row. Skipping this does not fail, it returns values two orders
            # of magnitude off, so it is not optional.
            scale = self._gather_rows(self._scale, index).to(out_dtype)
            rows = (
                rows.reshape(-1, scale.shape[1], self.block_size) * scale.unsqueeze(-1)
            ).reshape(-1, self.head_dim)
        return rows.reshape(*row_indices.shape, self.head_dim)

    # ---- UVA path ----------------------------------------------------------
    # The serving default (ATOM_ENGRAM_UVA), with the host gather above kept as
    # the reference implementation. Only THIS RANK'S shard of the table is
    # page-locked -- no HBM -- and a device kernel reads the rows it needs
    # across the bus, which also moves the fp8 dequantization off the host.
    #
    # The shard is a whole number of hash heads. Each head owns a disjoint,
    # contiguous, prime-sized row range, so whole heads are a contiguous BYTE
    # range -- which is what lets a rank register a slice instead of the ~98 GB
    # table. Registering the whole table on every rank is what a TP=4 job cannot
    # afford: 4 x 203 GB of unswappable pages.

    def enable_uva(
        self, row_start: int = 0, row_end: int | None = None, share=None
    ) -> bool:
        """Page-lock rows `[row_start, row_end)` so a device kernel can read
        them; all-or-nothing. A table that holds no range copies them into
        page-locked memory (`host_memory.pin_rows`); one that holds them in
        shared rows (`hold_shared`, here or in the process that loaded it)
        locks them where they are (`host_memory.lock_rows`), and on False
        still holds them, unlocked.

        `share` (`host_memory.NodeShare`): every DP-attention rank of the node
        holds this same whole table, one copy of it on the node; a failure to
        share it raises `host_memory.SharedTablesError`.

        A table holds one range: enabling a different one while a range is
        held raises -- `disable_uva()` first.
        """
        row_end = self.num_rows if row_end is None else row_end
        if not 0 <= row_start <= row_end <= self.num_rows:
            raise ValueError(
                f"engram shard rows [{row_start}, {row_end}) outside "
                f"[0, {self.num_rows})"
            )
        if self._uva is not None:
            if self._uva != (row_start, row_end):
                raise RuntimeError(
                    f"engram table already holds rows {list(self._uva)}; "
                    f"disable_uva() before enabling [{row_start}, {row_end})"
                )
            # Shared rows: page-locked where they are, by each process itself.
            self._locked = self._locked or all(
                host_memory.lock_rows(t) for t in self._shard
            )
            return self._locked
        if self._tensor is None:
            raise RuntimeError(
                "engram table kept a row range alone and let go of it: no rows "
                "to page-lock"
            )
        sources = [self._tensor[row_start:row_end]]
        if self._scale is not None:
            sources.append(self._scale[row_start:row_end])
        shard = host_memory.pin_rows(sources, share=share)
        if shard is None:
            return False
        self._shard = shard
        self._uva = (row_start, row_end)
        self._locked = True
        return True

    def disable_uva(self) -> None:
        """Let go of the range this table holds, page-locked or not.

        The memory goes when the last tensor over it does: at once unless a
        caller still holds one from `registered_shard`, then with that tensor.
        Shared rows give their page-lock back here. Those that are the whole
        table stay mapped, for the host gather; a row range alone is read no
        more by this process, which says so (`host_memory.leave_rows`).
        """
        for rows in self._shard:
            if self._locked:
                host_memory.unlock_rows(rows)
            if self._tensor is None:
                host_memory.leave_rows(rows)
        self._shard = ()
        self._uva = None
        self._locked = False

    def registered_shard(self):
        """`(weight, scales, row_start, row_end)` as the UVA kernel addresses them.

        The rows are the registered range alone, so the kernel reaches a row by
        `index - row_start`. `scales` is the exponent bytes -- Triton has no
        pointer type for float8_e8m0fnu -- or, for an unquantized table, the
        weight itself, which is the argument the kernel then never reads.
        """
        if not self._locked:
            raise RuntimeError("engram UVA lookup needs enable_uva() first")
        row_start, row_end = self._uva
        weight = self._shard[0]
        scales = weight if not self._quantized else self._shard[1].view(torch.uint8)
        return weight, scales, row_start, row_end

    @staticmethod
    def _gather_rows(tensor: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
        if tensor.element_size() == 1:
            return tensor.view(torch.uint8)[index].view(tensor.dtype)
        return tensor[index]
