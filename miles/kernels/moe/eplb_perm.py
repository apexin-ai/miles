"""Permutation-Only EPLB (Expert-Parallel Load Balancing) for MoE training (`MILES_MOE_EPLB=1`).

Zero extra HBM, zero redundant-expert gradient-sync overhead, and mathematically equivalent
forward/backward passes (bit-exact per-expert computation and `<1e-6` FP32 combined parity).

Design summary (DeepSeek-V4.1-Flash: L=40, E=384, topk=6; works for any E % ep_size == 0):
1. Router stays strictly in **logical** expert order (`router.weight`, `expert_bias`,
   `expert_bias_vl`, `local_tokens_per_expert`, aux loss, z-loss, and R3 replay are untouched).
2. `ExpertLoadTracker` accumulates per-layer logical routed token counts `[L, E]` in a GPU
   int64 buffer with zero per-microbatch CPU sync, and performs a single async `all_reduce`
   (`~123 KB` for L=40, E=384 -> `<0.05 ms`) once per rebalance interval.
3. `compute_lpt_ep_permutation` solves cardinality-constrained bin packing (exact `E // ep_size`
   experts per EP rank -> zero HBM change) via LPT greedy + 2-opt pairwise swap refinement, plus
   optional rank-locality matching against the previous permutation to minimize migration traffic.
4. `apply_router_permutation` remaps router outputs from logical to physical expert slots using
   a custom bijection autograd function (`_BijectionColumnPermute`) whose backward is a pure
   gather (`index_select`, zero atomicAdd, 100% deterministic).
5. `permute_moe_weights_and_optimizer` migrates expert weights, optional `main_grad`/`.grad`,
   and optimizer states (PyTorch Adam/AdamW, Megatron `Float16OptimizerWithFloat16Params`,
   `DistributedOptimizer` for both `expt_dp == 1` and `expt_dp > 1`, `ChainedOptimizer`, and
   `HybridDeviceOptimizer` CPU-offload) across `ep_group` layer-by-layer with zero persistent
   HBM overhead.
6. Supports both:
   - Offline init-time map (`MILES_MOE_EPLB_MAP=/path/to/perm.pt`): permute once after checkpoint
     load for **zero runtime weight-swap cost** (ideal for frozen-gate SFT).
   - Dynamic step-boundary rebalancing (`MILES_MOE_EPLB_INTERVAL=N`): delta-permute across EP
     ranks only when imbalance exceeds threshold and predicted gain is significant.
"""

from __future__ import annotations

import logging
import math
import os
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Optional, Sequence

import torch
import torch.distributed as dist
import torch.nn as nn

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Permutation validation & imbalance metrics
# ---------------------------------------------------------------------------


def make_identity_permutation(
    num_experts: int, device: Optional[torch.device | str] = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return identity `(logical_to_physical, physical_to_logical)` of shape `[E]` (int64)."""
    idx = torch.arange(num_experts, dtype=torch.int64, device=device)
    return idx, idx.clone()


def invert_permutation(perm: torch.Tensor) -> torch.Tensor:
    """Invert a 1D (`[E]`) or 2D (`[L, E]`) int64 permutation tensor."""
    if perm.dtype != torch.int64:
        perm = perm.to(torch.int64)
    if perm.dim() == 1:
        inv = torch.empty_like(perm)
        inv[perm] = torch.arange(perm.numel(), dtype=torch.int64, device=perm.device)
        return inv
    if perm.dim() == 2:
        L, E = perm.shape
        inv = torch.empty_like(perm)
        arange_e = torch.arange(E, dtype=torch.int64, device=perm.device).unsqueeze(0).expand(L, E)
        inv.scatter_(1, perm, arange_e)
        return inv
    raise ValueError(f"Expected 1D or 2D permutation tensor, got shape {tuple(perm.shape)}")


def is_identity_permutation(perm: torch.Tensor) -> bool:
    """Check whether a 1D or 2D permutation equals `arange(E)` along the last dimension."""
    E = perm.shape[-1]
    eye = torch.arange(E, dtype=perm.dtype, device=perm.device)
    if perm.dim() == 1:
        return bool(torch.equal(perm, eye))
    return bool(torch.all(perm == eye.unsqueeze(0)).item())


def validate_bijection(
    logical_to_physical: torch.Tensor,
    physical_to_logical: Optional[torch.Tensor] = None,
    num_experts: Optional[int] = None,
) -> None:
    """Assert that `(logical_to_physical, physical_to_logical)` is a valid bijection on `[0, E)`."""
    if logical_to_physical.dim() != 1:
        raise ValueError(f"logical_to_physical must be 1D, got {tuple(logical_to_physical.shape)}")
    E = int(logical_to_physical.numel())
    if num_experts is not None and E != num_experts:
        raise ValueError(f"Expected num_experts={num_experts}, got {E}")
    l2p_cpu = logical_to_physical.detach().to(device="cpu", dtype=torch.int64)
    eye = torch.arange(E, dtype=torch.int64)
    if not torch.equal(torch.sort(l2p_cpu).values, eye):
        raise ValueError("logical_to_physical is not a valid bijection over [0, E)")
    if physical_to_logical is not None:
        if physical_to_logical.shape != logical_to_physical.shape:
            raise ValueError(
                f"Shape mismatch: l2p={tuple(logical_to_physical.shape)} vs "
                f"p2l={tuple(physical_to_logical.shape)}"
            )
        p2l_cpu = physical_to_logical.detach().to(device="cpu", dtype=torch.int64)
        if not torch.equal(p2l_cpu[l2p_cpu], eye) or not torch.equal(l2p_cpu[p2l_cpu], eye):
            raise ValueError("physical_to_logical is not the exact inverse of logical_to_physical")


def compute_ep_imbalance_stats(
    counts_per_expert: torch.Tensor,
    ep_size: int,
    logical_to_physical: Optional[torch.Tensor] = None,
) -> dict[str, Any]:
    """Compute per-rank load statistics for a single layer `[E]` under a given EP mapping.

    Args:
        counts_per_expert: 1D tensor `[E]` of routed token counts per **logical** expert.
        ep_size: Number of expert-parallel ranks (`E % ep_size == 0`).
        logical_to_physical: Optional 1D tensor `[E]` mapping logical expert `l` -> physical slot `p`.
            If None, evaluates the canonical identity mapping (`p == l`).

    Returns:
        Dict with keys `max_load`, `min_load`, `mean_load`, `std_load`,
        `max_over_mean`, `max_over_min`, `cv`, and `rank_loads` (`Tensor[ep_size]`).
    """
    if counts_per_expert.dim() != 1:
        raise ValueError(f"Expected 1D counts_per_expert, got shape {tuple(counts_per_expert.shape)}")
    E = int(counts_per_expert.numel())
    if ep_size <= 0 or E % ep_size != 0:
        raise ValueError(f"ep_size={ep_size} must be > 0 and divide num_experts={E}")
    e_local = E // ep_size

    counts = counts_per_expert.detach().to(device="cpu", dtype=torch.float64)
    if logical_to_physical is not None:
        p2l = invert_permutation(logical_to_physical.detach().to(device="cpu", dtype=torch.int64))
        phys_counts = counts[p2l]
    else:
        phys_counts = counts

    rank_loads = phys_counts.view(ep_size, e_local).sum(dim=1)
    max_load = float(rank_loads.max().item())
    min_load = float(rank_loads.min().item())
    mean_load = float(rank_loads.mean().item())
    std_load = float(rank_loads.std(unbiased=False).item())
    max_over_mean = (max_load / mean_load) if mean_load > 0.0 else 1.0
    max_over_min = (max_load / min_load) if min_load > 0.0 else (float("inf") if max_load > 0.0 else 1.0)
    cv = (std_load / mean_load) if mean_load > 0.0 else 0.0
    return {
        "max_load": max_load,
        "min_load": min_load,
        "mean_load": mean_load,
        "std_load": std_load,
        "max_over_mean": max_over_mean,
        "max_over_min": max_over_min,
        "cv": cv,
        "rank_loads": rank_loads,
    }


# ---------------------------------------------------------------------------
# Cardinality-constrained LPT + 2-opt EP bin packing + rank-locality matching
# ---------------------------------------------------------------------------


def _match_bins_to_prev_ranks(
    bin_members: list[list[int]],
    prev_logical_to_physical: Sequence[int],
    ep_size: int,
    e_local: int,
) -> list[list[int]]:
    """Assign balanced bins to physical EP ranks to maximize overlap with previous placement.

    Preserves exact bin contents (hence exact rank loads) while minimizing cross-rank weight
    migration and keeping experts that remain on the same rank in their previous local slot.
    """
    # overlap[b][r] = number of experts in bin b currently residing on rank r
    overlap = [[0] * ep_size for _ in range(ep_size)]
    for b, members in enumerate(bin_members):
        for e in members:
            prev_r = int(prev_logical_to_physical[e]) // e_local
            overlap[b][prev_r] += 1

    # Greedy highest-overlap initial assignment
    assigned_rank = [-1] * ep_size
    used_ranks = [False] * ep_size
    pairs = []
    for b in range(ep_size):
        for r in range(ep_size):
            pairs.append((overlap[b][r], -b, -r, b, r))
    pairs.sort(reverse=True)
    for _, _, _, b, r in pairs:
        if assigned_rank[b] == -1 and not used_ranks[r]:
            assigned_rank[b] = r
            used_ranks[r] = True

    # 2-opt pairwise swap refinement on assignment matrix to improve total overlap
    improved = True
    while improved:
        improved = False
        for b1 in range(ep_size):
            r1 = assigned_rank[b1]
            for b2 in range(b1 + 1, ep_size):
                r2 = assigned_rank[b2]
                cur = overlap[b1][r1] + overlap[b2][r2]
                swp = overlap[b1][r2] + overlap[b2][r1]
                if swp > cur:
                    assigned_rank[b1], assigned_rank[b2] = r2, r1
                    r1 = r2
                    improved = True

    # Place bins on their matched ranks, preserving local slots for stationary experts
    rank_slots: list[list[int]] = [[] for _ in range(ep_size)]
    for b, r in enumerate(assigned_rank):
        slots = [-1] * e_local
        incoming: list[int] = []
        for e in bin_members[b]:
            prev_p = int(prev_logical_to_physical[e])
            if prev_p // e_local == r:
                slots[prev_p % e_local] = e
            else:
                incoming.append(e)
        incoming.sort()
        inc_iter = iter(incoming)
        for i in range(e_local):
            if slots[i] == -1:
                slots[i] = next(inc_iter)
        rank_slots[r] = slots
    return rank_slots


def compute_lpt_ep_permutation(
    counts_per_expert: torch.Tensor,
    ep_size: int,
    *,
    two_opt: bool = True,
    max_two_opt_iters: int = 256,
    prev_logical_to_physical: Optional[torch.Tensor] = None,
    preserve_rank_locality: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute a cardinality-constrained EP expert permutation via LPT + 2-opt refinement.

    Distributes `E` logical experts across `ep_size` ranks with **exactly** `E // ep_size`
    experts per rank (zero memory change), minimizing `max_rank_load / mean_rank_load`.

    Args:
        counts_per_expert: 1D tensor `[E]` of non-negative token counts (or weights) per logical expert.
        ep_size: Expert parallel world size (`ep_size >= 1`, `E % ep_size == 0`).
        two_opt: If True, run 2-opt pairwise swap refinement after LPT greedy packing.
        max_two_opt_iters: Safety bound on 2-opt swap iterations.
        prev_logical_to_physical: Optional previous 1D `[E]` permutation. When provided and
            `preserve_rank_locality=True`, bins are matched to EP ranks to minimize cross-rank
            expert movement without changing any rank's load.
        preserve_rank_locality: Whether to align bins to `prev_logical_to_physical`.

    Returns:
        `(logical_to_physical, physical_to_logical)`: pair of 1D `torch.int64` tensors of shape `[E]`
        on the same device as `counts_per_expert`.
    """
    if counts_per_expert.dim() != 1:
        raise ValueError(f"Expected 1D counts_per_expert, got shape {tuple(counts_per_expert.shape)}")
    E = int(counts_per_expert.numel())
    if ep_size <= 0 or E % ep_size != 0:
        raise ValueError(f"ep_size={ep_size} must be > 0 and divide num_experts={E}")
    out_device = counts_per_expert.device

    if ep_size == 1:
        return make_identity_permutation(E, device=out_device)

    counts_list: list[float] = counts_per_expert.detach().to(device="cpu", dtype=torch.float64).tolist()
    if any(c < 0.0 or not math.isfinite(c) for c in counts_list):
        raise ValueError("counts_per_expert must contain finite non-negative values")

    if max(counts_list) == min(counts_list):
        if prev_logical_to_physical is not None:
            l2p = prev_logical_to_physical.detach().to(device=out_device, dtype=torch.int64).clone()
            return l2p, invert_permutation(l2p)
        return make_identity_permutation(E, device=out_device)

    e_local = E // ep_size

    # Phase 1: Cardinality-constrained LPT greedy assignment
    # Sort descending by load, tie-breaking deterministically by ascending logical id
    sorted_experts = sorted(range(E), key=lambda e: (-counts_list[e], e))
    bin_loads = [0.0] * ep_size
    bin_members: list[list[int]] = [[] for _ in range(ep_size)]

    for e in sorted_experts:
        best_r = -1
        best_load = float("inf")
        best_len = e_local + 1
        for r in range(ep_size):
            cur_len = len(bin_members[r])
            if cur_len >= e_local:
                continue
            cur_load = bin_loads[r]
            if cur_load < best_load or (cur_load == best_load and cur_len < best_len):
                best_load = cur_load
                best_len = cur_len
                best_r = r
        bin_members[best_r].append(e)
        bin_loads[best_r] += counts_list[e]

    # Phase 2: 2-opt pairwise swap refinement (preserves exact e_local experts per bin)
    # Each accepted swap strictly reduces the heavier bin's load while keeping the partner strictly
    # below the old max load, guaranteeing monotonic improvement of (count_at_max, max_load, sum_sq).
    if two_opt and e_local > 0:
        mean_load = sum(counts_list) / ep_size
        eps = 1e-12 * max(1.0, mean_load)
        # Exact theoretical lower bound: the rank holding the heaviest single expert
        # must also hold at least (e_local - 1) other experts.
        sorted_asc = sorted(counts_list)
        lower_bound = max(mean_load, sorted_asc[-1] + sum(sorted_asc[: e_local - 1]))
        secondary_used = 0
        max_secondary_iters = 8
        for _ in range(max_two_opt_iters):
            r_max = max(range(ep_size), key=lambda r: bin_loads[r])
            l_max = bin_loads[r_max]
            if l_max <= lower_bound * 1.002 + eps:
                break
            members_max = bin_members[r_max]

            best_swap: Optional[tuple[int, int, int]] = None
            best_pair_max = l_max - eps
            best_var_gain = 0.0

            # Scan the lightest partner bins first (largest headroom for reducing r_max)
            partner_order = sorted((r for r in range(ep_size) if r != r_max), key=lambda r: bin_loads[r])[:6]
            for r_other in partner_order:
                l_other = bin_loads[r_other]
                gap = l_max - l_other
                if gap <= eps:
                    break
                members_other = bin_members[r_other]
                for ia, ea in enumerate(members_max):
                    ca = counts_list[ea]
                    for ib, eb in enumerate(members_other):
                        delta = ca - counts_list[eb]
                        if delta <= eps or delta >= gap - eps:
                            continue
                        new_a = l_max - delta
                        new_b = l_other + delta
                        pair_max = new_a if new_a >= new_b else new_b
                        var_gain = delta * (gap - delta)
                        if pair_max < best_pair_max - eps or (
                            abs(pair_max - best_pair_max) <= eps and var_gain > best_var_gain + eps
                        ):
                            best_pair_max = pair_max
                            best_var_gain = var_gain
                            best_swap = (r_other, ia, ib)

            if best_swap is None:
                # Bounded secondary pass between top-4 heaviest and bottom-4 lightest bins
                if secondary_used >= 4 or (mean_load > 0.0 and l_max <= lower_bound * 1.005 + eps):
                    break
                ranked = sorted(range(ep_size), key=lambda r: bin_loads[r])
                lo_bins = ranked[: min(4, ep_size)]
                hi_bins = ranked[-min(4, ep_size) :]
                best_any: Optional[tuple[int, int, int, int]] = None
                best_any_gain = eps
                for hi_r in hi_bins:
                    l_hi = bin_loads[hi_r]
                    m_hi = bin_members[hi_r]
                    for lo_r in lo_bins:
                        if hi_r == lo_r:
                            continue
                        l_lo = bin_loads[lo_r]
                        gap = l_hi - l_lo
                        if gap <= eps:
                            continue
                        m_lo = bin_members[lo_r]
                        for ia, ea in enumerate(m_hi):
                            ca = counts_list[ea]
                            for ib, eb in enumerate(m_lo):
                                delta = ca - counts_list[eb]
                                if delta <= eps or delta >= gap - eps:
                                    continue
                                var_gain = delta * (gap - delta)
                                if var_gain > best_any_gain:
                                    best_any_gain = var_gain
                                    best_any = (hi_r, lo_r, ia, ib)
                if best_any is None:
                    break
                secondary_used += 1
                hi_r, lo_r, ia, ib = best_any
                ea = bin_members[hi_r][ia]
                eb = bin_members[lo_r][ib]
                bin_members[hi_r][ia] = eb
                bin_members[lo_r][ib] = ea
                delta = counts_list[ea] - counts_list[eb]
                bin_loads[hi_r] -= delta
                bin_loads[lo_r] += delta
                continue
            r_other, ia, ib = best_swap
            ea = bin_members[r_max][ia]
            eb = bin_members[r_other][ib]
            bin_members[r_max][ia] = eb
            bin_members[r_other][ib] = ea
            delta = counts_list[ea] - counts_list[eb]
            bin_loads[r_max] -= delta
            bin_loads[r_other] += delta

    # Phase 3: Optional rank-locality alignment to previous placement
    if prev_logical_to_physical is not None and preserve_rank_locality:
        prev_list = prev_logical_to_physical.detach().to(device="cpu", dtype=torch.int64).tolist()
        rank_slots = _match_bins_to_prev_ranks(bin_members, prev_list, ep_size, e_local)
    else:
        # Canonical deterministic order within each rank
        rank_slots = [sorted(members) for members in bin_members]

    # Build bijection tensors
    p2l_list = [0] * E
    l2p_list = [0] * E
    for r in range(ep_size):
        base = r * e_local
        for i, logical_e in enumerate(rank_slots[r]):
            p = base + i
            p2l_list[p] = logical_e
            l2p_list[logical_e] = p

    logical_to_physical = torch.tensor(l2p_list, dtype=torch.int64, device=out_device)
    physical_to_logical = torch.tensor(p2l_list, dtype=torch.int64, device=out_device)
    return logical_to_physical, physical_to_logical


def compute_lpt_ep_permutations_all_layers(
    counts: torch.Tensor,
    ep_size: int,
    *,
    two_opt: bool = True,
    max_two_opt_iters: int = 256,
    prev_logical_to_physical: Optional[torch.Tensor] = None,
    preserve_rank_locality: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Vectorized wrapper over all `L` layers (`counts: [L, E]`)."""
    if counts.dim() != 2:
        raise ValueError(f"Expected 2D counts [L, E], got shape {tuple(counts.shape)}")
    L, E = counts.shape
    l2p_all = torch.empty((L, E), dtype=torch.int64, device=counts.device)
    p2l_all = torch.empty((L, E), dtype=torch.int64, device=counts.device)
    for layer_idx in range(L):
        prev_l = prev_logical_to_physical[layer_idx] if prev_logical_to_physical is not None else None
        l2p, p2l = compute_lpt_ep_permutation(
            counts[layer_idx],
            ep_size,
            two_opt=two_opt,
            max_two_opt_iters=max_two_opt_iters,
            prev_logical_to_physical=prev_l,
            preserve_rank_locality=preserve_rank_locality,
        )
        l2p_all[layer_idx] = l2p
        p2l_all[layer_idx] = p2l
    return l2p_all, p2l_all


# ---------------------------------------------------------------------------
# ExpertLoadTracker: zero-sync accumulation + async all_reduce (<0.1 ms)
# ---------------------------------------------------------------------------


class ExpertLoadTracker:
    """Accumulates per-layer logical routed token counts `[L, E]` across microbatches.

    Runtime overhead:
    - Per microbatch: single in-place GPU reduction (`routing_map.sum(dim=0)` or `bincount`)
      into a `[L, E]` int64 buffer — ZERO CPU-GPU sync, ~0.005 ms per layer.
    - Per rebalance interval: single async `dist.all_reduce` of `[L, E]` (`40 * 384 * 8 B = 123 KB`),
      typically `<0.05 ms` on NVLink / InfiniBand.
    """

    def __init__(
        self,
        num_layers: int,
        num_experts: int,
        *,
        device: Optional[torch.device | str] = None,
        ema_decay: float = 0.0,
    ) -> None:
        if num_layers <= 0 or num_experts <= 0:
            raise ValueError(f"num_layers ({num_layers}) and num_experts ({num_experts}) must be > 0")
        if not (0.0 <= ema_decay < 1.0):
            raise ValueError(f"ema_decay must be in [0, 1), got {ema_decay}")
        self.num_layers = int(num_layers)
        self.num_experts = int(num_experts)
        self.ema_decay = float(ema_decay)

        self._device: Optional[torch.device] = torch.device(device) if device is not None else None
        self._local_counts: Optional[torch.Tensor] = None
        self._ema_counts: Optional[torch.Tensor] = None
        self._ema_initialized: bool = False
        self._last_global_counts: Optional[torch.Tensor] = None

        self._async_buf: Optional[torch.Tensor] = None
        self._async_work: Optional[Any] = None
        self._recorded_calls: int = 0

        if self._device is not None:
            self._ensure_allocated(self._device)

    def _ensure_allocated(self, device: torch.device) -> torch.Tensor:
        if self._local_counts is None:
            self._device = device
            self._local_counts = torch.zeros(
                (self.num_layers, self.num_experts), dtype=torch.int64, device=device
            )
        elif self._local_counts.device != device:
            self._device = device
            self._local_counts = self._local_counts.to(device=device)
        return self._local_counts

    @property
    def local_counts(self) -> torch.Tensor:
        if self._local_counts is None:
            return self._ensure_allocated(torch.device("cpu"))
        return self._local_counts

    @property
    def last_global_counts(self) -> Optional[torch.Tensor]:
        return self._last_global_counts

    def reset_local(self) -> None:
        if self._local_counts is not None:
            self._local_counts.zero_()
        self._recorded_calls = 0

    def reset_all(self) -> None:
        self.reset_local()
        self._ema_counts = None
        self._ema_initialized = False
        self._last_global_counts = None
        self._async_buf = None
        self._async_work = None

    def record(
        self,
        layer_idx: int,
        routing_map_or_indices: torch.Tensor,
        *,
        padding_mask: Optional[torch.Tensor] = None,
        is_dense_indices: Optional[bool] = None,
        require_grad_enabled: bool = True,
    ) -> None:
        """Record routed token counts for a single layer in **logical** expert space.

        Args:
            layer_idx: 0-based transformer layer index (`0 <= layer_idx < num_layers`).
            routing_map_or_indices: Either
                - Sparse 2D boolean/numeric mask `[T, E]` (Megatron `TopKRouter` output), OR
                - Dense integer expert indices `[T, K]` (values in `[0, E)`, `-1` for dropped tokens).
            padding_mask: Optional boolean mask `[...,]` where `True` = padding (excluded from counts).
            is_dense_indices: Explicit override for sparse vs dense detection. Auto-detected if None.
            require_grad_enabled: If True (default), skips recording when `not torch.is_grad_enabled()`.
                This mirrors `TopKRouter._apply_expert_bias` so full activation recomputation counts
                each microbatch strictly once (during recompute backward) rather than twice.
        """
        if require_grad_enabled and not torch.is_grad_enabled():
            return
        if not (0 <= layer_idx < self.num_layers):
            raise IndexError(f"layer_idx={layer_idx} out of range [0, {self.num_layers})")

        with torch.no_grad():
            buf = self._ensure_allocated(routing_map_or_indices.device)
            t = routing_map_or_indices.detach()

            if is_dense_indices is None:
                is_dense_indices = (
                    t.dtype in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8)
                    and t.shape[-1] != self.num_experts
                )

            if is_dense_indices:
                idx = t.reshape(-1)
                if padding_mask is not None:
                    valid_tok = (~padding_mask.detach().reshape(-1).bool()).unsqueeze(-1)
                    idx = t.reshape(-1, t.shape[-1]).masked_fill(~valid_tok, -1).reshape(-1)
                valid = idx >= 0
                if valid.all():
                    counts = torch.bincount(idx.to(torch.int64), minlength=self.num_experts)
                else:
                    counts = torch.bincount(idx[valid].to(torch.int64), minlength=self.num_experts)
                if counts.numel() > self.num_experts:
                    counts = counts[: self.num_experts]
            else:
                rmap = t.reshape(-1, self.num_experts)
                if padding_mask is not None:
                    valid_tok = (~padding_mask.detach().reshape(-1).bool()).unsqueeze(-1)
                    if rmap.dtype == torch.bool:
                        rmap = rmap & valid_tok
                    else:
                        rmap = rmap * valid_tok.to(rmap.dtype)
                counts = rmap.sum(dim=0, dtype=torch.int64)

            buf[layer_idx].add_(counts)
            self._recorded_calls += 1

    def start_async_sync(
        self,
        reduce_group: Optional[dist.ProcessGroup] = None,
        *,
        reset_local: bool = True,
    ) -> None:
        """Launch a single non-blocking `all_reduce` over `[L, E]` counts (typically `<0.05 ms`)."""
        if self._async_work is not None:
            raise RuntimeError("An async sync is already in flight; call finish_async_sync() first")

        buf = self.local_counts.clone()
        if reset_local:
            self.reset_local()

        self._async_buf = buf
        if dist.is_available() and dist.is_initialized():
            group_size = dist.get_world_size(group=reduce_group)
            if group_size > 1:
                self._async_work = dist.all_reduce(
                    self._async_buf, op=dist.ReduceOp.SUM, group=reduce_group, async_op=True
                )
                return
        self._async_work = None

    def finish_async_sync(self) -> torch.Tensor:
        """Wait for the in-flight `all_reduce`, update optional EMA state, and return `[L, E]` counts."""
        if self._async_buf is None:
            raise RuntimeError("No async sync in flight; call start_async_sync() first")

        if self._async_work is not None:
            self._async_work.wait()
            self._async_work = None

        synced = self._async_buf
        self._async_buf = None

        if self.ema_decay > 0.0:
            synced_f64 = synced.to(dtype=torch.float64)
            if not self._ema_initialized or self._ema_counts is None:
                self._ema_counts = synced_f64.clone()
                self._ema_initialized = True
            else:
                if self._ema_counts.device != synced_f64.device:
                    self._ema_counts = self._ema_counts.to(device=synced_f64.device)
                self._ema_counts.mul_(self.ema_decay).add_(synced_f64, alpha=1.0 - self.ema_decay)
            result = self._ema_counts.clone()
        else:
            result = synced

        self._last_global_counts = result.detach().cpu()
        return result

    def sync_and_get_counts(
        self,
        reduce_group: Optional[dist.ProcessGroup] = None,
        *,
        reset_local: bool = True,
    ) -> torch.Tensor:
        """Synchronous convenience wrapper: `start_async_sync` followed by `finish_async_sync`."""
        self.start_async_sync(reduce_group=reduce_group, reset_local=reset_local)
        return self.finish_async_sync()

    def save_counts(self, path: str | Path, counts: Optional[torch.Tensor] = None) -> None:
        """Save `[L, E]` token counts to disk for offline analysis / map generation."""
        tensor = counts if counts is not None else (
            self._last_global_counts if self._last_global_counts is not None else self.local_counts
        )
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "counts": tensor.detach().cpu(),
                "num_layers": self.num_layers,
                "num_experts": self.num_experts,
                "ema_decay": self.ema_decay,
            },
            path,
        )

    @staticmethod
    def load_counts(path: str | Path) -> torch.Tensor:
        payload = torch.load(path, map_location="cpu", weights_only=True)
        if isinstance(payload, dict) and "counts" in payload:
            return payload["counts"]
        if isinstance(payload, torch.Tensor):
            return payload
        raise ValueError(f"Unrecognized counts file format at {path}")


# ---------------------------------------------------------------------------
# Router permutation hook (bit-exact deterministic autograd)
# ---------------------------------------------------------------------------


class _BijectionColumnPermute(torch.autograd.Function):
    """Permute the last dimension of `x` by a bijection `(physical_to_logical, logical_to_physical)`.

    Unlike `torch.index_select` (whose backward uses `index_add_` / atomicAdd), a bijection's
    exact transpose is simply `index_select(-1, logical_to_physical)`:
    - Zero GPU atomics -> faster and 100% deterministic (`0.00e+00` backward parity).
    """

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        physical_to_logical: torch.Tensor,
        logical_to_physical: torch.Tensor,
    ) -> torch.Tensor:
        ctx.save_for_backward(logical_to_physical)
        return x.index_select(-1, physical_to_logical)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        (logical_to_physical,) = ctx.saved_tensors
        return grad_output.index_select(-1, logical_to_physical), None, None


def apply_topk_indices_permutation(
    topk_indices: torch.Tensor,
    logical_to_physical: torch.Tensor,
) -> torch.Tensor:
    """Remap dense top-k logical expert indices `[..., K]` -> physical expert indices `[..., K]`.

    Negative sentinel entries (e.g. `-1` for dropped/masked tokens) are preserved unchanged.
    """
    l2p = logical_to_physical
    if l2p.device != topk_indices.device:
        l2p = l2p.to(device=topk_indices.device)
    if topk_indices.dtype != torch.int64:
        idx_long = topk_indices.to(torch.int64)
        out_dtype = topk_indices.dtype
    else:
        idx_long = topk_indices
        out_dtype = torch.int64

    safe_idx = idx_long.clamp_min(0)
    mapped = torch.where(idx_long >= 0, l2p[safe_idx], idx_long)
    return mapped.to(out_dtype)


def apply_router_permutation(
    probs: torch.Tensor,
    routing_map_or_indices: torch.Tensor,
    logical_to_physical: torch.Tensor,
    physical_to_logical: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Permute router outputs from logical expert IDs to physical EP expert slots.

    Supports both:
    1. **Megatron sparse 2D format** (`probs: [T, E]`, `routing_map: [T, E]` bool/mask):
       - `probs_phys[..., p] = probs[..., physical_to_logical[p]]` (via `_BijectionColumnPermute`,
         preserving exact, atomic-free autograd back to logical router probabilities).
       - `routing_map_phys[..., p] = routing_map[..., physical_to_logical[p]]`.
    2. **Dense top-k format** (`probs: [T, K]`, `topk_indices: [T, K]` int32/int64):
       - `probs` is unchanged (position `j` still weights the `j`-th selected expert).
       - `topk_indices_phys = logical_to_physical[topk_indices]` (preserving `-1`).

    Args:
        probs: Routing probabilities (`[T, E]` or `[T, K]`).
        routing_map_or_indices: Sparse bool mask `[T, E]` or dense integer indices `[T, K]`.
        logical_to_physical: 1D `[E]` int64 mapping `l -> p`.
        physical_to_logical: Optional 1D `[E]` int64 inverse mapping `p -> l` (computed if None).

    Returns:
        `(probs_physical, routing_map_or_indices_physical)` ready for `token_dispatcher`.
    """
    E = int(logical_to_physical.numel())
    l2p = logical_to_physical
    if l2p.device != probs.device:
        l2p = l2p.to(device=probs.device)

    is_dense = (
        routing_map_or_indices.dtype in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8)
        and routing_map_or_indices.shape[-1] != E
    )
    if is_dense:
        return probs, apply_topk_indices_permutation(routing_map_or_indices, l2p)

    if probs.shape[-1] != E or routing_map_or_indices.shape[-1] != E:
        raise ValueError(
            f"Expected last dim E={E} for sparse routing, got probs={tuple(probs.shape)}, "
            f"routing_map={tuple(routing_map_or_indices.shape)}"
        )

    p2l = physical_to_logical
    if p2l is None:
        p2l = invert_permutation(l2p)
    elif p2l.device != probs.device:
        p2l = p2l.to(device=probs.device)

    probs_phys = _BijectionColumnPermute.apply(probs, p2l, l2p)
    rmap_phys = routing_map_or_indices.index_select(-1, p2l)
    return probs_phys, rmap_phys


# ---------------------------------------------------------------------------
# Collective All-to-All expert weight + grad + optimizer state migration
# ---------------------------------------------------------------------------


def compose_physical_delta(
    old_logical_to_physical: torch.Tensor,
    new_logical_to_physical: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute physical-to-physical delta maps `(src_to_dst, dst_from_src)`.

    If logical expert `l` currently resides at physical slot `p_old = old_l2p[l]` and must move
    to `p_new = new_l2p[l]`, then:
      - `src_to_dst[p_old] = p_new`
      - `dst_from_src[p_new] = p_old`
    """
    old_l2p = old_logical_to_physical.detach().to(device="cpu", dtype=torch.int64)
    new_l2p = new_logical_to_physical.detach().to(device="cpu", dtype=torch.int64)
    old_p2l = invert_permutation(old_l2p)
    new_p2l = invert_permutation(new_l2p)
    src_to_dst = new_l2p[old_p2l]
    dst_from_src = old_l2p[new_p2l]
    return src_to_dst, dst_from_src


def _build_a2a_schedule(
    src_to_dst: Sequence[int],
    dst_from_src: Sequence[int],
    ep_rank: int,
    ep_size: int,
    e_local: int,
) -> tuple[list[int], list[int], list[int], list[int]]:
    """Build exact send/recv split sizes and local slot orders for `all_to_all_single`."""
    base = ep_rank * e_local

    # Sender groups local experts by destination rank, sorted by ascending destination slot p_new.
    send_buckets: list[list[tuple[int, int]]] = [[] for _ in range(ep_size)]
    for local_i in range(e_local):
        p_new = int(src_to_dst[base + local_i])
        dst_r = p_new // e_local
        send_buckets[dst_r].append((p_new, local_i))

    send_splits: list[int] = []
    send_local_order: list[int] = []
    for dst_r in range(ep_size):
        items = sorted(send_buckets[dst_r])
        send_splits.append(len(items))
        send_local_order.extend(local_i for _, local_i in items)

    # Receiver iterates local destination slot local_j in ascending order (hence ascending p_new!),
    # matching the sender's exact sort key.
    recv_buckets: list[list[int]] = [[] for _ in range(ep_size)]
    for local_j in range(e_local):
        p_old = int(dst_from_src[base + local_j])
        src_r = p_old // e_local
        recv_buckets[src_r].append(local_j)

    recv_splits: list[int] = []
    recv_dst_slots: list[int] = []
    for src_r in range(ep_size):
        items = recv_buckets[src_r]
        recv_splits.append(len(items))
        recv_dst_slots.extend(items)

    return send_splits, send_local_order, recv_splits, recv_dst_slots


@torch.no_grad()
def _all_to_all_permute_stacked(
    stacked: torch.Tensor,
    src_to_dst: Sequence[int],
    dst_from_src: Sequence[int],
    ep_group: Optional[dist.ProcessGroup],
) -> torch.Tensor:
    """Permute a `[E_local, ...]` tensor across `ep_group` according to `(src_to_dst, dst_from_src)`.

    Automatically stages CPU tensors through GPU when `ep_group` uses the NCCL backend
    (required for CPU-offloaded optimizer states in `HybridDeviceOptimizer`).
    """
    e_local = int(stacked.shape[0])
    if ep_group is None or not (dist.is_available() and dist.is_initialized()):
        ep_size = 1
        ep_rank = 0
    else:
        ep_size = dist.get_world_size(group=ep_group)
        ep_rank = dist.get_rank(group=ep_group)

    if ep_size == 1:
        order = torch.tensor(dst_from_src, dtype=torch.int64, device=stacked.device)
        return stacked.index_select(0, order).contiguous()

    send_splits, send_order, recv_splits, recv_dst_slots = _build_a2a_schedule(
        src_to_dst, dst_from_src, ep_rank, ep_size, e_local
    )

    orig_device = stacked.device
    need_gpu_stage = (
        orig_device.type == "cpu"
        and dist.get_backend(ep_group) == "nccl"
        and torch.cuda.is_available()
    )
    comm_device = torch.device("cuda", torch.cuda.current_device()) if need_gpu_stage else orig_device

    send_order_t = torch.tensor(send_order, dtype=torch.int64, device=orig_device)
    send_buf = stacked.index_select(0, send_order_t).contiguous()
    if need_gpu_stage:
        send_buf = send_buf.to(device=comm_device, non_blocking=False)

    recv_buf = torch.empty_like(send_buf)
    dist.all_to_all_single(
        recv_buf,
        send_buf,
        output_split_sizes=recv_splits,
        input_split_sizes=send_splits,
        group=ep_group,
    )

    if need_gpu_stage:
        recv_buf = recv_buf.to(device=orig_device, non_blocking=False)

    inv_recv_order = [0] * e_local
    for buf_pos, dst_slot in enumerate(recv_dst_slots):
        inv_recv_order[dst_slot] = buf_pos
    inv_recv_t = torch.tensor(inv_recv_order, dtype=torch.int64, device=orig_device)
    return recv_buf.index_select(0, inv_recv_t).contiguous()


@dataclass
class ExpertParamGroup:
    """Descriptor for one homogeneous family of local expert parameters in one MoE layer.

    Either:
      - `params`: list of `E_local` distinct `nn.Parameter` tensors (e.g. `TEGroupedMLP`
        `weight0..weight{E_local-1}` or `SequentialMLP` `local_experts[i].linear_fc1.weight`), OR
      - `grouped_param`: a single stacked `nn.Parameter` whose expert axis is `expert_axis`
        (e.g. `TEGroupedMLP` with `single_grouped_weight=True`, or legacy `GroupedMLP`).
    """

    name: str
    num_local_experts: int
    params: Optional[list[nn.Parameter]] = None
    grouped_param: Optional[nn.Parameter] = None
    grouped_shape_kind: str = "axis0"  # "axis0" ([E_local, ...]) or "grouped_mlp_w1" / "grouped_mlp_w2"


def extract_moe_layer_expert_param_groups(moe_layer: nn.Module) -> list[ExpertParamGroup]:
    """Extract all local expert parameter families from a Megatron or custom MoE layer.

    Supports:
    - `TEGroupedMLP` (`linear_fc1/fc2` with indexed `weight0..weight{E_local-1}` or `single_grouped_weight`)
    - `SequentialMLP` (`local_experts[0..E_local-1]` with arbitrary sub-parameters)
    - `GroupedMLP` (`weight1`, `weight2`)
    - Custom test modules exposing `experts.fc1_weights` / `experts.fc2_weights` or `local_experts`
    """
    experts = getattr(moe_layer, "experts", moe_layer)
    groups: list[ExpertParamGroup] = []

    # Case 1: SequentialMLP (ModuleList of local_experts)
    local_experts = getattr(experts, "local_experts", None)
    if local_experts is not None and len(local_experts) > 0:
        e_local = len(local_experts)
        first_named = list(local_experts[0].named_parameters())
        for pname, _ in first_named:
            plist: list[nn.Parameter] = []
            for i in range(e_local):
                p = dict(local_experts[i].named_parameters())[pname]
                plist.append(p)
            groups.append(ExpertParamGroup(name=pname, num_local_experts=e_local, params=plist))
        return groups

    # Case 2: TEGroupedMLP (linear_fc1, linear_fc2)
    if hasattr(experts, "linear_fc1") and hasattr(experts, "linear_fc2"):
        e_local = int(getattr(experts, "num_local_experts", 0))
        for lin_name in ("linear_fc1", "linear_fc2"):
            lin = getattr(experts, lin_name)
            for base in ("weight", "bias"):
                if e_local > 0 and hasattr(lin, f"{base}0"):
                    plist = [getattr(lin, f"{base}{i}") for i in range(e_local)]
                    if all(isinstance(p, nn.Parameter) for p in plist):
                        groups.append(
                            ExpertParamGroup(
                                name=f"{lin_name}.{base}",
                                num_local_experts=e_local,
                                params=plist,
                            )
                        )
                elif hasattr(lin, base):
                    p = getattr(lin, base)
                    if isinstance(p, nn.Parameter) and e_local > 0 and p.shape[0] == e_local:
                        groups.append(
                            ExpertParamGroup(
                                name=f"{lin_name}.{base}",
                                num_local_experts=e_local,
                                grouped_param=p,
                                grouped_shape_kind="axis0",
                            )
                        )
        if groups:
            return groups

    # Case 3: Legacy GroupedMLP (`weight1: [H, E_local * ffn]`, `weight2: [E_local * ffn, H]`)
    if hasattr(experts, "weight1") and hasattr(experts, "weight2"):
        e_local = int(getattr(experts, "num_local_experts", 0))
        if e_local > 0:
            groups.append(
                ExpertParamGroup(
                    name="weight1",
                    num_local_experts=e_local,
                    grouped_param=experts.weight1,
                    grouped_shape_kind="grouped_mlp_w1",
                )
            )
            groups.append(
                ExpertParamGroup(
                    name="weight2",
                    num_local_experts=e_local,
                    grouped_param=experts.weight2,
                    grouped_shape_kind="grouped_mlp_w2",
                )
            )
            return groups

    raise ValueError(
        f"Could not extract local expert parameters from module of type {type(experts).__name__}"
    )


def _view_grouped_as_expert_first(tensor: torch.Tensor, e_local: int, kind: str) -> torch.Tensor:
    if kind == "axis0":
        return tensor.view(e_local, *tensor.shape[1:])
    if kind == "grouped_mlp_w1":
        # [H, E_local * F] -> [E_local, H, F]
        H, ef = tensor.shape
        return tensor.view(H, e_local, ef // e_local).transpose(0, 1).contiguous()
    if kind == "grouped_mlp_w2":
        # [E_local * F, H] -> [E_local, F, H]
        ef, H = tensor.shape
        return tensor.view(e_local, ef // e_local, H).contiguous()
    raise ValueError(f"Unknown grouped_shape_kind={kind!r}")


def _unview_expert_first_to_grouped(
    stacked: torch.Tensor, orig_shape: torch.Size, kind: str
) -> torch.Tensor:
    if kind == "axis0":
        return stacked.view(orig_shape)
    if kind == "grouped_mlp_w1":
        # [E_local, H, F] -> [H, E_local * F]
        return stacked.transpose(0, 1).contiguous().view(orig_shape)
    if kind == "grouped_mlp_w2":
        return stacked.contiguous().view(orig_shape)
    raise ValueError(f"Unknown grouped_shape_kind={kind!r}")


def _unwrap_optimizers(optimizer: Any) -> list[Any]:
    if optimizer is None:
        return []
    chained = getattr(optimizer, "chained_optimizers", None)
    if chained is not None:
        out: list[Any] = []
        for sub in chained:
            out.extend(_unwrap_optimizers(sub))
        return out
    return [optimizer]


def _is_hybrid_device_optimizer(opt: Any) -> bool:
    return (
        opt is not None
        and hasattr(opt, "_wait_h2d_copies")
        and hasattr(opt, "_sync_hdo_state_to_sub_optimizers")
        and hasattr(opt, "sub_optimizers")
    )


def _is_megatron_distributed_optimizer(opt: Any) -> bool:
    return (
        hasattr(opt, "model_param_group_index_map")
        and hasattr(opt, "_get_main_param_and_optimizer_states")
        and hasattr(opt, "_set_main_param_and_optimizer_states")
        and hasattr(opt, "_get_model_param_range_map")
    )


def _is_megatron_float16_optimizer(opt: Any) -> bool:
    return (
        not _is_megatron_distributed_optimizer(opt)
        and hasattr(opt, "float16_groups")
        and hasattr(opt, "fp32_from_float16_groups")
        and hasattr(opt, "optimizer")
    )


@torch.no_grad()
def _permute_pytorch_optimizer_states_for_group(
    opt: torch.optim.Optimizer,
    param_group: ExpertParamGroup,
    src_to_dst: Sequence[int],
    dst_from_src: Sequence[int],
    ep_group: Optional[dist.ProcessGroup],
) -> bool:
    """Permute per-parameter tensor states in a standard PyTorch optimizer (Adam/AdamW/SGD).

    Collective-safe even when some experts (or an entire cold EP rank) have uninitialized
    `opt.state[p]` because they received 0 tokens before rebalancing: synchronizes state keys
    and per-expert `step`/initialization flags across `ep_group`.
    """
    state_map = opt.state
    ep_dist = (
        ep_group is not None
        and dist.is_available()
        and dist.is_initialized()
        and dist.get_world_size(group=ep_group) > 1
    )

    if param_group.params is not None:
        params = param_group.params
        p_numel = params[0].numel()
        ref_dev = params[0].device

        # Collect local per-element state keys and dtypes, plus whether `step` exists
        local_key_dtypes: dict[str, str] = {}
        local_step_meta: Optional[tuple[str, str]] = None  # ("tensor", dtype) or ("scalar", "")
        for p in params:
            st = state_map.get(p)
            if not st:
                continue
            if "step" in st and local_step_meta is None:
                sv = st["step"]
                if isinstance(sv, torch.Tensor):
                    local_step_meta = ("tensor", str(sv.dtype))
                else:
                    local_step_meta = ("scalar", "")
            for k, v in st.items():
                if isinstance(v, torch.Tensor) and v.numel() == p_numel and k != "step":
                    local_key_dtypes[k] = str(v.dtype)

        if ep_dist:
            gathered: list[Any] = [None] * dist.get_world_size(group=ep_group)
            dist.all_gather_object(gathered, (local_key_dtypes, local_step_meta), group=ep_group)
            merged_keys: dict[str, str] = {}
            step_meta: Optional[tuple[str, str]] = None
            for kd, sm in gathered:
                merged_keys.update(kd)
                if sm is not None and step_meta is None:
                    step_meta = sm
        else:
            merged_keys = local_key_dtypes
            step_meta = local_step_meta

        if not merged_keys:
            return False

        # Track per-expert initialized flag + step value so cold experts stay uninitialized
        # and hot experts migrating onto previously cold slots retain their exact Adam step!
        init_and_step = torch.zeros((len(params), 2), dtype=torch.float64, device=ref_dev)
        for i, p in enumerate(params):
            st = state_map.get(p)
            if st and len(st) > 0:
                init_and_step[i, 0] = 1.0
                if "step" in st:
                    sv = st["step"]
                    init_and_step[i, 1] = float(sv.item() if isinstance(sv, torch.Tensor) else sv)
        perm_init_step = _all_to_all_permute_stacked(init_and_step, src_to_dst, dst_from_src, ep_group)

        permuted_by_key: dict[str, torch.Tensor] = {}
        for k in sorted(merged_keys.keys()):
            k_dtype = getattr(torch, merged_keys[k].split(".")[-1])
            stacked = torch.stack(
                [
                    state_map[p][k]
                    if (p in state_map and k in state_map[p])
                    else torch.zeros(p.shape, dtype=k_dtype, device=p.device)
                    for p in params
                ],
                dim=0,
            )
            permuted_by_key[k] = _all_to_all_permute_stacked(stacked, src_to_dst, dst_from_src, ep_group)

        for i, p in enumerate(params):
            is_init = float(perm_init_step[i, 0].item()) > 0.5
            step_val = float(perm_init_step[i, 1].item())
            if not is_init:
                state_map.pop(p, None)
                continue
            st = state_map.get(p)
            if st is None:
                st = {}
                state_map[p] = st
            if step_meta is not None:
                kind, dt_str = step_meta
                if kind == "tensor":
                    dt = getattr(torch, dt_str.split(".")[-1])
                    if "step" in st and isinstance(st["step"], torch.Tensor):
                        st["step"].fill_(step_val)
                    else:
                        st["step"] = torch.tensor(step_val, dtype=dt)
                else:
                    st["step"] = int(round(step_val))
            for k, perm_t in permuted_by_key.items():
                if k in st and isinstance(st[k], torch.Tensor) and st[k].shape == perm_t[i].shape:
                    st[k].copy_(perm_t[i])
                else:
                    st[k] = perm_t[i].clone()
        return True

    assert param_group.grouped_param is not None
    gp = param_group.grouped_param
    st = state_map.get(gp)
    local_keys = (
        {k: str(v.dtype) for k, v in st.items() if isinstance(v, torch.Tensor) and v.shape == gp.shape}
        if st
        else {}
    )
    if ep_dist:
        gathered_g: list[Any] = [None] * dist.get_world_size(group=ep_group)
        dist.all_gather_object(gathered_g, local_keys, group=ep_group)
        merged_g: dict[str, str] = {}
        for kd in gathered_g:
            merged_g.update(kd)
    else:
        merged_g = local_keys
    if not merged_g:
        return False
    for k in sorted(merged_g.keys()):
        k_dtype = getattr(torch, merged_g[k].split(".")[-1])
        src_v = st[k] if (st and k in st) else torch.zeros(gp.shape, dtype=k_dtype, device=gp.device)
        stacked = _view_grouped_as_expert_first(
            src_v, param_group.num_local_experts, param_group.grouped_shape_kind
        )
        permuted = _all_to_all_permute_stacked(stacked, src_to_dst, dst_from_src, ep_group)
        out_v = _unview_expert_first_to_grouped(permuted, gp.shape, param_group.grouped_shape_kind)
        if st is not None and k in st:
            st[k].copy_(out_v)
    return True


@torch.no_grad()
def _permute_megatron_float16_optimizer_states_for_group(
    opt: Any,
    param_group: ExpertParamGroup,
    src_to_dst: Sequence[int],
    dst_from_src: Sequence[int],
    ep_group: Optional[dist.ProcessGroup],
) -> bool:
    """Permute main params and inner optimizer states in Megatron Float16OptimizerWithFloat16Params."""
    model_to_main: dict[nn.Parameter, torch.Tensor] = {}
    for m_grp, fp32_grp in zip(opt.float16_groups, opt.fp32_from_float16_groups):
        for mp, fp32p in zip(m_grp, fp32_grp):
            model_to_main[mp] = fp32p
    for fp32_grp in getattr(opt, "fp32_groups", ()):
        for p in fp32_grp:
            model_to_main[p] = p

    inner_opt = opt.optimizer
    if param_group.params is not None:
        if not any(p in model_to_main for p in param_group.params):
            return False
        main_params = [model_to_main[p] for p in param_group.params]
        # Permute FP32 main params
        stacked_main = torch.stack([mp.data for mp in main_params], dim=0)
        permuted_main = _all_to_all_permute_stacked(stacked_main, src_to_dst, dst_from_src, ep_group)
        for i, mp in enumerate(main_params):
            mp.data.copy_(permuted_main[i])
        # Permute inner optimizer states (exp_avg, exp_avg_sq, ...)
        dummy_group = ExpertParamGroup(
            name=param_group.name, num_local_experts=param_group.num_local_experts, params=main_params
        )
        _permute_pytorch_optimizer_states_for_group(
            inner_opt, dummy_group, src_to_dst, dst_from_src, ep_group
        )
        return True

    assert param_group.grouped_param is not None
    gp = param_group.grouped_param
    if gp not in model_to_main:
        return False
    main_gp = model_to_main[gp]
    stacked_main = _view_grouped_as_expert_first(
        main_gp.data, param_group.num_local_experts, param_group.grouped_shape_kind
    )
    permuted_main = _all_to_all_permute_stacked(stacked_main, src_to_dst, dst_from_src, ep_group)
    main_gp.data.copy_(
        _unview_expert_first_to_grouped(permuted_main, main_gp.shape, param_group.grouped_shape_kind)
    )
    dummy_group = ExpertParamGroup(
        name=param_group.name,
        num_local_experts=param_group.num_local_experts,
        grouped_param=main_gp,
        grouped_shape_kind=param_group.grouped_shape_kind,
    )
    _permute_pytorch_optimizer_states_for_group(
        inner_opt, dummy_group, src_to_dst, dst_from_src, ep_group
    )
    return True


@torch.no_grad()
def _permute_megatron_distrib_optimizer_states_for_group(
    dist_opt: Any,
    param_group: ExpertParamGroup,
    src_to_dst: Sequence[int],
    dst_from_src: Sequence[int],
    ep_group: Optional[dist.ProcessGroup],
    expt_dp_group: Optional[dist.ProcessGroup] = None,
) -> bool:
    """Permute main params and optimizer states in Megatron `DistributedOptimizer` (with or without HDO).

    Handles both:
    - `expt_dp == 1` fast path: every EP rank owns 100% of each local expert's shard -> direct
      `ep_group` all-to-all with zero DP communication.
    - `expt_dp > 1` general path: reconstructs each local expert's full state vector across
      `expt_dp_group` via disjoint-slice `all_reduce`, permutes across `ep_group`, and slices
      back each rank's exact owned `[param_range.start : param_range.end]` shard!
    """
    dp_group = expt_dp_group if expt_dp_group is not None else getattr(dist_opt, "data_parallel_group", None)
    if dp_group is not None and dist.is_available() and dist.is_initialized():
        dp_size = dist.get_world_size(group=dp_group)
    else:
        dp_size = 1

    # Check if this DistributedOptimizer instance owns any of the parameters in param_group
    params_list = param_group.params if param_group.params is not None else [param_group.grouped_param]
    owned_any_local = any(p in dist_opt.model_param_group_index_map for p in params_list)
    if dp_size > 1:
        flag = torch.tensor(
            [1 if owned_any_local else 0],
            dtype=torch.int32,
            device=params_list[0].device
            if (dist.get_backend(dp_group) == "nccl" and params_list[0].is_cuda)
            else torch.device("cpu"),
        )
        dist.all_reduce(flag, op=dist.ReduceOp.MAX, group=dp_group)
        if int(flag.item()) == 0:
            return False
    elif not owned_any_local:
        return False

    inner_opt = dist_opt.optimizer
    is_hdo = _is_hybrid_device_optimizer(inner_opt)
    if is_hdo:
        inner_opt._wait_h2d_copies()

    # Collect per-param shard state dicts
    shard_states: list[Optional[dict[str, torch.Tensor]]] = []
    param_ranges: list[Optional[tuple[int, int]]] = []
    local_keys: set[str] = set()

    for p in params_list:
        if p in dist_opt.model_param_group_index_map:
            try:
                st = dist_opt._get_main_param_and_optimizer_states(p)
            except KeyError:
                # Pre-step-0: HDO/optimizer state dict not yet populated; reload_model_params handles it
                st = {}
            # Filter out scalar `step` tensors
            filtered = {
                k: v for k, v in st.items() if isinstance(v, torch.Tensor) and k != "step" and v.dim() >= 1
            }
            shard_states.append(filtered)
            rmap = dist_opt._get_model_param_range_map(p)["param"]
            param_ranges.append((int(rmap.start), int(rmap.end)))
            local_keys.update(filtered.keys())
        else:
            shard_states.append(None)
            param_ranges.append(None)

    # Synchronize state key set across dp_group (in case a DP rank has empty shard for this group)
    if dp_size > 1:
        gathered_keys: list[Any] = [None] * dp_size
        dist.all_gather_object(gathered_keys, sorted(local_keys), group=dp_group)
        all_keys = sorted({k for ks in gathered_keys for k in ks})
    else:
        all_keys = sorted(local_keys)

    if not all_keys:
        # No optimizer moments exist yet (e.g., step-0 init-time map); caller will reload main params
        return False

    # Case A: Per-expert individual parameters (TEGroupedMLP / SequentialMLP)
    if param_group.params is not None:
        e_local = param_group.num_local_experts
        p_numel = int(param_group.params[0].numel())
        updated_dicts: list[dict[str, torch.Tensor]] = [{} for _ in range(e_local)]

        for k in all_keys:
            # Find dtype and device for key k
            sample_t = next(
                (st[k] for st in shard_states if st is not None and k in st),
                None,
            )
            if dp_size > 1:
                meta = (str(sample_t.dtype), sample_t.device.type) if sample_t is not None else None
                gathered_meta: list[Any] = [None] * dp_size
                dist.all_gather_object(gathered_meta, meta, group=dp_group)
                dtype_str, dev_type = next(m for m in gathered_meta if m is not None)
                state_dtype = getattr(torch, dtype_str.split(".")[-1])
            else:
                assert sample_t is not None
                state_dtype = sample_t.dtype
                dev_type = sample_t.device.type

            if dp_size == 1:
                stacked = torch.stack([st[k].view(-1) for st in shard_states], dim=0)  # type: ignore[index]
                permuted = _all_to_all_permute_stacked(stacked, src_to_dst, dst_from_src, ep_group)
                for i in range(e_local):
                    updated_dicts[i][k] = permuted[i].view_as(shard_states[i][k])  # type: ignore[index]
            else:
                use_cuda_dp = (
                    dist.get_backend(dp_group) == "nccl" and torch.cuda.is_available()
                )
                work_device = (
                    torch.device("cuda", torch.cuda.current_device())
                    if use_cuda_dp
                    else torch.device("cpu")
                )
                full = torch.zeros((e_local, p_numel), dtype=state_dtype, device=work_device)
                for i in range(e_local):
                    st = shard_states[i]
                    rng = param_ranges[i]
                    if st is not None and rng is not None and k in st:
                        s, e = rng
                        full[i, s:e].copy_(st[k].view(-1).to(device=work_device))
                dist.all_reduce(full, op=dist.ReduceOp.SUM, group=dp_group)
                permuted = _all_to_all_permute_stacked(full, src_to_dst, dst_from_src, ep_group)
                for i in range(e_local):
                    st = shard_states[i]
                    rng = param_ranges[i]
                    if st is not None and rng is not None and k in st:
                        s, e = rng
                        target_dev = st[k].device
                        updated_dicts[i][k] = permuted[i, s:e].to(device=target_dev).view_as(st[k])

        for i, p in enumerate(param_group.params):
            if shard_states[i] is not None and updated_dicts[i]:
                dist_opt._set_main_param_and_optimizer_states(p, updated_dicts[i])
    else:
        # Case B: Single grouped parameter (e.g., GroupedMLP or single_grouped_weight=True)
        assert param_group.grouped_param is not None
        gp = param_group.grouped_param
        g_numel = int(gp.numel())
        st = shard_states[0]
        rng = param_ranges[0]
        updated: dict[str, torch.Tensor] = {}

        for k in all_keys:
            sample_t = st[k] if (st is not None and k in st) else None
            if dp_size > 1:
                meta = str(sample_t.dtype) if sample_t is not None else None
                gathered_meta = [None] * dp_size
                dist.all_gather_object(gathered_meta, meta, group=dp_group)
                dtype_str = next(m for m in gathered_meta if m is not None)
                state_dtype = getattr(torch, dtype_str.split(".")[-1])
                use_cuda_dp = dist.get_backend(dp_group) == "nccl" and torch.cuda.is_available()
                work_device = (
                    torch.device("cuda", torch.cuda.current_device())
                    if use_cuda_dp
                    else torch.device("cpu")
                )
                full_flat = torch.zeros((g_numel,), dtype=state_dtype, device=work_device)
                if st is not None and rng is not None and k in st:
                    full_flat[rng[0] : rng[1]].copy_(st[k].view(-1).to(device=work_device))
                dist.all_reduce(full_flat, op=dist.ReduceOp.SUM, group=dp_group)
                stacked = _view_grouped_as_expert_first(
                    full_flat.view(gp.shape),
                    param_group.num_local_experts,
                    param_group.grouped_shape_kind,
                )
                permuted = _all_to_all_permute_stacked(stacked, src_to_dst, dst_from_src, ep_group)
                perm_flat = _unview_expert_first_to_grouped(
                    permuted, gp.shape, param_group.grouped_shape_kind
                ).view(-1)
                if st is not None and rng is not None and k in st:
                    updated[k] = perm_flat[rng[0] : rng[1]].to(device=st[k].device).view_as(st[k])
            else:
                assert st is not None
                stacked = _view_grouped_as_expert_first(
                    st[k].view(gp.shape),
                    param_group.num_local_experts,
                    param_group.grouped_shape_kind,
                )
                permuted = _all_to_all_permute_stacked(stacked, src_to_dst, dst_from_src, ep_group)
                updated[k] = _unview_expert_first_to_grouped(
                    permuted, gp.shape, param_group.grouped_shape_kind
                ).view_as(st[k])

        if st is not None and updated:
            dist_opt._set_main_param_and_optimizer_states(gp, updated)

    if is_hdo:
        inner_opt._sync_hdo_state_to_sub_optimizers()
    return True


def _invalidate_moe_weight_caches() -> None:
    """Clear any step-level quantized MoE weight caches after permuting expert weights."""
    for mod_path, fn_name in (
        ("miles.kernels.moe.grouped_mlp_b300", "clear_b300_moe_weight_cache"),
        ("miles.kernels.moe.deepgemm_grouped_mlp_sm90", "clear_sm90_moe_weight_cache"),
    ):
        try:
            mod = __import__(mod_path, fromlist=[fn_name])
            fn = getattr(mod, fn_name, None)
            if fn is not None:
                fn()
        except Exception:
            pass


@torch.no_grad()
def permute_moe_weights_and_optimizer(
    moe_layer: nn.Module,
    old_logical_to_physical: torch.Tensor,
    new_logical_to_physical: torch.Tensor,
    *,
    ep_group: Optional[dist.ProcessGroup] = None,
    optimizer: Any = None,
    expt_dp_group: Optional[dist.ProcessGroup] = None,
    permute_grads: bool = False,
) -> bool:
    """Collectively permute one MoE layer's expert weights, optional grads, and optimizer states.

    Executes the physical delta `src_to_dst = new_l2p[old_p2l]` across `ep_group` using one
    temporary buffer per parameter family (zero extra persistent HBM).

    Args:
        moe_layer: MoE layer module (or `experts` submodule).
        old_logical_to_physical: Current 1D `[E]` bijection before swap.
        new_logical_to_physical: Target 1D `[E]` bijection after swap.
        ep_group: Expert-parallel process group (None for single-rank EP=1).
        optimizer: Optional optimizer (PyTorch `Adam`/`AdamW`, Megatron `Float16Optimizer`,
            `DistributedOptimizer`, `ChainedOptimizer`, or `HybridDeviceOptimizer`).
        expt_dp_group: Optional expert data-parallel group (for `DistributedOptimizer` when `expt_dp > 1`).
        permute_grads: If True, also permute `.main_grad` and `.grad` buffers (typically False at
            step boundary after `optimizer.step()` + `zero_grad()`, True if permuting mid-step).

    Returns:
        True if any communication/permutation was performed, False if `old == new` (no-op).
    """
    src_to_dst, dst_from_src = compose_physical_delta(old_logical_to_physical, new_logical_to_physical)
    if is_identity_permutation(src_to_dst):
        return False

    src_list = src_to_dst.tolist()
    dst_list = dst_from_src.tolist()
    param_groups = extract_moe_layer_expert_param_groups(moe_layer)
    sub_optimizers = _unwrap_optimizers(optimizer)
    migrated_any_dist_opt_state = False

    for pg in param_groups:
        # 1. Permute model weights (and optional grads)
        if pg.params is not None:
            stacked_w = torch.stack([p.data for p in pg.params], dim=0)
            perm_w = _all_to_all_permute_stacked(stacked_w, src_list, dst_list, ep_group)
            for i, p in enumerate(pg.params):
                p.data.copy_(perm_w[i])
            del stacked_w, perm_w

            if permute_grads:
                def _ep_any_flag(local_flag: bool, ref_dev: torch.device) -> bool:
                    if ep_group is None or not (dist.is_available() and dist.is_initialized()):
                        return local_flag
                    if dist.get_world_size(group=ep_group) <= 1:
                        return local_flag
                    f_dev = (
                        ref_dev
                        if (dist.get_backend(ep_group) == "nccl" and ref_dev.type == "cuda")
                        else torch.device("cpu")
                    )
                    t = torch.tensor([1 if local_flag else 0], dtype=torch.int32, device=f_dev)
                    dist.all_reduce(t, op=dist.ReduceOp.MAX, group=ep_group)
                    return int(t.item()) > 0

                if _ep_any_flag(any(getattr(p, "main_grad", None) is not None for p in pg.params), pg.params[0].device):
                    ref_mg = next((p.main_grad for p in pg.params if getattr(p, "main_grad", None) is not None), None)
                    mg_dtype = ref_mg.dtype if ref_mg is not None else pg.params[0].dtype
                    stacked_mg = torch.stack(
                        [
                            p.main_grad
                            if getattr(p, "main_grad", None) is not None
                            else torch.zeros(p.shape, dtype=mg_dtype, device=p.device)
                            for p in pg.params
                        ],
                        dim=0,
                    )
                    perm_mg = _all_to_all_permute_stacked(stacked_mg, src_list, dst_list, ep_group)
                    for i, p in enumerate(pg.params):
                        if getattr(p, "main_grad", None) is not None:
                            p.main_grad.copy_(perm_mg[i])
                        else:
                            p.main_grad = perm_mg[i].clone()
                    del stacked_mg, perm_mg
                if _ep_any_flag(any(p.grad is not None for p in pg.params), pg.params[0].device):
                    stacked_g = torch.stack(
                        [p.grad if p.grad is not None else torch.zeros_like(p.data) for p in pg.params],
                        dim=0,
                    )
                    perm_g = _all_to_all_permute_stacked(stacked_g, src_list, dst_list, ep_group)
                    for i, p in enumerate(pg.params):
                        if p.grad is not None:
                            p.grad.copy_(perm_g[i])
                        else:
                            p.grad = perm_g[i].clone()
                    del stacked_g, perm_g
        else:
            assert pg.grouped_param is not None
            gp = pg.grouped_param
            stacked_w = _view_grouped_as_expert_first(gp.data, pg.num_local_experts, pg.grouped_shape_kind)
            perm_w = _all_to_all_permute_stacked(stacked_w, src_list, dst_list, ep_group)
            gp.data.copy_(_unview_expert_first_to_grouped(perm_w, gp.shape, pg.grouped_shape_kind))
            del stacked_w, perm_w

            if permute_grads:
                mg = getattr(gp, "main_grad", None)
                if mg is not None:
                    stacked_mg = _view_grouped_as_expert_first(mg, pg.num_local_experts, pg.grouped_shape_kind)
                    perm_mg = _all_to_all_permute_stacked(stacked_mg, src_list, dst_list, ep_group)
                    mg.copy_(_unview_expert_first_to_grouped(perm_mg, gp.shape, pg.grouped_shape_kind))
                    del stacked_mg, perm_mg
                if gp.grad is not None:
                    stacked_g = _view_grouped_as_expert_first(gp.grad, pg.num_local_experts, pg.grouped_shape_kind)
                    perm_g = _all_to_all_permute_stacked(stacked_g, src_list, dst_list, ep_group)
                    gp.grad.copy_(_unview_expert_first_to_grouped(perm_g, gp.shape, pg.grouped_shape_kind))
                    del stacked_g, perm_g

        # 2. Permute optimizer states (main_param, exp_avg, exp_avg_sq, ...)
        for sub_opt in sub_optimizers:
            if _is_megatron_distributed_optimizer(sub_opt):
                did = _permute_megatron_distrib_optimizer_states_for_group(
                    sub_opt, pg, src_list, dst_list, ep_group, expt_dp_group=expt_dp_group
                )
                migrated_any_dist_opt_state = migrated_any_dist_opt_state or did
            elif _is_megatron_float16_optimizer(sub_opt):
                _permute_megatron_float16_optimizer_states_for_group(
                    sub_opt, pg, src_list, dst_list, ep_group
                )
            elif isinstance(sub_opt, torch.optim.Optimizer):
                _permute_pytorch_optimizer_states_for_group(
                    sub_opt, pg, src_list, dst_list, ep_group
                )

    # Pre-step-0 DistributedOptimizer master sync: if no optimizer states existed yet,
    # reload FP32 master shards from the newly permuted model weights.
    if not migrated_any_dist_opt_state:
        for sub_opt in sub_optimizers:
            if _is_megatron_distributed_optimizer(sub_opt) and hasattr(sub_opt, "reload_model_params"):
                sub_opt.reload_model_params()

    _invalidate_moe_weight_caches()
    return True


# ---------------------------------------------------------------------------
# Offline permutation map persistence
# ---------------------------------------------------------------------------


def save_eplb_permutation_map(
    path: str | Path,
    logical_to_physical: torch.Tensor,
    *,
    ep_size: int,
    counts: Optional[torch.Tensor] = None,
    metadata: Optional[dict[str, Any]] = None,
) -> None:
    """Save a `[L, E]` permutation map to disk for init-time `MILES_MOE_EPLB_MAP` loading."""
    l2p = logical_to_physical.detach().to(device="cpu", dtype=torch.int64)
    if l2p.dim() != 2:
        raise ValueError(f"Expected 2D [L, E] logical_to_physical, got {tuple(l2p.shape)}")
    L, E = l2p.shape
    p2l = invert_permutation(l2p)
    for layer_idx in range(L):
        validate_bijection(l2p[layer_idx], p2l[layer_idx], num_experts=E)

    payload: dict[str, Any] = {
        "format_version": 1,
        "num_layers": L,
        "num_experts": E,
        "ep_size": int(ep_size),
        "logical_to_physical": l2p,
        "physical_to_logical": p2l,
    }
    if counts is not None:
        payload["counts"] = counts.detach().cpu()
    if metadata is not None:
        payload["metadata"] = dict(metadata)

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, out_path)


def load_eplb_permutation_map(
    path: str | Path,
    *,
    expected_num_layers: Optional[int] = None,
    expected_num_experts: Optional[int] = None,
    expected_ep_size: Optional[int] = None,
    device: Optional[torch.device | str] = None,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    """Load and validate an offline `[L, E]` permutation map (`MILES_MOE_EPLB_MAP`)."""
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(payload, torch.Tensor):
        l2p = payload.to(torch.int64)
        p2l = invert_permutation(l2p)
        meta: dict[str, Any] = {}
    elif isinstance(payload, dict) and "logical_to_physical" in payload:
        l2p = payload["logical_to_physical"].to(torch.int64)
        p2l = payload.get("physical_to_logical")
        p2l = invert_permutation(l2p) if p2l is None else p2l.to(torch.int64)
        meta = payload
    else:
        raise ValueError(f"Invalid EPLB permutation map format at {path}")

    if l2p.dim() != 2:
        raise ValueError(f"Expected 2D [L, E] permutation map, got shape {tuple(l2p.shape)}")
    L, E = l2p.shape
    if expected_num_layers is not None and L != expected_num_layers:
        raise ValueError(f"Map num_layers={L} != expected {expected_num_layers}")
    if expected_num_experts is not None and E != expected_num_experts:
        raise ValueError(f"Map num_experts={E} != expected {expected_num_experts}")
    if expected_ep_size is not None and "ep_size" in meta and int(meta["ep_size"]) != expected_ep_size:
        logger.warning(
            "[EPLB] Map was generated for ep_size=%s, current ep_size=%s; "
            "bijection remains numerically exact, though load optimality may differ.",
            meta["ep_size"],
            expected_ep_size,
        )

    for layer_idx in range(L):
        validate_bijection(l2p[layer_idx], p2l[layer_idx], num_experts=E)

    if device is not None:
        l2p = l2p.to(device=device)
        p2l = p2l.to(device=device)
    return l2p, p2l, meta


# ---------------------------------------------------------------------------
# High-level EPLBManager (env-gated lifecycle & Megatron integration)
# ---------------------------------------------------------------------------


@dataclass
class EPLBConfig:
    enabled: bool = False
    num_layers: int = 40
    num_experts: int = 384
    ep_size: int = 1
    map_path: Optional[str] = None
    save_map_path: Optional[str] = None
    dump_counts_path: Optional[str] = None
    rebalance_interval: int = 0
    warmup_steps: int = 1
    min_imbalance: float = 1.05
    min_gain: float = 0.03
    two_opt: bool = True
    ema_decay: float = 0.0
    preserve_rank_locality: bool = True

    @classmethod
    def from_env(
        cls,
        num_layers: int,
        num_experts: int,
        ep_size: int,
    ) -> "EPLBConfig":
        enabled = os.environ.get("MILES_MOE_EPLB", "0").strip() == "1"
        map_path = os.environ.get("MILES_MOE_EPLB_MAP", "").strip() or None
        save_map_path = os.environ.get("MILES_MOE_EPLB_SAVE_MAP", "").strip() or None
        dump_counts_path = os.environ.get("MILES_MOE_EPLB_DUMP_COUNTS", "").strip() or None
        default_interval = 0 if map_path is not None else 10
        interval = int(os.environ.get("MILES_MOE_EPLB_INTERVAL", str(default_interval)))
        return cls(
            enabled=enabled,
            num_layers=num_layers,
            num_experts=num_experts,
            ep_size=ep_size,
            map_path=map_path,
            save_map_path=save_map_path,
            dump_counts_path=dump_counts_path,
            rebalance_interval=interval,
            warmup_steps=int(os.environ.get("MILES_MOE_EPLB_WARMUP_STEPS", "1")),
            min_imbalance=float(os.environ.get("MILES_MOE_EPLB_MIN_IMBALANCE", "1.05")),
            min_gain=float(os.environ.get("MILES_MOE_EPLB_MIN_GAIN", "0.03")),
            two_opt=os.environ.get("MILES_MOE_EPLB_TWO_OPT", "1").strip() == "1",
            ema_decay=float(os.environ.get("MILES_MOE_EPLB_EMA_DECAY", "0.0")),
            preserve_rank_locality=os.environ.get("MILES_MOE_EPLB_LOCALITY", "1").strip() == "1",
        )


def _iter_moe_layers_with_indices(model_or_layers: Any) -> list[tuple[int, nn.Module]]:
    """Discover `(layer_idx_0based, moe_layer)` pairs from a Megatron model/list or dict/sequence."""
    if isinstance(model_or_layers, dict):
        return sorted((int(k), v) for k, v in model_or_layers.items())

    models = model_or_layers if isinstance(model_or_layers, (list, tuple)) else [model_or_layers]
    found: dict[int, nn.Module] = {}
    for m in models:
        # Direct MoE layer sequence
        if hasattr(m, "router") and hasattr(m, "experts") and hasattr(m, "layer_number"):
            ln = getattr(m, "layer_number")
            if ln is not None:
                found[int(ln) - 1] = m
            continue
        for sub in m.modules():
            if hasattr(sub, "router") and hasattr(sub, "experts") and hasattr(sub, "layer_number"):
                ln = getattr(sub, "layer_number")
                if ln is not None and not getattr(sub, "is_mtp_layer", False):
                    found[int(ln) - 1] = sub
    return sorted(found.items())


class EPLBManager:
    """End-to-end manager for Permutation-Only EPLB across all MoE layers.

    Responsibilities:
    - Holds `[L, E]` `logical_to_physical` & `physical_to_logical` tables (with cached device copies
      and fast per-layer `is_identity` flags).
    - Tracks logical routing counts via `ExpertLoadTracker`.
    - Permutes router outputs in `permute_routing(layer_idx, probs, routing_map)`.
    - Applies init-time offline map (`apply_initial_map`) or step-boundary dynamic rebalancing
      (`maybe_rebalance`).
    - Provides `restore_logical_order` / `logical_order_context` for checkpoint saving & HF export.
    """

    def __init__(
        self,
        config: EPLBConfig,
        *,
        device: Optional[torch.device | str] = None,
    ) -> None:
        self.config = config
        self.num_layers = config.num_layers
        self.num_experts = config.num_experts
        self.ep_size = config.ep_size

        eye = torch.arange(self.num_experts, dtype=torch.int64)
        self._l2p_cpu = eye.unsqueeze(0).repeat(self.num_layers, 1)
        self._p2l_cpu = eye.unsqueeze(0).repeat(self.num_layers, 1)
        self._is_identity: list[bool] = [True] * self.num_layers
        self._device_cache: dict[torch.device, tuple[torch.Tensor, torch.Tensor]] = {}

        self.tracker = ExpertLoadTracker(
            num_layers=self.num_layers,
            num_experts=self.num_experts,
            device=device,
            ema_decay=config.ema_decay,
        )
        self.step_count: int = 0
        self.rebalance_count: int = 0
        self._initial_map_applied: bool = False

    @classmethod
    def from_env(
        cls,
        num_layers: int,
        num_experts: int,
        ep_size: int,
        *,
        device: Optional[torch.device | str] = None,
    ) -> Optional["EPLBManager"]:
        cfg = EPLBConfig.from_env(num_layers=num_layers, num_experts=num_experts, ep_size=ep_size)
        if not cfg.enabled:
            return None
        return cls(cfg, device=device)

    @property
    def logical_to_physical(self) -> torch.Tensor:
        return self._l2p_cpu

    @property
    def physical_to_logical(self) -> torch.Tensor:
        return self._p2l_cpu

    def _get_layer_tables(self, layer_idx: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        cached = self._device_cache.get(device)
        if cached is None:
            cached = (self._l2p_cpu.to(device=device), self._p2l_cpu.to(device=device))
            self._device_cache[device] = cached
        return cached[0][layer_idx], cached[1][layer_idx]

    def _set_layer_permutation(
        self,
        layer_idx: int,
        l2p: torch.Tensor,
        p2l: Optional[torch.Tensor] = None,
    ) -> None:
        l2p_cpu = l2p.detach().to(device="cpu", dtype=torch.int64)
        p2l_cpu = invert_permutation(l2p_cpu) if p2l is None else p2l.detach().to(device="cpu", dtype=torch.int64)
        validate_bijection(l2p_cpu, p2l_cpu, num_experts=self.num_experts)
        self._l2p_cpu[layer_idx].copy_(l2p_cpu)
        self._p2l_cpu[layer_idx].copy_(p2l_cpu)
        self._is_identity[layer_idx] = is_identity_permutation(l2p_cpu)
        for dev, (l2p_d, p2l_d) in self._device_cache.items():
            l2p_d[layer_idx].copy_(l2p_cpu.to(device=dev))
            p2l_d[layer_idx].copy_(p2l_cpu.to(device=dev))

    def record_routing(
        self,
        layer_idx: int,
        routing_map_or_indices: torch.Tensor,
        *,
        padding_mask: Optional[torch.Tensor] = None,
        is_dense_indices: Optional[bool] = None,
        require_grad_enabled: bool = True,
    ) -> None:
        """Record logical routing counts (only when dynamic rebalancing or count dumping is active)."""
        if self.config.rebalance_interval <= 0 and not self.config.dump_counts_path and not self.config.save_map_path:
            return
        self.tracker.record(
            layer_idx,
            routing_map_or_indices,
            padding_mask=padding_mask,
            is_dense_indices=is_dense_indices,
            require_grad_enabled=require_grad_enabled,
        )

    def permute_routing(
        self,
        layer_idx: int,
        probs: torch.Tensor,
        routing_map_or_indices: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply layer `layer_idx`'s permutation to router outputs (zero-cost if identity)."""
        if self._is_identity[layer_idx]:
            return probs, routing_map_or_indices
        l2p, p2l = self._get_layer_tables(layer_idx, probs.device)
        return apply_router_permutation(probs, routing_map_or_indices, l2p, p2l)

    def apply_permutation_table(
        self,
        model_or_layers: Any,
        new_logical_to_physical: torch.Tensor,
        *,
        optimizer: Any = None,
        ep_group: Optional[dist.ProcessGroup] = None,
        expt_dp_group: Optional[dist.ProcessGroup] = None,
        permute_grads: bool = False,
    ) -> int:
        """Migrate all MoE layers in `model_or_layers` from current placement to `new_logical_to_physical`."""
        new_l2p_cpu = new_logical_to_physical.detach().to(device="cpu", dtype=torch.int64)
        if new_l2p_cpu.shape != (self.num_layers, self.num_experts):
            raise ValueError(
                f"Expected new_logical_to_physical shape {(self.num_layers, self.num_experts)}, "
                f"got {tuple(new_l2p_cpu.shape)}"
            )
        migrated_layers = 0
        for layer_idx, moe_layer in _iter_moe_layers_with_indices(model_or_layers):
            layer_ep = ep_group if ep_group is not None else getattr(moe_layer, "ep_group", None)
            old_l2p = self._l2p_cpu[layer_idx]
            target_l2p = new_l2p_cpu[layer_idx]
            changed = permute_moe_weights_and_optimizer(
                moe_layer,
                old_l2p,
                target_l2p,
                ep_group=layer_ep,
                optimizer=optimizer,
                expt_dp_group=expt_dp_group,
                permute_grads=permute_grads,
            )
            self._set_layer_permutation(layer_idx, target_l2p)
            if changed:
                migrated_layers += 1
        return migrated_layers

    def apply_initial_map(
        self,
        model_or_layers: Any,
        *,
        map_path: Optional[str | Path] = None,
        optimizer: Any = None,
        ep_group: Optional[dist.ProcessGroup] = None,
        expt_dp_group: Optional[dist.ProcessGroup] = None,
    ) -> int:
        """Load offline map (`MILES_MOE_EPLB_MAP`) and permute expert weights once at init time."""
        path = map_path if map_path is not None else self.config.map_path
        if path is None or self._initial_map_applied:
            return 0
        t0 = time.perf_counter()
        l2p, _, _ = load_eplb_permutation_map(
            path,
            expected_num_layers=self.num_layers,
            expected_num_experts=self.num_experts,
            expected_ep_size=self.ep_size,
        )
        migrated = self.apply_permutation_table(
            model_or_layers,
            l2p,
            optimizer=optimizer,
            ep_group=ep_group,
            expt_dp_group=expt_dp_group,
        )
        self._initial_map_applied = True
        if not dist.is_initialized() or dist.get_rank() == 0:
            logger.info(
                "[EPLB] Applied offline map %s across %d/%d MoE layers in %.1f ms (zero runtime swap cost).",
                path,
                migrated,
                self.num_layers,
                (time.perf_counter() - t0) * 1000.0,
            )
        return migrated

    def restore_logical_order(
        self,
        model_or_layers: Any,
        *,
        optimizer: Any = None,
        ep_group: Optional[dist.ProcessGroup] = None,
        expt_dp_group: Optional[dist.ProcessGroup] = None,
        permute_grads: bool = False,
    ) -> tuple[torch.Tensor, int]:
        """Unpermute all layers back to canonical logical order (e.g. before checkpoint save/export).

        Returns `(saved_logical_to_physical, num_migrated_layers)` so the caller can re-apply
        the exact balanced permutation after checkpoint saving finishes.
        """
        saved_l2p = self._l2p_cpu.clone()
        eye = torch.arange(self.num_experts, dtype=torch.int64).unsqueeze(0).repeat(self.num_layers, 1)
        migrated = self.apply_permutation_table(
            model_or_layers,
            eye,
            optimizer=optimizer,
            ep_group=ep_group,
            expt_dp_group=expt_dp_group,
            permute_grads=permute_grads,
        )
        return saved_l2p, migrated

    @contextmanager
    def logical_order_context(
        self,
        model_or_layers: Any,
        *,
        optimizer: Any = None,
        ep_group: Optional[dist.ProcessGroup] = None,
        expt_dp_group: Optional[dist.ProcessGroup] = None,
    ):
        """Context manager that temporarily restores logical order (e.g., around `save_checkpoint`)."""
        saved_l2p, migrated = self.restore_logical_order(
            model_or_layers, optimizer=optimizer, ep_group=ep_group, expt_dp_group=expt_dp_group
        )
        try:
            yield
        finally:
            if migrated > 0:
                self.apply_permutation_table(
                    model_or_layers,
                    saved_l2p,
                    optimizer=optimizer,
                    ep_group=ep_group,
                    expt_dp_group=expt_dp_group,
                )

    def maybe_rebalance(
        self,
        model_or_layers: Any,
        *,
        optimizer: Any = None,
        ep_group: Optional[dist.ProcessGroup] = None,
        reduce_group: Optional[dist.ProcessGroup] = None,
        expt_dp_group: Optional[dist.ProcessGroup] = None,
        step: Optional[int] = None,
        force: bool = False,
    ) -> dict[str, Any]:
        """Step-boundary hook: sync counts, compute LPT+2-opt permutations, and delta-migrate experts."""
        self.step_count = (self.step_count + 1) if step is None else int(step)
        should_run = force or (
            self.config.rebalance_interval > 0
            and self.step_count >= self.config.warmup_steps
            and (self.step_count - self.config.warmup_steps) % self.config.rebalance_interval == 0
        )
        if not should_run:
            return {"rebalanced": False, "step": self.step_count}

        t0 = time.perf_counter()
        counts = self.tracker.sync_and_get_counts(reduce_group=reduce_group, reset_local=True).cpu()
        t_sync = time.perf_counter()

        is_rank0 = not (dist.is_available() and dist.is_initialized()) or dist.get_rank() == 0
        if self.config.dump_counts_path and is_rank0:
            self.tracker.save_counts(self.config.dump_counts_path, counts=counts)

        moe_layers = _iter_moe_layers_with_indices(model_or_layers)
        before_ratios: list[float] = []
        after_ratios: list[float] = []
        migrated_layers = 0
        target_l2p_all = self._l2p_cpu.clone()

        for layer_idx, moe_layer in moe_layers:
            c_layer = counts[layer_idx]
            if float(c_layer.sum().item()) <= 0.0:
                continue
            old_l2p = self._l2p_cpu[layer_idx]
            old_stats = compute_ep_imbalance_stats(c_layer, self.ep_size, old_l2p)
            before_ratios.append(old_stats["max_over_mean"])

            if not force and old_stats["max_over_mean"] < self.config.min_imbalance:
                after_ratios.append(old_stats["max_over_mean"])
                continue

            new_l2p, _ = compute_lpt_ep_permutation(
                c_layer,
                self.ep_size,
                two_opt=self.config.two_opt,
                prev_logical_to_physical=old_l2p,
                preserve_rank_locality=self.config.preserve_rank_locality,
            )
            new_stats = compute_ep_imbalance_stats(c_layer, self.ep_size, new_l2p)
            gain = old_stats["max_over_mean"] - new_stats["max_over_mean"]
            if not force and gain < self.config.min_gain:
                after_ratios.append(old_stats["max_over_mean"])
                continue

            layer_ep = ep_group if ep_group is not None else getattr(moe_layer, "ep_group", None)
            changed = permute_moe_weights_and_optimizer(
                moe_layer,
                old_l2p,
                new_l2p,
                ep_group=layer_ep,
                optimizer=optimizer,
                expt_dp_group=expt_dp_group,
            )
            self._set_layer_permutation(layer_idx, new_l2p)
            target_l2p_all[layer_idx].copy_(new_l2p)
            after_ratios.append(new_stats["max_over_mean"])
            if changed:
                migrated_layers += 1

        if self.config.save_map_path and is_rank0:
            # When PP > 1 and counts were reduced across WORLD, also compute optimal maps
            # for non-local pipeline stages so the saved map covers all L layers.
            local_layer_set = {idx for idx, _ in moe_layers}
            for layer_idx in range(self.num_layers):
                if layer_idx not in local_layer_set and float(counts[layer_idx].sum().item()) > 0.0:
                    other_l2p, _ = compute_lpt_ep_permutation(
                        counts[layer_idx],
                        self.ep_size,
                        two_opt=self.config.two_opt,
                        prev_logical_to_physical=target_l2p_all[layer_idx],
                        preserve_rank_locality=self.config.preserve_rank_locality,
                    )
                    target_l2p_all[layer_idx].copy_(other_l2p)
            save_eplb_permutation_map(
                self.config.save_map_path,
                target_l2p_all,
                ep_size=self.ep_size,
                counts=counts,
                metadata={
                    "step": self.step_count,
                    "mean_max_over_mean_before": sum(before_ratios) / max(1, len(before_ratios)),
                    "mean_max_over_mean_after": sum(after_ratios) / max(1, len(after_ratios)),
                },
            )

        t_end = time.perf_counter()
        if migrated_layers > 0:
            self.rebalance_count += 1

        summary = {
            "rebalanced": migrated_layers > 0,
            "step": self.step_count,
            "migrated_layers": migrated_layers,
            "total_layers": len(moe_layers),
            "mean_imbalance_before": sum(before_ratios) / max(1, len(before_ratios)),
            "mean_imbalance_after": sum(after_ratios) / max(1, len(after_ratios)),
            "max_imbalance_before": max(before_ratios) if before_ratios else 1.0,
            "max_imbalance_after": max(after_ratios) if after_ratios else 1.0,
            "sync_ms": (t_sync - t0) * 1000.0,
            "total_ms": (t_end - t0) * 1000.0,
        }
        if is_rank0:
            logger.info(
                "[EPLB step=%d] migrated=%d/%d layers | max/mean: %.3fx -> %.3fx (worst %.3fx -> %.3fx) "
                "| sync=%.2fms total=%.1fms",
                self.step_count,
                migrated_layers,
                len(moe_layers),
                summary["mean_imbalance_before"],
                summary["mean_imbalance_after"],
                summary["max_imbalance_before"],
                summary["max_imbalance_after"],
                summary["sync_ms"],
                summary["total_ms"],
            )
        return summary


# ---------------------------------------------------------------------------
# Runtime monkeypatch installer (zero edits to Megatron-LM required)
# ---------------------------------------------------------------------------

_GLOBAL_EPLB_MANAGER: Optional[EPLBManager] = None


def get_global_eplb_manager() -> Optional[EPLBManager]:
    return _GLOBAL_EPLB_MANAGER


def maybe_install_moe_eplb(
    config: Any,
    *,
    ep_size: Optional[int] = None,
) -> Optional[EPLBManager]:
    """Install env-gated `MILES_MOE_EPLB=1` router hook on Megatron `MoELayer.route`.

    Follows the same zero-Megatron-diff runtime-hook convention as `moe_router_fast.py`:
    - Records logical routing counts (skipped under `no_grad` to avoid recompute double-counting).
    - Permutes `(probs, routing_map)` via `apply_router_permutation` before `MoELayer.preprocess`.
    - Leaves `TopKRouter`, `DeepSeekV41VisionRouter`, aux losses, `expert_bias`, and R3 replay
      100% untouched in logical expert space.
    """
    global _GLOBAL_EPLB_MANAGER
    if os.environ.get("MILES_MOE_EPLB", "0").strip() != "1":
        return None

    num_layers = int(getattr(config, "num_layers", 40))
    num_experts = int(getattr(config, "num_moe_experts", 384))
    resolved_ep = int(ep_size if ep_size is not None else getattr(config, "expert_model_parallel_size", 1))
    if _GLOBAL_EPLB_MANAGER is None:
        _GLOBAL_EPLB_MANAGER = EPLBManager.from_env(
            num_layers=num_layers,
            num_experts=num_experts,
            ep_size=resolved_ep,
        )
    manager = _GLOBAL_EPLB_MANAGER
    if manager is None:
        return None

    from megatron.core.transformer.moe.moe_layer import MoELayer

    if not getattr(MoELayer.route, "_miles_eplb_wrapped", False):
        orig_route = MoELayer.route

        def _eplb_route(
            self,
            hidden_states: torch.Tensor,
            padding_mask: Optional[torch.Tensor] = None,
            input_ids: Optional[torch.Tensor] = None,
            packed_seq_params: Any = None,
        ):
            probs, routing_map = orig_route(self, hidden_states, padding_mask, input_ids, packed_seq_params)
            if not getattr(self, "is_mtp_layer", False) and self.layer_number is not None:
                layer_idx = int(self.layer_number) - 1
                if 0 <= layer_idx < manager.num_layers:
                    if self.training:
                        manager.record_routing(
                            layer_idx,
                            routing_map,
                            padding_mask=padding_mask,
                            require_grad_enabled=True,
                        )
                    probs, routing_map = manager.permute_routing(layer_idx, probs, routing_map)
            return probs, routing_map

        _eplb_route._miles_eplb_wrapped = True
        MoELayer.route = _eplb_route

    return manager
