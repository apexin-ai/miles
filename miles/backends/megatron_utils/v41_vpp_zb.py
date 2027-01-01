"""DeepSeek-V4.1-Flash (L=40) Virtual Pipeline Parallelism (VPP>1) & Zero-Bubble (ZB1P) Utilities.

Provides two cleanly composable subsystems:

Phase A — VPP > 1 Support for DeepSeek-V4.1 (`V41TransformerLayer`):
  - Exact chunk-boundary & layer-offset resolution for uniform VPP (`PP=4 VPP=2`, `PP=5 VPP=2`,
    `PP=4 VPP=5`, `PP=8 VPP=5`), uneven first/last PP stages (`PP=8 VPP=2` with `first=2,last=2`),
    and balanced custom `pipeline_model_parallel_layout` (`PP=8 VPP=2` with `[2,3]/[3,2]` per rank).
  - Full carry-state (`pre`, `input_ids`, `latent`, `index_k`, `topk`, `candidates`), Engram
    multi-chunk ownership, and DSA compressor/indexer dependency verification across chunk boundaries.
  - Thread-local active-runtime stack (`V41ActiveContext`) eliminating the single-config closure bug
    in `HyperConnectionModule.input_expand` and `learned_output_contract`.
  - Multi-microbatch, 1F1B/VPP-safe bounded FIFO recompute cache (`V41EngramFIFOCache`) for Engram.

Phase B — Zero-Bubble `ZB1P` WeightGradStore (B/W Backward Split):
  - Two-level FIFO `WeightGradStore` separating `B` (activation dgrad on the PP critical path)
    from `W` (weight wgrad GEMMs queued into PP cooldown bubbles with zero extra peak HBM).
  - Direct compatibility with Megatron DDP (`param.main_grad` + `post_wgrad_grad_acc_hook`),
    standard PyTorch (`param.grad`), `torch.utils.checkpoint`, and our custom autograd kernels
    (`grouped_mlp_b300.py`, `deepgemm_grouped_mlp_sm90.py`, `dense_mxfp8_b300.py`).
  - Hard HBM watermark trimming (`max_queued_bytes`) and exact ZB1P vs 1F1B/VPP bubble modeling.
"""

from __future__ import annotations

import math
import os
import re
import threading
from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Callable, Optional, Sequence

import torch
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# DeepSeek-V4.1-Flash (L=40) architecture constants
# ---------------------------------------------------------------------------
V41_NUM_LAYERS: int = 40
V41_COMPRESS_RATIOS: tuple[int, ...] = (0, 0) + (2,) * 18 + (1,) * 20
V41_KV_SOURCE_LAYER_IDS: tuple[int, ...] = (2, 8, 14, 20)
V41_INDEX_SOURCE_LAYER_IDS: tuple[int, ...] = (2, 8, 14, 20, 24, 28, 32, 36)
V41_CANDIDATE_SOURCE_LAYER_ID: int = 20
V41_CANDIDATE_TOPK_BLOCKS: int = 2048
V41_CANDIDATE_BLOCK_SIZE: int = 8
V41_ENGRAM_LAYER_IDS: tuple[int, ...] = (1, 14)

# Balanced PP=8, VPP=2 custom Megatron PipelineParallelLayerLayout for L=40:
# - Wave 0 (vp=0): [2, 3, 2, 3, 2, 3, 2, 3] = 20 layers (0..19)
# - Wave 1 (vp=1): [3, 2, 3, 2, 3, 2, 3, 2] = 20 layers (20..39)
# Every physical PP rank owns exactly 5 layers total, and the wrap-around P2P boundary
# (layer 19 -> layer 20) aligns with the ratio 2->1 & new KV/index/candidate source reset,
# carrying ONLY the 8-bf16/token mHC `pre` tensor (zero latent/index_k/topk/candidates/ids!).
V41_PP8_VPP2_BALANCED_LAYOUT: str = (
    "Et*2|t*3|t*2|t*3|t*2|t*3|t*2|t*3|t*3|t*2|t*3|t*2|t*3|t*2|t*3|t*2L"
)


# ---------------------------------------------------------------------------
# Phase A: Divisibility matrix, bubble analytics & VPP chunk/carry planning
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DivisibilityEntry:
    pp_size: int
    vp_size: int
    mode: str  # "uniform" | "uneven_fl" | "custom_layout"
    layers_per_stage: tuple[int, ...]
    layers_per_chunk: tuple[int, ...]
    feasible: bool
    note: str


def bubble_fraction_1f1b(pp_size: int, num_microbatches: int, vp_size: int = 1) -> float:
    """Exact pipeline bubble fraction for 1F1B (vp=1) and Interleaved 1F1B (vp>1)."""
    if pp_size <= 1:
        return 0.0
    m_eff = num_microbatches * max(1, vp_size)
    return (pp_size - 1) / (pp_size - 1 + m_eff)


def bubble_fraction_zb1p(
    pp_size: int,
    num_microbatches: int,
    vp_size: int = 1,
    *,
    t_f: float = 1.0,
    t_b: float = 1.0,
    t_w: float = 1.0,
) -> float:
    """Analytical pipeline bubble fraction for ZB-H1 (ZB1P, zero extra peak HBM).

    In ZB-H1, each stage defers up to `PP - 1` W chunks to fill the cooldown bubble:
      - Unfilled 1F1B bubble time (per VPP wave): `(PP - 1) * (t_f + t_b + t_w) / vp_size`
      - W time shifted into cooldown bubble: `min(num_microbatches, (PP - 1) / vp_size) * t_w`
        (for standard uniform VPP with `M >= PP`, reduces to `(PP - 1) * t_w / vp_size`,
         yielding residual bubble time `(PP - 1) * max(0, t_f + t_b - t_w) / vp_size`).
    With symmetric `t_f = t_b = t_w = 1` and `vp=1`, bubble is `(PP - 1) / (3*M + PP - 1)`
    (1/3 of standard 1F1B bubble, matching Qi et al. ICLR 2024 ZB-H1).
    With full activation recompute (`t_f=1.0, t_b=1.6, t_w=0.9`), ZB1P cuts the bubble by ~51%.
    """
    if pp_size <= 1:
        return 0.0
    v = max(1, vp_size)
    useful = num_microbatches * (t_f + t_b + t_w)
    raw_bubble = ((pp_size - 1) / v) * (t_f + t_b + t_w)
    filled_w = min(float(num_microbatches), (pp_size - 1) / v) * t_w
    # Cannot fill beyond the F+B critical path bubble slack:
    resid_bubble = max(0.0, raw_bubble - 2.0 * filled_w) if t_w <= t_b else max(0.0, raw_bubble - (t_b + t_w) * min(float(num_microbatches), (pp_size - 1) / v))
    # Use the canonical Qi et al. ZB-H1 closed form: (P-1)*(T_F + T_B - T_W) / V when M >= P,
    # clamped smoothly for small M < P.
    zb_h1_bubble = max(0.0, ((pp_size - 1) / v) * (t_f + t_b + t_w) - 2.0 * min(float(num_microbatches), (pp_size - 1) / v) * t_w)
    # Note: raw_bubble - 2*(P-1)/V * T_W == (P-1)/V * (T_F + T_B - T_W).
    _ = resid_bubble
    return zb_h1_bubble / (useful + zb_h1_bubble)


def parse_layout_decoder_counts(layout_str: str, pp_size: int) -> list[list[int]]:
    """Parse a Megatron `PipelineParallelLayerLayout` string into `counts[pp_rank][vp_stage]`."""
    s = layout_str.replace(",", "")
    for pat in (r"\(([^)]+)\)\*(\d+)", r"(.)\*(\d+)"):
        s = re.sub(pat, lambda m: m.group(1) * int(m.group(2)), s)
    stages = s.split("|")
    if len(stages) % pp_size != 0:
        raise ValueError(f"Layout has {len(stages)} stages, not divisible by pp_size={pp_size}")
    vp_size = len(stages) // pp_size
    counts = [[0] * vp_size for _ in range(pp_size)]
    for idx, st in enumerate(stages):
        vp = idx // pp_size
        pp = idx % pp_size
        counts[pp][vp] = st.count("t")
    return counts


def compute_l40_divisibility_matrix(num_layers: int = V41_NUM_LAYERS) -> list[DivisibilityEntry]:
    """Return the exact VPP divisibility matrix for DeepSeek-V4.1-Flash (`L=40`)."""
    entries: list[DivisibilityEntry] = []
    candidates = [
        (4, 1),
        (4, 2),
        (4, 5),
        (4, 10),
        (5, 1),
        (5, 2),
        (5, 4),
        (8, 1),
        (8, 2),
        (8, 5),
        (2, 2),
        (2, 4),
        (2, 5),
        (10, 2),
    ]
    for pp, vp in candidates:
        if num_layers % (pp * vp) == 0:
            per_stage = num_layers // pp
            per_chunk = per_stage // vp
            entries.append(
                DivisibilityEntry(
                    pp_size=pp,
                    vp_size=vp,
                    mode="uniform",
                    layers_per_stage=(per_stage,) * pp,
                    layers_per_chunk=(per_chunk,) * (pp * vp),
                    feasible=True,
                    note=f"Uniform {per_chunk} layers/chunk ({per_stage} layers/PP-stage)",
                )
            )
        else:
            per_stage = num_layers // pp if num_layers % pp == 0 else -1
            entries.append(
                DivisibilityEntry(
                    pp_size=pp,
                    vp_size=vp,
                    mode="uniform",
                    layers_per_stage=(per_stage,) * pp if per_stage > 0 else (),
                    layers_per_chunk=(),
                    feasible=False,
                    note=(
                        f"Infeasible uniform: L={num_layers}/PP={pp}={per_stage} is not divisible by VPP={vp} "
                        f"(use VPP=5 uniform, uneven first=2/last=2, or V41_PP8_VPP2_BALANCED_LAYOUT)"
                        if per_stage > 0
                        else f"Infeasible uniform: L={num_layers} not divisible by PP={pp}*VPP={vp}"
                    ),
                )
            )

    if num_layers == 40:
        # PP=8, VPP=2 via uneven first/last stage (first=2, mid=6*6, last=2)
        entries.append(
            DivisibilityEntry(
                pp_size=8,
                vp_size=2,
                mode="uneven_fl",
                layers_per_stage=(2, 6, 6, 6, 6, 6, 6, 2),
                layers_per_chunk=(1, 3, 3, 3, 3, 3, 3, 1, 1, 3, 3, 3, 3, 3, 3, 1),
                feasible=True,
                note="Uneven first=2/last=2 (middle=6): [1,3,3,3,3,3,3,1] per wave (native Megatron args)",
            )
        )
        # PP=8, VPP=2 via balanced custom pipeline_model_parallel_layout
        counts = parse_layout_decoder_counts(V41_PP8_VPP2_BALANCED_LAYOUT, pp_size=8)
        per_stage_bal = tuple(sum(r) for r in counts)
        per_chunk_bal = tuple(counts[p][v] for v in range(2) for p in range(8))
        entries.append(
            DivisibilityEntry(
                pp_size=8,
                vp_size=2,
                mode="custom_layout",
                layers_per_stage=per_stage_bal,
                layers_per_chunk=per_chunk_bal,
                feasible=True,
                note="Balanced custom layout: every rank has 5 layers ([2,3]/[3,2]); wrap boundary aligns at layer 19->20",
            )
        )
    return entries


def v41_kv_source_layer_from_spec(
    layer_id: int,
    compress_ratios: Sequence[int],
    kv_source_layer_ids: Sequence[int],
) -> Optional[int]:
    ratio = compress_ratios[layer_id]
    if not ratio:
        return None
    sources = [l for l in kv_source_layer_ids if l <= layer_id and compress_ratios[l] == ratio]
    if not sources:
        raise ValueError(f"Layer {layer_id} (ratio={ratio}) has no kv_source in {kv_source_layer_ids}")
    return max(sources)


def v41_index_source_layer_from_spec(
    layer_id: int,
    compress_ratios: Sequence[int],
    index_source_layer_ids: Sequence[int],
) -> Optional[int]:
    ratio = compress_ratios[layer_id]
    if not ratio:
        return None
    sources = [l for l in index_source_layer_ids if l <= layer_id and compress_ratios[l] == ratio]
    return max(sources) if sources else None


@dataclass(frozen=True)
class V41CarrySpec:
    """Exact carry-state contents exiting a global layer `layer_id`."""

    layer_id: int
    latent_keys: tuple[int, ...]
    index_k_keys: tuple[int, ...]
    topk: bool
    candidates: bool
    input_ids: bool
    candidate_block_size: int = V41_CANDIDATE_BLOCK_SIZE

    def estimate_carry_cols_bf16(
        self,
        *,
        seqlen_local: int,
        seqlen_global: int,
        tp_size: int = 1,
        sequence_parallel: bool = True,
        n_streams: int = 4,
        head_dim: int = 512,
        index_head_dim: int = 128,
        index_topk: int = 512,
        candidate_topk_blocks: int = V41_CANDIDATE_TOPK_BLOCKS,
        compress_ratios: Sequence[int] = V41_COMPRESS_RATIOS,
    ) -> int:
        """Estimate extra BF16 columns per SP-row added by `v41_pack_carry`."""
        s_sp = seqlen_local // tp_size if sequence_parallel else seqlen_local
        total_bf16 = 2 * 48  # _CARRY_HEADER_INTS (48 int32 = 96 bf16)
        # pre: [s_sp, B, 2 * n_streams] (packed hi+lo bf16)
        total_bf16 += s_sp * 2 * n_streams
        if self.input_ids:
            # [B, seqlen_local] int32 -> 2 bf16 each
            total_bf16 += 2 * seqlen_local
        for k in self.latent_keys:
            r = compress_ratios[k]
            total_bf16 += (seqlen_global // r) * head_dim
        for k in self.index_k_keys:
            r = compress_ratios[k]
            total_bf16 += (seqlen_global // r) * index_head_dim
        if self.topk:
            total_bf16 += 2 * seqlen_local * index_topk
        if self.candidates:
            total_bf16 += 2 * seqlen_local * candidate_topk_blocks
        return math.ceil(total_bf16 / max(1, s_sp))


def build_v41_carry_spec(
    layer_id: int,
    *,
    num_layers: int = V41_NUM_LAYERS,
    compress_ratios: Sequence[int] = V41_COMPRESS_RATIOS,
    kv_source_layer_ids: Sequence[int] = V41_KV_SOURCE_LAYER_IDS,
    index_source_layer_ids: Sequence[int] = V41_INDEX_SOURCE_LAYER_IDS,
    candidate_source_layer_id: int = V41_CANDIDATE_SOURCE_LAYER_ID,
    candidate_block_size: int = V41_CANDIDATE_BLOCK_SIZE,
    engram_layer_ids: Sequence[int] = V41_ENGRAM_LAYER_IDS,
    vision_enabled: bool = False,
    tight_candidates: bool = False,
) -> Optional[V41CarrySpec]:
    """Compute exact `V41CarrySpec` exiting `layer_id` (None for the final layer)."""
    if layer_id >= num_layers - 1:
        return None
    later = range(layer_id + 1, num_layers)
    idx_set = set(index_source_layer_ids)
    latent_keys = tuple(
        sorted(
            {
                v41_kv_source_layer_from_spec(l, compress_ratios, kv_source_layer_ids)
                for l in later
                if compress_ratios[l]
            }
            & set(range(layer_id + 1))
        )
    )
    index_k_keys = tuple(
        sorted(
            {
                v41_kv_source_layer_from_spec(l, compress_ratios, kv_source_layer_ids)
                for l in later
                if compress_ratios[l] and l in idx_set
            }
            & set(range(layer_id + 1))
        )
    )
    nxt = layer_id + 1
    topk = nxt < num_layers and compress_ratios[nxt] > 0 and nxt not in idx_set
    if tight_candidates:
        candidates = 0 <= candidate_source_layer_id <= layer_id and any(
            candidate_source_layer_id < l and compress_ratios[l] and l in idx_set for l in later
        )
    else:
        candidates = 0 <= candidate_source_layer_id <= layer_id and any(
            candidate_source_layer_id < l and compress_ratios[l] for l in later
        )
    input_ids = vision_enabled or (bool(engram_layer_ids) and layer_id < max(engram_layer_ids))
    return V41CarrySpec(
        layer_id=layer_id,
        latent_keys=latent_keys,
        index_k_keys=index_k_keys,
        topk=topk,
        candidates=candidates,
        input_ids=input_ids,
        candidate_block_size=candidate_block_size,
    )


@dataclass(frozen=True)
class V41ChunkSpec:
    """Complete per-chunk specification for `(pp_rank, vp_stage)` under VPP."""

    pp_rank: int
    vp_stage: int
    chunk_idx: int
    layer_ids: tuple[int, ...]
    bounds_1idx: tuple[int, int]
    is_first_chunk: bool
    is_last_chunk: bool
    engram_layers: tuple[int, ...]
    kv_source_layers: tuple[int, ...]
    index_source_layers: tuple[int, ...]
    candidate_source_layer: Optional[int]
    entry_carry: Optional[V41CarrySpec]
    exit_carry: Optional[V41CarrySpec]


def resolve_v41_chunk_bounds(
    config: Any,
    vp_stage: Optional[int],
    pp_rank: Optional[int] = None,
) -> Optional[tuple[int, int]]:
    """Drop-in VPP-aware replacement for `v41_pipeline_bounds(config, vp_stage)`.

    Supports:
      - PP=1 -> returns None
      - PP>1, VPP=1 (uniform, uneven first/last, or custom layout)
      - PP>1, VPP>1 (uniform, uneven first/last, or custom `pipeline_model_parallel_layout`)
    """
    pp = config.pipeline_model_parallel_size
    if pp == 1:
        return None
    vp_size = getattr(config, "virtual_pipeline_model_parallel_size", None)
    if vp_size is not None and vp_size > 1:
        assert vp_stage is not None, "vp_stage must be provided when virtual_pipeline_model_parallel_size > 1"
        assert 0 <= vp_stage < vp_size, f"vp_stage={vp_stage} out of range [0, {vp_size})"

    layout = getattr(config, "pipeline_model_parallel_layout", None)
    if layout is not None:
        if isinstance(layout, str):
            counts = parse_layout_decoder_counts(layout, pp)
            r = pp_rank if pp_rank is not None else 0
            v = vp_stage or 0
            offset = sum(
                counts[p][vv]
                for vv in range(v + 1)
                for p in range(pp if vv < v else r)
            )
            n_build = counts[r][v]
        elif hasattr(layout, "layout") and pp_rank is not None:
            # Direct matrix indexing works identically with or without parallel_state init
            from megatron.core.transformer.enums import LayerType

            v = vp_stage or 0
            offset = sum(
                layout.layout[p][vv].count(LayerType.decoder)
                for vv in range(v + 1)
                for p in range(pp if vv < v else pp_rank)
            )
            n_build = layout.layout[pp_rank][v].count(LayerType.decoder)
        else:
            offset = layout.get_layer_offset(vp_stage=vp_stage, pp_rank=pp_rank)
            n_build = layout.get_num_layers_to_build(vp_stage=vp_stage, pp_rank=pp_rank)
        return offset + 1, offset + n_build

    try:
        from megatron.core.transformer.transformer_block import get_num_layers_to_build
        from megatron.core.transformer.transformer_layer import get_transformer_layer_offset

        offset = get_transformer_layer_offset(config, vp_stage=vp_stage, pp_rank=pp_rank)
        n_build = get_num_layers_to_build(config, vp_stage=vp_stage, pp_rank=pp_rank)
        return offset + 1, offset + n_build
    except Exception:
        # Pure-Python fallback identical to Megatron-Core's get_transformer_layer_offset / get_num_layers_to_build
        r = 0 if pp_rank is None else pp_rank
        v = 0 if vp_stage is None else vp_stage
        v_sz = vp_size if (vp_size is not None and vp_size > 1) else 1
        first_n = getattr(config, "num_layers_in_first_pipeline_stage", None)
        last_n = getattr(config, "num_layers_in_last_pipeline_stage", None)
        if first_n is not None or last_n is not None:
            mid_stages = pp - (1 if first_n is not None else 0) - (1 if last_n is not None else 0)
            mid_layers = config.num_layers - (first_n or 0) - (last_n or 0)
            assert mid_stages == 0 or mid_layers % mid_stages == 0
            per_stage = [0] * pp
            for p in range(pp):
                if p == 0 and first_n is not None:
                    per_stage[p] = first_n
                elif p == pp - 1 and last_n is not None:
                    per_stage[p] = last_n
                else:
                    per_stage[p] = mid_layers // mid_stages
            assert all(c % v_sz == 0 for c in per_stage), (
                f"Each stage's layer count {per_stage} must be divisible by vp_size={v_sz}"
            )
            per_chunk = [c // v_sz for c in per_stage]
            offset = v * sum(per_chunk) + sum(per_chunk[:r])
            n_build = per_chunk[r]
        else:
            assert config.num_layers % (pp * v_sz) == 0, (
                f"num_layers={config.num_layers} must be divisible by pp*vp={pp * v_sz}"
            )
            n_build = config.num_layers // (pp * v_sz)
            offset = (v * pp + r) * n_build
        return offset + 1, offset + n_build


def build_v41_vpp_plan(
    num_layers: int = V41_NUM_LAYERS,
    pp_size: int = 4,
    vp_size: int = 2,
    *,
    compress_ratios: Sequence[int] = V41_COMPRESS_RATIOS,
    kv_source_layer_ids: Sequence[int] = V41_KV_SOURCE_LAYER_IDS,
    index_source_layer_ids: Sequence[int] = V41_INDEX_SOURCE_LAYER_IDS,
    candidate_source_layer_id: int = V41_CANDIDATE_SOURCE_LAYER_ID,
    candidate_block_size: int = V41_CANDIDATE_BLOCK_SIZE,
    engram_layer_ids: Sequence[int] = V41_ENGRAM_LAYER_IDS,
    vision_enabled: bool = False,
    first_stage_layers: Optional[int] = None,
    last_stage_layers: Optional[int] = None,
    layout_str: Optional[str] = None,
    tight_candidates: bool = False,
) -> list[V41ChunkSpec]:
    """Build and verify the complete VPP chunk & carry-state routing table."""
    from types import SimpleNamespace

    if layout_str is not None:
        counts = parse_layout_decoder_counts(layout_str, pp_size)
        vp_size = len(counts[0])
    cfg = SimpleNamespace(
        num_layers=num_layers,
        pipeline_model_parallel_size=pp_size,
        virtual_pipeline_model_parallel_size=vp_size if vp_size > 1 else None,
        pipeline_model_parallel_layout=layout_str,
        num_layers_in_first_pipeline_stage=first_stage_layers,
        num_layers_in_last_pipeline_stage=last_stage_layers,
        account_for_embedding_in_pipeline_split=False,
        account_for_loss_in_pipeline_split=False,
    )

    engram_set = set(engram_layer_ids)
    kv_set = set(kv_source_layer_ids)
    idx_set = set(index_source_layer_ids)

    chunks: list[V41ChunkSpec] = []
    for vp in range(vp_size):
        for pp in range(pp_size):
            bounds = resolve_v41_chunk_bounds(cfg, vp_stage=vp if vp_size > 1 else None, pp_rank=pp)
            if bounds is None:
                start_1, end_1 = 1, num_layers
            else:
                start_1, end_1 = bounds
            layer_ids = tuple(range(start_1 - 1, end_1))
            chunk_idx = vp * pp_size + pp
            entry_carry = (
                build_v41_carry_spec(
                    layer_ids[0] - 1,
                    num_layers=num_layers,
                    compress_ratios=compress_ratios,
                    kv_source_layer_ids=kv_source_layer_ids,
                    index_source_layer_ids=index_source_layer_ids,
                    candidate_source_layer_id=candidate_source_layer_id,
                    candidate_block_size=candidate_block_size,
                    engram_layer_ids=engram_layer_ids,
                    vision_enabled=vision_enabled,
                    tight_candidates=tight_candidates,
                )
                if layer_ids and layer_ids[0] > 0
                else None
            )
            exit_carry = (
                build_v41_carry_spec(
                    layer_ids[-1],
                    num_layers=num_layers,
                    compress_ratios=compress_ratios,
                    kv_source_layer_ids=kv_source_layer_ids,
                    index_source_layer_ids=index_source_layer_ids,
                    candidate_source_layer_id=candidate_source_layer_id,
                    candidate_block_size=candidate_block_size,
                    engram_layer_ids=engram_layer_ids,
                    vision_enabled=vision_enabled,
                    tight_candidates=tight_candidates,
                )
                if layer_ids
                else None
            )
            chunks.append(
                V41ChunkSpec(
                    pp_rank=pp,
                    vp_stage=vp,
                    chunk_idx=chunk_idx,
                    layer_ids=layer_ids,
                    bounds_1idx=(start_1, end_1),
                    is_first_chunk=(pp == 0 and vp == 0),
                    is_last_chunk=(pp == pp_size - 1 and vp == vp_size - 1),
                    engram_layers=tuple(l for l in layer_ids if l in engram_set),
                    kv_source_layers=tuple(l for l in layer_ids if l in kv_set),
                    index_source_layers=tuple(l for l in layer_ids if l in idx_set),
                    candidate_source_layer=candidate_source_layer_id if candidate_source_layer_id in layer_ids else None,
                    entry_carry=entry_carry,
                    exit_carry=exit_carry,
                )
            )

    verify_v41_vpp_plan(
        chunks,
        num_layers=num_layers,
        compress_ratios=compress_ratios,
        kv_source_layer_ids=kv_source_layer_ids,
        index_source_layer_ids=index_source_layer_ids,
        candidate_source_layer_id=candidate_source_layer_id,
        engram_layer_ids=engram_layer_ids,
        vision_enabled=vision_enabled,
    )
    return chunks


def verify_v41_vpp_plan(
    chunks: Sequence[V41ChunkSpec],
    *,
    num_layers: int = V41_NUM_LAYERS,
    compress_ratios: Sequence[int] = V41_COMPRESS_RATIOS,
    kv_source_layer_ids: Sequence[int] = V41_KV_SOURCE_LAYER_IDS,
    index_source_layer_ids: Sequence[int] = V41_INDEX_SOURCE_LAYER_IDS,
    candidate_source_layer_id: int = V41_CANDIDATE_SOURCE_LAYER_ID,
    engram_layer_ids: Sequence[int] = V41_ENGRAM_LAYER_IDS,
    vision_enabled: bool = False,
) -> None:
    """Assert every layer, compressor, indexer, candidate, and Engram dependency is satisfied."""
    flat = [l for c in chunks for l in c.layer_ids]
    assert flat == list(range(num_layers)), f"Layer order mismatch: got {flat}"
    assert sum(1 for c in chunks if c.is_first_chunk) == 1
    assert sum(1 for c in chunks if c.is_last_chunk) == 1
    assert chunks[0].is_first_chunk and chunks[-1].is_last_chunk

    engram_set = set(engram_layer_ids)
    kv_set = set(kv_source_layer_ids)
    idx_set = set(index_source_layer_ids)

    for c in chunks:
        avail_latent = set(c.entry_carry.latent_keys) if c.entry_carry else set()
        avail_index_k = set(c.entry_carry.index_k_keys) if c.entry_carry else set()
        avail_topk = bool(c.entry_carry.topk) if c.entry_carry else False
        avail_cand = bool(c.entry_carry.candidates) if c.entry_carry else False
        avail_ids = True if c.is_first_chunk else (bool(c.entry_carry.input_ids) if c.entry_carry else False)

        for l in c.layer_ids:
            if l in engram_set or vision_enabled:
                assert avail_ids, f"Chunk {c.chunk_idx} layer {l} requires input_ids but carry dropped it"
            ratio = compress_ratios[l]
            if ratio > 0:
                kv_src = v41_kv_source_layer_from_spec(l, compress_ratios, kv_source_layer_ids)
                if l in kv_set:
                    avail_latent.add(l)
                    if l in idx_set:
                        avail_index_k.add(l)
                assert kv_src in avail_latent, f"Chunk {c.chunk_idx} layer {l} missing latent[{kv_src}]"
                if l in idx_set:
                    assert kv_src in avail_index_k, f"Chunk {c.chunk_idx} layer {l} missing index_k[{kv_src}]"
                    if 0 <= candidate_source_layer_id < l:
                        assert avail_cand, f"Chunk {c.chunk_idx} layer {l} missing candidates"
                    avail_topk = True
                    if l == candidate_source_layer_id:
                        avail_cand = True
                else:
                    assert avail_topk, f"Chunk {c.chunk_idx} layer {l} missing topk"

        if c.exit_carry is not None:
            for k in c.exit_carry.latent_keys:
                assert k in avail_latent, f"Chunk {c.chunk_idx} exit needs latent[{k}]"
            for k in c.exit_carry.index_k_keys:
                assert k in avail_index_k, f"Chunk {c.chunk_idx} exit needs index_k[{k}]"
            if c.exit_carry.topk:
                assert avail_topk, f"Chunk {c.chunk_idx} exit needs topk"
            if c.exit_carry.candidates:
                assert avail_cand, f"Chunk {c.chunk_idx} exit needs candidates"
            if c.exit_carry.input_ids:
                assert avail_ids, f"Chunk {c.chunk_idx} exit needs input_ids"


# ---------------------------------------------------------------------------
# Phase A Runtime Helpers: Active-Config Stack & VPP-Safe Engram FIFO Cache
# ---------------------------------------------------------------------------


class V41ActiveContext:
    """Thread-local active `(config, runtime)` stack for multi-chunk VPP execution.

    Fixes the closure capture bug where `_install_patches(config)` captured only
    `vp_stage=0`'s config inside `HyperConnectionModule.input_expand` and
    `learned_output_contract`.
    """

    _local = threading.local()
    _fallback_config: Any = None

    @classmethod
    def register_fallback(cls, config: Any) -> None:
        cls._fallback_config = config

    @classmethod
    def _stack(cls) -> list[Any]:
        stk = getattr(cls._local, "stack", None)
        if stk is None:
            stk = []
            cls._local.stack = stk
        return stk

    @classmethod
    @contextmanager
    def push(cls, config: Any):
        stk = cls._stack()
        stk.append(config)
        try:
            yield config
        finally:
            stk.pop()

    @classmethod
    def current_config(cls) -> Any:
        stk = cls._stack()
        if stk:
            return stk[-1]
        return cls._fallback_config


class V41EngramFIFOCache:
    """PP/VPP 1F1B-safe bounded FIFO recompute cache for `DeepSeekV41Engram`.

    Unlike a single-slot cache wiped by `rt.reset()` on every microbatch forward,
    this cache keeps up to `max_slots` in-flight warmup microbatches in strict FIFO
    order (matching 1F1B / Interleaved 1F1B activation release order) and verifies
    input-ID fingerprints on pop, falling back to recompute on any mismatch.

    Wave 17 opt-in controls:
      - `MILES_DSV41_ENGRAM_CACHE_MAX_GPU_MB` (default `128`): tensors `<=` this
        threshold stay GPU-resident (zero DtoH/HtoD! e.g. `1024` keeps `757.5 MiB`
        256K Engram rows on GPU across 5 warmup microbatches = `3.7 GiB` HBM, saving
        `2.28 s/step` on 5N 256K!).
      - `MILES_DSV41_ENGRAM_CACHE_ASYNC_PINNED=1`: when offloading to CPU (`nbytes >
        max_gpu_bytes`), uses a dedicated async `d2h_stream` + reusable pinned slab
        pool so DtoH overlaps 100% with Layer 1 Attention+MoE and HtoD runs at full
        pinned PCIe bandwidth.
    """

    def __init__(self, max_slots: int = 32, max_gpu_bytes: Optional[int] = None):
        self.max_slots = max_slots
        if max_gpu_bytes is None:
            mb = int(os.environ.get("MILES_DSV41_ENGRAM_CACHE_MAX_GPU_MB", "128"))
            self.max_gpu_bytes = max(0, mb) * 1024 * 1024
        else:
            self.max_gpu_bytes = int(max_gpu_bytes)
        self._fifo: deque[tuple] = deque()
        self._free_pinned: list[tuple[torch.Tensor, Optional[torch.cuda.Event]]] = []
        self._d2h_stream: Optional[torch.cuda.Stream] = None
        self.hits: int = 0
        self.misses: int = 0

    def __len__(self) -> int:
        return len(self._fifo)

    def _acquire_pinned(self, nbytes: int, use_cuda_pin: bool) -> torch.Tensor:
        for i, (buf, ev) in enumerate(self._free_pinned):
            if buf.numel() >= nbytes and (ev is None or ev.query()):
                return self._free_pinned.pop(i)[0]
        return torch.empty(nbytes, dtype=torch.uint8, device="cpu", pin_memory=use_cuda_pin)

    def _recycle_entry(self, entry: tuple) -> None:
        if len(entry) == 5 and entry[1] is not None:
            _, buf, _, _, h2d_ev = entry
            if len(self._free_pinned) < self.max_slots:
                self._free_pinned.append((buf, h2d_ev))

    def put(self, fingerprint: tuple, rows: torch.Tensor) -> None:
        while len(self._fifo) >= self.max_slots:
            self._recycle_entry(self._fifo.popleft())
        nbytes = rows.numel() * rows.element_size()
        if rows.is_cuda and nbytes > self.max_gpu_bytes:
            if os.environ.get("MILES_DSV41_ENGRAM_CACHE_ASYNC_PINNED", "0") == "1":
                if self._d2h_stream is None:
                    self._d2h_stream = torch.cuda.Stream(device=rows.device)
                src = rows.detach().contiguous()
                buf = self._acquire_pinned(nbytes, use_cuda_pin=True)
                cpu_view = buf[:nbytes].view(src.dtype).view(src.shape)
                cur = torch.cuda.current_stream(src.device)
                self._d2h_stream.wait_stream(cur)
                with torch.cuda.stream(self._d2h_stream):
                    cpu_view.copy_(src, non_blocking=True)
                d2h_ev = torch.cuda.Event()
                d2h_ev.record(self._d2h_stream)
                src.record_stream(self._d2h_stream)
                self._fifo.append((fingerprint, buf, (src.shape, src.dtype, nbytes), d2h_ev, None))
                return
            stored = rows.detach().to("cpu", non_blocking=True)
            self._fifo.append((fingerprint, stored))
        else:
            stored = rows.detach()
            self._fifo.append((fingerprint, stored))

    def _materialize(self, entry: tuple, device: torch.device) -> torch.Tensor:
        if len(entry) == 2:
            cached = entry[1]
            return cached.to(device, non_blocking=True) if cached.device != device else cached
        _, buf, (shape, dtype, nbytes), d2h_ev, _ = entry
        cur = torch.cuda.current_stream(device) if device.type == "cuda" else None
        if d2h_ev is not None and cur is not None:
            cur.wait_event(d2h_ev)
        cpu_view = buf[:nbytes].view(dtype).view(shape)
        out = cpu_view.to(device, non_blocking=(device.type == "cuda"))
        h2d_ev = None
        if cur is not None:
            h2d_ev = torch.cuda.Event()
            h2d_ev.record(cur)
        if len(self._free_pinned) < self.max_slots:
            self._free_pinned.append((buf, h2d_ev))
        return out

    def try_pop(self, fingerprint: tuple, device: torch.device) -> Optional[torch.Tensor]:
        if self._fifo and self._fifo[0][0] == fingerprint:
            entry = self._fifo.popleft()
            self.hits += 1
            return self._materialize(entry, device)
        # Search for non-head match (e.g., interleaved chunk reordering) without leaking stale head
        for i, entry in enumerate(self._fifo):
            if entry[0] == fingerprint:
                del self._fifo[i]
                self.hits += 1
                return self._materialize(entry, device)
        self.misses += 1
        return None

    def clear(self) -> None:
        while self._fifo:
            self._recycle_entry(self._fifo.popleft())
        for _, ev in self._free_pinned:
            if ev is not None:
                try:
                    ev.synchronize()
                except Exception:
                    pass
        self._free_pinned.clear()


# ---------------------------------------------------------------------------
# Phase B: Zero-Bubble ZB1P WeightGradStore (B/W Backward Split)
# ---------------------------------------------------------------------------


def accumulate_param_grad(param: torch.Tensor, grad: torch.Tensor) -> None:
    """Accumulate a deferred weight gradient into Megatron `main_grad` or PyTorch `param.grad`."""
    if grad is None:
        return
    main_grad = getattr(param, "main_grad", None)
    if main_grad is not None:
        if grad.dtype != main_grad.dtype:
            main_grad.add_(grad.to(main_grad.dtype))
        else:
            main_grad.add_(grad)
        if hasattr(param, "grad_added_to_main_grad"):
            param.grad_added_to_main_grad = True
        post_hook = getattr(param, "post_wgrad_grad_acc_hook", None)
        if post_hook is not None:
            post_hook()
        return

    if param.grad is None:
        param.grad = grad.to(param.dtype).clone() if grad.dtype != param.dtype else grad.clone()
    else:
        if grad.dtype != param.grad.dtype:
            param.grad.add_(grad.to(param.grad.dtype))
        else:
            param.grad.add_(grad)


def accumulate_grouped_param_grads(
    params: Sequence[torch.Tensor],
    stacked_grad: torch.Tensor,
) -> None:
    """Accumulate `[E, ...]` grouped expert wgrad into a sequence of `E` expert parameters.

    Uses a single fused multi-tensor `torch._foreach_add_` kernel when all parameters share
    a `main_grad` of matching dtype (collapsing 48 sequential `aten::add_` launches -> 1).
    """
    assert stacked_grad.shape[0] == len(params), (stacked_grad.shape[0], len(params))
    if len(params) > 1:
        main_grads = [getattr(p, "main_grad", None) for p in params]
        if all(mg is not None and mg.dtype == stacked_grad.dtype for mg in main_grads):
            torch._foreach_add_(main_grads, list(stacked_grad.unbind(0)))
            for p in params:
                if hasattr(p, "grad_added_to_main_grad"):
                    p.grad_added_to_main_grad = True
                post_hook = getattr(p, "post_wgrad_grad_acc_hook", None)
                if post_hook is not None:
                    post_hook()
            return
    for p, g in zip(params, stacked_grad.unbind(0), strict=True):
        accumulate_param_grad(p, g)


@dataclass
class WgradTask:
    """Single deferred weight-gradient unit stored in `WeightGradStore`."""

    fn: Callable[[], None]
    nbytes: int = 0
    label: str = ""


def _tensor_nbytes(*tensors: Optional[torch.Tensor]) -> int:
    total = 0
    for t in tensors:
        if isinstance(t, torch.Tensor):
            total += t.numel() * t.element_size()
    return total


class WeightGradStore:
    """Two-level FIFO queue splitting Backward into `B` (dgrad) and `W` (wgrad) for ZB1P.

    Usage pattern in a pipeline step:
      1. During `B` (activation backward): custom autograd functions compute `dx` immediately
         and call `store.put(wgrad_fn, nbytes=..., label=...)` returning `None` for weight grads.
      2. At the end of each microbatch's `B` pass: call `store.flush_chunk()` to seal the
         microbatch's tasks into one `W` scheduling unit.
      3. During steady-state 1F1B (once queued chunks > stage watermark) or PP cooldown bubbles:
         call `store.pop()` to execute one full `W` chunk and free its compact FP8 operands.
      4. Before `finalize_model_grads` / DDP grad sync: call `store.flush()` to drain any
         remaining tasks.

    Can be used either via the process-wide singleton (`get_weight_grad_store()`) or as an
    isolated instance in unit tests.
    """

    def __init__(self, *, enabled: bool = False, max_queued_bytes: int = 0):
        self._enabled: bool = enabled
        self._defer_depth: int = 0
        self._pause_depth: int = 0
        self.max_queued_bytes: int = max_queued_bytes
        self._current_chunk: list[WgradTask] = []
        self._queue: deque[list[WgradTask]] = deque()
        self._queued_bytes: int = 0
        self._peak_queued_bytes: int = 0
        self._peak_queued_chunks: int = 0
        self._put_count: int = 0
        self._pop_count: int = 0
        self._auto_trimmed: int = 0

    @property
    def enabled(self) -> bool:
        return self._enabled

    def set_enabled(self, flag: bool) -> None:
        self._enabled = bool(flag)

    def is_deferring(self) -> bool:
        return self._enabled and self._defer_depth > 0 and self._pause_depth == 0

    def can_defer_params(self, params: Sequence[torch.Tensor]) -> bool:
        """Return True iff deferring wgrad for `params` is active AND safe (all params are leaves)."""
        if not self.is_deferring():
            return False
        return len(params) > 0 and all(isinstance(p, torch.Tensor) and p.is_leaf and p.requires_grad for p in params)

    @contextmanager
    def defer_context(self, enabled: Optional[bool] = None):
        prev_enabled = self._enabled
        if enabled is not None:
            self._enabled = bool(enabled)
        self._defer_depth += 1
        try:
            yield self
        finally:
            self._defer_depth -= 1
            if enabled is not None:
                self._enabled = prev_enabled

    @contextmanager
    def pause_deferring(self):
        self._pause_depth += 1
        try:
            yield self
        finally:
            self._pause_depth -= 1

    def put(self, fn: Callable[[], None], *, nbytes: int = 0, label: str = "") -> None:
        """Enqueue a deferred weight-gradient closure into the active `B` chunk."""
        task = WgradTask(fn=fn, nbytes=int(nbytes), label=label)
        self._current_chunk.append(task)
        self._queued_bytes += task.nbytes
        self._put_count += 1
        if self._queued_bytes > self._peak_queued_bytes:
            self._peak_queued_bytes = self._queued_bytes
        total_chunks = len(self._queue) + (1 if self._current_chunk else 0)
        if total_chunks > self._peak_queued_chunks:
            self._peak_queued_chunks = total_chunks

        # Enforce hard HBM watermark by draining oldest queued tasks if over budget
        if self.max_queued_bytes > 0:
            while self._queued_bytes > self.max_queued_bytes and (self._queue or len(self._current_chunk) > 1):
                if self.pop_one():
                    self._auto_trimmed += 1
                else:
                    break

    def flush_chunk(self) -> int:
        """Seal all tasks accumulated during the current `B` step into one FIFO `W` chunk."""
        if not self._current_chunk:
            return 0
        chunk = self._current_chunk
        self._current_chunk = []
        self._queue.append(chunk)
        if len(self._queue) > self._peak_queued_chunks:
            self._peak_queued_chunks = len(self._queue)
        return len(chunk)

    def _run_task(self, task: WgradTask) -> None:
        self._queued_bytes = max(0, self._queued_bytes - task.nbytes)
        self._pop_count += 1
        with self.pause_deferring():
            task.fn()

    def pop_one(self) -> bool:
        """Execute a single oldest deferred wgrad task (fine-grained bubble fill / trimming)."""
        while self._queue and not self._queue[0]:
            self._queue.popleft()
        if self._queue:
            task = self._queue[0].pop(0)
            if not self._queue[0]:
                self._queue.popleft()
            self._run_task(task)
            return True
        if self._current_chunk:
            task = self._current_chunk.pop(0)
            self._run_task(task)
            return True
        return False

    def pop(self) -> int:
        """Pop and execute the oldest sealed `W` chunk (one microbatch-chunk's wgrads)."""
        while self._queue and not self._queue[0]:
            self._queue.popleft()
        if self._queue:
            chunk = self._queue.popleft()
        elif self._current_chunk:
            chunk = self._current_chunk
            self._current_chunk = []
        else:
            return 0
        count = len(chunk)
        for task in chunk:
            self._run_task(task)
        return count

    def flush(self) -> int:
        """Drain all sealed chunks and any unsealed tasks in strict FIFO order."""
        total = 0
        self.flush_chunk()
        while self._queue:
            total += self.pop()
        return total

    def queued_chunks(self) -> int:
        return len(self._queue) + (1 if self._current_chunk else 0)

    def queued_tasks(self) -> int:
        return sum(len(c) for c in self._queue) + len(self._current_chunk)

    def queued_bytes(self) -> int:
        return self._queued_bytes

    def reset_stats(self) -> None:
        self._peak_queued_bytes = self._queued_bytes
        self._peak_queued_chunks = self.queued_chunks()
        self._put_count = 0
        self._pop_count = 0
        self._auto_trimmed = 0

    def stats(self) -> dict[str, int]:
        return {
            "queued_chunks": self.queued_chunks(),
            "queued_tasks": self.queued_tasks(),
            "queued_bytes": self._queued_bytes,
            "peak_queued_bytes": self._peak_queued_bytes,
            "peak_queued_chunks": self._peak_queued_chunks,
            "put_count": self._put_count,
            "pop_count": self._pop_count,
            "auto_trimmed": self._auto_trimmed,
        }


_GLOBAL_WGRAD_STORE: Optional[WeightGradStore] = None


def get_weight_grad_store() -> WeightGradStore:
    """Return the process-wide `WeightGradStore` singleton (env-configured on first call)."""
    global _GLOBAL_WGRAD_STORE
    if _GLOBAL_WGRAD_STORE is None:
        enabled = os.environ.get("MILES_DSV41_ZB1P", "0") == "1"
        max_mb = int(os.environ.get("MILES_DSV41_ZB1P_MAX_QUEUE_MB", "0"))
        _GLOBAL_WGRAD_STORE = WeightGradStore(enabled=enabled, max_queued_bytes=max_mb * 1024 * 1024)
    return _GLOBAL_WGRAD_STORE


# ---------------------------------------------------------------------------
# Phase B: Reference & Custom-Kernel B/W-Split Autograd Adapters
# ---------------------------------------------------------------------------


class BWSplitLinearFunction(torch.autograd.Function):
    """Exact BF16/FP32 Linear with B/W split into `WeightGradStore`."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        weight: torch.Tensor,
        bias: Optional[torch.Tensor],
        store: Optional[WeightGradStore],
    ):
        ctx.save_for_backward(x, weight)
        ctx.has_bias = bias is not None
        ctx.bias_ref = bias
        ctx.weight_ref = weight
        ctx.store = store if store is not None else get_weight_grad_store()
        return F.linear(x, weight, bias)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x, weight = ctx.saved_tensors
        store: WeightGradStore = ctx.store
        dx = grad_out.matmul(weight) if ctx.needs_input_grad[0] else None

        db = None
        if ctx.has_bias and ctx.needs_input_grad[2]:
            reduce_dims = tuple(range(grad_out.dim() - 1))
            db = grad_out.sum(dim=reduce_dims)

        dw = None
        if ctx.needs_input_grad[1]:
            K = x.shape[-1]
            N = weight.shape[0]
            x2d = x.reshape(-1, K)
            dy2d = grad_out.reshape(-1, N)
            if store.can_defer_params((ctx.weight_ref,)):
                w_ref = ctx.weight_ref
                x_saved = x2d.detach()
                dy_saved = dy2d.detach()

                def _wgrad():
                    g = dy_saved.transpose(0, 1).matmul(x_saved)
                    accumulate_param_grad(w_ref, g)

                store.put(_wgrad, nbytes=_tensor_nbytes(x_saved, dy_saved), label="bw_linear_wgrad")
                dw = None
            else:
                dw = dy2d.transpose(0, 1).matmul(x2d)
        return dx, dw, db, None


def bw_split_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    *,
    store: Optional[WeightGradStore] = None,
) -> torch.Tensor:
    """Drop-in `F.linear` that splits `B` (dgrad) and `W` (wgrad) when `WeightGradStore` is deferring."""
    return BWSplitLinearFunction.apply(x, weight, bias, store)


def _clamped_weighted_swiglu_fwd_ref(h1: torch.Tensor, probs: torch.Tensor, clamp_val: float) -> torch.Tensor:
    gate, up = h1.chunk(2, dim=-1)
    if clamp_val > 0.0:
        gate = gate.clamp(min=-clamp_val, max=clamp_val)
        up = up.clamp(min=-clamp_val, max=clamp_val)
    act = F.silu(gate.float()) * up.float() * probs.float().unsqueeze(-1)
    return act.to(h1.dtype)


def _clamped_weighted_swiglu_bwd_ref(
    dact: torch.Tensor, h1: torch.Tensor, probs: torch.Tensor, clamp_val: float
) -> tuple[torch.Tensor, torch.Tensor]:
    gate_raw, up_raw = h1.float().chunk(2, dim=-1)
    p = probs.float().unsqueeze(-1)
    da = dact.float()
    if clamp_val > 0.0:
        g_mask = (gate_raw >= -clamp_val) & (gate_raw <= clamp_val)
        u_mask = (up_raw >= -clamp_val) & (up_raw <= clamp_val)
        gate = gate_raw.clamp(min=-clamp_val, max=clamp_val)
        up = up_raw.clamp(min=-clamp_val, max=clamp_val)
    else:
        g_mask = torch.ones_like(gate_raw, dtype=torch.bool)
        u_mask = torch.ones_like(up_raw, dtype=torch.bool)
        gate, up = gate_raw, up_raw
    sig = torch.sigmoid(gate)
    silu_g = gate * sig
    dsilu = sig * (1.0 + gate * (1.0 - sig))
    dgate = (da * p * up * dsilu) * g_mask
    dup = (da * p * silu_g) * u_mask
    dprobs = (da * silu_g * up).sum(dim=-1)
    dh1 = torch.cat([dgate, dup], dim=-1).to(h1.dtype)
    return dh1, dprobs.to(probs.dtype)


class BWSplitGroupedMLPFunction(torch.autograd.Function):
    """Exact BF16/FP32 MoE Grouped MLP (FC1 + ClampedWeightedSwiGLU + FC2) with ZB1P B/W split."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        probs: torch.Tensor,
        counts_list: list[int],
        clamp_val: float,
        store: Optional[WeightGradStore],
        *weights: torch.Tensor,
    ):
        E = len(weights) // 2
        w1_list = weights[:E]
        w2_list = weights[E:]
        M, H = x.shape
        two_ffn = w1_list[0].shape[0]
        FFN = two_ffn // 2
        h1 = torch.empty((M, two_ffn), dtype=x.dtype, device=x.device)
        act = torch.empty((M, FFN), dtype=x.dtype, device=x.device)
        out = torch.empty((M, H), dtype=x.dtype, device=x.device)
        off = 0
        for e, c in enumerate(counts_list):
            if c == 0:
                continue
            xe = x[off : off + c]
            pe = probs[off : off + c]
            h1e = F.linear(xe, w1_list[e])
            ae = _clamped_weighted_swiglu_fwd_ref(h1e, pe, clamp_val)
            oe = F.linear(ae, w2_list[e])
            h1[off : off + c] = h1e
            act[off : off + c] = ae
            out[off : off + c] = oe
            off += c
        ctx.save_for_backward(x, probs, h1, act, *weights)
        ctx.counts_list = counts_list
        ctx.clamp_val = clamp_val
        ctx.E = E
        ctx.w1_refs = w1_list
        ctx.w2_refs = w2_list
        ctx.store = store if store is not None else get_weight_grad_store()
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        E = ctx.E
        saved = ctx.saved_tensors
        x, probs, h1, act = saved[:4]
        w1_list = saved[4 : 4 + E]
        w2_list = saved[4 + E : 4 + 2 * E]
        counts_list = ctx.counts_list
        store: WeightGradStore = ctx.store
        M, H = x.shape
        FFN = act.shape[1]

        # ---- B phase (critical path: FC2 dgrad -> SwiGLU bwd -> FC1 dgrad) ----
        dact = torch.empty((M, FFN), dtype=x.dtype, device=x.device)
        off = 0
        for e, c in enumerate(counts_list):
            if c == 0:
                continue
            dact[off : off + c] = grad_out[off : off + c].matmul(w2_list[e])
            off += c

        dh1, dp = _clamped_weighted_swiglu_bwd_ref(dact, h1, probs, ctx.clamp_val)
        del dact

        dx = torch.empty((M, H), dtype=x.dtype, device=x.device)
        off = 0
        for e, c in enumerate(counts_list):
            if c == 0:
                continue
            dx[off : off + c] = dh1[off : off + c].matmul(w1_list[e])
            off += c

        # ---- W phase (deferred to WeightGradStore when ZB1P is active!) ----
        defer_w2 = store.can_defer_params(ctx.w2_refs)
        defer_w1 = store.can_defer_params(ctx.w1_refs)

        if defer_w2:
            dy_saved = grad_out.detach()
            act_saved = act.detach()
            w2_refs = ctx.w2_refs

            def _w2_fn():
                o2 = 0
                for e, c in enumerate(counts_list):
                    if c == 0:
                        g2 = torch.zeros_like(w2_refs[e])
                    else:
                        g2 = dy_saved[o2 : o2 + c].transpose(0, 1).matmul(act_saved[o2 : o2 + c])
                        o2 += c
                    accumulate_param_grad(w2_refs[e], g2)

            store.put(_w2_fn, nbytes=_tensor_nbytes(dy_saved, act_saved), label="bw_moe_fc2_wgrad")
            dw2_tuple = (None,) * E
        else:
            dw2_list = []
            o2 = 0
            for e, c in enumerate(counts_list):
                if c == 0:
                    dw2_list.append(torch.zeros_like(w2_list[e]))
                else:
                    dw2_list.append(grad_out[o2 : o2 + c].transpose(0, 1).matmul(act[o2 : o2 + c]))
                    o2 += c
            dw2_tuple = tuple(dw2_list)

        if defer_w1:
            dh1_saved = dh1.detach()
            x_saved = x.detach()
            w1_refs = ctx.w1_refs

            def _w1_fn():
                o1 = 0
                for e, c in enumerate(counts_list):
                    if c == 0:
                        g1 = torch.zeros_like(w1_refs[e])
                    else:
                        g1 = dh1_saved[o1 : o1 + c].transpose(0, 1).matmul(x_saved[o1 : o1 + c])
                        o1 += c
                    accumulate_param_grad(w1_refs[e], g1)

            store.put(_w1_fn, nbytes=_tensor_nbytes(dh1_saved, x_saved), label="bw_moe_fc1_wgrad")
            dw1_tuple = (None,) * E
        else:
            dw1_list = []
            o1 = 0
            for e, c in enumerate(counts_list):
                if c == 0:
                    dw1_list.append(torch.zeros_like(w1_list[e]))
                else:
                    dw1_list.append(dh1[o1 : o1 + c].transpose(0, 1).matmul(x[o1 : o1 + c]))
                    o1 += c
            dw1_tuple = tuple(dw1_list)

        return (dx, dp, None, None, None) + dw1_tuple + dw2_tuple


def bw_split_grouped_mlp(
    x: torch.Tensor,
    w1_list: Sequence[torch.Tensor],
    w2_list: Sequence[torch.Tensor],
    probs: torch.Tensor,
    tokens_per_expert: Sequence[int] | torch.Tensor,
    *,
    clamp_val: float = 10.0,
    store: Optional[WeightGradStore] = None,
) -> torch.Tensor:
    """Reference Clamped-Weighted-SwiGLU MoE Grouped MLP supporting ZB1P B/W split."""
    counts = tokens_per_expert.tolist() if isinstance(tokens_per_expert, torch.Tensor) else list(tokens_per_expert)
    return BWSplitGroupedMLPFunction.apply(x, probs, counts, float(clamp_val), store, *w1_list, *w2_list)


# ---------------------------------------------------------------------------
# Phase B: Direct Deferred-Wgrad Launchers for Custom B300 & SM90 Kernels
# ---------------------------------------------------------------------------


def enqueue_b300_dense_mxfp8_wgrad(
    *,
    weight: torch.Tensor,
    dy_q: torch.Tensor,
    dy_sf: torch.Tensor,
    x_q: torch.Tensor,
    x_sf: torch.Tensor,
    M: int,
    N: int,
    K: int,
    use_kgrp: bool,
    ks_tensor: Optional[torch.Tensor] = None,
    use_psum_layout: bool = False,
    store: Optional[WeightGradStore] = None,
) -> None:
    """Enqueue a B300 `dense_mxfp8_b300.py` Wgrad GEMM into `WeightGradStore`."""
    st = store if store is not None else get_weight_grad_store()
    dy_q_d, dy_sf_d = dy_q.detach(), dy_sf.detach()
    x_q_d, x_sf_d = x_q.detach(), x_sf.detach()

    def _run():
        import deep_gemm

        recipe = (1, 1, 32)
        if use_kgrp:
            dw_3d = torch.empty((1, N, K), dtype=weight.dtype, device=dy_q_d.device)
            deep_gemm.k_grouped_fp8_gemm_tn_contiguous(
                (dy_q_d, dy_sf_d),
                (x_q_d, x_sf_d),
                dw_3d,
                [M],
                ks_tensor,
                recipe=recipe,
                use_psum_layout=bool(use_psum_layout),
            )
            dw = dw_3d.squeeze(0)
        else:
            dw = torch.empty((N, K), dtype=weight.dtype, device=dy_q_d.device)
            deep_gemm.fp8_gemm_nt((dy_q_d, dy_sf_d), (x_q_d, x_sf_d), dw, recipe=recipe)
        accumulate_param_grad(weight, dw)

    st.put(
        _run,
        nbytes=_tensor_nbytes(dy_q_d, dy_sf_d, x_q_d, x_sf_d),
        label="b300_dense_mxfp8_wgrad",
    )


def enqueue_b300_moe_mxfp8_wgrad(
    *,
    weight_list: Sequence[torch.Tensor],
    a_kq: torch.Tensor,
    a_ksf: torch.Tensor,
    b_kq: torch.Tensor,
    b_ksf: torch.Tensor,
    out_shape: tuple[int, int, int],
    w_dtype: torch.dtype,
    ks_al: list[int],
    ks_al_d: torch.Tensor,
    offs_al: Optional[torch.Tensor] = None,
    use_psum_layout: bool = False,
    label: str = "b300_moe_mxfp8_wgrad",
    store: Optional[WeightGradStore] = None,
) -> None:
    """Enqueue a B300 `grouped_mlp_b300(_v4).py` MXFP8 k_grouped Wgrad GEMM into `WeightGradStore`."""
    st = store if store is not None else get_weight_grad_store()
    a_q, a_s = a_kq.detach(), a_ksf.detach()
    b_q, b_s = b_kq.detach(), b_ksf.detach()
    ks_d = ks_al_d.detach()
    offs_d = offs_al.detach() if offs_al is not None else None
    use_psum = bool(use_psum_layout and offs_d is not None)
    schedule_t = offs_d if use_psum else ks_d
    w_refs = tuple(weight_list)

    def _run():
        import deep_gemm

        dw = torch.empty(out_shape, dtype=w_dtype, device=a_q.device)
        deep_gemm.k_grouped_fp8_gemm_tn_contiguous(
            (a_q, a_s), (b_q, b_s), dw, ks_al, schedule_t, recipe=(1, 1, 32), use_psum_layout=use_psum
        )
        accumulate_grouped_param_grads(w_refs, dw)

    st.put(_run, nbytes=_tensor_nbytes(a_q, a_s, b_q, b_s), label=label)


def enqueue_sm90_moe_fp8_wgrad(
    *,
    weight_list: Sequence[torch.Tensor],
    a_kpack: tuple[torch.Tensor, torch.Tensor],
    b_kpack: tuple[torch.Tensor, torch.Tensor],
    out_shape: tuple[int, int, int],
    pad_counts: list[int],
    pc_t: torch.Tensor,
    T_pad: int,
    label: str = "sm90_moe_fp8_wgrad",
    store: Optional[WeightGradStore] = None,
) -> None:
    """Enqueue an H20 SM90 `deepgemm_grouped_mlp_sm90.py` k_grouped Wgrad GEMM into `WeightGradStore`."""
    st = store if store is not None else get_weight_grad_store()
    a0, a1 = a_kpack[0].detach(), a_kpack[1].detach()
    b0, b1 = b_kpack[0].detach(), b_kpack[1].detach()
    pc_d = pc_t.detach()
    w_refs = tuple(weight_list)

    def _run():
        import deep_gemm

        dw = torch.zeros(out_shape, device=a0.device, dtype=torch.float32)
        if T_pad > 0:
            deep_gemm.k_grouped_fp8_gemm_nt_contiguous((a0, a1), (b0, b1), dw, pad_counts, pc_d, c=dw)
        accumulate_grouped_param_grads(w_refs, dw.to(torch.bfloat16))

    st.put(_run, nbytes=_tensor_nbytes(a0, a1, b0, b1), label=label)


# ---------------------------------------------------------------------------
# Phase B: ZB1P Stage Schedule Helper (Zero-Extra-Peak-HBM W-Queue Budget)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ZB1PStageBudget:
    """Per-stage memory-neutral `W` queue budget for ZB-H1 / ZB1P."""

    pp_rank: int
    pp_size: int
    vp_size: int
    num_microbatches: int
    warmup_f_steps: int
    max_deferred_w_chunks: int


def compute_zb1p_stage_budget(
    pp_rank: int,
    pp_size: int,
    num_microbatches: int,
    vp_size: int = 1,
) -> ZB1PStageBudget:
    """Compute the ZB-H1 `W` queue watermark for `pp_rank` with zero extra peak HBM.

    In 1F1B (vp=1), stage `r` holds `PP - 1 - r` in-flight forward activations during steady state,
    leaving `r` activation-slots of HBM headroom compared to stage 0's peak (`PP - 1` activations).
    In ZB-H1, stage `r` may defer up to `max(1, r)` (capped by `PP - 1`) `W` chunks — where each
    compact FP8 `W` chunk is ~10-20% the size of a full forward activation — and drains them into
    the cooldown bubble once `F` completes.
    """
    if pp_size <= 1:
        return ZB1PStageBudget(pp_rank, pp_size, vp_size, num_microbatches, 0, 0)
    if vp_size <= 1:
        warmup = min(pp_size - 1 - pp_rank, num_microbatches)
        max_w = min(pp_rank, num_microbatches)
    else:
        total_m = num_microbatches * vp_size
        warmup = min((pp_size - 1 - pp_rank) * 2 + (vp_size - 1) * pp_size, total_m)
        max_w = min(pp_rank * vp_size, total_m)
    return ZB1PStageBudget(
        pp_rank=pp_rank,
        pp_size=pp_size,
        vp_size=vp_size,
        num_microbatches=num_microbatches,
        warmup_f_steps=warmup,
        max_deferred_w_chunks=max_w,
    )


def zb1p_step_after_b(
    store: WeightGradStore,
    budget: ZB1PStageBudget,
    *,
    in_cooldown: bool = False,
) -> int:
    """Called right after each `B` step in 1F1B/VPP to seal the chunk and pop `W` if over watermark."""
    store.flush_chunk()
    executed = 0
    if in_cooldown:
        # In cooldown, pop one W chunk per B step (and flush remaining in idle tail)
        executed += store.pop()
    else:
        while store.queued_chunks() > budget.max_deferred_w_chunks:
            executed += store.pop()
    return executed


def maybe_install_zb1p_schedule_hooks() -> bool:
    """Install opt-in ZB1P B/W-split hooks onto Megatron `backward_step` & `finalize_model_grads`.

    Gated by env `MILES_DSV41_ZB1P=1`. Safe to call multiple times (idempotent).
    """
    if os.environ.get("MILES_DSV41_ZB1P", "0") != "1":
        return False

    import importlib

    import megatron.core.distributed as _dist_pkg
    from megatron.core import parallel_state
    from megatron.core.pipeline_parallel import schedules as _sched_mod

    _fmg_mod = importlib.import_module("megatron.core.distributed.finalize_model_grads")

    store = get_weight_grad_store()
    store.set_enabled(True)

    def _wrap_finalize_fn(fn):
        if fn is None or getattr(fn, "_v41_zb1p_hooked", False):
            return fn

        def _zb1p_finalize_wrapper(*args, **kwargs):
            store.flush()
            return fn(*args, **kwargs)

        _zb1p_finalize_wrapper._v41_zb1p_hooked = True
        return _zb1p_finalize_wrapper

    if not getattr(_sched_mod.backward_step, "_v41_zb1p_hooked", False):
        _orig_bwd_step = _sched_mod.backward_step

        def _zb1p_backward_step(input_tensor, output_tensor, output_tensor_grad, config):
            pp_size = getattr(config, "pipeline_model_parallel_size", 1) or 1
            if pp_size <= 1 or not store.enabled:
                return _orig_bwd_step(input_tensor, output_tensor, output_tensor_grad, config)
            fmg_fn = getattr(config, "finalize_model_grads_func", None)
            if fmg_fn is not None and not getattr(fmg_fn, "_v41_zb1p_hooked", False):
                config.finalize_model_grads_func = _wrap_finalize_fn(fmg_fn)
            pp_rank = parallel_state.get_pipeline_model_parallel_rank()
            vp_size = getattr(config, "virtual_pipeline_model_parallel_size", None) or 1
            budget = compute_zb1p_stage_budget(
                pp_rank=pp_rank,
                pp_size=pp_size,
                num_microbatches=max(pp_size, 1),
                vp_size=vp_size,
            )
            with store.defer_context(enabled=True):
                grad_in = _orig_bwd_step(input_tensor, output_tensor, output_tensor_grad, config)
            zb1p_step_after_b(store, budget, in_cooldown=False)
            return grad_in

        _zb1p_backward_step._v41_zb1p_hooked = True
        _sched_mod.backward_step = _zb1p_backward_step

    wrapped_fmg = _wrap_finalize_fn(_fmg_mod.finalize_model_grads)
    _fmg_mod.finalize_model_grads = wrapped_fmg
    _dist_pkg.finalize_model_grads = wrapped_fmg
    try:
        import miles.backends.megatron_utils.model as _miles_model_mod

        if hasattr(_miles_model_mod, "finalize_model_grads"):
            _miles_model_mod.finalize_model_grads = _wrap_finalize_fn(_miles_model_mod.finalize_model_grads)
        if hasattr(_miles_model_mod, "finalize_model_grads_with_empty_cache"):
            _miles_model_mod.finalize_model_grads_with_empty_cache = _wrap_finalize_fn(
                _miles_model_mod.finalize_model_grads_with_empty_cache
            )
    except Exception:
        pass

    return True

