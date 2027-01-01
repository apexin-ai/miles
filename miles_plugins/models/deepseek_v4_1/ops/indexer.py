import functools
import os

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from megatron.core.extensions.transformer_engine import TELinear
from megatron.core.transformer.module import MegatronModule, mark_keep_in_fp32
from megatron.core.transformer.transformer_config import TransformerConfig

from miles.kernels.attention import dsa as _dsa_kernels
from miles.kernels.attention.dsa import indexer_logits_sbhd
from miles.kernels.attention.dsa.indexer import prequant_k_sbhd, resolve_use_fp8
from miles.kernels.attention.dsa.topk import SCORE_ROW_ALIGN, canonical_dsa_topk, get_dsa_topk_fn
from miles.kernels.position.rope import apply_rotary_emb
from miles.kernels.quant.fake_quant import fake_quant_fp4
from miles.utils.replay_base import indexer_replay_manager
from miles_plugins.models.deepseek_v4.ops.cp_row_balance import plan_causal_row_balance, send_rows_to_scorers
from miles_plugins.models.deepseek_v4.ops.norm import RMSNorm

_INT32_MAX = 0x7FFFFFFF


def select_candidate_blocks(
    logits: torch.Tensor,
    compress_lens: torch.Tensor,
    topk_blocks: int,
    block_size: int,
    doc_starts_compressed: torch.Tensor | None = None,
) -> torch.Tensor:
    """Select compact candidate block indices [B, S_q, K_blocks] int32.

    Valid block IDs are sorted ascending first; invalid blocks (whose max score is -inf)
    are padded with -1 at the tail. K_blocks = min(topk_blocks, num_blocks).
    """
    bsz, seqlen, width = logits.shape
    if width == 0 or topk_blocks <= 0:
        return torch.empty((bsz, seqlen, 0), dtype=torch.int32, device=logits.device)
    scores = F.pad(logits, (0, -width % block_size), value=-torch.inf)
    scores = scores.unflatten(-1, (-1, block_size)).amax(dim=-1)
    num_blocks = scores.size(-1)
    last = (compress_lens - 1) // block_size
    if doc_starts_compressed is not None:
        starts_col = doc_starts_compressed.reshape_as(compress_lens)
        has_valid = compress_lens > starts_col
        first_blk = starts_col // block_size
        blk_arange = torch.arange(num_blocks, device=logits.device)
        scores = scores.masked_fill((blk_arange < first_blk) | (~has_valid), -torch.inf)
    else:
        has_valid = compress_lens > 0
        blk_arange = torch.arange(num_blocks, device=logits.device)
    # Guard compress_lens == 0 (or <= doc_starts_compressed) so last == -1 never matches arange(num_blocks)
    last = torch.where(has_valid, last, -1)
    scores = scores.masked_fill(blk_arange == last, torch.inf)
    k_blocks = min(topk_blocks, num_blocks)
    top = scores.topk(k_blocks, dim=-1)
    block_ids = torch.where(top.values > -torch.inf, top.indices.to(torch.int32), _INT32_MAX)
    block_ids = block_ids.sort(dim=-1).values
    return torch.where(block_ids == _INT32_MAX, -1, block_ids)


def select_candidate_blocks_from_bmax(
    bmax: torch.Tensor,
    compress_lens: torch.Tensor,
    topk_blocks: int,
    block_size: int,
    *,
    use_canonical: bool = False,
    use_deep_sel: bool = False,
    doc_starts_compressed: torch.Tensor | None = None,
) -> torch.Tensor:
    """Fast candidate block selection from fused block-max tensor [B, S_q, num_blocks] (kopt H02).

    Bit-exact equivalent to ``select_candidate_blocks`` without re-reading the 4 GiB full logits tensor.
    """
    bsz, seqlen, num_blocks = bmax.shape
    if num_blocks == 0 or topk_blocks <= 0:
        return torch.empty((bsz, seqlen, 0), dtype=torch.int32, device=bmax.device)
    k_blocks = min(topk_blocks, num_blocks)
    lens_1d = compress_lens.reshape(seqlen).to(torch.int32)
    last = (lens_1d - 1) // block_size
    if doc_starts_compressed is not None:
        starts_1d = doc_starts_compressed.reshape(seqlen).to(torch.int32)
        first_blk = starts_1d // block_size
        valid_last = lens_1d > starts_1d
    else:
        starts_1d = None
        first_blk = None
        valid_last = lens_1d > 0

    bmax_work = bmax.clone()
    if first_blk is not None:
        blk_arange = torch.arange(num_blocks, device=bmax.device, dtype=torch.int32).view(1, 1, num_blocks)
        invalid_blk = (blk_arange < first_blk.view(1, seqlen, 1)) | (~valid_last.view(1, seqlen, 1))
        bmax_work.masked_fill_(invalid_blk, -torch.inf)
    # Zero-sync branchless equivalent to:
    #   if valid_last.any(): bmax_work[:, rows, last[valid_last].clamp(max=num_blocks - 1)] = float("inf")
    last_col = last.clamp(min=0, max=num_blocks - 1).to(torch.int64).view(1, seqlen, 1).expand(bsz, seqlen, 1)
    cur_vals = bmax_work.gather(-1, last_col)
    inf_val = torch.full_like(cur_vals, float("inf"))
    bmax_work.scatter_(-1, last_col, torch.where(valid_last.view(1, seqlen, 1), inf_val, cur_vals))

    if use_canonical and bmax.is_cuda and bmax_work.stride(-1) == 1 and bmax_work.stride(-2) % SCORE_ROW_ALIGN == 0:
        if first_blk is not None:
            row_starts = first_blk.repeat(bsz)
            row_ends = torch.where(valid_last, (last + 1).clamp(max=num_blocks), first_blk).to(torch.int32)
        else:
            row_starts = torch.zeros(bsz * seqlen, dtype=torch.int32, device=bmax.device)
            row_ends = torch.where(valid_last, (last + 1).clamp(max=num_blocks), torch.zeros_like(last)).to(
                torch.int32
            )
        flat = bmax_work.reshape(bsz * seqlen, num_blocks)
        return canonical_dsa_topk(flat, k_blocks, row_starts, row_ends.repeat(bsz)).reshape(bsz, seqlen, k_blocks)

    if use_deep_sel and bmax.is_cuda and deep_select is not None:
        align = deep_select.get_stride_requirement()[0] // 4
        pad_n = -(-num_blocks // align) * align - num_blocks
        work = F.pad(bmax_work, (0, pad_n), value=-torch.inf) if pad_n else bmax_work
        row_ends = torch.where(valid_last, (last + 1).clamp(max=num_blocks), torch.zeros_like(last)).to(torch.int32)
        _, idx = deep_select.topk(
            work.reshape(bsz * seqlen, work.size(-1)),
            k_blocks,
            end=row_ends.repeat(bsz),
            indices_type=torch.int32,
            return_value=False,
            idx_oob_fill_value=_INT32_MAX,
        )
        idx = idx.reshape(bsz, seqlen, k_blocks)
        if first_blk is not None:
            idx = torch.where(
                (idx >= first_blk.view(1, seqlen, 1)) & (idx < row_ends.view(1, seqlen, 1)),
                idx,
                _INT32_MAX,
            )
        idx = idx.sort(dim=-1).values
        return torch.where(idx == _INT32_MAX, -1, idx)

    top = bmax_work.topk(k_blocks, dim=-1)
    block_ids = torch.where(top.values > -torch.inf, top.indices.to(torch.int32), _INT32_MAX)
    block_ids = block_ids.sort(dim=-1).values
    return torch.where(block_ids == _INT32_MAX, -1, block_ids)


INDEXER_QUERY_CHUNK = int(os.environ.get("MILES_DSV41_INDEXER_QUERY_CHUNK", "1024"))

try:
    import deep_select
except ImportError:  # the torch path stays for images without it
    deep_select = None


@functools.lru_cache(maxsize=1)
def use_deep_select() -> bool:
    if deep_select is None or os.environ.get("MILES_DSV41_DEEP_SELECT", "1") != "1":
        return False
    if not torch.cuda.is_available():
        return False
    # the package carries sm100a and sm103a cubins, so anything older keeps torch.topk
    return torch.cuda.get_device_capability()[0] >= 10


@functools.lru_cache(maxsize=1)
def _has_sglang_ragged_topk() -> bool:
    try:
        from sglang.kernels.ops.attention.dsv4.topk import topk_transform_ragged_v2  # noqa: F401

        return True
    except Exception:
        return False


def _resolve_topk_backend(configured_backend: str, device: torch.device) -> str:
    if (
        configured_backend == "torch"
        and device.type == "cuda"
        and not use_deep_select()
        and os.environ.get("MILES_DSV41_SM90_CANONICAL_TOPK", "1") == "1"
        and _has_sglang_ragged_topk()
    ):
        return "canonical"
    return configured_backend


def _tp_shard_enabled() -> bool:
    return os.environ.get("MILES_DSV41_INDEXER_TP_SHARD", "1") == "1"


def _cp_balance_enabled() -> bool:
    return os.environ.get("MILES_DSV41_INDEXER_CP_BALANCE", "1") == "1"


def _indexer_logits_sbhd_torch(
    q: torch.Tensor,
    k: torch.Tensor,
    weights: torch.Tensor,
    cu_seqlen_ks: torch.Tensor,
    cu_seqlen_ke: torch.Tensor,
    clean_logits: bool = True,
) -> torch.Tensor:
    """Pure-PyTorch reference for dense indexer logits (used on CPU)."""
    s_q, bsz, heads, dim = q.shape
    s_kv = k.shape[0]
    padded = -(-s_kv // SCORE_ROW_ALIGN) * SCORE_ROW_ALIGN if s_kv > 0 else 0
    out = torch.empty((bsz, s_q, padded), dtype=torch.float32, device=q.device)[..., :s_kv]
    if s_q == 0 or s_kv == 0:
        return out
    qf = q.permute(1, 0, 2, 3).float()
    kf = k.permute(1, 2, 0).float()
    wf = weights.permute(1, 0, 2).float()
    dot = torch.matmul(qf.reshape(bsz, s_q * heads, dim), kf).view(bsz, s_q, heads, s_kv)
    scores = (F.relu(dot) * wf.unsqueeze(-1)).sum(dim=2)
    if clean_logits:
        cols = torch.arange(s_kv, device=q.device, dtype=torch.int32).view(1, 1, s_kv)
        ks = cu_seqlen_ks.to(torch.int32).view(1, s_q, 1)
        ke = cu_seqlen_ke.to(torch.int32).view(1, s_q, 1)
        valid = (cols >= ks) & (cols < ke)
        scores = scores.masked_fill(~valid, -torch.inf)
    out.copy_(scores)
    return out


def _indexer_logits_block_sparse_sbhd_torch(
    q: torch.Tensor,
    k: torch.Tensor,
    weights: torch.Tensor,
    candidate_blocks: torch.Tensor,
    block_size: int,
    cu_seqlen_ke: torch.Tensor,
) -> torch.Tensor:
    """Pure-PyTorch reference for block-sparse indexer logits (CPU or fallback)."""
    s_q, bsz, heads, dim = q.shape
    s_kv = k.shape[0]
    k_blocks = candidate_blocks.shape[-1]
    m = k_blocks * block_size
    if s_q == 0 or m == 0:
        return torch.empty((bsz, s_q, m), dtype=torch.float32, device=q.device)
    if s_kv == 0:
        return torch.full((bsz, s_q, m), -torch.inf, dtype=torch.float32, device=q.device)

    offsets = torch.arange(block_size, device=q.device, dtype=torch.int64)
    kf = k.permute(1, 0, 2).float()  # [B, S_kv, D]
    qf = q.permute(1, 0, 2, 3).float()  # [B, S_q, H, D]
    wf = weights.permute(1, 0, 2).float()  # [B, S_q, H]
    scores = torch.full((bsz, s_q, m), -torch.inf, dtype=torch.float32, device=q.device)
    # Sub-chunk queries to keep transient [sub, M, D] bounded even if used as GPU fallback.
    q_sub = 64
    for qs in range(0, s_q, q_sub):
        qe = min(qs + q_sub, s_q)
        blk = candidate_blocks[:, qs:qe].to(torch.int64)  # [B, sub, K_blocks]
        key_idx = (blk.unsqueeze(-1) * block_size + offsets).reshape(bsz, qe - qs, m)
        ke = cu_seqlen_ke[qs:qe].to(torch.int64).view(1, qe - qs, 1)
        valid = (blk.unsqueeze(-1) >= 0).expand(-1, -1, -1, block_size).reshape(bsz, qe - qs, m)
        valid = valid & (key_idx >= 0) & (key_idx < ke) & (key_idx < s_kv)
        safe_idx = key_idx.clamp(min=0, max=s_kv - 1)
        for b in range(bsz):
            k_sel = kf[b][safe_idx[b]]  # [sub, M, D]
            dot = torch.bmm(qf[b, qs:qe], k_sel.transpose(1, 2))  # [sub, H, M]
            s_b = (F.relu(dot) * wf[b, qs:qe].unsqueeze(-1)).sum(dim=1)  # [sub, M]
            scores[b, qs:qe] = torch.where(valid[b], s_b, -torch.inf)
    return scores


def _call_dense_logits(
    q, k, weights, row_starts, lens, *, clean_logits: bool, k_prequant_list=None, return_block_max: bool = False, cand_block_size: int = 8
):
    if q.device.type != "cuda":
        scores = _indexer_logits_sbhd_torch(q, k, weights, row_starts, lens, clean_logits=clean_logits)
        return (scores, None) if return_block_max else scores
    if (
        os.environ.get("MILES_DSA_INDEXER_B300", "0") == "1"
        and resolve_use_fp8(None, q.device)
        and (not return_block_max or cand_block_size == 8)
    ):
        from miles.kernels.attention.dsa.indexer_b300 import indexer_logits_dense_b300_sbhd

        return indexer_logits_dense_b300_sbhd(
            q,
            k,
            weights,
            row_starts,
            lens,
            clean_logits=clean_logits,
            k_prequant_list=k_prequant_list,
            return_block_max=return_block_max,
            cand_block_size=cand_block_size,
        )
    return indexer_logits_sbhd(
        q,
        k,
        weights,
        row_starts,
        lens,
        clean_logits=clean_logits,
        k_prequant_list=k_prequant_list,
        return_block_max=return_block_max,
        cand_block_size=cand_block_size,
    )


def _call_block_sparse_logits(
    q: torch.Tensor,
    k: torch.Tensor,
    weights: torch.Tensor,
    candidate_blocks: torch.Tensor,
    block_size: int,
    lens: torch.Tensor,
    *,
    cu_seqlen_ks: torch.Tensor | None = None,
    k_prequant_list=None,
    k_mxfp8_prequant_list=None,
) -> torch.Tensor:
    if (
        os.environ.get("MILES_DSA_INDEXER_B300", "0") == "1"
        and q.device.type == "cuda"
        and q.shape[2] == 32
        and q.shape[3] == 128
    ):
        from miles.kernels.attention.dsa.indexer_b300 import indexer_logits_block_sparse_b300_sbhd

        return indexer_logits_block_sparse_b300_sbhd(
            q,
            k,
            weights,
            candidate_blocks,
            block_size,
            lens,
            cu_seqlen_ks=cu_seqlen_ks,
            k_mxfp8_prequant_list=k_mxfp8_prequant_list,
        )
    kernel_fn = getattr(_dsa_kernels, "indexer_logits_block_sparse_sbhd", None)
    if kernel_fn is not None and q.device.type == "cuda":
        return kernel_fn(q, k, weights, candidate_blocks, block_size, lens, k_prequant_list=k_prequant_list)
    return _indexer_logits_block_sparse_sbhd_torch(q, k, weights, candidate_blocks, block_size, lens)


def _map_compact_topk_to_global(
    local_idx: torch.Tensor,
    scores: torch.Tensor,
    cand_chunk: torch.Tensor,
    block_size: int,
    lens: torch.Tensor,
    *,
    canonical_topk: bool,
    row_starts: torch.Tensor | None = None,
) -> torch.Tensor:
    """Map compact column indices [B, chunk, topk] back to global compressed KV indices int64."""
    valid = local_idx >= 0
    safe_c = local_idx.clamp(min=0).to(torch.int64)
    picked_scores = torch.gather(scores, dim=-1, index=safe_c)
    valid = valid & (picked_scores > -torch.inf)
    blk_idx = safe_c // block_size
    in_blk = safe_c % block_size
    blk = torch.gather(cand_chunk.to(torch.int64), dim=-1, index=blk_idx)
    global_idx = blk * block_size + in_blk
    valid = valid & (blk >= 0) & (global_idx < lens.to(torch.int64).unsqueeze(-1))
    if row_starts is not None:
        valid = valid & (global_idx >= row_starts.to(torch.int64).unsqueeze(-1))
    if canonical_topk:
        # Valid indices ascending first, -1 padded at tail.
        sentinel = _INT32_MAX
        sorted_vals = torch.where(valid, global_idx, sentinel).sort(dim=-1).values
        return torch.where(sorted_vals == sentinel, -1, sorted_vals)
    # Non-canonical convention: -1 first, valid ascending after (matches torch/deep_select path).
    return torch.where(valid, global_idx, -1).sort(dim=-1).values


def indexer_select(
    q: torch.Tensor,
    index_k: torch.Tensor,
    weights: torch.Tensor,
    compress_lens: torch.Tensor,
    candidates: torch.Tensor | None,
    *,
    is_candidate_source: bool,
    uses_candidates: bool,
    candidate_topk_blocks: int,
    candidate_block_size: int,
    topk: int,
    topk_fn,
    canonical_topk: bool,
    allow_deep_select: bool,
    query_chunk: int | None,
    doc_starts_compressed: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    bsz, seqlen = q.shape[:2]
    n_kv = index_k.size(1)
    if seqlen == 0:
        empty_idx = torch.empty((bsz, 0, topk), dtype=torch.int64, device=q.device)
        if is_candidate_source:
            num_blocks = -(-n_kv // candidate_block_size) if n_kv > 0 else 0
            k_blocks = min(candidate_topk_blocks, num_blocks)
            return empty_idx, torch.empty((bsz, 0, k_blocks), dtype=torch.int32, device=q.device)
        return empty_idx, candidates

    compact_candidates = uses_candidates and candidates is not None and candidates.dtype != torch.bool
    k_t = index_k.transpose(0, 1).contiguous()
    deep_selecting = allow_deep_select and use_deep_select()
    clean_logits = not canonical_topk or deep_selecting or is_candidate_source or (uses_candidates and not compact_candidates)
    if deep_selecting and not compact_candidates:
        # deep_select requires aligned score rows; the padded columns sit past every query's length
        align = deep_select.get_stride_requirement()[0] // 4
        pad_kv = -(-n_kv // align) * align - n_kv
        if pad_kv:
            k_t = torch.nn.functional.pad(k_t, (0, 0, 0, 0, 0, pad_kv))
    chunk = seqlen if not query_chunk or query_chunk >= seqlen else query_chunk
    # Pre-quantize K once across all query chunks when FP8 indexer is enabled on CUDA (kopt H02/H03).
    k_prequant_list = prequant_k_sbhd(k_t) if (q.is_cuda and resolve_use_fp8(None, q.device)) else None
    k_mxfp8_prequant_list = None
    if (
        compact_candidates
        and os.environ.get("MILES_DSA_INDEXER_B300", "0") == "1"
        and q.is_cuda
        and q.shape[2] == 32
        and q.shape[3] == 128
    ):
        from miles.kernels.attention.dsa.indexer_b300 import prequant_k_mxfp8_sbhd_b300

        k_mxfp8_prequant_list = prequant_k_mxfp8_sbhd_b300(k_t)
    idx_parts: list[torch.Tensor] = []
    cand_parts: list[torch.Tensor] = []

    for s in range(0, seqlen, chunk):
        e = min(s + chunk, seqlen)
        sub_len = e - s
        lens = compress_lens[s:e].to(torch.int32)
        row_starts = (
            doc_starts_compressed[s:e].to(torch.int32)
            if doc_starts_compressed is not None
            else torch.zeros(sub_len, dtype=torch.int32, device=q.device)
        )

        if compact_candidates:
            assert candidates is not None
            cand_chunk = candidates[:, s:e].to(torch.int32).contiguous()
            m_cols = cand_chunk.size(-1) * candidate_block_size
            if m_cols == 0:
                idx_parts.append(torch.full((bsz, sub_len, topk), -1, dtype=torch.int64, device=q.device))
                continue
            scores = _call_block_sparse_logits(
                q[:, s:e].transpose(0, 1).contiguous(),
                k_t,
                weights[:, s:e].transpose(0, 1).float().contiguous(),
                cand_chunk,
                candidate_block_size,
                lens,
                cu_seqlen_ks=row_starts if doc_starts_compressed is not None else None,
                k_prequant_list=k_prequant_list,
                k_mxfp8_prequant_list=k_mxfp8_prequant_list,
            )
            if doc_starts_compressed is not None:
                # Mask any expanded column inside a shared boundary block that belongs to a prior document.
                offsets = torch.arange(candidate_block_size, device=q.device, dtype=torch.int32)
                key_idx = (cand_chunk.unsqueeze(-1) * candidate_block_size + offsets).reshape(bsz, sub_len, m_cols)
                scores = scores.masked_fill(key_idx < row_starts.view(1, sub_len, 1), -torch.inf)
            # scores: [B, sub_len, m_cols] with -inf on invalid blocks / OOB / < row_starts / >= lens
            if deep_selecting:
                align = deep_select.get_stride_requirement()[0] // 4
                pad_m = -(-m_cols // align) * align - m_cols
                scores_for_ds = F.pad(scores, (0, pad_m), value=-torch.inf) if pad_m else scores
                flat = scores_for_ds.reshape(bsz * sub_len, scores_for_ds.size(-1))
                row_end = torch.full((bsz * sub_len,), m_cols, dtype=torch.int32, device=q.device)
                _, local_idx = deep_select.topk(
                    flat,
                    min(topk, m_cols),
                    end=row_end,
                    indices_type=torch.int64,
                    return_value=False,
                    idx_oob_fill_value=-1,
                )
                local_idx = local_idx.reshape(bsz, sub_len, -1)
                if m_cols < topk:
                    local_idx = F.pad(local_idx, (0, topk - m_cols), value=-1)
                idx_parts.append(
                    _map_compact_topk_to_global(
                        local_idx,
                        scores,
                        cand_chunk,
                        candidate_block_size,
                        lens,
                        canonical_topk=False,
                        row_starts=row_starts if doc_starts_compressed is not None else None,
                    )
                )
                continue

            compact_starts = torch.zeros(sub_len, dtype=torch.int32, device=q.device)
            compact_ends = torch.full((sub_len,), m_cols, dtype=torch.int32, device=q.device)
            need_cols = max(m_cols, topk)
            padded_cols = -(-need_cols // SCORE_ROW_ALIGN) * SCORE_ROW_ALIGN
            scores_for_topk = (
                F.pad(scores, (0, padded_cols - m_cols), value=-torch.inf) if padded_cols > m_cols else scores
            )
            local_idx = topk_fn(
                scores_for_topk.reshape(bsz * sub_len, scores_for_topk.size(-1)),
                topk,
                compact_starts.repeat(bsz),
                compact_ends.repeat(bsz),
            )
            local_idx = local_idx.reshape(bsz, sub_len, topk)
            idx_parts.append(
                _map_compact_topk_to_global(
                    local_idx,
                    scores,
                    cand_chunk,
                    candidate_block_size,
                    lens,
                    canonical_topk=canonical_topk,
                    row_starts=row_starts if doc_starts_compressed is not None else None,
                )
            )
            continue

        fused_bmax = is_candidate_source and q.is_cuda and n_kv > 0 and candidate_block_size > 0
        dense_res = _call_dense_logits(
            q[:, s:e].transpose(0, 1).contiguous(),
            k_t,
            weights[:, s:e].transpose(0, 1).float().contiguous(),
            row_starts,
            lens,
            clean_logits=clean_logits,
            k_prequant_list=k_prequant_list,
            return_block_max=fused_bmax,
            cand_block_size=candidate_block_size,
        )
        scores, bmax = dense_res if fused_bmax else (dense_res, None)
        # with clean_logits, indexer_logits_sbhd wrote -inf outside [row_starts, lens) for every query
        if is_candidate_source:
            if bmax is not None:
                num_blks = -(-n_kv // candidate_block_size)
                cand = select_candidate_blocks_from_bmax(
                    bmax[..., :num_blks],
                    lens,
                    candidate_topk_blocks,
                    candidate_block_size,
                    use_canonical=canonical_topk,
                    use_deep_sel=deep_selecting,
                    doc_starts_compressed=row_starts if doc_starts_compressed is not None else None,
                )
            else:
                cand = select_candidate_blocks(
                    scores[..., :n_kv],
                    lens.unsqueeze(-1),
                    candidate_topk_blocks,
                    candidate_block_size,
                    doc_starts_compressed=row_starts.unsqueeze(-1) if doc_starts_compressed is not None else None,
                )
            cand_parts.append(cand)
        elif uses_candidates:
            assert candidates is not None
            scores[..., :n_kv].masked_fill_(~candidates[:, s:e], -torch.inf)
        if deep_selecting:
            flat = scores.reshape(bsz * sub_len, scores.size(-1))
            row_end = lens.to(torch.int32).repeat(bsz)
            _, idx = deep_select.topk(
                flat,
                min(topk, n_kv),
                end=row_end,
                indices_type=torch.int64,
                return_value=False,
                idx_oob_fill_value=-1,
            )
            idx = idx.reshape(bsz, sub_len, -1)
            if n_kv < topk:
                idx = torch.nn.functional.pad(idx, (0, topk - n_kv), value=-1)
            if doc_starts_compressed is not None:
                valid_ds = (idx >= row_starts.view(1, sub_len, 1)) & (idx < lens.view(1, sub_len, 1))
                idx = torch.where(valid_ds, idx, -1)
            idx_parts.append(idx.sort(dim=-1).values)
            continue
        if n_kv < topk:
            scores = torch.nn.functional.pad(scores, (0, topk - n_kv), value=-torch.inf)
        idx = topk_fn(scores.reshape(bsz * sub_len, scores.size(-1)), topk, row_starts.repeat(bsz), lens.repeat(bsz))
        idx = idx.reshape(bsz, sub_len, topk)
        if canonical_topk:
            idx_parts.append(idx.to(torch.int64))
            continue
        idx = idx.to(torch.int64)
        valid_nc = (idx >= row_starts.unsqueeze(-1)) & (idx < lens.unsqueeze(-1))
        idx = torch.where(valid_nc, idx, -1).sort(dim=-1).values
        idx_parts.append(idx)
    idx = idx_parts[0] if len(idx_parts) == 1 else torch.cat(idx_parts, dim=1)
    if is_candidate_source:
        candidates = cand_parts[0] if len(cand_parts) == 1 else torch.cat(cand_parts, dim=1)
    return idx, candidates


def _all_gather_tp_zigzag(
    res_a: torch.Tensor, res_b: torch.Tensor, tp_group: dist.ProcessGroup
) -> torch.Tensor:
    """Gather zigzag TP slices [B, c, K] (first half) & [B, c, K] (reversed second half) -> [B, 2*tp*c, K]."""
    tp_size = dist.get_world_size(tp_group)
    bsz, c, k = res_a.shape
    packed = torch.stack([res_a.contiguous(), res_b.contiguous()], dim=0).unsqueeze(0)  # [1, 2, B, c, K]
    gathered = torch.empty((tp_size, 2, bsz, c, k), dtype=packed.dtype, device=packed.device)
    dist.all_gather_into_tensor(gathered, packed, group=tp_group)
    first_half = gathered[:, 0].permute(1, 0, 2, 3).reshape(bsz, tp_size * c, k)
    second_half = gathered[:, 1].flip(0).permute(1, 0, 2, 3).reshape(bsz, tp_size * c, k)
    return torch.cat([first_half, second_half], dim=1)


def _all_gather_tp_contiguous(local: torch.Tensor, tp_group: dist.ProcessGroup) -> torch.Tensor:
    """Gather contiguous TP slices [B, c, K] -> [B, tp*c, K]."""
    tp_size = dist.get_world_size(tp_group)
    bsz, c, k = local.shape
    gathered = torch.empty((tp_size, bsz, c, k), dtype=local.dtype, device=local.device)
    dist.all_gather_into_tensor(gathered, local.contiguous().unsqueeze(0), group=tp_group)
    return gathered.permute(1, 0, 2, 3).reshape(bsz, tp_size * c, k)


def _exchange_with_cp_partner(
    tensor: torch.Tensor, partner: int, cp_size: int, cp_group: dist.ProcessGroup
) -> torch.Tensor:
    """Swap `tensor` (shape [c, ...]) with `partner` across `cp_group` via all_to_all_single."""
    src = tensor.contiguous()
    if partner == dist.get_rank(cp_group):
        return src
    c = src.shape[0]
    splits = [0] * cp_size
    splits[partner] = c
    recv = torch.empty_like(src)
    dist.all_to_all_single(
        recv,
        src,
        output_split_sizes=splits,
        input_split_sizes=splits,
        group=cp_group,
    )
    return recv


class DeepSeekV41Indexer(MegatronModule):
    def __init__(
        self,
        config: TransformerConfig,
        layer_id: int,
        head_dim: int,
        compress_ratio: int,
        owns_k: bool,
        is_candidate_source: bool,
        uses_candidates: bool,
        tp_group: dist.ProcessGroup | None = None,
        cp_group: dist.ProcessGroup | None = None,
    ):
        super().__init__(config=config)
        self.layer_id = layer_id
        self.compress_ratio = compress_ratio
        self.owns_k = owns_k
        self.is_candidate_source = is_candidate_source
        self.uses_candidates = uses_candidates
        self.candidate_topk_blocks = config.v41_candidate_topk_blocks
        self.candidate_block_size = config.v41_candidate_block_size
        self.index_n_heads = config.dsa_indexer_n_heads
        self.index_head_dim = config.dsa_indexer_head_dim
        self.index_topk = config.dsa_indexer_topk
        self.topk_backend = config.miles_dsa_topk_backend
        self.rope_head_dim = config.qk_pos_emb_head_dim
        self.softmax_scale = self.index_head_dim**-0.5
        self.tp_group = tp_group
        self.cp_group = cp_group
        q_lora_rank = config.q_lora_rank if config.q_lora_rank is not None else config.hidden_size

        self.linear_wq_b = TELinear(
            q_lora_rank,
            self.index_n_heads * self.index_head_dim,
            config=config,
            init_method=config.init_method,
            bias=False,
            skip_bias_add=False,
            skip_weight_param_allocation=False,
            parallel_mode="duplicated",
        )
        self.linear_weights_proj = TELinear(
            config.hidden_size,
            self.index_n_heads,
            config=config,
            init_method=config.init_method,
            bias=False,
            skip_bias_add=False,
            skip_weight_param_allocation=False,
            parallel_mode="duplicated",
        )
        if owns_k:
            self.linear_wk = nn.Linear(head_dim, self.index_head_dim, bias=False, dtype=torch.bfloat16)
            self.k_norm = RMSNorm(self.index_head_dim, config.layernorm_epsilon)
            mark_keep_in_fp32(self.k_norm.weight)
        indexer_replay_manager.register_to_module(
            self, "indexer_replay", stream_idx=sorted(config.v41_index_source_layer_ids).index(layer_id)
        )

    @torch.no_grad()
    def index_keys(self, latent: torch.Tensor, freqs_cis: torch.Tensor) -> torch.Tensor:
        k = self.k_norm(F.linear(latent, self.linear_wk.weight)).clone()
        apply_rotary_emb(k[..., -self.rope_head_dim :], freqs_cis)
        return fake_quant_fp4(k)

    def _project_q_and_weights(
        self, x: torch.Tensor, qr: torch.Tensor, freqs_cis: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, seqlen, _ = x.shape
        rd = self.rope_head_dim
        q, _ = self.linear_wq_b(qr)
        q = q.view(bsz, seqlen, self.index_n_heads, self.index_head_dim).clone()
        apply_rotary_emb(q[..., -rd:], freqs_cis)
        q = fake_quant_fp4(q)
        weights, _ = self.linear_weights_proj(x)
        weights = weights * (self.softmax_scale * self.index_n_heads**-0.5)
        return q, weights

    def _run_select(
        self,
        q: torch.Tensor,
        index_k: torch.Tensor,
        weights: torch.Tensor,
        compress_lens: torch.Tensor,
        candidates: torch.Tensor | None,
        doc_starts_compressed: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        backend = _resolve_topk_backend(self.topk_backend, q.device)
        topk_fn = indexer_replay_manager.get_topk_fn(get_dsa_topk_fn(backend), return_probs=False)
        return indexer_select(
            q,
            index_k,
            weights,
            compress_lens,
            candidates,
            is_candidate_source=self.is_candidate_source,
            uses_candidates=self.uses_candidates,
            candidate_topk_blocks=self.candidate_topk_blocks,
            candidate_block_size=self.candidate_block_size,
            topk=self.index_topk,
            topk_fn=topk_fn,
            canonical_topk=backend == "canonical",
            allow_deep_select=backend == "torch"
            and (not indexer_replay_manager.enabled or indexer_replay_manager.stage == "fallthrough"),
            query_chunk=INDEXER_QUERY_CHUNK,
            doc_starts_compressed=doc_starts_compressed,
        )

    @torch.no_grad()
    def forward(
        self,
        x: torch.Tensor,
        qr: torch.Tensor,
        index_k: torch.Tensor,
        freqs_cis: torch.Tensor,
        compress_lens: torch.Tensor,
        candidates: torch.Tensor | None,
        doc_starts_compressed: torch.Tensor | None = None,
        cu_seqlens: torch.Tensor | None = None,
    ):
        bsz, seqlen, _ = x.shape
        tp_size = dist.get_world_size(self.tp_group) if self.tp_group is not None and dist.is_initialized() else 1
        cp_size = dist.get_world_size(self.cp_group) if self.cp_group is not None and dist.is_initialized() else 1
        replay_active = indexer_replay_manager.enabled and indexer_replay_manager.stage != "fallthrough"

        use_tp = _tp_shard_enabled() and tp_size > 1 and not replay_active and seqlen >= tp_size and seqlen % tp_size == 0
        use_cp = _cp_balance_enabled() and cp_size > 1 and not replay_active

        # Check whether CP causal row balancing lowers peak causal cost.
        cp_plan = None
        if use_cp:
            cp_rank = dist.get_rank(self.cp_group)
            cp_plan = plan_causal_row_balance(
                (seqlen * cp_size,), cp_rank=cp_rank, cp_size=cp_size, device=x.device
            )

        # Case 1: Combined TP zigzag sharding + CP causal row balancing (perfect 1.00x balance across CP*TP,
        # 1/TP compute & HBM for q/weights projection, and 1/TP inter-node CP exchange volume!).
        if cp_plan is not None and use_tp and seqlen % (2 * tp_size) == 0:
            tp_rank = dist.get_rank(self.tp_group)
            cp_rank = dist.get_rank(self.cp_group)
            partner = cp_size - 1 - cp_rank
            half = seqlen // 2
            c = half // tp_size
            a_s, a_e = tp_rank * c, (tp_rank + 1) * c
            b_s = half + (tp_size - 1 - tp_rank) * c
            b_e = b_s + c

            x_sub = torch.cat([x[:, a_s:a_e], x[:, b_s:b_e]], dim=1)
            qr_sub = torch.cat([qr[:, a_s:a_e], qr[:, b_s:b_e]], dim=1)
            f_sub = torch.cat([freqs_cis[a_s:a_e], freqs_cis[b_s:b_e]], dim=0)
            q_sub, w_sub = self._project_q_and_weights(x_sub, qr_sub, f_sub)

            q_a, q_b_send = q_sub[:, :c], q_sub[:, c:]
            w_a, w_b_send = w_sub[:, :c], w_sub[:, c:]
            q_b_recv = _exchange_with_cp_partner(q_b_send.transpose(0, 1), partner, cp_size, self.cp_group).transpose(0, 1)
            w_b_recv = _exchange_with_cp_partner(w_b_send.transpose(0, 1), partner, cp_size, self.cp_group).transpose(0, 1)

            q_score = torch.cat([q_a, q_b_recv], dim=1)
            w_score = torch.cat([w_a, w_b_recv], dim=1)

            pos_a = torch.arange(cp_rank * seqlen + a_s, cp_rank * seqlen + a_e, device=x.device)
            pos_b_recv = torch.arange(partner * seqlen + b_s, partner * seqlen + b_e, device=x.device)
            pos_score = torch.cat([pos_a, pos_b_recv], dim=0)
            lens_score = (pos_score + 1) // self.compress_ratio
            starts_score = None
            if cu_seqlens is not None and cu_seqlens.numel() > 2:
                from miles.backends.training_utils.data.dsv41_doc_packing import doc_starts_at_positions_gpu

                starts_score = (
                    doc_starts_at_positions_gpu(cu_seqlens.to(device=x.device), pos_score) // self.compress_ratio
                ).to(torch.int32)

            cand_score = None
            if self.uses_candidates:
                assert candidates is not None
                c_a = candidates[:, a_s:a_e]
                c_b_send = candidates[:, b_s:b_e]
                c_b_recv = _exchange_with_cp_partner(
                    c_b_send.transpose(0, 1), partner, cp_size, self.cp_group
                ).transpose(0, 1)
                cand_score = torch.cat([c_a, c_b_recv], dim=1)

            idx_score, cand_out = self._run_select(
                q_score, index_k, w_score, lens_score, cand_score, doc_starts_compressed=starts_score
            )

            idx_score_i32 = idx_score.to(torch.int32)
            idx_a = idx_score_i32[:, :c]
            idx_b_mine = _exchange_with_cp_partner(
                idx_score_i32[:, c:].transpose(0, 1), partner, cp_size, self.cp_group
            ).transpose(0, 1)
            idx_full = _all_gather_tp_zigzag(idx_a, idx_b_mine, self.tp_group).to(torch.int64)

            if self.is_candidate_source:
                assert cand_out is not None
                cand_a = cand_out[:, :c]
                cand_b_mine = _exchange_with_cp_partner(
                    cand_out[:, c:].transpose(0, 1), partner, cp_size, self.cp_group
                ).transpose(0, 1)
                cand_full = _all_gather_tp_zigzag(cand_a, cand_b_mine, self.tp_group)
                return idx_full, cand_full
            return idx_full, candidates

        # Case 2: CP causal row balancing (TP=1 or seqlen not divisible by 2*TP).
        if cp_plan is not None:
            q, weights = self._project_q_and_weights(x, qr, freqs_cis)
            send_list = [q.transpose(0, 1).detach().contiguous(), weights.transpose(0, 1).detach().contiguous()]
            if self.uses_candidates:
                assert candidates is not None
                send_list.append(candidates.transpose(0, 1).detach().contiguous())
            exchange = send_rows_to_scorers(send_list, cp_plan, self.cp_group)
            recvd = exchange.wait()
            q_score = recvd[0].transpose(0, 1)
            w_score = recvd[1].transpose(0, 1)
            cand_score = recvd[2].transpose(0, 1) if self.uses_candidates else None
            lens_score = (exchange.scored_positions + 1) // self.compress_ratio
            starts_score = None
            if cu_seqlens is not None and cu_seqlens.numel() > 2:
                from miles.backends.training_utils.data.dsv41_doc_packing import doc_starts_at_positions_gpu

                starts_score = (
                    doc_starts_at_positions_gpu(cu_seqlens.to(device=x.device), exchange.scored_positions)
                    // self.compress_ratio
                ).to(torch.int32)

            num_scored = q_score.size(1)
            if use_tp and num_scored >= tp_size and num_scored % tp_size == 0:
                tp_rank = dist.get_rank(self.tp_group)
                c = num_scored // tp_size
                s0, s1 = tp_rank * c, (tp_rank + 1) * c
                idx_part, cand_part = self._run_select(
                    q_score[:, s0:s1],
                    index_k,
                    w_score[:, s0:s1],
                    lens_score[s0:s1],
                    cand_score[:, s0:s1] if cand_score is not None else None,
                    doc_starts_compressed=starts_score[s0:s1] if starts_score is not None else None,
                )
                idx_score = _all_gather_tp_contiguous(idx_part.to(torch.int32), self.tp_group)
                cand_out = (
                    _all_gather_tp_contiguous(cand_part, self.tp_group) if self.is_candidate_source else None
                )
            else:
                idx_score, cand_out = self._run_select(
                    q_score, index_k, w_score, lens_score, cand_score, doc_starts_compressed=starts_score
                )
                idx_score = idx_score.to(torch.int32)

            idx_full = exchange.return_to_owners(idx_score, dim=1).to(torch.int64)
            if self.is_candidate_source:
                assert cand_out is not None
                cand_full = exchange.return_to_owners(cand_out, dim=1)
                return idx_full, cand_full
            return idx_full, candidates

        # Case 3: TP-only sharding (CP=1 or CP balance disabled).
        if use_tp:
            tp_rank = dist.get_rank(self.tp_group)
            if seqlen % (2 * tp_size) == 0:
                half = seqlen // 2
                c = half // tp_size
                a_s, a_e = tp_rank * c, (tp_rank + 1) * c
                b_s = half + (tp_size - 1 - tp_rank) * c
                b_e = b_s + c
                x_sub = torch.cat([x[:, a_s:a_e], x[:, b_s:b_e]], dim=1)
                qr_sub = torch.cat([qr[:, a_s:a_e], qr[:, b_s:b_e]], dim=1)
                f_sub = torch.cat([freqs_cis[a_s:a_e], freqs_cis[b_s:b_e]], dim=0)
                lens_sub = torch.cat([compress_lens[a_s:a_e], compress_lens[b_s:b_e]], dim=0)
                starts_sub = (
                    torch.cat([doc_starts_compressed[a_s:a_e], doc_starts_compressed[b_s:b_e]], dim=0)
                    if doc_starts_compressed is not None
                    else None
                )
                cand_sub = (
                    torch.cat([candidates[:, a_s:a_e], candidates[:, b_s:b_e]], dim=1)
                    if self.uses_candidates and candidates is not None
                    else None
                )
                q_sub, w_sub = self._project_q_and_weights(x_sub, qr_sub, f_sub)
                idx_sub, cand_out = self._run_select(
                    q_sub, index_k, w_sub, lens_sub, cand_sub, doc_starts_compressed=starts_sub
                )
                idx_sub_i32 = idx_sub.to(torch.int32)
                idx_full = _all_gather_tp_zigzag(idx_sub_i32[:, :c], idx_sub_i32[:, c:], self.tp_group).to(torch.int64)
                if self.is_candidate_source:
                    assert cand_out is not None
                    cand_full = _all_gather_tp_zigzag(cand_out[:, :c], cand_out[:, c:], self.tp_group)
                    return idx_full, cand_full
                return idx_full, candidates

            c = seqlen // tp_size
            s0, s1 = tp_rank * c, (tp_rank + 1) * c
            q_sub, w_sub = self._project_q_and_weights(x[:, s0:s1], qr[:, s0:s1], freqs_cis[s0:s1])
            cand_sub = candidates[:, s0:s1] if self.uses_candidates and candidates is not None else None
            starts_sub = doc_starts_compressed[s0:s1] if doc_starts_compressed is not None else None
            idx_sub, cand_out = self._run_select(
                q_sub, index_k, w_sub, compress_lens[s0:s1], cand_sub, doc_starts_compressed=starts_sub
            )
            idx_full = _all_gather_tp_contiguous(idx_sub.to(torch.int32), self.tp_group).to(torch.int64)
            if self.is_candidate_source:
                assert cand_out is not None
                cand_full = _all_gather_tp_contiguous(cand_out, self.tp_group)
                return idx_full, cand_full
            return idx_full, candidates

        # Case 4: Unsharded, unbalanced baseline.
        q, weights = self._project_q_and_weights(x, qr, freqs_cis)
        return self._run_select(
            q, index_k, weights, compress_lens, candidates, doc_starts_compressed=doc_starts_compressed
        )
