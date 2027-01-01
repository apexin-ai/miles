"""Leakage-free Multi-Document Packing Core for DeepSeek-V4.1 (DSA + Indexer + Compressor + Engram + RoPE).

Provides 100% distribution-agnostic, bit-exact multi-document packing primitives:
  1. `pack_documents_ffd_aligned`: FFD bin packing where every packed document is padded to
     `doc_align` (a multiple of `compress_ratio`, default 2) so `DeepSeekV41Compressor`'s
     adjacent-pair `(2g, 2g+1)` compression NEVER straddles a document boundary.
  2. `build_packed_doc_metadata`: From `cu_seqlens` (padded doc boundaries) and `real_lengths`,
     computes `doc_ids`, `doc_pos_ids` (resets to 0 at each doc boundary for RoPE & Engram),
     `doc_starts`, `doc_starts_compressed`, `compress_lens` (for `DeepSeekV41Indexer`
     `cu_seqlen_ks` / `cu_seqlen_ke`), and `valid_token_mask`.
  3. `mask_window_topk_for_packed_docs`: Masks out any sliding-window index `< doc_start[q]`
     to `-1` so `SparseAttentionForwardSm103ZeroPad` / `FlashAttentionDSABackwardSm100` achieve
     0.000000 cross-document attention leakage with ZERO CUDA kernel changes.
  4. `compute_packed_engram_hashes`: Bit-exact multi-doc Engram n-gram hashing resetting at
     every document boundary (`doc_pos_ids < shift`).
  5. `mask_packed_loss_for_doc_boundaries`: Masks final token of each document and inter-doc
     alignment pad tokens to 0 in `loss_mask` so next-token CE never crosses document boundaries.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import os

import torch
import torch.nn.functional as F


def is_doc_packing_enabled() -> bool:
    """Return True when opt-in leakage-free multi-document packing (`MILES_DSV41_DOC_PACKING=1`) is enabled."""
    return os.environ.get("MILES_DSV41_DOC_PACKING", "0").strip().lower() in ("1", "true", "yes", "on")


def get_doc_packing_max_tokens() -> int:
    """Optional upper bound (total packed tokens per multi-doc bin) via `MILES_DSV41_DOC_PACKING_MAX_TOKENS`.

    Default `0` uses the full CP tier capacity (`cp * max_tokens_per_gpu`).
    Setting e.g. `262144` or `327680` under `MIN_CP=8` packs short docs into the golden
    `S_local=32K-48K` compute-efficient range while keeping ~35-45 waves (small PP bubble)
    and never inflating 1M HBM/PCIe spikes; single docs exceeding this cap remain untouched solo bins.
    """
    raw = os.environ.get("MILES_DSV41_DOC_PACKING_MAX_TOKENS", "0").strip()
    if not raw:
        return 0
    return max(0, int(raw))


def get_doc_packing_align(compress_ratio: int = 2, candidate_block_size: int = 8) -> int:
    """Per-document alignment multiple for leakage-free packing.

    Default `max(2, compress_ratio * candidate_block_size) = 16` guarantees BOTH:
      - Zero cross-document Compressor pair straddling (`compress_ratio=2`);
      - 100% bit-exact Indexer candidate-block boundary alignment (`candidate_block_size=8`)
        at negligible overhead (~7.5 pad tokens avg per doc).
    Override via `MILES_DSV41_DOC_PACKING_ALIGN` (must be a multiple of `compress_ratio`).
    """
    ratio = max(1, int(compress_ratio))
    default_align = max(2, ratio * max(1, int(candidate_block_size)))
    raw = os.environ.get("MILES_DSV41_DOC_PACKING_ALIGN", "").strip()
    if not raw:
        return default_align
    val = max(ratio, int(raw))
    return ((val + ratio - 1) // ratio) * ratio


@dataclass(frozen=True)
class PackedDocBin:
    """One packed sequence bin holding >= 1 aligned single documents."""

    sample_indices: tuple[int, ...]
    real_lengths: tuple[int, ...]
    padded_lengths: tuple[int, ...]
    cu_seqlens: tuple[int, ...]  # length = len(sample_indices) + 1
    total_padded_tokens: int


@dataclass(frozen=True)
class PackedDocMetadata:
    """Per-token metadata guaranteeing zero cross-document leakage across all DSv4.1 ops."""

    cu_seqlens: torch.Tensor  # [D + 1] int32
    doc_ids: torch.Tensor  # [S] int32
    doc_starts: torch.Tensor  # [S] int32
    doc_pos_ids: torch.Tensor  # [S] int32 (0..L_d-1 per doc, for RoPE & Engram)
    doc_starts_compressed: torch.Tensor  # [S] int32 (doc_starts // compress_ratio, Indexer ks)
    compress_lens: torch.Tensor  # [S] int32 ((global_pos + 1) // compress_ratio, Indexer ke)
    valid_token_mask: torch.Tensor  # [S] bool (False on inter-doc alignment pad tokens)


def align_up(n: int, mult: int) -> int:
    m = max(1, int(mult))
    return ((int(n) + m - 1) // m) * m


def pack_documents_ffd_aligned(
    lengths: Sequence[int],
    *,
    max_tokens: int,
    doc_align: int = 2,
    max_docs_per_bin: int | None = None,
) -> list[PackedDocBin]:
    """Pack variable-length documents via First-Fit Decreasing with per-doc `doc_align` alignment.

    Padding each document to a multiple of `doc_align` (e.g., `compress_ratio=2`) guarantees that
    `DeepSeekV41Compressor`'s 2-to-1 adjacent pairing NEVER mixes tokens from different documents.
    Any single document whose aligned length exceeds `max_tokens` is placed solo in its own bin.
    """
    if max_tokens <= 0:
        raise ValueError(f"max_tokens must be > 0, got {max_tokens}")
    if doc_align < 1:
        raise ValueError(f"doc_align must be >= 1, got {doc_align}")
    if not lengths:
        return []

    indexed = sorted(
        [(idx, int(raw_l), align_up(int(raw_l), doc_align)) for idx, raw_l in enumerate(lengths)],
        key=lambda t: (-t[2], t[0]),
    )

    raw_bins: list[list[tuple[int, int, int]]] = []
    bin_loads: list[int] = []

    for item in indexed:
        _, _, pad_l = item
        placed = False
        for b_idx, load in enumerate(bin_loads):
            if load + pad_l <= max_tokens and (
                max_docs_per_bin is None or len(raw_bins[b_idx]) < max_docs_per_bin
            ):
                raw_bins[b_idx].append(item)
                bin_loads[b_idx] = load + pad_l
                placed = True
                break
        if not placed:
            raw_bins.append([item])
            bin_loads.append(pad_l)

    out: list[PackedDocBin] = []
    for rb in raw_bins:
        cu = [0]
        for _, _, pad_l in rb:
            cu.append(cu[-1] + pad_l)
        out.append(
            PackedDocBin(
                sample_indices=tuple(t[0] for t in rb),
                real_lengths=tuple(t[1] for t in rb),
                padded_lengths=tuple(t[2] for t in rb),
                cu_seqlens=tuple(cu),
                total_padded_tokens=cu[-1],
            )
        )
    return out


def build_packed_doc_metadata(
    cu_seqlens: Sequence[int] | torch.Tensor,
    real_lengths: Sequence[int] | None = None,
    *,
    total_seq_len: int | None = None,
    compress_ratio: int = 2,
    device: torch.device | str | None = None,
) -> PackedDocMetadata:
    """Build per-token boundary metadata for RoPE, Sliding Window, Compressor, Indexer, and Engram."""
    cu_list = [int(x) for x in (cu_seqlens.tolist() if isinstance(cu_seqlens, torch.Tensor) else cu_seqlens)]
    if len(cu_list) < 2 or cu_list[0] != 0:
        raise ValueError(f"Invalid cu_seqlens: {cu_list}")
    ratio = max(1, int(compress_ratio))
    for i in range(len(cu_list) - 1):
        seg_len = cu_list[i + 1] - cu_list[i]
        if seg_len <= 0:
            raise ValueError(f"Non-positive document span in cu_seqlens at doc {i}: {cu_list}")
        if ratio > 1 and (cu_list[i] % ratio != 0 or cu_list[i + 1] % ratio != 0):
            raise ValueError(
                f"Document boundary [{cu_list[i]}, {cu_list[i + 1]}) not divisible by compress_ratio={ratio}"
            )

    seq_len = int(total_seq_len) if total_seq_len is not None else cu_list[-1]
    if seq_len < cu_list[-1]:
        raise ValueError(f"total_seq_len ({seq_len}) < cu_seqlens[-1] ({cu_list[-1]})")

    dev = torch.device(device) if device is not None else torch.device("cpu")
    cu_t = torch.tensor(cu_list, dtype=torch.int32, device=dev)
    doc_ids = torch.zeros(seq_len, dtype=torch.int32, device=dev)
    doc_starts = torch.zeros(seq_len, dtype=torch.int32, device=dev)
    doc_pos_ids = torch.zeros(seq_len, dtype=torch.int32, device=dev)
    valid_mask = torch.zeros(seq_len, dtype=torch.bool, device=dev)

    n_docs = len(cu_list) - 1
    if real_lengths is not None and len(real_lengths) != n_docs:
        raise ValueError(f"real_lengths len ({len(real_lengths)}) != num docs ({n_docs})")

    for d in range(n_docs):
        s, e = cu_list[d], cu_list[d + 1]
        rl = int(real_lengths[d]) if real_lengths is not None else (e - s)
        if rl > (e - s) or rl < 0:
            raise ValueError(f"Doc {d} real_length={rl} outside padded span {e - s}")
        doc_ids[s:e] = d
        doc_starts[s:e] = s
        doc_pos_ids[s:e] = torch.arange(e - s, dtype=torch.int32, device=dev)
        valid_mask[s : s + rl] = True

    if seq_len > cu_list[-1]:
        # Trailing bin padding forms a masked tail segment starting at cu_list[-1]
        tail_s = cu_list[-1]
        doc_ids[tail_s:seq_len] = n_docs
        doc_starts[tail_s:seq_len] = tail_s
        doc_pos_ids[tail_s:seq_len] = torch.arange(seq_len - tail_s, dtype=torch.int32, device=dev)

    global_pos = torch.arange(seq_len, dtype=torch.int32, device=dev)
    doc_starts_compressed = doc_starts // ratio
    # Compress length is global exclusive upper bound (same as single-doc `(q_pos + 1) // ratio`),
    # paired with `row_starts = doc_starts_compressed` so Indexer scores strictly [ks, ke).
    compress_lens = (global_pos + 1) // ratio

    return PackedDocMetadata(
        cu_seqlens=cu_t,
        doc_ids=doc_ids,
        doc_starts=doc_starts,
        doc_pos_ids=doc_pos_ids,
        doc_starts_compressed=doc_starts_compressed,
        compress_lens=compress_lens,
        valid_token_mask=valid_mask,
    )


def mask_window_topk_for_packed_docs(
    q_positions: torch.Tensor,
    doc_starts: torch.Tensor,
    *,
    window_size: int,
    kv_global_offset: int = 0,
    bsz: int = 1,
) -> torch.Tensor:
    """Compute sliding-window `topk_idxs [B, S_q, W]` strictly masked to `-1` across doc boundaries.

    Places valid indices ascending first and `-1` padding at the tail — bit-for-bit identical to
    `get_window_topk_idxs_cp` and `get_window_topk_idxs_cp_halo` on single-document sequences.
    """
    q_pos = q_positions.to(torch.int64)
    d_start = doc_starts.to(torch.int64)
    win_start = torch.maximum(q_pos - int(window_size) + 1, d_start).unsqueeze(-1)  # [S_q, 1]
    offs = torch.arange(int(window_size), device=q_pos.device, dtype=torch.int64).unsqueeze(0)  # [1, W]
    global_k = win_start + offs  # [S_q, W]
    local_k = global_k - int(kv_global_offset)
    valid = (global_k >= d_start.unsqueeze(-1)) & (global_k <= q_pos.unsqueeze(-1)) & (local_k >= 0)
    idxs = torch.where(valid, local_k, torch.full_like(local_k, -1)).to(torch.int32)
    return idxs.unsqueeze(0).expand(bsz, -1, -1).contiguous()


def compute_packed_engram_hashes(
    input_ids: torch.Tensor,
    doc_pos_ids: torch.Tensor,
    *,
    token_map: torch.Tensor,
    pad_id: int,
    multipliers: torch.Tensor,
    primes: torch.Tensor,
    offsets: torch.Tensor,
    max_ngram_size: int,
) -> torch.Tensor:
    """Bit-exact multi-doc Engram n-gram hashing resetting cleanly at every document boundary."""
    batch, seqlen = input_ids.shape
    compressed = token_map[input_ids]
    global_pos = torch.arange(seqlen, device=input_ids.device, dtype=torch.int64).expand(batch, seqlen)
    dpos = doc_pos_ids.to(device=input_ids.device, dtype=torch.int64).view(1, seqlen).expand(batch, seqlen)
    tokens: list[torch.Tensor] = []
    blocked = torch.zeros_like(global_pos, dtype=torch.bool)
    for shift in range(max_ngram_size):
        source = compressed.gather(1, (global_pos - shift).clamp_min(0))
        blocked = blocked | (dpos < shift) | (source == -1)
        tokens.append(torch.where(blocked, pad_id, source))
    tok_stack = torch.stack(tokens, dim=-1)
    products = tok_stack * multipliers
    rolling = products[..., 0]
    hashes: list[torch.Tensor] = []
    for i in range(1, max_ngram_size):
        rolling = torch.bitwise_xor(rolling, products[..., i])
        hashes.append(rolling.unsqueeze(-1) % primes[i - 1])
    return torch.cat(hashes, dim=-1) + offsets


def mask_packed_loss_for_doc_boundaries(
    loss_mask: torch.Tensor,
    cu_seqlens: Sequence[int] | torch.Tensor,
    real_lengths: Sequence[int] | None = None,
) -> torch.Tensor:
    """Zero out cross-document boundary prediction positions & alignment pad positions in `loss_mask`.

    In causal next-token prediction where logit `t` predicts token `t + 1`, logit at
    `doc_start + real_len - 1` would predict either an alignment pad token or token 0 of the
    next document — zeroing `[doc_start + real_len - 1 : doc_end)` guarantees bit-exact CE loss.
    """
    out = loss_mask.clone()
    cu_list = [int(x) for x in (cu_seqlens.tolist() if isinstance(cu_seqlens, torch.Tensor) else cu_seqlens)]
    seq_len = out.shape[-1]
    n_docs = len(cu_list) - 1
    for d in range(n_docs):
        s, e = cu_list[d], cu_list[d + 1]
        rl = int(real_lengths[d]) if real_lengths is not None else (e - s)
        # Position (s + rl - 1) predicts token (s + rl), which is pad or next doc's token 0
        cut = min(seq_len, max(s, s + rl - 1))
        if cut < min(seq_len, e):
            out[..., cut : min(seq_len, e)] = 0
    if cu_list[-1] < seq_len:
        out[..., cu_list[-1] :] = 0
    return out


def build_packed_doc_metadata_gpu(
    cu_seqlens: torch.Tensor,
    total_seq_len: int,
    *,
    compress_ratio: int = 2,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Zero-sync pure-device `(doc_starts, doc_pos_ids, doc_starts_compressed)` via `torch.searchsorted`.

    Avoids any GPU->CPU `.tolist()` synchronization while handling arbitrary trailing padding
    past `cu_seqlens[-1]`. Every returned tensor has shape `[total_seq_len]` int32 on `cu_seqlens.device`.
    """
    dev = cu_seqlens.device
    cu = cu_seqlens.to(dtype=torch.int32).contiguous()
    ratio = max(1, int(compress_ratio))
    global_pos = torch.arange(int(total_seq_len), dtype=torch.int32, device=dev)
    # `searchsorted(cu, global_pos, right=True) - 1` finds largest `d` with `cu[d] <= global_pos`.
    # For positions >= cu[-1] (trailing bin padding), clamps to last boundary `cu[-1]` so pad tokens
    # form an isolated tail segment starting at `cu[-1]`.
    idx = (torch.searchsorted(cu, global_pos, right=True) - 1).clamp(min=0, max=cu.numel() - 1)
    doc_starts = cu[idx]
    doc_pos_ids = (global_pos - doc_starts).clamp(min=0)
    doc_starts_compressed = doc_starts // ratio
    return doc_starts, doc_pos_ids, doc_starts_compressed


def doc_starts_at_positions_gpu(
    cu_seqlens: torch.Tensor,
    positions: torch.Tensor,
    *,
    compress_ratio: int = 1,
) -> torch.Tensor:
    """Zero-sync lookup of `doc_start // compress_ratio` at arbitrary global token `positions`."""
    cu = cu_seqlens.to(device=positions.device, dtype=torch.int32).contiguous()
    pos32 = positions.to(dtype=torch.int32)
    idx = (torch.searchsorted(cu, pos32, right=True) - 1).clamp(min=0, max=cu.numel() - 1)
    starts = cu[idx]
    ratio = max(1, int(compress_ratio))
    return starts // ratio if ratio > 1 else starts


def pack_bshd_batch_documents(
    tokens_list: Sequence[torch.Tensor],
    loss_masks_list: Sequence[torch.Tensor],
    total_lengths: Sequence[int],
    response_lengths: Sequence[int],
    *,
    doc_align: int = 2,
    pad_token_id: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, list[int], list[int]]:
    """Concatenate multiple single-doc samples into ONE `B=1` aligned packed sequence with zero cross-doc loss leak.

    Returns `(packed_tokens, packed_response_loss_mask, cu_seqlens, real_lengths)`:
      - `packed_tokens`: `[L_pack]` long tensor (each doc right-padded to `doc_align`, e.g. `compress_ratio=2`).
      - `packed_response_loss_mask`: `[L_pack - 1]` int tensor aligned to `total_length=L_pack, response_length=L_pack - 1`
        so standard `sft_loss` / `chunked_lm_head` / `slice_response_mask_for_sub_cp` work unmodified:
        index `p` weights logit `p` predicting token `p + 1`, and is guaranteed `0` for `p = cu_d + real_d - 1`
        (last token of doc `d`), all inter-doc alignment pad tokens, and all prompt tokens!
      - `cu_seqlens`: `[0, a_0, a_0 + a_1, ..., L_pack]` (all divisible by `doc_align`).
      - `real_lengths`: `[r_0, r_1, ...]`.
    """
    assert len(tokens_list) == len(loss_masks_list) == len(total_lengths) == len(response_lengths)
    assert len(tokens_list) >= 1
    dev = tokens_list[0].device
    tok_dtype = tokens_list[0].dtype
    mask_dtype = loss_masks_list[0].dtype

    aligned_toks: list[torch.Tensor] = []
    cu_seqlens: list[int] = [0]
    real_lengths: list[int] = []
    for t, tl in zip(tokens_list, total_lengths, strict=True):
        rl = int(tl)
        al = align_up(rl, doc_align)
        t_slice = t[:rl]
        if al > rl:
            t_slice = F.pad(t_slice, (0, al - rl), value=pad_token_id)
        aligned_toks.append(t_slice)
        cu_seqlens.append(cu_seqlens[-1] + al)
        real_lengths.append(rl)

    packed_tokens = torch.cat(aligned_toks, dim=0).to(device=dev, dtype=tok_dtype)
    total_pack = int(packed_tokens.size(0))
    # `prompt_length = 1, response_length = total_pack - 1` -> mask[t - 1] scores prediction of token `t` (t >= 1).
    packed_resp_mask = torch.zeros((max(total_pack - 1, 1),), dtype=mask_dtype, device=dev)
    for d_idx, (lm, rl, resp_l) in enumerate(zip(loss_masks_list, real_lengths, response_lengths, strict=True)):
        s = cu_seqlens[d_idx]
        prompt_l = rl - int(resp_l)
        # Token index `t` inside doc `d` runs from `s + prompt_l` to `s + rl - 1`.
        # Predicting token `t` uses logit `p = t - 1`; token `s` (first token of doc `d`) has NO valid
        # intra-doc predecessor so `t` MUST be `>= s + 1` (i.e. skip lm[0] if prompt_l == 0).
        skip = 1 if prompt_l <= 0 else 0
        t_start = s + prompt_l + skip
        t_end = s + rl
        if t_end > t_start:
            src_m = lm[skip : skip + (t_end - t_start)].to(device=dev, dtype=mask_dtype)
            packed_resp_mask[t_start - 1 : t_end - 1] = src_m

    return packed_tokens, packed_resp_mask, cu_seqlens, real_lengths


def build_packed_sample_inv_denominators(
    loss_masks_list: Sequence[torch.Tensor],
    total_lengths: Sequence[int],
    response_lengths: Sequence[int],
    cu_seqlens: Sequence[int],
    real_lengths: Sequence[int],
    total_pack: int,
    *,
    denominators: Sequence[torch.Tensor] | None = None,
) -> torch.Tensor:
    """Build per-token float32 inverse denominators ``[total_pack - 1]`` for packed per-sample weighting.

    For each packed document ``d``, every position in its response span ``[t_start - 1 : t_end - 1]``
    receives ``1 / max(denom_d, 1)`` (where ``denom_d`` is ``denominators[d]`` if supplied, else
    ``loss_masks_list[d].sum()`` computed over the full unsplit doc ``d``). Positions outside any
    document's response span (prompts, alignment pads, final doc-boundary tokens) receive ``0.0``.

    Multiplying any (possibly RS/TIS-modified) packed response mask ``m_pack`` elementwise by this
    tensor yields exact per-sample equal weights ``m_{d,t} / max(denom_d, 1)`` for every document ``d``.
    """
    assert len(loss_masks_list) == len(total_lengths) == len(response_lengths) == len(real_lengths)
    assert len(cu_seqlens) == len(loss_masks_list) + 1
    dev = loss_masks_list[0].device
    inv_denoms = torch.zeros((max(int(total_pack) - 1, 1),), dtype=torch.float32, device=dev)
    for d_idx, (lm, rl, resp_l) in enumerate(zip(loss_masks_list, real_lengths, response_lengths, strict=True)):
        s = int(cu_seqlens[d_idx])
        rl_i = int(rl)
        prompt_l = rl_i - int(resp_l)
        skip = 1 if prompt_l <= 0 else 0
        t_start = s + prompt_l + skip
        t_end = s + rl_i
        if t_end > t_start:
            if denominators is not None:
                denom = denominators[d_idx].to(device=dev, dtype=torch.float32)
            else:
                denom = lm[skip : skip + (t_end - t_start)].to(device=dev, dtype=torch.float32).sum()
            inv_denoms[t_start - 1 : t_end - 1] = 1.0 / torch.clamp_min(denom, 1.0)
    return inv_denoms


def build_packed_sample_mean_weights(
    loss_masks_list: Sequence[torch.Tensor],
    total_lengths: Sequence[int],
    response_lengths: Sequence[int],
    cu_seqlens: Sequence[int],
    real_lengths: Sequence[int],
    total_pack: int,
    *,
    denominators: Sequence[torch.Tensor] | None = None,
) -> torch.Tensor:
    """Build per-token float32 weights ``[total_pack - 1]`` for exact per-sample equal-weight loss under packing.

    For each packed document ``d``, every supervised response token ``t`` receives weight
    ``m_{d,t} / max(N_d, 1)``, where ``N_d`` is computed over the FULL unsplit document ``d``
    before CP slicing (or taken from ``denominators[d]`` when supplied).
    Summing ``w_t * loss_t`` across all CP ranks reconstructs
    ``sum_d (1 / max(N_d, 1)) * sum_{t in d} m_{d,t} * loss_t`` bit-for-bit identically to
    unpacked per-sample equal-weight loss, regardless of CP degree or document length skew.
    """
    assert len(loss_masks_list) == len(total_lengths) == len(response_lengths) == len(real_lengths)
    assert len(cu_seqlens) == len(loss_masks_list) + 1
    dev = loss_masks_list[0].device
    packed_weights = torch.zeros((max(int(total_pack) - 1, 1),), dtype=torch.float32, device=dev)
    for d_idx, (lm, rl, resp_l) in enumerate(zip(loss_masks_list, real_lengths, response_lengths, strict=True)):
        s = int(cu_seqlens[d_idx])
        rl_i = int(rl)
        prompt_l = rl_i - int(resp_l)
        skip = 1 if prompt_l <= 0 else 0
        t_start = s + prompt_l + skip
        t_end = s + rl_i
        if t_end > t_start:
            src_m = lm[skip : skip + (t_end - t_start)].to(device=dev, dtype=torch.float32)
            if denominators is not None:
                denom = denominators[d_idx].to(device=dev, dtype=torch.float32)
            else:
                denom = src_m.sum()
            packed_weights[t_start - 1 : t_end - 1] = src_m / torch.clamp_min(denom, 1.0)
    return packed_weights


# Per-token response-aligned RL tensors carried in `batch` (stored in per-sample CP zigzag layout
# inside `rollout_data` and repacked into the single B=1 packed-doc CP zigzag layout).
PACKED_BSHD_PER_TOKEN_RL_KEYS: tuple[str, ...] = (
    "rollout_log_probs",
    "advantages",
    "returns",
    "log_probs",
    "ref_log_probs",
    "teacher_log_probs",
    "opd_reverse_kl",
    "values",
    "loss_weights",
)


def packed_doc_response_spans(
    cu_seqlens: Sequence[int] | torch.Tensor,
    response_length: int,
) -> list[tuple[int, int]]:
    """Return disjoint half-open ``(start, end)`` spans per packed document in ``[0, response_length)``.

    For a BSHD packed sequence of length ``L_pack`` with ``response_length = L_pack - 1``,
    every active response token of document ``d`` lies strictly inside
    ``[cu_seqlens[d], min(cu_seqlens[d + 1], response_length))``, and the returned spans form
    an exact disjoint partition of ``[0, response_length)``.
    """
    cu_list = [int(x) for x in (cu_seqlens.tolist() if isinstance(cu_seqlens, torch.Tensor) else cu_seqlens)]
    if len(cu_list) < 2 or cu_list[0] != 0:
        raise ValueError(f"Invalid packed cu_seqlens: {cu_list}")
    resp_len = int(response_length)
    return [
        (min(cu_list[d], resp_len), min(cu_list[d + 1], resp_len))
        for d in range(len(cu_list) - 1)
    ]


@torch.no_grad()
def pack_bshd_rl_per_token_tensors(
    per_key_tensors: dict[str, Sequence[torch.Tensor]],
    *,
    was_doc_packed: bool,
    orig_total_lengths: Sequence[int],
    orig_response_lengths: Sequence[int],
    orig_max_seq_lens: Sequence[int] | None,
    cu_seqlens: Sequence[int],
    packed_total_length: int,
    packed_response_length: int,
    packed_max_seqlen: int,
    qkv_format: str = "bshd",
) -> dict[str, list[torch.Tensor]]:
    """Pack and/or CP-reslice per-token response-aligned RL tensors into one B=1 BSHD sequence.

    Handles both:
      - Multi-document packing (``was_doc_packed=True``, ``D > 1`` docs concatenated along
        ``cu_seqlens`` into ``packed_total_length = L_pack``, ``packed_response_length = L_pack - 1``).
      - Solo-document dynamic-BSHD CP reslicing (``was_doc_packed=False``, ``D == 1`` when
        ``orig_max_seq_lens[0] != packed_max_seqlen`` under ``cp_size > 1``).

    Under ``cp_size == 1``, uses zero collectives. Under ``cp_size > 1``, batches all keys of the
    same ``(dtype, tail_shape)`` into ONE ``dist.all_reduce(..., SUM, group=cp_group)`` to reconstruct
    the full packed response tensors and re-slices them with ``slice_log_prob_with_cp`` to match
    ``get_log_probs_and_entropy`` / ``allgather_cp_redistribute`` bit-for-bit.
    """
    if not per_key_tensors:
        return {}

    import torch.distributed as dist

    from miles.backends.training_utils.data.context_parallel import (
        get_logits_and_tokens_offset_with_cp,
        slice_log_prob_with_cp,
    )
    from miles.backends.training_utils.parallel import get_parallel_state

    parallel_state = get_parallel_state()
    cp_size = parallel_state.cp.size
    n_docs = len(orig_total_lengths)
    assert len(orig_response_lengths) == n_docs

    if not was_doc_packed:
        assert n_docs == 1
        if cp_size == 1 or (orig_max_seq_lens is not None and int(orig_max_seq_lens[0]) == int(packed_max_seqlen)):
            return {k: list(v) for k, v in per_key_tensors.items()}

    if cp_size == 1:
        # Pure local packing, zero collectives.
        out: dict[str, list[torch.Tensor]] = {}
        for key, tensors in per_key_tensors.items():
            assert len(tensors) == n_docs, f"{key}: len={len(tensors)} != n_docs={n_docs}"
            first = tensors[0]
            tail_shape = tuple(first.shape[1:])
            packed = torch.zeros(
                (max(int(packed_response_length), 1), *tail_shape),
                dtype=first.dtype,
                device=first.device,
            )
            for d_idx, (t, rl, resp_l) in enumerate(
                zip(tensors, orig_total_lengths, orig_response_lengths, strict=True)
            ):
                s = int(cu_seqlens[d_idx])
                rl_i = int(rl)
                resp_i = int(resp_l)
                prompt_l = rl_i - resp_i
                skip = 1 if prompt_l <= 0 else 0
                t_start = s + prompt_l + skip
                t_end = s + rl_i
                if t_end > t_start:
                    packed[t_start - 1 : t_end - 1] = t[skip : skip + (t_end - t_start)].to(
                        device=first.device, dtype=first.dtype
                    )
            out[key] = [packed]
        return out

    assert orig_max_seq_lens is not None and len(orig_max_seq_lens) == n_docs, (
        "orig_max_seq_lens is required for CP > 1 BSHD RL tensor repacking"
    )
    cp_group = parallel_state.cp.group

    # Precompute each doc's local zigzag chunk mapping into [0, packed_response_length).
    doc_copy_specs: list[tuple[int, int, int, int, int]] = []
    # Each entry: (doc_idx, src_start, src_end, dst_start, dst_end)
    for d_idx in range(n_docs):
        tl_d = int(orig_total_lengths[d_idx])
        rl_d = int(orig_response_lengths[d_idx])
        msl_d = int(orig_max_seq_lens[d_idx])
        prompt_d = tl_d - rl_d
        _, _, logits_offset, _ = get_logits_and_tokens_offset_with_cp(
            tl_d, rl_d, qkv_format, msl_d
        )
        if was_doc_packed:
            s = int(cu_seqlens[d_idx])
            skip = 1 if prompt_d <= 0 else 0
            dst_base = s + prompt_d - 1
        else:
            skip = 0
            dst_base = 0

        local_cursor = 0
        for lo, hi in logits_offset:
            width = hi - lo
            if width <= 0:
                continue
            j_start = lo - (prompt_d - 1)
            j_end = hi - (prompt_d - 1)
            clip_start = max(j_start, skip)
            if j_end > clip_start:
                src_s = local_cursor + (clip_start - j_start)
                src_e = local_cursor + (j_end - j_start)
                dst_s = dst_base + clip_start
                dst_e = dst_base + j_end
                doc_copy_specs.append((d_idx, src_s, src_e, dst_s, dst_e))
            local_cursor += width

    # Group keys by (device, dtype, tail_shape) so all float32 1D RL tensors share ONE all_reduce.
    groups: dict[tuple, list[str]] = {}
    for key, tensors in per_key_tensors.items():
        assert len(tensors) == n_docs, f"{key}: len={len(tensors)} != n_docs={n_docs}"
        first = tensors[0]
        gkey = (first.device, first.dtype, tuple(first.shape[1:]))
        groups.setdefault(gkey, []).append(key)

    resp_buf_len = max(int(packed_response_length), 1)
    out = {}
    for (dev, dtype, tail_shape), keys in groups.items():
        stacked = torch.zeros(
            (len(keys), resp_buf_len, *tail_shape),
            dtype=dtype,
            device=dev,
        )
        for k_idx, key in enumerate(keys):
            tensors = per_key_tensors[key]
            for d_idx, src_s, src_e, dst_s, dst_e in doc_copy_specs:
                stacked[k_idx, dst_s:dst_e] = tensors[d_idx][src_s:src_e].to(device=dev, dtype=dtype)

        dist.all_reduce(stacked, op=dist.ReduceOp.SUM, group=cp_group)

        for k_idx, key in enumerate(keys):
            full_t = stacked[k_idx]
            if int(packed_response_length) == 0:
                full_t = full_t[:0]
            sliced = slice_log_prob_with_cp(
                full_t,
                int(packed_total_length),
                int(packed_response_length),
                qkv_format,
                int(packed_max_seqlen),
            )
            out[key] = [sliced]

    return out


def finalize_packed_bshd_rl_batch(batch: dict) -> None:
    """Execute any deferred CP-synchronized RL tensor repacking on the main thread (idempotent)."""
    meta = batch.pop("_pending_packed_rl_repack", None)
    if meta is None:
        return
    per_key = {
        k: batch[k]
        for k in PACKED_BSHD_PER_TOKEN_RL_KEYS
        if batch.get(k) is not None and len(batch[k]) > 0
    }
    if not per_key:
        return
    packed = pack_bshd_rl_per_token_tensors(
        per_key,
        was_doc_packed=meta["was_doc_packed"],
        orig_total_lengths=meta["orig_total_lengths"],
        orig_response_lengths=meta["orig_response_lengths"],
        orig_max_seq_lens=meta["orig_max_seq_lens"],
        cu_seqlens=meta["cu_seqlens"],
        packed_total_length=meta["packed_total_length"],
        packed_response_length=meta["packed_response_length"],
        packed_max_seqlen=meta["packed_max_seqlen"],
        qkv_format=meta["qkv_format"],
    )
    for k, v in packed.items():
        batch[k] = v


@torch.no_grad()
def unpack_bshd_packed_forward_outputs(
    res: dict[str, list[torch.Tensor]],
    meta: dict,
    *,
    qkv_format: str = "bshd",
) -> dict[str, list[torch.Tensor]]:
    """Unpack forward-only outputs (e.g. ref_log_probs, log_probs, values) from packed BSHD back to per-sample layout."""
    from miles.backends.training_utils.data.context_parallel import (
        all_gather_with_cp,
        slice_log_prob_with_cp,
    )
    from miles.backends.training_utils.parallel import get_parallel_state

    cp_size = get_parallel_state().cp.size
    was_doc_packed = bool(meta["was_doc_packed"])
    orig_total_lengths = meta["orig_total_lengths"]
    orig_response_lengths = meta["orig_response_lengths"]
    orig_max_seq_lens = meta["orig_max_seq_lens"]
    cu_seqlens = meta["cu_seqlens"]
    packed_total_length = int(meta["packed_total_length"])
    packed_response_length = int(meta["packed_response_length"])
    packed_max_seqlen = int(meta["packed_max_seqlen"])

    if not was_doc_packed and (
        cp_size == 1 or (orig_max_seq_lens is not None and int(orig_max_seq_lens[0]) == packed_max_seqlen)
    ):
        return res

    unpacked: dict[str, list[torch.Tensor]] = {}
    for key, values in res.items():
        assert len(values) == 1, f"Expected 1 packed tensor for {key}, got {len(values)}"
        packed_val = values[0]
        if cp_size > 1:
            full_packed = all_gather_with_cp(
                packed_val,
                packed_total_length,
                packed_response_length,
                qkv_format=qkv_format,
                max_seq_len=packed_max_seqlen,
            )
        else:
            full_packed = packed_val

        per_doc: list[torch.Tensor] = []
        for d_idx, (tl_d, rl_d) in enumerate(zip(orig_total_lengths, orig_response_lengths, strict=True)):
            tl_i = int(tl_d)
            rl_i = int(rl_d)
            if was_doc_packed:
                s = int(cu_seqlens[d_idx])
                prompt_d = tl_i - rl_i
                skip = 1 if prompt_d <= 0 else 0
                t_start = s + prompt_d + skip
                t_end = s + tl_i
                doc_full = torch.zeros(
                    (rl_i, *full_packed.shape[1:]),
                    dtype=full_packed.dtype,
                    device=full_packed.device,
                )
                if t_end > t_start:
                    doc_full[skip : skip + (t_end - t_start)] = full_packed[t_start - 1 : t_end - 1]
            else:
                doc_full = full_packed

            if cp_size > 1:
                msl_d = int(orig_max_seq_lens[d_idx]) if orig_max_seq_lens is not None else None
                doc_local = slice_log_prob_with_cp(doc_full, tl_i, rl_i, qkv_format, msl_d)
            else:
                doc_local = doc_full
            per_doc.append(doc_local)
        unpacked[key] = per_doc

    return unpacked
