"""Unit & carry-roundtrip regression tests for compact block-level DeepSeek-V4.1 indexer candidates."""

from __future__ import annotations

import math
import types

import pytest
import torch
import torch.nn.functional as F

from miles.kernels.attention.dsa.topk import get_dsa_topk_fn
from miles_plugins.models.deepseek_v4_1 import deepseek_v4_1 as dsv41_mod
from miles_plugins.models.deepseek_v4_1.ops import indexer as dsv41_idx


def _make_fake_logits_fn():
    def fake_indexer_logits(q_sbh, k_t, w_sb, row_starts, lens, clean_logits=True):
        q_bshd = q_sbh.permute(1, 0, 2, 3)
        k_bkd = k_t.permute(1, 0, 2)
        w_bsh = w_sb.permute(1, 0, 2)
        dot = torch.relu(torch.einsum("bshd,bkd->bshk", q_bshd, k_bkd))
        scores = torch.einsum("bsh,bshk->bsk", w_bsh, dot)
        if clean_logits:
            pos = torch.arange(scores.size(-1), device=scores.device).unsqueeze(0).unsqueeze(0)
            scores = scores.masked_fill(pos >= lens.view(1, -1, 1), -torch.inf)
        return scores

    return fake_indexer_logits


def _ref_indexer_select_token_level(
    q, k, w, compress_lens, candidates_token, *, is_source, uses_cand, topk_blocks, block_size, topk, topk_fn
):
    """Original parent-commit token-level reference implementation (exact baseline)."""
    bsz, seqlen = q.shape[:2]
    n_kv = k.size(1)
    k_t = k.transpose(0, 1).contiguous()
    lens = compress_lens.to(torch.int32)
    row_starts = torch.zeros(seqlen, dtype=torch.int32, device=q.device)
    scores = _make_fake_logits_fn()(
        q.transpose(0, 1).contiguous(), k_t, w.transpose(0, 1).float().contiguous(), row_starts, lens, clean_logits=True
    )
    if is_source:
        candidates_token = dsv41_idx.select_candidate_blocks(
            scores[..., :n_kv], lens.unsqueeze(-1), topk_blocks, block_size, return_blocks=False
        )
    elif uses_cand:
        scores[..., :n_kv].masked_fill_(~candidates_token, -torch.inf)
    if n_kv < topk:
        scores = F.pad(scores, (0, topk - n_kv), value=-torch.inf)
    idx = topk_fn(scores.reshape(bsz * seqlen, scores.size(-1)), topk, row_starts.repeat(bsz), lens.repeat(bsz))
    idx = idx.reshape(bsz, seqlen, topk).sort(dim=-1).values.to(torch.int64)
    idx = torch.where(idx < lens.unsqueeze(-1), idx, -1)
    return idx, candidates_token


@pytest.mark.parametrize("bsz,seqlen,n_kv,topk_blocks,topk", [
    (1, 16, 16, 1, 1),     # Q38-RV-CX@pool P0-1 repro #1
    (2, 16, 67, 3, 12),    # non-divisible n_kv + batch > 1
    (1, 33, 133, 4, 16),   # non-divisible seqlen & n_kv
    (1, 8, 8192, 128, 512),  # Q38-RV-CX@pool P0-1 repro #2 (production topk=512 scale)
])
@pytest.mark.parametrize("query_chunk", [None, 4, 7])
def test_indexer_and_carry_roundtrip_bit_identical_with_real_torch_dsa_topk(
    monkeypatch, bsz: int, seqlen: int, n_kv: int, topk_blocks: int, topk: int, query_chunk: int | None
):
    """End-to-end regression for P0-1 + P1-3 + P2-2:
    1. Source layer -> compact block-level candidates (pre-allocated, 8x smaller)
    2. Real v41_pack_carry() -> v41_unpack_carry() across full-recompute / PP boundary
    3. Consumer layer with real miles torch_dsa_topk
    4. Downstream gather gradient parity against parent-commit token-level reference!
    """
    torch.manual_seed(1234 + n_kv + seqlen)
    heads, hdim = 4, 8
    block_size = 8
    topk_fn = get_dsa_topk_fn("torch")

    q_src = torch.randn(bsz, seqlen, heads, hdim)
    q_use = torch.randn(bsz, seqlen, heads, hdim)
    k = torch.randn(bsz, n_kv, hdim)
    w_src = torch.randn(bsz, seqlen, heads)
    w_use = torch.randn(bsz, seqlen, heads)
    compress_lens = torch.linspace(1, n_kv, steps=seqlen).to(torch.int64).clamp(min=1, max=n_kv)

    monkeypatch.setattr(dsv41_idx, "indexer_logits_sbhd", _make_fake_logits_fn())
    monkeypatch.setattr(dsv41_idx, "use_deep_select", lambda: False)

    # Reference parent-commit baseline (token-level candidates)
    ref_idx_src, ref_cand_tok = _ref_indexer_select_token_level(
        q_src, k, w_src, compress_lens, None,
        is_source=True, uses_cand=False, topk_blocks=topk_blocks, block_size=block_size, topk=topk, topk_fn=topk_fn,
    )
    ref_idx_use, _ = _ref_indexer_select_token_level(
        q_use, k, w_use, compress_lens, ref_cand_tok,
        is_source=False, uses_cand=True, topk_blocks=topk_blocks, block_size=block_size, topk=topk, topk_fn=topk_fn,
    )

    # New compact block-level source layer
    idx_src, cand_blocks = dsv41_idx.indexer_select(
        q_src, k, w_src, compress_lens, None,
        is_candidate_source=True, uses_candidates=False,
        candidate_topk_blocks=topk_blocks, candidate_block_size=block_size,
        topk=topk, topk_fn=topk_fn, canonical_topk=False, allow_deep_select=False, query_chunk=query_chunk,
    )
    expected_blocks = math.ceil(n_kv / block_size)
    assert cand_blocks is not None and cand_blocks.shape == (bsz, seqlen, expected_blocks)
    assert cand_blocks.dtype == torch.bool
    assert torch.equal(idx_src, ref_idx_src)
    assert torch.equal(cand_blocks.repeat_interleave(block_size, dim=-1)[..., :n_kv], ref_cand_tok)

    # Pack & unpack across real v41_pack_carry / v41_unpack_carry boundary (full recompute / PP>1!)
    plan = types.SimpleNamespace(
        input_ids=False, latent_keys=(), index_k_keys=(), topk=False,
        candidates=True, candidate_block_size=block_size,
    )
    rt_src = dsv41_mod.V41Runtime()
    rt_src.candidates = cand_blocks
    hidden = torch.randn(seqlen, bsz, 32, dtype=torch.bfloat16)
    packed = dsv41_mod.v41_pack_carry(hidden, rt_src, plan)

    rt_dst = dsv41_mod.V41Runtime()
    unpacked_hidden = dsv41_mod.v41_unpack_carry(packed, rt_dst, base_cols=32)
    assert torch.equal(unpacked_hidden, hidden)
    assert rt_dst.candidates is not None and rt_dst.candidates.shape == (bsz, seqlen, expected_blocks)
    assert torch.equal(rt_dst.candidates, cand_blocks)

    # Consumer layer using unpacked compact block-level candidates
    idx_use, _ = dsv41_idx.indexer_select(
        q_use, k, w_use, compress_lens, rt_dst.candidates,
        is_candidate_source=False, uses_candidates=True,
        candidate_topk_blocks=topk_blocks, candidate_block_size=block_size,
        topk=topk, topk_fn=topk_fn, canonical_topk=False, allow_deep_select=False, query_chunk=query_chunk,
    )
    assert torch.equal(idx_use, ref_idx_use)

    # Downstream sparse gather gradient parity
    v_ref = torch.randn(bsz, n_kv, 4, requires_grad=True)
    v_new = v_ref.detach().clone().requires_grad_(True)
    for v_t, idx_t in ((v_ref, ref_idx_use), (v_new, idx_use)):
        valid = idx_t >= 0
        safe_idx = idx_t.clamp(min=0)
        gathered = torch.gather(
            v_t.unsqueeze(1).expand(bsz, seqlen, n_kv, 4),
            2,
            safe_idx.unsqueeze(-1).expand(bsz, seqlen, topk, 4),
        )
        (gathered * valid.unsqueeze(-1)).sum().backward()
    assert torch.equal(v_new.grad, v_ref.grad)


def test_legacy_carry_cand_tag_remains_unpackable():
    """Verify backward compatibility if an old _CARRY_CAND token-level section is unpacked."""
    bsz, seqlen, n_kv, bs = 1, 4, 16, 8
    blocks = torch.tensor([[[True, False], [False, True], [True, True], [False, False]]], dtype=torch.bool)
    hidden = torch.zeros(seqlen, bsz, 16, dtype=torch.bfloat16)
    meta = [[dsv41_mod._CARRY_CAND, bs, bsz, seqlen, n_kv]]
    header = torch.zeros(dsv41_mod._CARRY_HEADER_INTS, dtype=torch.int32)
    header[0] = 1
    header[1:6] = torch.tensor(meta[0], dtype=torch.int32)
    parts = [header.view(torch.bfloat16), dsv41_mod._bits_to_bf16(blocks)]
    flat = torch.cat(parts)
    pad = (-flat.numel()) % (seqlen * bsz)
    if pad:
        flat = F.pad(flat, (0, pad))
    packed = torch.cat([hidden, flat.view(seqlen, bsz, -1)], dim=-1)

    rt = dsv41_mod.V41Runtime()
    dsv41_mod.v41_unpack_carry(packed, rt, base_cols=16)
    assert rt.candidates.shape == (bsz, seqlen, n_kv)
    assert torch.equal(rt.candidates, blocks.repeat_interleave(bs, dim=-1)[..., :n_kv])


def test_indexer_select_non_candidate_layer_allows_zero_block_size(monkeypatch):
    """Regression for P2-2: non-candidate layers with candidate_block_size=0 must not ZeroDivisionError."""
    torch.manual_seed(77)
    bsz, seqlen, n_kv, heads, hdim, topk = 1, 12, 32, 4, 8, 8
    topk_fn = get_dsa_topk_fn("torch")
    q = torch.randn(bsz, seqlen, heads, hdim)
    k = torch.randn(bsz, n_kv, hdim)
    w = torch.randn(bsz, seqlen, heads)
    compress_lens = torch.linspace(1, n_kv, steps=seqlen).to(torch.int64).clamp(min=1, max=n_kv)

    monkeypatch.setattr(dsv41_idx, "indexer_logits_sbhd", _make_fake_logits_fn())
    monkeypatch.setattr(dsv41_idx, "use_deep_select", lambda: False)

    ref_idx, _ = _ref_indexer_select_token_level(
        q, k, w, compress_lens, None,
        is_source=False, uses_cand=False, topk_blocks=0, block_size=0, topk=topk, topk_fn=topk_fn,
    )
    idx, cand = dsv41_idx.indexer_select(
        q, k, w, compress_lens, None,
        is_candidate_source=False, uses_candidates=False,
        candidate_topk_blocks=0, candidate_block_size=0,
        topk=topk, topk_fn=topk_fn, canonical_topk=False, allow_deep_select=False, query_chunk=5,
    )
    assert cand is None
    assert torch.equal(idx, ref_idx)
