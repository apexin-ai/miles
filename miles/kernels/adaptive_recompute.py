"""P18 + P19: 2-Tier Adaptive Per-Microbatch Partial Activation Recompute (MILES_ADAPTIVE_RECOMPUTE=1).

Replaces the all-or-nothing full-recompute cliff above no_recompute_max_tokens with deterministic,
TPxEPxCP-synchronized 2-tier selective recompute calibrated strictly below the expandable_segments
multi-stream ping-pong threshold (~212 GiB peak on 268 GiB B300 -> ZERO cuMemUnmap thrashing!):
  - Tier 1 (Highest ROI/GiB): Keep QSA _forward_attention (~0.022 GiB/1k tok = 3.1x smaller than full layer!)
    while checkpointing only _forward_mlp (eliminates QSA fwd recompute even on T=180k-205k!).
  - Tier 2: Upgrade QSA layers to full_keep (+0.040 GiB/1k tok) to also eliminate MoE + EP AllToAll recompute.
  - Tier 3: Keep trailing GDN layers (full_keep, then attn_only) so backward frees earliest.
  - Uses the exact same chained MAX allreduce over (EP, TP, CP) so every rank on 1-node & 32-node agrees
    100% deterministically (zero deadlock, 0.00e+00 identical math).
"""

import os
from contextlib import nullcontext
from typing import Set, Tuple

import torch
import torch.distributed as dist

_PATCHED = False
_LOGGED = False
_STEP_CTX = None
# T2-PERF-01: Dual-path sync:
# - Path A (NO-F8, overlap_grad_reduce=False): intra-node _GROUP_ORDER_LOCAL = ("ep", "tp", "cp")
#   eliminates per-microbatch cross-DP lockstep bubbles & preserves real-time HBM sensing.
# - Path B (F8, overlap_grad_reduce=True): single step-start vectorized DP all_reduce(MAX)
#   (with M_min == M_max fail-closed check) preserves P0-06 isomorphic backward graphs with 0 per-mb DP barriers.
# - Standalone callers outside prepare_step_schedule() remain fail-closed (_GROUP_ORDER = _GROUP_ORDER_DP).
_GROUP_ORDER_LOCAL = ("ep", "tp", "cp")
_GROUP_ORDER_DP = ("ep", "tp", "cp", "dp")
_GROUP_ORDER = _GROUP_ORDER_DP
_GROUP_GETTERS = {
    "ep": "get_expert_model_parallel_group",
    "tp": "get_tensor_model_parallel_group",
    "cp": "get_context_parallel_group",
    "dp": "get_data_parallel_group",
}


def is_enabled() -> bool:
    return os.environ.get("MILES_ADAPTIVE_RECOMPUTE", "1") == "1"


def clear_step_schedule() -> None:
    global _STEP_CTX
    _STEP_CTX = None


_DEDUP_GROUP_CACHE: dict[Tuple[Tuple[str, ...], Tuple[int, ...]], Tuple[object, ...]] = {}

# Qwen3.8 125B TP4/SP reference point for dimension-parameterized activation memory calibration.
_REF_HIDDEN = 2560
_REF_LAYERS = 48
_REF_MOE_FFN = 640
_REF_TOPK = 10
_REF_TP_EFF = 4
_REF_STREAMS = 4
_REF_VOCAB = 248320
_REF_CKPT_INPUT_PER_K = (
    _REF_LAYERS * (1000.0 / _REF_TP_EFF) * (_REF_STREAMS * _REF_HIDDEN) * 2.0 / float(1 << 30)
)
_REF_LOGIT_PER_K = 1000.0 * (_REF_VOCAB / _REF_TP_EFF) * 2.0 / float(1 << 30)
_REF_SCRATCH_PER_K = max(0.0, 0.42 - _REF_CKPT_INPUT_PER_K - _REF_LOGIT_PER_K)


def _chunked_lm_head_mtp_active() -> bool:
    """True ONLY when main LM head chunking is active in the current forward, Patch 0008
    ``_q38_checkpointed_mtp_ce`` hook is actually installed, and no MTP fallback has occurred.
    Fail-closed to False so full-logits HBM reserve is never dropped on env-var-only or fallback paths.
    """
    try:
        from miles.backends.training_utils.loss.hub.chunked_lm_head import is_chunked_mtp_runtime_active

        return bool(is_chunked_mtp_runtime_active())
    except Exception:
        return False


def _calibrate_per_k_costs(
    cfg,
    num_layers: int,
    base_attn: float,
    base_mlp: float,
    base_transient: float,
    *,
    env_attn_set: bool = False,
    env_mlp_set: bool = False,
    env_transient_set: bool = False,
    mtp_active: bool = False,
    chunked_lm_head_mtp: bool = False,
) -> Tuple[float, float, float]:
    """Scale per-1K-global-token activation estimates by model & sharding dimensions.

    Preserves Qwen3.8 125B (hidden=2560, layers=48, TP=4/SP) values bitwise unchanged, and honors
    any explicit env overrides unconditionally. On smaller models / lower TP (e.g. Qwen4-35B
    C=2048, L=40, ffn=512, topk=8 at TP=2 or TP=1), reflects exact per-GPU activation and
    checkpoint-input scaling (plus removes full-logits transient reserve when chunked LM head +
    MTP is active).
    """
    if os.environ.get("MILES_ADAPTIVE_RECOMPUTE_AUTO_SCALE", "1") != "1":
        return base_attn, base_mlp, base_transient
    hidden = getattr(cfg, "hidden_size", None)
    if not hidden:
        return base_attn, base_mlp, base_transient
    hidden = int(hidden)
    tp = max(1, int(getattr(cfg, "tensor_model_parallel_size", 1) or 1))
    sp = bool(getattr(cfg, "sequence_parallel", False))
    tp_eff = tp if sp else 1
    cp = max(1, int(getattr(cfg, "context_parallel_size", 1) or 1))
    moe_ffn = int(getattr(cfg, "moe_ffn_hidden_size", None) or getattr(cfg, "ffn_hidden_size", None) or _REF_MOE_FFN)
    topk = int(getattr(cfg, "moe_router_topk", None) or _REF_TOPK)
    streams = int(getattr(cfg, "num_residual_streams", None) or _REF_STREAMS)
    vocab = int(getattr(cfg, "padded_vocab_size", None) or getattr(cfg, "vocab_size", None) or _REF_VOCAB)

    # Exact Qwen3.8 125B reference: keep legacy constants bitwise unchanged unless chunked MTP is opted in.
    if (
        hidden == _REF_HIDDEN
        and num_layers == _REF_LAYERS
        and tp_eff == _REF_TP_EFF
        and cp == 1
        and moe_ffn == _REF_MOE_FFN
        and topk == _REF_TOPK
        and streams == _REF_STREAMS
        and not chunked_lm_head_mtp
    ):
        return base_attn, base_mlp, base_transient

    shard_ratio = float(_REF_TP_EFF) / float(tp_eff * cp)
    hidden_ratio = float(hidden) / float(_REF_HIDDEN)

    attn_k = base_attn if env_attn_set else base_attn * hidden_ratio * shard_ratio
    mlp_width_ratio = float((hidden + 2 * moe_ffn) * topk) / float((_REF_HIDDEN + 2 * _REF_MOE_FFN) * _REF_TOPK)
    mlp_k = base_mlp if env_mlp_set else base_mlp * mlp_width_ratio * shard_ratio

    if env_transient_set:
        trans_k = base_transient
    else:
        ckpt_in_k = float(num_layers) * (1000.0 / float(tp_eff * cp)) * float(streams * hidden) * 2.0 / float(1 << 30)
        logit_k = (
            1000.0 * (float(vocab) / float(tp)) * 2.0 / float(1 << 30)
            if (mtp_active and not chunked_lm_head_mtp)
            else 0.0
        )
        scratch_k = _REF_SCRATCH_PER_K * hidden_ratio * shard_ratio
        trans_k = ckpt_in_k + logit_k + scratch_k
    return attn_k, mlp_k, trans_k


def _resolve_dedup_groups(ps, group_order: Tuple[str, ...]) -> Tuple[object, ...]:
    """Resolve active groups for ``group_order``, dropping any real ProcessGroup whose ranks are
    already a subset of a preceding group (e.g. TP=2 is a strict subset of EP=8 when ETP=1)."""
    raw_groups = []
    for name in group_order:
        g = getattr(ps, _GROUP_GETTERS[name])()
        if g is not None and dist.get_world_size(g) > 1:
            raw_groups.append(g)
    if len(raw_groups) <= 1:
        return tuple(raw_groups)
    cache_key = (group_order, tuple(id(g) for g in raw_groups))
    cached = _DEDUP_GROUP_CACHE.get(cache_key)
    if cached is not None:
        return cached

    kept = []
    covered_sets = []
    for g in raw_groups:
        if isinstance(g, dist.ProcessGroup):
            try:
                ranks = frozenset(dist.get_process_group_ranks(g))
            except Exception:
                ranks = None
            if ranks is not None:
                if any(ranks.issubset(prev) for prev in covered_sets):
                    continue
                covered_sets.append(ranks)
        kept.append(g)
    res = tuple(kept)
    _DEDUP_GROUP_CACHE[cache_key] = res
    return res


def _all_reduce_max_groups(x: torch.Tensor, group_order: Tuple[str, ...]) -> None:
    if not dist.is_initialized():
        return
    from megatron.core import parallel_state as ps

    for g in _resolve_dedup_groups(ps, group_order):
        dist.all_reduce(x, op=dist.ReduceOp.MAX, group=g)


_MEMINFO_CACHE: dict[int, Tuple[int, int, int, int]] = {}
_MEMINFO_STEP_GEN: int = 0


def _reset_meminfo_cache() -> None:
    """Advance per-step generation so cudaMemGetInfo is refreshed at most once per step (W2-HOT-02)."""
    global _MEMINFO_STEP_GEN
    _MEMINFO_STEP_GEN += 1


def _measure_true_used_mib_and_total_gib(dev: torch.device) -> Tuple[int, float]:
    if dev.type != "cuda":
        return 0, 0.0
    # True physical HBM occupied excluding PyTorch reusable free pool:
    # true_used = memory_allocated + non_pytorch_driver_used
    alloc_b = torch.cuda.memory_allocated(dev)
    res_b = torch.cuda.memory_reserved(dev)
    use_cache = os.environ.get("MILES_ADAPTIVE_RECOMPUTE_CACHE_MEMINFO", "1") == "1"
    dev_idx = getattr(dev, "index", None)
    if dev_idx is None:
        dev_idx = torch.cuda.current_device()
    if use_cache:
        entry = _MEMINFO_CACHE.get(dev_idx)
        if entry is not None:
            gen, total_b, non_torch_b, last_res_b = entry
            # Fail-closed: refresh if new step, reserved jumped >2 GiB, or within 72 GiB of physical ceiling.
            if (
                gen == _MEMINFO_STEP_GEN
                and res_b <= last_res_b + (2 << 30)
                and (alloc_b + non_torch_b) < (total_b - (72 << 30))
            ):
                true_used_mib = int((alloc_b + non_torch_b + (1 << 20) - 1) >> 20)
                return true_used_mib, float(total_b) / float(1 << 30)
    free_b, total_b = torch.cuda.mem_get_info(dev)
    non_torch_b = max(0, (total_b - free_b) - res_b)
    if use_cache:
        _MEMINFO_CACHE[dev_idx] = (_MEMINFO_STEP_GEN, total_b, non_torch_b, res_b)
    true_used_mib = int((alloc_b + non_torch_b + (1 << 20) - 1) >> 20)
    return true_used_mib, float(total_b) / float(1 << 30)


def _compute_group_max_tokens_and_used_mib(
    hidden_states: torch.Tensor, cfg, group_order: Tuple[str, ...] = _GROUP_ORDER
) -> Tuple[int, float, float]:
    dev = hidden_states.device
    cp_size = int(getattr(cfg, "context_parallel_size", 1) or 1)
    n = (
        int(hidden_states.shape[0])
        * int(hidden_states.shape[1])
        * (cfg.tensor_model_parallel_size if cfg.sequence_parallel else 1)
        * cp_size
    )
    true_used_mib, total_gib = _measure_true_used_mib_and_total_gib(dev)
    x = torch.tensor([n, true_used_mib], dtype=torch.int64, device=dev)
    _all_reduce_max_groups(x, group_order)
    return int(x[0].item()), float(x[1].item()) / 1024.0, total_gib


def _extract_local_mb_tokens(data_iterator, num_microbatches: int, model, args):
    """Pure local extraction of padded per-microbatch token counts (never calls collectives)."""
    try:
        m_count = int(num_microbatches)
        if m_count <= 0:
            return None, 1
        qkv_format = getattr(args, "qkv_format", "thd") if args is not None else "thd"
        if qkv_format != "thd":
            return None, 1
        if isinstance(data_iterator, (list, tuple)):
            if len(data_iterator) != 1:
                return None, 1
            di = data_iterator[0]
        else:
            di = data_iterator
        if di is None:
            return None, 1
        rollout_data = getattr(di, "rollout_data", None)
        if not isinstance(rollout_data, dict):
            return None, 1
        tokens_list = rollout_data.get("tokens")
        if not isinstance(tokens_list, (list, tuple)):
            return None, 1

        model_list = model if isinstance(model, (list, tuple)) else ([model] if model is not None else [])
        cfg = None
        for m in model_list:
            cfg = getattr(m, "config", None) or getattr(getattr(m, "module", None), "config", None)
            if cfg is not None:
                break
        pp_size = int(getattr(cfg, "pipeline_model_parallel_size", 1) or 1)
        vpp_size = int(getattr(cfg, "virtual_pipeline_model_parallel_size", None) or 1)
        if pp_size > 1 or vpp_size > 1:
            return None, 1

        tp_size = int(getattr(cfg, "tensor_model_parallel_size", 1) or 1)
        cp_size = int(getattr(cfg, "context_parallel_size", 1) or 1)
        pad_mult = int(getattr(args, "data_pad_size_multiplier", 128) or 128) if args is not None else 128
        pad_size = tp_size * pad_mult
        allgather_cp = bool(getattr(args, "allgather_cp", False)) if args is not None else False

        mb_indices = getattr(di, "micro_batch_indices", None)
        mbs = getattr(di, "micro_batch_size", None)
        offset = int(getattr(di, "offset", 0))
        if mb_indices is None and (mbs is None or int(mbs) <= 0):
            return None, 1

        lens = []
        for mb in range(m_count):
            if mb_indices is not None:
                if offset + mb >= len(mb_indices):
                    return None, 1
                idxs = mb_indices[offset + mb]
            else:
                step = int(mbs)
                start = offset + mb * step
                if start + step > len(tokens_list):
                    return None, 1
                idxs = range(start, start + step)

            sample_lens = []
            for idx in idxs:
                t = tokens_list[idx]
                sample_lens.append(int(t.size(0)) if isinstance(t, torch.Tensor) else len(t))

            if allgather_cp:
                raw_sum = sum(sample_lens)
                global_pad = cp_size * pad_size
                mb_tok = ((raw_sum + global_pad - 1) // global_pad) * global_pad if raw_sum > 0 else 0
            else:
                if cp_size > 1:
                    cp_unit = 2 * cp_size
                    local_sum = sum((((sl + cp_unit - 1) // cp_unit) * cp_unit) // cp_size for sl in sample_lens)
                else:
                    local_sum = sum(sample_lens)
                local_pad = ((local_sum + pad_size - 1) // pad_size) * pad_size if local_sum > 0 else 0
                mb_tok = local_pad * cp_size
            lens.append(int(mb_tok))
        return lens, 0
    except Exception:
        return None, 1


def _has_active_loop_controller(model) -> bool:
    model_list = model if isinstance(model, (list, tuple)) else ([model] if model is not None else [])
    for m in model_list:
        cur = m
        seen = set()
        while cur is not None and id(cur) not in seen:
            seen.add(id(cur))
            if getattr(cur, "_loop_decoder_controller", None) is not None:
                return True
            dec = getattr(cur, "decoder", None)
            if dec is not None and getattr(dec, "_loop_decoder_controller", None) is not None:
                return True
            cur = getattr(cur, "module", None)
    return False


def prepare_step_schedule(
    data_iterator,
    num_microbatches: int,
    model,
    args=None,
    *,
    overlap_grad_reduce: bool | None = None,
):
    """Prepare per-step adaptive recompute sync context before forward_backward_func."""
    global _STEP_CTX
    _STEP_CTX = None
    _reset_meminfo_cache()
    if _has_active_loop_controller(model):
        # LoopDecoderController owns fixed_segment recompute independently of adaptive_recompute;
        # never populate _STEP_CTX cursors or issue per-step DP presyncs for looped models.
        return {"mode": "loop_fixed_segment"}
    if not is_enabled():
        return {"mode": "disabled"}

    env_sync = os.environ.get("MILES_ADAPTIVE_RECOMPUTE_SYNC_DP", "auto").strip().lower()
    if env_sync == "0":
        sync_dp = False
    elif env_sync == "1":
        sync_dp = True
    elif env_sync not in ("", "auto"):
        # Fail-closed on unrecognized env value
        sync_dp = True
    elif overlap_grad_reduce is not None:
        sync_dp = bool(overlap_grad_reduce)
    else:
        model_list = model if isinstance(model, (list, tuple)) else ([model] if model is not None else [])
        has_ddp_cfg = any(getattr(m, "ddp_config", None) is not None for m in model_list)
        if has_ddp_cfg:
            sync_dp = any(
                bool(getattr(getattr(m, "ddp_config", None), "overlap_grad_reduce", False))
                for m in model_list
            )
        else:
            sync_dp = bool(getattr(getattr(args, "backend", None), "overlap_grad_reduce", False))

    if not sync_dp:
        if os.environ.get("MILES_ADAPTIVE_RECOMPUTE_EP_PRESYNC", "0") != "1":
            _STEP_CTX = {"mode": "ep_local"}
            return _STEP_CTX
        local_lens, bad_flag = _extract_local_mb_tokens(data_iterator, num_microbatches, model, args)
        m_val = int(num_microbatches or 0)
        dev = torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else torch.device("cpu")
        true_used_mib, total_gib = _measure_true_used_mib_and_total_gib(dev)
        total_mib = int(round(total_gib * 1024.0))
        hdr = torch.tensor([m_val, -m_val, int(bad_flag), int(true_used_mib), -total_mib], dtype=torch.int64, device=dev)
        _all_reduce_max_groups(hdr, _GROUP_ORDER_LOCAL)
        m_max = int(hdr[0].item())
        m_min = -int(hdr[1].item())
        any_bad = int(hdr[2].item())
        max_used_gib = float(hdr[3].item()) / 1024.0
        min_total_gib = float(-int(hdr[4].item())) / 1024.0
        if m_min != m_max or m_max <= 0 or any_bad != 0:
            _STEP_CTX = {"mode": "ep_local"}
            return _STEP_CTX
        vec = torch.tensor(local_lens, dtype=torch.int64, device=dev)
        _all_reduce_max_groups(vec, _GROUP_ORDER_LOCAL)
        _STEP_CTX = {
            "mode": "ep_presynced",
            "mb_max_tokens": [int(v) for v in vec.tolist()],
            "max_used_gib": max_used_gib,
            "total_gib": min_total_gib,
            "cursor": 0,
        }
        return _STEP_CTX

    if os.environ.get("MILES_ADAPTIVE_RECOMPUTE_PRESYNC", "1") != "1":
        _STEP_CTX = {"mode": "dp_per_mb"}
        return _STEP_CTX

    local_lens, bad_flag = _extract_local_mb_tokens(data_iterator, num_microbatches, model, args)
    m_val = int(num_microbatches or 0)
    dev = torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else torch.device("cpu")
    true_used_mib, total_gib = _measure_true_used_mib_and_total_gib(dev)
    total_mib = int(round(total_gib * 1024.0))

    hdr = torch.tensor([m_val, -m_val, int(bad_flag), int(true_used_mib), -total_mib], dtype=torch.int64, device=dev)
    _all_reduce_max_groups(hdr, _GROUP_ORDER_DP)
    m_max = int(hdr[0].item())
    m_min = -int(hdr[1].item())
    any_bad = int(hdr[2].item())
    max_used_gib = float(hdr[3].item()) / 1024.0
    min_total_gib = float(-int(hdr[4].item())) / 1024.0

    if m_min != m_max or m_max <= 0:
        _STEP_CTX = {"mode": "fail_closed_full_recompute", "m_min": m_min, "m_max": m_max}
        return _STEP_CTX

    if any_bad != 0:
        _STEP_CTX = {"mode": "dp_per_mb"}
        return _STEP_CTX

    vec = torch.tensor(local_lens, dtype=torch.int64, device=dev)
    _all_reduce_max_groups(vec, _GROUP_ORDER_DP)
    _STEP_CTX = {
        "mode": "dp_presynced",
        "mb_max_tokens": [int(v) for v in vec.tolist()],
        "max_used_gib": max_used_gib,
        "total_gib": min_total_gib,
        "cursor": 0,
    }
    return _STEP_CTX


def _plan_layers(
    block, avail_gib: float, t_k: float, attn_per_k: float, mlp_per_k: float, enable_sublayer: bool
) -> Tuple[Set[int], Set[int]]:
    """Return (full_keep_set, attn_only_keep_set) deterministically within avail_gib."""
    num_layers = block.num_layers_per_pipeline_rank
    full_set: Set[int] = set()
    attn_set: Set[int] = set()
    if avail_gib <= 0.0 or t_k <= 0.0:
        return full_set, attn_set

    qsa_idxs = []
    gdn_idxs = []
    for idx in range(num_layers - 1, -1, -1):
        layer = block._get_layer(idx)
        attn = getattr(layer, "self_attention", None)
        if attn is not None and hasattr(attn, "indexer"):
            qsa_idxs.append(idx)
        else:
            gdn_idxs.append(idx)

    c_attn = attn_per_k * t_k
    c_mlp = mlp_per_k * t_k
    c_full = c_attn + c_mlp
    rem = avail_gib

    if not enable_sublayer:
        for idx in qsa_idxs + gdn_idxs:
            if rem >= c_full:
                full_set.add(idx)
                rem -= c_full
        return full_set, attn_set

    # Tier 1: Keep QSA _forward_attention first (highest compute saved per GiB!)
    for idx in qsa_idxs:
        if rem >= c_attn:
            attn_set.add(idx)
            rem -= c_attn
    # Tier 2: Upgrade QSA layers from attn_only -> full_keep
    for idx in qsa_idxs:
        if idx in attn_set and rem >= c_mlp:
            attn_set.remove(idx)
            full_set.add(idx)
            rem -= c_mlp
    # Tier 3: Full-keep trailing GDN layers
    for idx in gdn_idxs:
        if rem >= c_full:
            full_set.add(idx)
            rem -= c_full
    # Tier 4: Leftover budget -> attn_only on remaining trailing GDN layers
    for idx in gdn_idxs:
        if idx not in full_set and rem >= c_attn:
            attn_set.add(idx)
            rem -= c_attn
    return full_set, attn_set



def _pick_evenly_spaced(cands: list, count: int) -> list:
    if count <= 0 or not cands:
        return []
    if count >= len(cands):
        return list(cands)
    n = len(cands)
    return [cands[(i * n + n // 2) // count] for i in range(count)]


def maybe_install():
    global _PATCHED
    if _PATCHED or not is_enabled():
        return
    _PATCHED = True
    try:
        from megatron.core import tensor_parallel
        from megatron.core.transformer import transformer_block as tb

        cls = tb.TransformerBlock
        if getattr(cls.forward, "qwen38_nrc_wrapped", False) and os.environ.get("MILES_ADAPTIVE_RECOMPUTE_ALLOW_NRC", "0") != "1":
            raise RuntimeError(
                "[ADAPTIVE-RECOMPUTE] P0-V13-INT-01 guard: TransformerBlock.forward has qwen38_nrc_wrapped "
                "(EP/TP/CP-local skip) while adaptive_recompute synchronizes across DP; this deadlocks on >=2 nodes. "
                "Set no_recompute_max_tokens=null (recommended) or MILES_ADAPTIVE_RECOMPUTE=0."
            )
        orig_ckpt_fwd = cls._checkpointed_forward

        budget_env = os.environ.get("MILES_ADAPTIVE_RECOMPUTE_BUDGET_GIB")
        headroom_env = os.environ.get("MILES_ADAPTIVE_RECOMPUTE_HEADROOM_GIB")
        transient_env = os.environ.get("MILES_ADAPTIVE_RECOMPUTE_TRANSIENT_PER_K")
        attn_env = os.environ.get("MILES_ADAPTIVE_RECOMPUTE_ATTN_PER_K")
        mlp_env = os.environ.get("MILES_ADAPTIVE_RECOMPUTE_MLP_PER_K")
        # T2-MEM-01: tighten default budget (114G) & MTP cap (88G / 46G headroom) so >=200K (incl. 205K+VL & 259K)
        # retains 0 layers -> 0 alloc_retries even with empty_cache=null.
        budget_gib = float(budget_env) if budget_env is not None else 114.0
        headroom_gib = float(headroom_env) if headroom_env is not None else 28.0
        mtp_budget_gib = float(os.environ.get("MILES_ADAPTIVE_RECOMPUTE_MTP_BUDGET_GIB", "88.0"))
        mtp_headroom_gib = float(os.environ.get("MILES_ADAPTIVE_RECOMPUTE_MTP_HEADROOM_GIB", "46.0"))
        mtp_chunked_budget_gib = float(os.environ.get("MILES_ADAPTIVE_RECOMPUTE_MTP_CHUNKED_BUDGET_GIB", "106.0"))
        mtp_chunked_headroom_gib = float(os.environ.get("MILES_ADAPTIVE_RECOMPUTE_MTP_CHUNKED_HEADROOM_GIB", "32.0"))
        transient_per_k = float(transient_env) if transient_env is not None else 0.42
        attn_per_k = float(attn_env) if attn_env is not None else 0.022
        mlp_per_k = float(mlp_env) if mlp_env is not None else 0.040
        enable_sublayer = os.environ.get("MILES_ADAPTIVE_RECOMPUTE_SUBLAYER", "1") == "1"
        # P0-05/P1-06: default OFF (opt-in kill-switch; avoids unconditional 256 GiB/node pinned RAM)
        enable_qsa_offload = os.environ.get("MILES_QSA_HOST_OFFLOAD", "0") == "1"
        offload_min_tokens = int(os.environ.get("MILES_QSA_HOST_OFFLOAD_MIN_TOKENS", "131072"))
        offload_max_tokens = int(os.environ.get("MILES_QSA_HOST_OFFLOAD_MAX_TOKENS", "210000"))
        offload_prefetch_dist = int(os.environ.get("MILES_QSA_HOST_OFFLOAD_PREFETCH_DIST", "2"))
        enable_full_offload = os.environ.get("MILES_FULL_HOST_OFFLOAD", "0") == "1"
        enable_gdn_attn_offload = os.environ.get("MILES_GDN_ATTN_HOST_OFFLOAD", "0") == "1"
        offload_budget_gib = float(os.environ.get("MILES_HOST_OFFLOAD_BUDGET_GIB", "52.0"))
        offload_qsa_per_k = float(os.environ.get("MILES_HOST_OFFLOAD_QSA_PER_K", "0.017"))
        offload_gdn_per_k = float(os.environ.get("MILES_HOST_OFFLOAD_GDN_PER_K", "0.016"))
        offload_mlp_per_k = float(os.environ.get("MILES_HOST_OFFLOAD_MLP_PER_K", "0.036"))
        if enable_qsa_offload:
            from miles.kernels.qsa_host_offload import (
                attach_prefetch_trigger,
                get_slab,
                offload_attention_context,
                reset_microbatch_slab,
            )
        seen_t = set()

        def _adaptive_checkpointed_forward(
            self,
            hidden_states,
            attention_mask,
            context,
            context_mask,
            rotary_pos_emb,
            attention_bias,
            packed_seq_params,
            use_inner_quantization_context,
            padding_mask=None,
            extract_layer_indices=None,
            layer_offset=0,
            input_ids=None,
        ):
            global _LOGGED
            loop_ctrl = getattr(self, "_loop_decoder_controller", None)
            if loop_ctrl is not None:
                if loop_ctrl.loop_config.num_iters == 1:
                    return orig_ckpt_fwd(
                        self, hidden_states, attention_mask, context, context_mask,
                        rotary_pos_emb, attention_bias, packed_seq_params,
                        use_inner_quantization_context, padding_mask=padding_mask,
                        extract_layer_indices=extract_layer_indices,
                        layer_offset=layer_offset, input_ids=input_ids,
                    )
                return loop_ctrl._checkpointed_forward(
                    hidden_states=hidden_states,
                    attention_mask=attention_mask,
                    context=context,
                    context_mask=context_mask,
                    rotary_pos_emb=rotary_pos_emb,
                    attention_bias=attention_bias,
                    packed_seq_params=packed_seq_params,
                    use_inner_quantization_context=use_inner_quantization_context,
                    padding_mask=padding_mask,
                    extract_layer_indices=extract_layer_indices,
                    layer_offset=layer_offset,
                    input_ids=input_ids,
                )
            cfg = self.config
            if (
                not (self.training and torch.is_grad_enabled())
                or not getattr(cfg, "num_moe_experts", None)
                or cfg.fp8
                or cfg.fp4
                or extract_layer_indices
                or layer_offset != 0
                or cfg.recompute_method != "uniform"
                or cfg.recompute_num_layers != 1
            ):
                return orig_ckpt_fwd(
                    self, hidden_states, attention_mask, context, context_mask,
                    rotary_pos_emb, attention_bias, packed_seq_params,
                    use_inner_quantization_context, padding_mask=padding_mask,
                    extract_layer_indices=extract_layer_indices,
                    layer_offset=layer_offset, input_ids=input_ids,
                )

            if getattr(type(self).forward, "qwen38_nrc_wrapped", False) and os.environ.get("MILES_ADAPTIVE_RECOMPUTE_ALLOW_NRC", "0") != "1":
                raise RuntimeError(
                    "[ADAPTIVE-RECOMPUTE] P0-V13-INT-01 runtime guard: qwen38_nrc_wrapped detected on TransformerBlock.forward; "
                    "set no_recompute_max_tokens=null or MILES_ADAPTIVE_RECOMPUTE=0."
                )
            ctx = _STEP_CTX
            sync_mode = ctx["mode"] if isinstance(ctx, dict) else None
            if sync_mode == "fail_closed_full_recompute":
                return orig_ckpt_fwd(
                    self, hidden_states, attention_mask, context, context_mask,
                    rotary_pos_emb, attention_bias, packed_seq_params,
                    use_inner_quantization_context, padding_mask=padding_mask,
                    extract_layer_indices=extract_layer_indices,
                    layer_offset=layer_offset, input_ids=input_ids,
                )
            if sync_mode in ("dp_presynced", "ep_presynced"):
                mb_idx = ctx["cursor"]
                ctx["cursor"] = mb_idx + 1
                mb_list = ctx["mb_max_tokens"]
                if mb_idx >= len(mb_list):
                    return orig_ckpt_fwd(
                        self, hidden_states, attention_mask, context, context_mask,
                        rotary_pos_emb, attention_bias, packed_seq_params,
                        use_inner_quantization_context, padding_mask=padding_mask,
                        extract_layer_indices=extract_layer_indices,
                        layer_offset=layer_offset, input_ids=input_ids,
                    )
                group_max = int(mb_list[mb_idx])
                max_used_gib = float(ctx["max_used_gib"])
                total_gib = float(ctx["total_gib"])
            elif sync_mode == "ep_local" or (
                sync_mode is None
                and os.environ.get("MILES_ADAPTIVE_RECOMPUTE_SYNC_DP", "auto").strip().lower() == "0"
            ):
                group_max, max_used_gib, total_gib = _compute_group_max_tokens_and_used_mib(
                    hidden_states, cfg, group_order=_GROUP_ORDER_LOCAL
                )
            else:
                group_max, max_used_gib, total_gib = _compute_group_max_tokens_and_used_mib(
                    hidden_states, cfg, group_order=_GROUP_ORDER_DP
                )
            t_k = group_max / 1000.0
            eff_budget = budget_gib
            eff_headroom = headroom_gib
            mtp_active = bool(getattr(cfg, "mtp_num_layers", None))
            chunked_mtp = mtp_active and _chunked_lm_head_mtp_active()
            # When MTP is active and chunked_lm_head is bypassed, reserve extra headroom for full logits;
            # when MILES_CHUNKED_LM_HEAD_ALLOW_MTP=1 chunks both main & MTP logits, use tighter chunked cap.
            if mtp_active:
                target_mtp_budget = mtp_chunked_budget_gib if chunked_mtp else mtp_budget_gib
                target_mtp_headroom = mtp_chunked_headroom_gib if chunked_mtp else mtp_headroom_gib
                if budget_env is None:
                    eff_budget = min(eff_budget, target_mtp_budget)
                if headroom_env is None and eff_headroom > 0.0:
                    eff_headroom = max(eff_headroom, target_mtp_headroom)
            if eff_headroom > 0.0:
                dyn_cap = max(0.0, (total_gib - max_used_gib) - eff_headroom)
                eff_budget = min(eff_budget, dyn_cap)
            num_layers = self.num_layers_per_pipeline_rank
            eff_attn_per_k, eff_mlp_per_k, eff_transient_per_k = _calibrate_per_k_costs(
                cfg,
                num_layers,
                attn_per_k,
                mlp_per_k,
                transient_per_k,
                env_attn_set=(attn_env is not None),
                env_mlp_set=(mlp_env is not None),
                env_transient_set=(transient_env is not None),
                mtp_active=mtp_active,
                chunked_lm_head_mtp=chunked_mtp,
            )
            avail = eff_budget - eff_transient_per_k * t_k
            full_set, attn_set = _plan_layers(
                self, avail, t_k, eff_attn_per_k, eff_mlp_per_k, enable_sublayer
            )
            # P0-07: gate ALL three offload sets on PP==1 & VPP==1 before populating any set
            _pp_ok = (
                getattr(cfg, "pipeline_model_parallel_size", 1) == 1
                and (getattr(cfg, "virtual_pipeline_model_parallel_size", None) or 1) == 1
            )
            offload_attn_set: Set[int] = set()
            offload_mlp_set: Set[int] = set()
            offload_full_set: Set[int] = set()
            if enable_qsa_offload and _pp_ok and offload_min_tokens <= group_max <= offload_max_tokens:
                # Tier 1: Always offload remaining QSA _forward_attention (highest ROI/GiB)
                for idx in range(num_layers):
                    if idx not in full_set and idx not in attn_set:
                        lyr = self._get_layer(idx)
                        attn_m = getattr(lyr, "self_attention", None)
                        if attn_m is not None and hasattr(attn_m, "indexer"):
                            offload_attn_set.add(idx)

                if enable_gdn_attn_offload and not enable_full_offload and t_k > 0.0:
                    # Uniform single-stream Attention-ONLY offload (QSA + GDN, ZERO MoE offload -> zero VMM fragmentation!)
                    c_oq = offload_qsa_per_k * t_k
                    c_og = offload_gdn_per_k * t_k
                    rem_off = max(0.0, offload_budget_gib - len(offload_attn_set) * c_oq)
                    if rem_off >= c_og:
                        gdn_cands = [
                            idx for idx in range(num_layers)
                            if idx not in full_set and idx not in attn_set
                            and idx not in offload_attn_set
                        ]
                        k_a = min(len(gdn_cands), int(rem_off // c_og))
                        for idx in _pick_evenly_spaced(gdn_cands, k_a):
                            offload_attn_set.add(idx)
                            rem_off -= c_og

                if enable_full_offload and t_k > 0.0:
                    c_oq = offload_qsa_per_k * t_k
                    c_og = offload_gdn_per_k * t_k
                    c_om = offload_mlp_per_k * t_k
                    rem_off = max(0.0, offload_budget_gib - len(offload_attn_set) * c_oq)

                    # Tier 2: Offload MoE _forward_mlp on layers whose attn is already kept in HBM
                    if rem_off >= c_om and attn_set:
                        attn_cands = sorted(attn_set)
                        k_m = min(len(attn_cands), int(rem_off // c_om))
                        for idx in _pick_evenly_spaced(attn_cands, k_m):
                            offload_mlp_set.add(idx)
                            rem_off -= c_om

                    # Tier 3: Upgrade offloaded QSA attn -> full layer offload (eliminates QSA MoE recompute!)
                    if rem_off >= c_om and offload_attn_set:
                        qsa_cands = sorted(offload_attn_set)
                        k_q = min(len(qsa_cands), int(rem_off // c_om))
                        for idx in _pick_evenly_spaced(qsa_cands, k_q):
                            offload_attn_set.remove(idx)
                            offload_full_set.add(idx)
                            rem_off -= c_om

                    # Tier 4: Evenly spaced full-layer offload on remaining checkpointed GDN+MoE layers
                    c_ofull = c_og + c_om
                    if rem_off >= c_ofull:
                        gdn_cands = [
                            idx for idx in range(num_layers)
                            if idx not in full_set and idx not in attn_set
                            and idx not in offload_attn_set and idx not in offload_full_set
                        ]
                        k_f = min(len(gdn_cands), int(rem_off // c_ofull))
                        for idx in _pick_evenly_spaced(gdn_cands, k_f):
                            offload_full_set.add(idx)
                            rem_off -= c_ofull

                    # Tier 5: Leftover budget -> evenly spaced GDN _forward_attention offload
                    if rem_off >= c_og:
                        gdn_cands = [
                            idx for idx in range(num_layers)
                            if idx not in full_set and idx not in attn_set
                            and idx not in offload_attn_set and idx not in offload_full_set
                        ]
                        k_a = min(len(gdn_cands), int(rem_off // c_og))
                        for idx in _pick_evenly_spaced(gdn_cands, k_a):
                            offload_attn_set.add(idx)
                            rem_off -= c_og

            has_offload = bool(offload_attn_set or offload_mlp_set or offload_full_set)
            _is_r0 = (not dist.is_initialized()) or dist.get_rank() == 0
            if not _LOGGED or (group_max not in seen_t and _is_r0):
                _LOGGED = True
                seen_t.add(group_max)
                if _is_r0:
                    print(
                        f"[ADAPTIVE-RECOMPUTE] mode={sync_mode or 'standalone'} group_max={group_max} -> full={len(full_set)}/{num_layers}, "
                        f"attn_only={len(attn_set)}/{num_layers}, off_full={len(offload_full_set)}, "
                        f"off_mlp={len(offload_mlp_set)}, off_attn={len(offload_attn_set)} "
                        f"(budget={budget_gib}G, eff={eff_budget:.1f}G, used={max_used_gib:.1f}G/{total_gib:.1f}G, est_avail={avail:.1f}G)",
                        flush=True,
                    )

            if not full_set and not attn_set and not has_offload:
                return orig_ckpt_fwd(
                    self, hidden_states, attention_mask, context, context_mask,
                    rotary_pos_emb, attention_bias, packed_seq_params,
                    use_inner_quantization_context, padding_mask=padding_mask,
                    extract_layer_indices=extract_layer_indices,
                    layer_offset=layer_offset, input_ids=input_ids,
                )

            is_dual_rope = isinstance(rotary_pos_emb, (tuple, list))
            rotary_pos_emb_t = rotary_pos_emb if is_dual_rope else (None, rotary_pos_emb)

            def custom_full(layer):
                def custom_forward(
                    hs, attn_mask, ctx, ctx_mask, rpe_local, rpe_global, pm=None
                ):
                    rpe = (rpe_local, rpe_global) if is_dual_rope else rpe_global
                    with nullcontext():
                        return layer(
                            hidden_states=hs,
                            attention_mask=attn_mask,
                            context=ctx,
                            context_mask=ctx_mask,
                            rotary_pos_emb=rpe,
                            attention_bias=attention_bias,
                            inference_context=None,
                            packed_seq_params=packed_seq_params,
                            padding_mask=pm,
                            input_ids=input_ids,
                        )
                return custom_forward

            def custom_mlp(layer):
                def mlp_forward(hs, pm):
                    return layer._forward_mlp(
                        hs,
                        None,
                        padding_mask=pm,
                        input_ids=input_ids,
                        packed_seq_params=packed_seq_params,
                        mhc_recompute_manager=getattr(layer, "_mhc_recompute_manager", None),
                    )
                return mlp_forward

            _step_offload = enable_qsa_offload and _pp_ok and has_offload
            if _step_offload:
                if not reset_microbatch_slab():
                    # P0-05: live activations still reference slab; skip offload for this microbatch
                    offload_full_set = set()
                    offload_attn_set = set()
                    offload_mlp_set = set()
                    has_offload = False
                    _step_offload = False
            else:
                offload_full_set = set()
                offload_attn_set = set()
                offload_mlp_set = set()
                has_offload = False
            _rpe_excl = (
                tuple(t for t in rotary_pos_emb if isinstance(t, torch.Tensor))
                if isinstance(rotary_pos_emb, (tuple, list))
                else ((rotary_pos_emb,) if isinstance(rotary_pos_emb, torch.Tensor) else ())
            )
            prev_offload_state = None
            pending_prefetch = {}
            for layer_idx in range(num_layers):
                layer = self._get_layer(layer_idx)
                if layer_idx in full_set:
                    hidden_states, context = custom_full(layer)(
                        hidden_states, attention_mask, context, context_mask,
                        *rotary_pos_emb_t, padding_mask,
                    )
                elif layer_idx in offload_full_set:
                    with offload_attention_context(
                        self, layer_idx, (hidden_states, attention_mask, context, *_rpe_excl), prev_offload_state
                    ) as off_state:
                        hidden_states, context = custom_full(layer)(
                            hidden_states, attention_mask, context, context_mask,
                            *rotary_pos_emb_t, padding_mask,
                        )
                    prev_offload_state = off_state
                    trig_idx = min(layer_idx + offload_prefetch_dist, num_layers - 1)
                    pending_prefetch.setdefault(trig_idx, []).append(off_state)
                elif layer_idx in attn_set and hasattr(layer, "_forward_attention") and hasattr(layer, "_forward_mlp") and hasattr(layer, "_mhc_recompute_manager"):
                    rpe = rotary_pos_emb
                    hidden_states, context = layer._forward_attention(
                        hidden_states=hidden_states,
                        attention_mask=attention_mask,
                        context=context,
                        context_mask=context_mask,
                        rotary_pos_emb=rpe,
                        attention_bias=attention_bias,
                        inference_context=None,
                        packed_seq_params=packed_seq_params,
                        padding_mask=padding_mask,
                        input_ids=input_ids,
                        mhc_recompute_manager=getattr(layer, "_mhc_recompute_manager", None),
                    )
                    if layer_idx in offload_mlp_set:
                        with offload_attention_context(
                            self, layer_idx, (hidden_states,), prev_offload_state
                        ) as off_state:
                            hidden_states = custom_mlp(layer)(hidden_states, padding_mask)
                        prev_offload_state = off_state
                        trig_idx = min(layer_idx + offload_prefetch_dist, num_layers - 1)
                        pending_prefetch.setdefault(trig_idx, []).append(off_state)
                    else:
                        hidden_states = tensor_parallel.checkpoint(
                            custom_mlp(layer),
                            cfg.distribute_saved_activations,
                            hidden_states,
                            padding_mask,
                        )
                elif layer_idx in offload_attn_set and hasattr(layer, "_forward_attention") and hasattr(layer, "_forward_mlp") and hasattr(layer, "_mhc_recompute_manager"):
                    rpe = rotary_pos_emb
                    with offload_attention_context(
                        self, layer_idx, (hidden_states, attention_mask, context, *_rpe_excl), prev_offload_state
                    ) as off_state:
                        hidden_states, context = layer._forward_attention(
                            hidden_states=hidden_states,
                            attention_mask=attention_mask,
                            context=context,
                            context_mask=context_mask,
                            rotary_pos_emb=rpe,
                            attention_bias=attention_bias,
                            inference_context=None,
                            packed_seq_params=packed_seq_params,
                            padding_mask=padding_mask,
                            input_ids=input_ids,
                            mhc_recompute_manager=getattr(layer, "_mhc_recompute_manager", None),
                        )
                    prev_offload_state = off_state
                    trig_idx = min(layer_idx + offload_prefetch_dist, num_layers - 1)
                    pending_prefetch.setdefault(trig_idx, []).append(off_state)
                    hidden_states = tensor_parallel.checkpoint(
                        custom_mlp(layer),
                        cfg.distribute_saved_activations,
                        hidden_states,
                        padding_mask,
                    )
                else:
                    hidden_states, context = tensor_parallel.checkpoint(
                        custom_full(layer),
                        cfg.distribute_saved_activations,
                        hidden_states,
                        attention_mask,
                        context,
                        context_mask,
                        *rotary_pos_emb_t,
                        padding_mask,
                    )
                if layer_idx in pending_prefetch:
                    for off_st in pending_prefetch.pop(layer_idx):
                        hidden_states = attach_prefetch_trigger(hidden_states, off_st)
            if enable_qsa_offload and has_offload and dist.get_rank() == 0:
                slab = get_slab()
                if group_max not in seen_t or slab.used_bytes > 0:
                    pass
                if not hasattr(self, "_qsa_off_logged"):
                    self._qsa_off_logged = set()
                if group_max not in self._qsa_off_logged:
                    self._qsa_off_logged.add(group_max)
                    print(
                        f"[HOST-OFFLOAD] group_max={group_max} full={len(offload_full_set)} mlp={len(offload_mlp_set)} "
                        f"attn={len(offload_attn_set)} used={slab.used_bytes/1024**3:.2f}G "
                        f"slab_alloc={len(slab.chunks)*4}G/{slab.max_bytes/1024**3:.0f}G",
                        flush=True,
                    )
            return hidden_states

        _adaptive_checkpointed_forward._adaptive_recompute_orig_checkpointed_forward = orig_ckpt_fwd
        _adaptive_checkpointed_forward._is_adaptive_recompute_wrapper = True
        cls._checkpointed_forward = _adaptive_checkpointed_forward
        print(
            f"[ADAPTIVE-RECOMPUTE] Hooked 2-tier sublayer TransformerBlock._checkpointed_forward "
            f"(budget={budget_gib}G, mtp_budget={mtp_budget_gib}G, headroom={headroom_gib}G/{mtp_headroom_gib}G, trans={transient_per_k}G/k, attn={attn_per_k}G/k, mlp={mlp_per_k}G/k, sublayer={enable_sublayer}) (pid={os.getpid()})",
            flush=True,
        )
    except RuntimeError:
        _PATCHED = False
        raise
    except Exception as e:
        print(f"[ADAPTIVE-RECOMPUTE] Hook skipped: {e}", flush=True)
