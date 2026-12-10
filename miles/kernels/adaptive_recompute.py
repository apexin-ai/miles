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
# P0-06: sync across DP as well as EP/TP/CP so every DP rank chooses an identical recompute
# tier (preserves F8 --overlap-grad-reduce & vision_grad_sync isomorphic backward graph).
_GROUP_ORDER = ("ep", "tp", "cp", "dp")
_GROUP_GETTERS = {
    "ep": "get_expert_model_parallel_group",
    "tp": "get_tensor_model_parallel_group",
    "cp": "get_context_parallel_group",
    "dp": "get_data_parallel_group",
}


def is_enabled() -> bool:
    return os.environ.get("MILES_ADAPTIVE_RECOMPUTE", "1") == "1"


def _compute_group_max_tokens_and_used_mib(hidden_states: torch.Tensor, cfg) -> Tuple[int, float, float]:
    from megatron.core import parallel_state as ps

    dev = hidden_states.device
    cp_size = int(getattr(cfg, "context_parallel_size", 1) or 1)
    n = (
        int(hidden_states.shape[0])
        * int(hidden_states.shape[1])
        * (cfg.tensor_model_parallel_size if cfg.sequence_parallel else 1)
        * cp_size
    )
    # True physical HBM occupied excluding PyTorch reusable free pool:
    # true_used = memory_allocated + non_pytorch_driver_used
    alloc_b = torch.cuda.memory_allocated(dev)
    res_b = torch.cuda.memory_reserved(dev)
    free_b, total_b = torch.cuda.mem_get_info(dev)
    non_torch_b = max(0, (total_b - free_b) - res_b)
    true_used_mib = int((alloc_b + non_torch_b + (1 << 20) - 1) >> 20)
    x = torch.tensor([n, true_used_mib], dtype=torch.int64, device=dev)
    for name in _GROUP_ORDER:
        g = getattr(ps, _GROUP_GETTERS[name])()
        if dist.get_world_size(g) > 1:
            dist.all_reduce(x, op=dist.ReduceOp.MAX, group=g)
    return int(x[0].item()), float(x[1].item()) / 1024.0, float(total_b) / float(1 << 30)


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
        budget_gib = float(budget_env) if budget_env is not None else 124.0
        headroom_gib = float(headroom_env) if headroom_env is not None else 24.0
        transient_per_k = float(os.environ.get("MILES_ADAPTIVE_RECOMPUTE_TRANSIENT_PER_K", "0.42"))
        attn_per_k = float(os.environ.get("MILES_ADAPTIVE_RECOMPUTE_ATTN_PER_K", "0.022"))
        mlp_per_k = float(os.environ.get("MILES_ADAPTIVE_RECOMPUTE_MLP_PER_K", "0.040"))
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
            group_max, max_used_gib, total_gib = _compute_group_max_tokens_and_used_mib(hidden_states, cfg)
            t_k = group_max / 1000.0
            eff_budget = budget_gib
            eff_headroom = headroom_gib
            # When MTP is active, chunked_lm_head is bypassed; reserve extra headroom for full logits.
            if getattr(cfg, "mtp_num_layers", None):
                if budget_env is None:
                    eff_budget = min(eff_budget, 108.0)
                if headroom_env is None and eff_headroom > 0.0:
                    eff_headroom = max(eff_headroom, 34.0)
            if eff_headroom > 0.0:
                dyn_cap = max(0.0, (total_gib - max_used_gib) - eff_headroom)
                eff_budget = min(eff_budget, dyn_cap)
            avail = eff_budget - transient_per_k * t_k
            num_layers = self.num_layers_per_pipeline_rank
            full_set, attn_set = _plan_layers(
                self, avail, t_k, attn_per_k, mlp_per_k, enable_sublayer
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
            if not _LOGGED or (group_max not in seen_t and dist.get_rank() == 0):
                _LOGGED = True
                seen_t.add(group_max)
                if dist.get_rank() == 0:
                    print(
                        f"[ADAPTIVE-RECOMPUTE] group_max={group_max} -> full={len(full_set)}/{num_layers}, "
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

        cls._checkpointed_forward = _adaptive_checkpointed_forward
        print(
            f"[ADAPTIVE-RECOMPUTE] Hooked 2-tier sublayer TransformerBlock._checkpointed_forward "
            f"(budget={budget_gib}G, trans={transient_per_k}G/k, attn={attn_per_k}G/k, mlp={mlp_per_k}G/k, sublayer={enable_sublayer}) (pid={os.getpid()})",
            flush=True,
        )
    except RuntimeError:
        _PATCHED = False
        raise
    except Exception as e:
        print(f"[ADAPTIVE-RECOMPUTE] Hook skipped: {e}", flush=True)
