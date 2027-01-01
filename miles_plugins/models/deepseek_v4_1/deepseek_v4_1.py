import copy
import os
import time
from collections import defaultdict
from contextlib import contextmanager

import einops
import torch
import torch.nn as nn
from megatron.core.extensions.transformer_engine import TEColumnParallelLinear, TELinear, TENorm, TERowParallelLinear
from megatron.core.models.gpt import experimental_attention_variant_module_specs as _eav_specs
from megatron.core.models.gpt.experimental_attention_variant_module_specs import (
    get_transformer_block_with_experimental_attention_variant_spec,
)
from megatron.core.models.gpt.gpt_model import GPTModel
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_parallel.layers import set_tensor_model_parallel_attributes
from megatron.core.tensor_parallel.mappings import (
    copy_to_tensor_model_parallel_region,
    gather_from_sequence_parallel_region,
    reduce_from_tensor_model_parallel_region,
    reduce_scatter_to_sequence_parallel_region,
    scatter_to_sequence_parallel_region,
)
from megatron.core.transformer import transformer_block as _transformer_block
from megatron.core.transformer.hyper_connection import BroadcastTensorFused, HyperConnectionModule
from megatron.core.transformer.module import MegatronModule, mark_keep_in_fp32
from megatron.core.transformer.spec_utils import ModuleSpec
from megatron.core.transformer.transformer_block import TransformerBlock, get_num_layers_to_build
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.core.transformer.transformer_layer import HyperConnectionTransformerLayer, get_transformer_layer_offset
from megatron.core.transformer.utils import make_sharded_tensors_for_checkpoint

from miles.kernels.attention.dsa import sparse_attention
from miles.kernels.hyper_connection.mhc import mhc_aggregate, mhc_mix
from miles.kernels.position.rope import apply_rotary_emb, apply_rotary_emb_tail_inplace
from miles.kernels.quant.fake_quant import fake_quant_compressed_kv
from miles.utils.hf_utils.config import load_hf_config
from miles_plugins.models.deepseek_v4.ops.cp_utils import (
    all_gather_cp,
    cp_window_halo,
    get_freqs_cis_for_cp,
    get_q_positions_for_cp,
    get_window_topk_idxs_cp,
    get_window_topk_idxs_cp_halo,
)
from miles_plugins.models.deepseek_v4.ops.grouped_matmul import GroupedMatmul
from miles_plugins.models.deepseek_v4.ops.rope import wrapped_precompute_freqs_cis
from miles_plugins.models.deepseek_v4_1.engram import DeepSeekV41Engram
from miles_plugins.models.deepseek_v4_1.ops.compressor import DeepSeekV41Compressor
from miles_plugins.models.deepseek_v4_1.ops.indexer import DeepSeekV41Indexer
from miles.backends.megatron_utils.v41_vpp_zb import (
    V41ActiveContext,
    get_weight_grad_store,
    maybe_install_zb1p_schedule_hooks,
    resolve_v41_chunk_bounds,
)
from miles_plugins.models.deepseek_v4_1.ops.kvnorm import compressed_kv_stored, kv_norm_rope_fp8

HC_FUSED = os.environ.get("MILES_DSV41_HC_FUSED", "1") == "1"


class _V41StepProfiler:
    """Zero-sync CUDA-event profiler for DeepSeek-V4.1 1M step breakdown (rank 0 only)."""

    def __init__(self):
        self.enabled = os.environ.get("MILES_DSV41_PROFILE_STEP", "0") == "1"
        self.events: dict[str, list[tuple[torch.cuda.Event, torch.cuda.Event]]] = defaultdict(list)
        self.bwd_stack: dict[str, list[torch.cuda.Event]] = defaultdict(list)
        self.cpu_ms: dict[str, float] = defaultdict(float)
        self.cpu_cnt: dict[str, int] = defaultdict(int)
        self.mb_idx = 0
        self.in_fwd = False
        self.fwd_start_wall = 0.0
        self.fwd_end_wall = 0.0

    def active(self) -> bool:
        if not self.enabled:
            return False
        if torch.distributed.is_initialized() and torch.distributed.get_rank() != 0:
            return False
        return True

    @contextmanager
    def span(self, name: str):
        if not self.active():
            yield
            return
        prefix = "fwd/" if (self.in_fwd or not torch.is_grad_enabled()) else "recomp/"
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        try:
            yield
        finally:
            e.record()
            self.events[prefix + name].append((s, e))

    def bwd_start(self, name: str):
        if not self.active():
            return
        s = torch.cuda.Event(enable_timing=True)
        s.record()
        self.bwd_stack[name].append(s)

    def bwd_end(self, name: str):
        if not self.active():
            return
        stk = self.bwd_stack.get(name)
        if not stk:
            return
        s = stk.pop()
        e = torch.cuda.Event(enable_timing=True)
        e.record()
        self.events["bwd/" + name].append((s, e))

    def add_cpu(self, name: str, dt_s: float):
        if self.active():
            self.cpu_ms[name] += dt_s * 1000.0
            self.cpu_cnt[name] += 1

    def flush(self, tag: str):
        if not self.active():
            return
        torch.cuda.synchronize()
        now = time.perf_counter()
        rows = []
        for k, evs in self.events.items():
            tot = sum(s.elapsed_time(e) for s, e in evs)
            rows.append((tot, k, len(evs), "gpu"))
        for k, tot in self.cpu_ms.items():
            rows.append((tot, k, self.cpu_cnt[k], "cpu"))
        rows.sort(reverse=True)
        wall_s = (
            (now - self.fwd_start_wall)
            if tag == "fwd_end"
            else (now - self.fwd_end_wall if self.fwd_end_wall > 0 else 0.0)
        )
        print(
            f"[V41-PROF mb={self.mb_idx} {tag} wall={wall_s:.2f}s]",
            " | ".join(f"{k}={tot:.0f}ms({cnt})" for tot, k, cnt, _ in rows),
            flush=True,
        )
        self.events.clear()
        self.bwd_stack.clear()
        self.cpu_ms.clear()
        self.cpu_cnt.clear()
        if tag == "fwd_end":
            self.fwd_end_wall = now
        elif tag == "bwd_end":
            self.mb_idx += 1


class _ProfBwdMark(torch.autograd.Function):
    """Zero-copy autograd marker recording GPU CUDA-event start/end during backward."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, name: str, is_start: bool):
        ctx.name = name
        ctx.is_start = is_start
        return x

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        if ctx.is_start:
            _V41_PROF.bwd_start(ctx.name)
        else:
            _V41_PROF.bwd_end(ctx.name)
        return grad_out, None, None


_V41_PROF = _V41StepProfiler()
_V41_SKIP_MLP_CTX = [False]

V41_CONFIG_FIELDS = (
    "kv_source_layer_ids",
    "index_source_layer_ids",
    "candidate_source_layer_id",
    "candidate_topk_blocks",
    "candidate_block_size",
    "engram_layer_ids",
    "engram_num_embeddings",
    "engram_max_ngram_size",
    "engram_vocab_size",
    "engram_n_heads",
    "engram_head_dim",
    "engram_pad_token_id",
    "engram_compressed_vocab_size",
)


class V41Runtime:
    def __init__(self):
        self._engram_clear_fns = []
        self.reset()

    def __deepcopy__(self, memo):
        return self

    def register_engram_clear(self, fn):
        if fn not in self._engram_clear_fns:
            self._engram_clear_fns.append(fn)

    def reset_transient(self):
        self.pre = None
        self.input_ids = None
        self.cu_seqlens = None
        self.latent = {}
        self.index_k = {}
        self.topk = None
        self.candidates = None

    def reset(self, *, clear_engram: bool = True):
        self.reset_transient()
        self.saved_input_ids = None
        self.saved_cu_seqlens = None
        self.saved_latent = {}
        self.saved_index_k = {}
        self.saved_topk = {}
        self.saved_candidates = None
        self.latent_grad_accum = {}
        self.live_latent = {}
        if clear_engram:
            for fn in self._engram_clear_fns:
                fn()


class _V41LatentConsume(torch.autograd.Function):
    """Attach a zero-copy side-channel consumer of saved_latent[key] during recompute backward."""

    @staticmethod
    def forward(ctx, latent: torch.Tensor, rt: V41Runtime, key: int):
        ctx.rt = rt
        ctx.key = key
        ctx.fp32_accum = os.environ.get("MILES_DSV41_DEFER_LATENT_TP_AR", "0") == "1"
        return latent

    @staticmethod
    def backward(ctx, grad_latent: torch.Tensor):
        if grad_latent is not None:
            key = ctx.key
            g = grad_latent.detach().float() if ctx.fp32_accum else grad_latent.detach()
            if key in ctx.rt.latent_grad_accum:
                ctx.rt.latent_grad_accum[key].add_(g)
            else:
                ctx.rt.latent_grad_accum[key] = g.clone() if g.data_ptr() == grad_latent.data_ptr() else g
        return None, None, None


class _V41LatentInject(torch.autograd.Function):
    """Inject accumulated downstream d_latent[key] back into the live compressor output at source layer."""

    @staticmethod
    def forward(ctx, output: torch.Tensor, latent: torch.Tensor, rt: V41Runtime, key: int):
        ctx.rt = rt
        ctx.key = key
        ctx.latent_dtype = latent.dtype
        return output

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        grad_latent = ctx.rt.latent_grad_accum.pop(ctx.key, None)
        if grad_latent is not None and grad_latent.dtype != ctx.latent_dtype:
            grad_latent = grad_latent.to(ctx.latent_dtype)
        ctx.rt.saved_latent.pop(ctx.key, None)
        ctx.rt.live_latent.pop(ctx.key, None)
        return grad_output, grad_latent, None, None


_V41_VP_STAGE_STACK: list[int] = []


def _push_v41_vp_stage(vp_stage: int | None):
    from contextlib import contextmanager

    @contextmanager
    def _cm():
        if vp_stage is None:
            yield
            return
        _V41_VP_STAGE_STACK.append(int(vp_stage))
        try:
            yield
        finally:
            _V41_VP_STAGE_STACK.pop()

    return _cm()


def _resolve_vp_stage(config, *, vp_stage: int | None = None, layer_id: int | None = None) -> int | None:
    if vp_stage is not None:
        return int(vp_stage)
    if layer_id is not None:
        lmap = getattr(config, "v41_layer_to_vp", None)
        if lmap is not None and int(layer_id) in lmap:
            return int(lmap[int(layer_id)])
    if _V41_VP_STAGE_STACK:
        return _V41_VP_STAGE_STACK[-1]
    return None


def get_runtime(config, *, vp_stage: int | None = None, layer_id: int | None = None) -> V41Runtime:
    """Return the VPP-isolated `V41Runtime` for `(config, vp_stage / layer_id)`.

    Under `VPP > 1`, each virtual pipeline chunk holds its own `V41Runtime` in
    `config.v41_runtimes[vp_key]` so interleaved 1F1B forwards and checkpoint recompute
    backwards across `vp_stage=0` and `vp_stage=1` NEVER clobber each other's
    `pre / latent / index_k / topk / candidates / input_ids / engram` state.
    """
    rts = getattr(config, "v41_runtimes", None)
    if rts:
        eff_vp = _resolve_vp_stage(config, vp_stage=vp_stage, layer_id=layer_id)
        if eff_vp is not None and eff_vp in rts:
            return rts[eff_vp]
        if 0 in rts:
            return rts[0]
    return config.v41_runtime


def get_all_runtimes(config) -> list[V41Runtime]:
    """Return all unique `V41Runtime` instances registered on `config` across all VPP stages."""
    out: list[V41Runtime] = []
    seen: set[int] = set()
    rts = getattr(config, "v41_runtimes", None)
    if rts:
        for rt in rts.values():
            if rt is not None and id(rt) not in seen:
                seen.add(id(rt))
                out.append(rt)
    fallback = getattr(config, "v41_runtime", None)
    if fallback is not None and id(fallback) not in seen:
        out.append(fallback)
    return out


def apply_v41_config(config, hf_config):
    for field in V41_CONFIG_FIELDS:
        value = getattr(hf_config, field)  # config-access-exempt: HF field name is selected from V41_CONFIG_FIELDS
        setattr(config, f"v41_{field}", tuple(value) if isinstance(value, list) else value)


def v41_aggregate(x: torch.Tensor, pre: torch.Tensor | None, n: int) -> torch.Tensor:
    s, b, nc = x.shape
    if pre is None:
        return x.view(s, b, n, nc // n)[:, :, 0].to(x.dtype)
    if HC_FUSED and x.is_cuda:
        return mhc_aggregate(x, pre, n)
    streams = x.view(s, b, n, nc // n).float()
    return (pre.float().unsqueeze(-1) * streams).sum(dim=2).to(x.dtype)


def v41_pack_pre(pre: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    hi = pre.to(dtype)
    lo = (pre - hi.float()).to(dtype)
    return torch.cat([hi, lo], dim=-1)


def v41_unpack_pre(packed: torch.Tensor, n: int) -> torch.Tensor:
    return packed[..., :n].float() + packed[..., n:].float()


def v41_kv_source_layer(config, layer_id: int):
    ratio = config.csa_compress_ratios[layer_id]
    if not ratio:
        return None
    return max(
        layer
        for layer in config.v41_kv_source_layer_ids
        if layer <= layer_id and config.csa_compress_ratios[layer] == ratio
    )


def v41_index_source_layer(config, layer_id: int):
    ratio = config.csa_compress_ratios[layer_id]
    if not ratio:
        return None
    sources = [
        layer
        for layer in config.v41_index_source_layer_ids
        if layer <= layer_id and config.csa_compress_ratios[layer] == ratio
    ]
    return max(sources) if sources else None


def v41_pipeline_bounds(config, vp_stage):
    return resolve_v41_chunk_bounds(config, vp_stage)


_CARRY_PRE, _CARRY_IDS, _CARRY_LATENT, _CARRY_INDEX_K, _CARRY_TOPK, _CARRY_CAND, _CARRY_CU_SEQLENS = range(7)
_CARRY_HEADER_INTS = 64


def _bits_to_bf16(t: torch.Tensor) -> torch.Tensor:
    t = t.detach().contiguous().flatten()
    if t.dtype == torch.bool:
        t = t.view(torch.uint8)
    if t.dtype == torch.uint8:
        if t.numel() % 2:
            t = torch.nn.functional.pad(t, (0, 1))
        return t.view(torch.bfloat16)
    if t.dtype != torch.int32:
        t = t.to(torch.int32)
    return t.view(torch.bfloat16)


class V41IdsOnlyPlan:
    input_ids = True
    latent_keys = ()
    index_k_keys = ()
    topk = False
    candidates = False


class V41PreOnlyPlan:
    input_ids = False
    latent_keys = ()
    index_k_keys = ()
    topk = False
    candidates = False


class V41CarryPlan:
    def __init__(self, config, layer_id: int):
        n_layers = config.num_layers
        ratios = config.csa_compress_ratios
        later = range(layer_id + 1, n_layers)
        self.latent_keys = sorted(
            {v41_kv_source_layer(config, layer) for layer in later if ratios[layer]} & set(range(layer_id + 1))
        )
        self.index_k_keys = sorted(
            {
                v41_kv_source_layer(config, layer)
                for layer in later
                if ratios[layer] and layer in config.v41_index_source_layer_ids
            }
            & set(range(layer_id + 1))
        )
        nxt = layer_id + 1
        self.topk = nxt < n_layers and ratios[nxt] > 0 and nxt not in config.v41_index_source_layer_ids
        cand = config.v41_candidate_source_layer_id
        self.candidates = 0 <= cand <= layer_id and any(cand < layer and ratios[layer] for layer in later)
        self.candidate_block_size = config.v41_candidate_block_size
        self.input_ids = getattr(
            config, "v41_vision_enabled", False
        ) or (  # config-access-exempt: V4.1 configs built outside get_dsv41_spec omit the image extension
            bool(config.v41_engram_layer_ids) and layer_id < max(config.v41_engram_layer_ids)
        )


_V41_CARRY_HEADER_REGISTRY: dict[tuple[int, int, tuple[int, ...], torch.dtype], tuple[int, tuple[int, ...]]] = {}
_V41_VALID_CARRY_KINDS = (_CARRY_PRE, _CARRY_IDS, _CARRY_LATENT, _CARRY_INDEX_K, _CARRY_TOPK, _CARRY_CAND, _CARRY_CU_SEQLENS)


def v41_zero_sync_carry_header_enabled() -> bool:
    """Wave 25-A: propagate packed carry headers on CPU to eliminate 100ms+ `.tolist()` DtoH DMA stalls."""
    return os.environ.get("MILES_DSV41_ZERO_SYNC_CARRY_HEADER", "1").strip().lower() in ("1", "true", "yes", "on")


def _v41_is_valid_carry_header(hdr: tuple[int, ...]) -> bool:
    if not hdr:
        return False
    n_sec = int(hdr[0])
    max_sec = (_CARRY_HEADER_INTS - 1) // 5
    if n_sec < 0 or n_sec > max_sec or len(hdr) < 1 + 5 * n_sec:
        return False
    for i in range(n_sec):
        kind, _key, d0, d1, d2 = hdr[1 + 5 * i : 6 + 5 * i]
        if kind not in _V41_VALID_CARRY_KINDS or d0 < 0 or d1 < 0 or d2 < 0:
            return False
    return True


def v41_register_carry_header(t: torch.Tensor, header: list[int] | tuple[int, ...]) -> None:
    """Attach immutable carry header metadata keyed by `(data_ptr, offset, shape, dtype)` with storage-lifetime eviction.

    Using `weakref.finalize(t.untyped_storage(), ...)` guarantees:
      1. Survives PyTorch C++ `ctx.saved_tensors` and `.detach()` wrapper recreation (100% hit in BWD recompute!),
      2. Evicts the exact microsecond the C++ `StorageImpl` is freed (BEFORE allocator address reuse -> 0 stale hits!),
      3. Holds ZERO GPU tensor references (0 bytes HBM leak!).
    """
    import weakref

    hdr = tuple(int(x) for x in header)
    key = (int(t.data_ptr()), int(t.storage_offset()), tuple(t.shape), t.dtype)
    _V41_CARRY_HEADER_REGISTRY[key] = (int(t._version), hdr)
    try:
        t._v41_carry_header = hdr
    except Exception:
        pass
    try:
        def _evict(k=key, expected=hdr):
            cur = _V41_CARRY_HEADER_REGISTRY.get(k)
            if cur is not None and cur[1] is expected:
                _V41_CARRY_HEADER_REGISTRY.pop(k, None)

        weakref.finalize(t.untyped_storage(), _evict)
    except Exception:
        pass


def v41_lookup_carry_header(t: torch.Tensor) -> tuple[int, ...] | None:
    """Return cached immutable carry header tuple for `t`, or `None` if absent/mutated."""
    if not isinstance(t, torch.Tensor):
        return None
    key = (int(t.data_ptr()), int(t.storage_offset()), tuple(t.shape), t.dtype)
    ent = _V41_CARRY_HEADER_REGISTRY.get(key)
    if ent is not None:
        return ent[1] if ent[0] == int(t._version) else None
    hdr = getattr(t, "_v41_carry_header", None)
    if isinstance(hdr, tuple) and _v41_is_valid_carry_header(hdr):
        return hdr
    return None


def v41_prefetch_carry_header(hidden: torch.Tensor, base_cols: int) -> tuple[int, ...] | None:
    """Pre-read only the 192-byte carry header on PP stage entry BEFORE `_pack()` queues GiBs onto `d2h_stream`.

    Strictly validates shape/dtype/header structure so ordinary 3D `[S, B, H]` activations are never misread.
    """
    if not v41_zero_sync_carry_header_enabled():
        return None
    if (
        not isinstance(hidden, torch.Tensor)
        or hidden.ndim != 3
        or hidden.dtype != torch.bfloat16
        or hidden.shape[-1] <= base_cols
    ):
        return None
    existing = v41_lookup_carry_header(hidden)
    if existing is not None:
        return existing
    carry_cols = int(hidden.shape[-1]) - int(base_cols)
    need_bf16 = 2 * _CARRY_HEADER_INTS
    if int(hidden.shape[0]) * int(hidden.shape[1]) * carry_cols < need_bf16:
        return None
    rows_needed = (need_bf16 + carry_cols - 1) // carry_cols
    hdr_slice = (
        hidden.detach()
        .reshape(-1, int(hidden.shape[-1]))[:rows_needed, int(base_cols) :]
        .contiguous()
        .flatten()[:need_bf16]
    )
    hdr = tuple(hdr_slice.view(torch.int32).tolist())
    if not _v41_is_valid_carry_header(hdr):
        return None
    v41_register_carry_header(hidden, hdr)
    return hdr


def v41_pack_carry(hidden: torch.Tensor, rt, plan: V41CarryPlan) -> torch.Tensor:
    s, b, _ = hidden.shape
    dt = hidden.dtype
    meta, parts = [], []

    def add(kind, key, shape, flat):
        meta.append([kind, key, *shape, *([0] * (3 - len(shape)))])
        parts.append(flat if flat.dtype == dt else flat.to(dt))

    if rt.pre is not None:
        add(_CARRY_PRE, 0, rt.pre.shape, v41_pack_pre(rt.pre, dt).flatten())
    if plan.input_ids:
        add(_CARRY_IDS, 0, rt.input_ids.shape, _bits_to_bf16(rt.input_ids))
    for k in plan.latent_keys:
        add(_CARRY_LATENT, k, rt.latent[k].shape, rt.latent[k].flatten())
    for k in plan.index_k_keys:
        add(_CARRY_INDEX_K, k, rt.index_k[k].shape, rt.index_k[k].flatten())
    if plan.topk:
        add(_CARRY_TOPK, 0, rt.topk.shape, _bits_to_bf16(rt.topk))
    if plan.candidates and rt.candidates is not None:
        if rt.candidates.dtype == torch.bool:
            bs = plan.candidate_block_size
            blocks = rt.candidates[..., ::bs]
            add(_CARRY_CAND, bs, (*rt.candidates.shape[:-1], rt.candidates.shape[-1]), _bits_to_bf16(blocks))
        else:
            # Compact int32 candidate block indices [B, S_q, K_blocks]
            add(_CARRY_CAND, 0, rt.candidates.shape, _bits_to_bf16(rt.candidates))
    if rt.cu_seqlens is not None and rt.cu_seqlens.numel() > 2:
        add(_CARRY_CU_SEQLENS, 0, rt.cu_seqlens.shape, _bits_to_bf16(rt.cu_seqlens))
    flat_meta = [v for m in meta for v in m]
    if os.environ.get("MILES_DSV41_FAST_CARRY", "0") == "1" and hidden.is_cuda:
        from miles.kernels.linear.b300_wave17_fusions import pack_carry_header_pinned

        header = pack_carry_header_pinned(len(meta), flat_meta, _CARRY_HEADER_INTS, hidden.device)
    else:
        header = torch.zeros(_CARRY_HEADER_INTS, dtype=torch.int32, device=hidden.device)
        header[0] = len(meta)
        header[1 : 1 + len(flat_meta)] = torch.tensor(flat_meta, dtype=torch.int32, device=hidden.device)
    parts.insert(0, header.view(torch.bfloat16))
    flat = torch.cat(parts)
    if os.environ.get("MILES_DSV41_FAST_CARRY", "0") == "1":
        from miles.kernels.linear.b300_kineto_fusions import fast_carry_cat

        out = fast_carry_cat(hidden, flat)
    else:
        rows = s * b
        pad = (-flat.numel()) % rows
        if pad:
            flat = torch.nn.functional.pad(flat, (0, pad))
        out = torch.cat([hidden, flat.view(s, b, -1)], dim=-1)
    if v41_zero_sync_carry_header_enabled():
        hdr_pad = max(0, _CARRY_HEADER_INTS - 1 - len(flat_meta))
        v41_register_carry_header(out, (len(meta), *flat_meta, *([0] * hdr_pad)))
    return out


def v41_unpack_carry(hidden: torch.Tensor, rt, base_cols: int, *, clear_saved: bool = True) -> torch.Tensor:
    if clear_saved:
        # Preserve cross-microbatch Engram FIFO cache during PP/VPP 1F1B warmup & recompute
        rt.reset(clear_engram=False)
    else:
        rt.reset_transient()
    if hidden.shape[-1] == base_cols:
        return hidden
    raw_hidden = hidden
    zero_sync_on = v41_zero_sync_carry_header_enabled()
    cached_header = v41_lookup_carry_header(raw_hidden) if zero_sync_on else None
    if os.environ.get("MILES_DSV41_FAST_CARRY", "0") == "1":
        from miles.kernels.linear.b300_kineto_fusions import fast_carry_split

        hidden, carry = fast_carry_split(hidden, base_cols)
    else:
        carry = hidden[..., base_cols:].contiguous().flatten()
        hidden = hidden[..., :base_cols].contiguous()
    if cached_header is not None:
        header = cached_header
    else:
        header = carry[: 2 * _CARRY_HEADER_INTS].detach().view(torch.int32).tolist()
        if zero_sync_on and _v41_is_valid_carry_header(tuple(header)):
            v41_register_carry_header(raw_hidden, header)
    off = 2 * _CARRY_HEADER_INTS
    for i in range(header[0]):
        kind, key, d0, d1, d2 = header[1 + 5 * i : 6 + 5 * i]
        if kind == _CARRY_PRE:
            n = 2 * d0 * d1 * d2
            rt.pre = v41_unpack_pre(carry[off : off + n].view(d0, d1, 2 * d2), d2)
        elif kind == _CARRY_IDS:
            n = 2 * d0 * d1
            rt.input_ids = carry[off : off + n].detach().view(torch.int32).view(d0, d1).to(torch.int64)
        elif kind == _CARRY_LATENT:
            n = d0 * d1 * d2
            rt.latent[key] = carry[off : off + n].view(d0, d1, d2)
        elif kind == _CARRY_INDEX_K:
            n = d0 * d1 * d2
            rt.index_k[key] = carry[off : off + n].view(d0, d1, d2)
        elif kind == _CARRY_TOPK:
            n = 2 * d0 * d1 * d2
            rt.topk = carry[off : off + n].detach().view(torch.int32).view(d0, d1, d2).to(torch.int64)
        elif kind == _CARRY_CAND:
            if key == 0:
                n = 2 * d0 * d1 * d2
                rt.candidates = carry[off : off + n].detach().view(torch.int32).view(d0, d1, d2)
            else:
                bs = key
                nb = -(-d2 // bs)
                n = (d0 * d1 * nb + 1) // 2
                raw = carry[off : off + n].detach().view(torch.uint8)
                blocks = raw[: d0 * d1 * nb].view(d0, d1, nb).bool()
                rt.candidates = blocks.repeat_interleave(bs, dim=-1)[..., :d2]
        elif kind == _CARRY_CU_SEQLENS:
            n = 2 * d0
            rt.cu_seqlens = carry[off : off + n].detach().view(torch.int32).view(d0)
        else:
            raise ValueError(f"unknown carry section {kind}")
        off += n
    return hidden


class V41HyperConnection(HyperConnectionModule):
    def __init__(self, config: TransformerConfig, layer_number: int):
        super().__init__(config, layer_number)
        self.norm_eps = config.layernorm_epsilon

    def _projection_and_get_norm(self, x: torch.Tensor):
        if (
            os.environ.get("MILES_DSV41_FUSED_MHC_PROJ", "0") == "1"
            and x.is_cuda
            and x.dtype == torch.bfloat16
        ):
            from miles.kernels.hyper_connection.mhc_proj_rms_bf16 import mhc_proj_rms_bf16

            return mhc_proj_rms_bf16(x, self.mapping_proj.weight, self.norm_eps)
        return super()._projection_and_get_norm(x)

    def forward(self, hidden_states, mhc_recompute_manager=None, output_slot=None):
        if mhc_recompute_manager is not None or output_slot is not None:
            raise NotImplementedError("mHC recompute is not supported for the DeepSeek-V4.1 plugin")
        return self._forward_normal(hidden_states)

    def _forward_normal(self, hidden_states):
        rt = get_runtime(self.config, layer_id=self.layer_number - 1)
        s, b, _ = hidden_states.shape
        hs_for_mappings, hs_for_aggregate, hs_for_residual = BroadcastTensorFused.apply(
            hidden_states, self._fused_add_3_op
        )
        proj, r = self._projection_and_get_norm(hs_for_mappings)
        h_pre, h_post, h_res = self._compute_h(proj, r)
        h_res = self._sinkhorn_op(h_res.view(s, b, self.n, self.n), self.sinkhorn_iterations, self.sinkhorn_eps)
        aggregated = v41_aggregate(hs_for_aggregate, rt.pre, self.n)
        rt.pre = h_pre
        return aggregated, h_res, h_post, hs_for_residual

    def fused_h_res_h_post_bda(
        self, h_res, original_residual, h_post, layer_output_with_bias, dropout_prob, training, fused, manager=None
    ):
        x, bias = layer_output_with_bias
        assert bias is None
        if HC_FUSED and original_residual.is_cuda:
            return mhc_mix(x, original_residual, h_res, h_post, self.n)
        s, b, _ = original_residual.shape
        residual = original_residual.view(s, b, self.n, self.hidden_size).float()
        mixed = torch.einsum("sbij,sbid->sbjd", h_res.float(), residual)
        out = h_post.float().unsqueeze(-1) * x.float().unsqueeze(2) + mixed
        return out.view(s, b, self.n * self.hidden_size).to(original_residual.dtype)


class V41TransformerLayer(HyperConnectionTransformerLayer):
    def __init__(self, config: TransformerConfig, submodules, layer_number: int = 1, **kwargs):
        super().__init__(config, submodules, layer_number=layer_number, **kwargs)
        layer_id = self.layer_number - 1
        self.v41_engram = None
        if layer_id in config.v41_engram_layer_ids:
            self.v41_engram = DeepSeekV41Engram(
                config,
                layer_id,
                self.pg_collection.tp,
                getattr(
                    self.pg_collection, "cp", None
                ),  # config-access-exempt: Megatron process-group collections may omit context parallelism
            )
        self.v41_layer_id = layer_id
        self.v41_is_last = self.layer_number == config.num_layers
        self.v41_carry = getattr(
            config, "v41_carry_state", False
        )  # config-access-exempt: Megatron configurations without V4.1 carry support omit this extension
        self.v41_dedup_carry = getattr(
            config, "v41_dedup_carry", False
        )  # config-access-exempt: Megatron configurations without V4.1 carry support omit this extension
        self.v41_kv_source = v41_kv_source_layer(config, layer_id)
        self.v41_is_kv_source = layer_id in config.v41_kv_source_layer_ids
        self.v41_index_source = v41_index_source_layer(config, layer_id)
        self.v41_is_index_source = layer_id in config.v41_index_source_layer_ids
        self.v41_uses_candidates = 0 <= config.v41_candidate_source_layer_id < layer_id
        if self.v41_dedup_carry:
            self.v41_plan = V41PreOnlyPlan
        elif self.v41_carry:
            self.v41_plan = V41CarryPlan(config, layer_id)
        else:
            self.v41_plan = None
        self.v41_base_cols = config.hidden_size * config.num_residual_streams

    def forward(self, hidden_states, *args, **kwargs):
        rt = get_runtime(self.config, layer_id=self.v41_layer_id)
        with _push_v41_vp_stage(_resolve_vp_stage(self.config, layer_id=self.v41_layer_id)):
            if self.v41_dedup_carry:
                hidden_states = v41_unpack_carry(hidden_states, rt, self.v41_base_cols, clear_saved=False)
                rt.input_ids = rt.saved_input_ids
                if rt.cu_seqlens is None:
                    rt.cu_seqlens = rt.saved_cu_seqlens
                rt.index_k = dict(rt.saved_index_k)
                if self.v41_uses_candidates:
                    rt.candidates = rt.saved_candidates
                if self.v41_index_source is not None and not self.v41_is_index_source:
                    rt.topk = rt.saved_topk[self.v41_index_source].to(torch.int64)
                if self.v41_kv_source is not None and not self.v41_is_kv_source:
                    src = self.v41_kv_source
                    if torch.is_grad_enabled():
                        if src in rt.live_latent:
                            rt.latent[src] = rt.live_latent[src]
                        else:
                            rt.latent[src] = _V41LatentConsume.apply(
                                rt.saved_latent[src].detach().requires_grad_(True), rt, src
                            )
                    else:
                        rt.latent[src] = rt.saved_latent[src]
            elif self.v41_carry:
                hidden_states = v41_unpack_carry(hidden_states, rt, self.v41_base_cols)
            if self.v41_engram is not None:
                with _V41_PROF.span("engram"):
                    _engram_dpos = None
                    if rt.cu_seqlens is not None and rt.cu_seqlens.numel() > 2 and rt.input_ids is not None:
                        from miles.backends.training_utils.data.dsv41_doc_packing import build_packed_doc_metadata_gpu

                        _e_cp = self.v41_engram.cp_size
                        _e_cpr = self.v41_engram.cp_group.rank() if _e_cp > 1 and self.v41_engram.cp_group is not None else 0
                        _e_loc = int(rt.input_ids.shape[1])
                        _, _e_dpos_all, _ = build_packed_doc_metadata_gpu(rt.cu_seqlens, _e_loc * _e_cp, compress_ratio=1)
                        _engram_dpos = _e_dpos_all[_e_cpr * _e_loc : (_e_cpr + 1) * _e_loc]
                    hidden_states = self.v41_engram(hidden_states, rt.input_ids, doc_pos_ids=_engram_dpos)
            try:
                with _V41_PROF.span("layer_total"):
                    output, context = super().forward(hidden_states, *args, **kwargs)
            finally:
                self.mlp_norm_manager = None
            if self.v41_dedup_carry and self.v41_is_kv_source:
                lat = rt.latent[self.v41_layer_id]
                if torch.is_grad_enabled():
                    rt.live_latent[self.v41_layer_id] = lat
                    output = _V41LatentInject.apply(output, lat, rt, self.v41_layer_id)
                else:
                    rt.saved_latent[self.v41_layer_id] = lat.detach()
            if self.v41_is_last:
                output = v41_aggregate(output, rt.pre, self.config.num_residual_streams)
            elif self.v41_carry:
                output = v41_pack_carry(output, rt, self.v41_plan)
            return output, context

    def v41_forward_attn(
        self,
        hidden_states,
        attention_mask=None,
        context=None,
        context_mask=None,
        rotary_pos_emb=None,
        attention_bias=None,
        packed_seq_params=None,
        padding_mask=None,
        input_ids=None,
    ):
        rt = get_runtime(self.config, layer_id=self.v41_layer_id)
        hidden_states = v41_unpack_carry(hidden_states, rt, self.v41_base_cols, clear_saved=False)
        rt.input_ids = rt.saved_input_ids
        if rt.cu_seqlens is None:
            rt.cu_seqlens = rt.saved_cu_seqlens
        rt.index_k = dict(rt.saved_index_k)
        if self.v41_uses_candidates:
            rt.candidates = rt.saved_candidates
        if self.v41_index_source is not None and not self.v41_is_index_source:
            rt.topk = rt.saved_topk[self.v41_index_source].to(torch.int64)
        if self.v41_kv_source is not None and not self.v41_is_kv_source:
            src = self.v41_kv_source
            if torch.is_grad_enabled():
                if src in rt.live_latent:
                    rt.latent[src] = rt.live_latent[src]
                else:
                    rt.latent[src] = _V41LatentConsume.apply(
                        rt.saved_latent[src].detach().requires_grad_(True), rt, src
                    )
            else:
                rt.latent[src] = rt.saved_latent[src]
        if self.v41_engram is not None:
            with _V41_PROF.span("engram"):
                _engram_dpos = None
                if rt.cu_seqlens is not None and rt.cu_seqlens.numel() > 2 and rt.input_ids is not None:
                    from miles.backends.training_utils.data.dsv41_doc_packing import build_packed_doc_metadata_gpu

                    _e_cp = self.v41_engram.cp_size
                    _e_cpr = self.v41_engram.cp_group.rank() if _e_cp > 1 and self.v41_engram.cp_group is not None else 0
                    _e_loc = int(rt.input_ids.shape[1])
                    _, _e_dpos_all, _ = build_packed_doc_metadata_gpu(rt.cu_seqlens, _e_loc * _e_cp, compress_ratio=1)
                    _engram_dpos = _e_dpos_all[_e_cpr * _e_loc : (_e_cpr + 1) * _e_loc]
                hidden_states = self.v41_engram(hidden_states, rt.input_ids, doc_pos_ids=_engram_dpos)
        mhc_recompute_manager = getattr(self, "_mhc_recompute_manager", None)
        with _V41_PROF.span("layer_attn_total"):
            hidden_states, context = self._forward_attention(
                hidden_states=hidden_states,
                attention_mask=attention_mask,
                context=context,
                context_mask=context_mask,
                rotary_pos_emb=rotary_pos_emb,
                attention_bias=attention_bias,
                inference_context=None,
                packed_seq_params=packed_seq_params,
                padding_mask=padding_mask,
                input_ids=input_ids,
                mhc_recompute_manager=mhc_recompute_manager,
            )
        if self.v41_dedup_carry and self.v41_is_kv_source:
            lat = rt.latent[self.v41_layer_id]
            if torch.is_grad_enabled():
                rt.live_latent[self.v41_layer_id] = lat
                hidden_states = _V41LatentInject.apply(hidden_states, lat, rt, self.v41_layer_id)
            else:
                rt.saved_latent[self.v41_layer_id] = lat.detach()
        hidden_states = v41_pack_carry(hidden_states, rt, V41PreOnlyPlan)
        return hidden_states, context

    def v41_forward_mlp(self, hidden_states, padding_mask=None, input_ids=None, packed_seq_params=None):
        rt = get_runtime(self.config, layer_id=self.v41_layer_id)
        hidden_states = v41_unpack_carry(hidden_states, rt, self.v41_base_cols, clear_saved=False)
        rt.input_ids = rt.saved_input_ids
        if rt.cu_seqlens is None:
            rt.cu_seqlens = rt.saved_cu_seqlens
        mhc_recompute_manager = getattr(self, "_mhc_recompute_manager", None)
        try:
            with _V41_PROF.span("layer_mlp_total"):
                output = self._forward_mlp(
                    hidden_states,
                    None,
                    padding_mask=padding_mask,
                    input_ids=input_ids,
                    packed_seq_params=packed_seq_params,
                    mhc_recompute_manager=mhc_recompute_manager,
                )
        finally:
            self.mlp_norm_manager = None
        if self.v41_is_last:
            output = v41_aggregate(output, rt.pre, self.config.num_residual_streams)
        elif self.v41_carry:
            output = v41_pack_carry(output, rt, self.v41_plan)
        return output


class DeepSeekV41Attention(MegatronModule):
    # Reads the contiguous token layout of --allgather-cp; see verify_allgather_cp_support.
    supports_allgather_cp = True

    def __init__(
        self,
        config: TransformerConfig,
        submodules=None,
        layer_number: int = 1,
        attn_mask_type=None,
        attention_type: str = None,
        cp_comm_type: str = None,
        pg_collection=None,
        name: str | None = None,
    ):
        torch.backends.cuda.matmul.allow_tf32 = True
        super().__init__(config=config)
        if pg_collection is None:
            pg_collection = ProcessGroupCollection.use_mpu_process_groups(required_pgs=["tp"])
        self.pg_collection = pg_collection
        self.tp_group = pg_collection.tp
        self.cp_group = (
            pg_collection.cp if hasattr(pg_collection, "cp") else None
        )  # config-access-exempt: Megatron process-group collections may omit context parallelism
        self.cp_size = self.cp_group.size() if self.cp_group is not None else 1

        layer_id = layer_number - 1
        self.layer_id = layer_id
        self.dim = config.hidden_size
        self.n_heads = config.num_attention_heads
        self.n_local_heads = self.n_heads // config.tensor_model_parallel_size
        self.q_lora_rank = config.q_lora_rank
        self.o_lora_rank = config.o_lora_rank
        self.head_dim = config.kv_lora_rank
        self.rope_head_dim = config.qk_pos_emb_head_dim
        self.nope_head_dim = self.head_dim - self.rope_head_dim
        self.n_groups = config.o_groups
        self.n_local_groups = self.n_groups // config.tensor_model_parallel_size
        self.window_size = config.csa_window_size
        self.compress_ratio = config.csa_compress_ratios[layer_id]
        self.eps = config.layernorm_epsilon
        self.softmax_scale = self.head_dim**-0.5
        self.sequence_parallel = config.sequence_parallel
        assert self.compress_ratio in (0, 1, 2)
        assert self.head_dim == 512 and self.rope_head_dim == 64 and self.window_size == 128

        self.is_kv_source = layer_id in config.v41_kv_source_layer_ids
        self.is_index_source = layer_id in config.v41_index_source_layer_ids
        self.kv_source_layer = None
        if self.compress_ratio:
            sources = [
                layer
                for layer in config.v41_kv_source_layer_ids
                if layer <= layer_id and config.csa_compress_ratios[layer] == self.compress_ratio
            ]
            assert sources, f"layer {layer_id} has no kv_source layer"
            self.kv_source_layer = max(sources)

        config_no_sp = copy.copy(config)
        config_no_sp.sequence_parallel = False

        self.core_attention = nn.Module()
        self.core_attention.attn_sink = nn.Parameter(torch.empty(self.n_local_heads, dtype=torch.float32))
        mark_keep_in_fp32(self.core_attention.attn_sink)
        set_tensor_model_parallel_attributes(self.core_attention.attn_sink, is_parallel=True, dim=0, stride=1)

        self.linear_q_down_proj = TELinear(
            self.dim,
            self.q_lora_rank,
            config=config,
            init_method=config.init_method,
            bias=False,
            skip_bias_add=False,
            skip_weight_param_allocation=False,
            parallel_mode="duplicated",
        )
        self.q_layernorm = TENorm(config_no_sp, self.q_lora_rank, eps=self.eps)
        self.linear_q_up_proj = TEColumnParallelLinear(
            self.q_lora_rank,
            self.n_heads * self.head_dim,
            config=config_no_sp,
            init_method=config.init_method,
            bias=False,
            gather_output=False,
            skip_bias_add=False,
            is_expert=False,
            tp_group=self.tp_group,
        )
        self.linear_kv_proj = TELinear(
            self.dim,
            self.head_dim,
            config=config,
            init_method=config.init_method,
            bias=False,
            skip_bias_add=False,
            skip_weight_param_allocation=False,
            parallel_mode="duplicated",
        )
        self.kv_layernorm = TENorm(config_no_sp, self.head_dim, eps=self.eps)
        for p in list(self.linear_q_down_proj.parameters()) + list(self.linear_kv_proj.parameters()):
            p.sequence_parallel = False

        o_group_proj = torch.empty(
            self.n_local_groups * self.o_lora_rank,
            self.n_heads * self.head_dim // self.n_groups,
            device=torch.cuda.current_device(),
            dtype=config.params_dtype,
        )
        config.init_method(o_group_proj)
        self.linear_o_group_proj = nn.Parameter(o_group_proj)
        set_tensor_model_parallel_attributes(self.linear_o_group_proj, is_parallel=True, dim=0, stride=1)
        self.o_group_matmul = GroupedMatmul()
        self.linear_proj = TERowParallelLinear(
            self.n_groups * self.o_lora_rank,
            self.dim,
            config=config_no_sp,
            init_method=config.init_method,
            bias=False,
            input_is_parallel=True,
            skip_bias_add=False,
            is_expert=False,
            tp_group=self.tp_group,
        )

        if self.is_kv_source:
            self.core_attention.compressor = DeepSeekV41Compressor(config, self.head_dim, self.compress_ratio)
        if self.is_index_source:
            self.core_attention.indexer = DeepSeekV41Indexer(
                config,
                layer_id=layer_id,
                head_dim=self.head_dim,
                compress_ratio=self.compress_ratio,
                owns_k=self.is_kv_source,
                is_candidate_source=layer_id == config.v41_candidate_source_layer_id,
                uses_candidates=0 <= config.v41_candidate_source_layer_id < layer_id,
                tp_group=self.tp_group,
                cp_group=self.cp_group,
            )

    def sharded_state_dict(self, prefix: str = "", sharded_offsets: tuple = (), metadata: dict | None = None):
        ans = super().sharded_state_dict(prefix, sharded_offsets, metadata)
        ans.update(
            make_sharded_tensors_for_checkpoint(
                state_dict={
                    "core_attention.attn_sink": self.core_attention.attn_sink,
                    "linear_o_group_proj": self.linear_o_group_proj,
                },
                prefix=prefix,
                tensor_parallel_layers_axis_map={"core_attention.attn_sink": 0, "linear_o_group_proj": 0},
                sharded_offsets=sharded_offsets,
                tp_group=self.tp_group,
                dp_cp_group=metadata["dp_cp_group"],
            )
        )
        return ans

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask=None,
        inference_context=None,
        rotary_pos_emb=None,
        rotary_pos_cos=None,
        rotary_pos_sin=None,
        rotary_pos_cos_sin=None,
        attention_bias=None,
        packed_seq_params=None,
        sequence_len_offset=None,
    ):
        if self.sequence_parallel:
            with _V41_PROF.span("attn_sp_ag"):
                hidden_states = gather_from_sequence_parallel_region(
                    hidden_states, tensor_parallel_output_grad=False, group=self.tp_group
                )
        x = einops.rearrange(hidden_states, "s b d -> b s d")
        bsz, seqlen, _ = x.shape
        rd = self.rope_head_dim
        ratio = self.compress_ratio
        rt = get_runtime(self.config, layer_id=self.layer_id)
        cp = self.cp_size
        seqlen_global = seqlen * cp
        if cp > 1 and ratio:
            assert (
                seqlen % ratio == 0
            ), f"context-parallel chunk {seqlen} must be a multiple of the compress ratio {ratio}"

        packed_cu = rt.cu_seqlens
        if packed_cu is None and packed_seq_params is not None:
            packed_cu = getattr(packed_seq_params, "cu_seqlens_q", None)
        is_multi_doc = packed_cu is not None and packed_cu.numel() > 2
        doc_starts_all = None
        doc_starts_comp_all = None

        rope_base = self.config.csa_compress_rotary_base if ratio else self.config.rotary_base
        freqs_full = wrapped_precompute_freqs_cis(self.config, rd, rope_base, not ratio, seqlen_global, x.device)[
            :seqlen_global
        ]
        if is_multi_doc:
            from miles.backends.training_utils.data.dsv41_doc_packing import build_packed_doc_metadata_gpu

            doc_starts_all, doc_pos_ids_all, doc_starts_comp_all = build_packed_doc_metadata_gpu(
                packed_cu.to(device=x.device), seqlen_global, compress_ratio=max(ratio, 1)
            )
            freqs_full = freqs_full[doc_pos_ids_all.long()]
        freqs_cis = get_freqs_cis_for_cp(freqs_full, seqlen, cp, self.cp_group)

        with _V41_PROF.span("attn_qkv_proj"):
            use_q_down_mxfp8 = (
                os.environ.get("MILES_DSV41_B300_Q_DOWN_MXFP8", "0") == "1"
                or os.environ.get("MILES_DSV41_B300_DENSE_MXFP8_EXTRA", "0") == "1"
            )
            if use_q_down_mxfp8 and x.is_cuda:
                from miles.kernels.linear.dense_mxfp8_b300 import b300_dense_mxfp8_linear

                qr = self.q_layernorm(b300_dense_mxfp8_linear(x, self.linear_q_down_proj.weight))
            else:
                qr = self.q_layernorm(self.linear_q_down_proj(x)[0])
            if os.environ.get("MILES_DSV41_B300_DENSE_MXFP8", "0") == "1" and qr.is_cuda:
                from miles.kernels.linear.dense_mxfp8_b300 import b300_dense_mxfp8_linear

                qr_tp = copy_to_tensor_model_parallel_region(qr, group=self.tp_group)
                q = b300_dense_mxfp8_linear(qr_tp, self.linear_q_up_proj.weight).unflatten(
                    -1, (self.n_local_heads, self.head_dim)
                )
            else:
                q = self.linear_q_up_proj(qr)[0].unflatten(-1, (self.n_local_heads, self.head_dim))
            if os.environ.get("MILES_DSV41_ZERO_COPY_ROPE", "0") == "1" and q.is_cuda:
                q = apply_rotary_emb_tail_inplace(q, freqs_cis, rd)
            else:
                q = q.clone()
                apply_rotary_emb(q[..., -rd:], freqs_cis)

            kv = kv_norm_rope_fp8(self.linear_kv_proj(x)[0], self.kv_layernorm.weight, self.eps, freqs_cis, rd)

        q_positions = get_q_positions_for_cp(seqlen, cp_size=cp, cp_group=self.cp_group, device=x.device)
        use_window_halo = (
            cp > 1
            and os.environ.get("MILES_DSV41_KV_WINDOW_HALO", "0") == "1"
            and seqlen >= self.window_size
        )
        if use_window_halo:
            halo = self.window_size
            if is_multi_doc:
                from miles.backends.training_utils.data.dsv41_doc_packing import mask_window_topk_for_packed_docs

                cp_r = self.cp_group.rank()
                # `_CPWindowHalo` ALWAYS prepends `halo` slots on EVERY CP rank (including zeros on cp_rank==0),
                # matching `get_window_topk_idxs_cp_halo`'s `base_offset = cp_rank * seqlen_local - halo`.
                kv_off = cp_r * seqlen - halo
                topk_idxs = mask_window_topk_for_packed_docs(
                    q_positions,
                    doc_starts_all[q_positions.long()],
                    window_size=self.window_size,
                    kv_global_offset=kv_off,
                    bsz=bsz,
                )
            else:
                topk_idxs = get_window_topk_idxs_cp_halo(
                    q_positions,
                    window_size=self.window_size,
                    cp_rank=self.cp_group.rank(),
                    seqlen_local=seqlen,
                    halo=halo,
                    bsz=bsz,
                )
            with _V41_PROF.span("attn_kv_cp_halo"):
                kv = cp_window_halo(kv, halo, self.cp_group)
        else:
            if is_multi_doc:
                from miles.backends.training_utils.data.dsv41_doc_packing import mask_window_topk_for_packed_docs

                topk_idxs = mask_window_topk_for_packed_docs(
                    q_positions,
                    doc_starts_all[q_positions.long()],
                    window_size=self.window_size,
                    kv_global_offset=0,
                    bsz=bsz,
                )
            else:
                topk_idxs = get_window_topk_idxs_cp(q_positions, window_size=self.window_size, cp_size=cp, bsz=bsz)
            if cp > 1:
                with _V41_PROF.span("attn_kv_cp_ag"):
                    kv = all_gather_cp(kv, dim=1, cp_group=self.cp_group)

        dedup_carry = getattr(
            self.config, "v41_dedup_carry", False
        )  # config-access-exempt: Megatron configurations without V4.1 carry support omit this extension
        defer_latent_tp_ar = (
            dedup_carry and ratio > 0 and os.environ.get("MILES_DSV41_DEFER_LATENT_TP_AR", "0") == "1"
        )
        if ratio:
            offset = kv.shape[1]
            compress_lens = (q_positions + 1) // ratio
            reuse_on_recompute = dedup_carry and os.environ.get("MILES_DSV41_REUSE_TOPK_ON_RECOMPUTE", "1") == "1"
            if self.is_kv_source:
                with _V41_PROF.span("attn_compressor"):
                    latent = self.core_attention.compressor(hidden_states)
                    latent = einops.rearrange(latent, "n b d -> b n d")
                    n_groups = latent.size(1)
                    freqs_compress = get_freqs_cis_for_cp(freqs_full, seqlen, cp, self.cp_group, stride=ratio)[:n_groups]
                    if self.is_index_source:
                        if reuse_on_recompute and torch.is_grad_enabled() and self.layer_id in rt.saved_index_k:
                            index_k = rt.saved_index_k[self.layer_id]
                        else:
                            index_k = self.core_attention.indexer.index_keys(latent, freqs_compress)
                            if cp > 1:
                                index_k = all_gather_cp(index_k, dim=1, cp_group=self.cp_group)
                            if dedup_carry:
                                rt.saved_index_k[self.layer_id] = index_k.detach()
                        rt.index_k[self.layer_id] = index_k
                    latent = latent.clone(memory_format=torch.contiguous_format)
                    apply_rotary_emb(latent[..., -rd:], freqs_compress)
                    latent = fake_quant_compressed_kv(latent)
                    latent = compressed_kv_stored(latent, rd)
                    if cp > 1:
                        latent = all_gather_cp(latent, dim=1, cp_group=self.cp_group)
                    if defer_latent_tp_ar:
                        latent = copy_to_tensor_model_parallel_region(
                            latent, group=self.tp_group, all_reduce_grad_fp32=True
                        )
                    rt.latent[self.layer_id] = latent
            latent = rt.latent[self.kv_source_layer]
            if self.is_index_source:
                if reuse_on_recompute and torch.is_grad_enabled() and self.layer_id in rt.saved_topk:
                    topk_rel = rt.saved_topk[self.layer_id].to(torch.int64)
                    candidates = (
                        rt.saved_candidates
                        if self.layer_id == self.config.v41_candidate_source_layer_id
                        else None
                    )
                else:
                    with _V41_PROF.span("attn_indexer"):
                        _doc_starts_comp_local = doc_starts_comp_all[q_positions.long()] if is_multi_doc else None
                        topk_rel, candidates = self.core_attention.indexer(
                            x,
                            qr,
                            rt.index_k[self.kv_source_layer],
                            freqs_cis,
                            compress_lens,
                            rt.candidates,
                            doc_starts_compressed=_doc_starts_comp_local,
                            cu_seqlens=packed_cu if is_multi_doc else None,
                        )
                    if dedup_carry:
                        rt.saved_topk[self.layer_id] = topk_rel.detach().to(torch.int32)
                        if candidates is not None and self.layer_id == self.config.v41_candidate_source_layer_id:
                            rt.saved_candidates = candidates.detach()
                rt.topk = topk_rel
                if candidates is not None:
                    rt.candidates = candidates
            topk_rel = rt.topk
            assert topk_rel is not None, f"layer {self.layer_id}: no index_source layer ran before it"
            with _V41_PROF.span("attn_kv_cat"):
                compress_idxs = torch.where(topk_rel < 0, -1, topk_rel + offset).int()
                topk_idxs = torch.cat([topk_idxs, compress_idxs], dim=-1)
                if defer_latent_tp_ar:
                    kv = copy_to_tensor_model_parallel_region(
                        kv, group=self.tp_group, all_reduce_grad_fp32=True
                    )
                kv = torch.cat([kv, latent], dim=1)

        topk_idxs = topk_idxs.int()
        if not defer_latent_tp_ar:
            kv = copy_to_tensor_model_parallel_region(kv, group=self.tp_group, all_reduce_grad_fp32=True)
        with _V41_PROF.span("attn_dsa_sparse"):
            if os.environ.get("MILES_DSA_B300_V2", "0") == "1" and q.is_cuda:
                from miles.kernels.attention.dsa.sparse_attention_b300_v2 import sparse_attention_b300_v2

                o = sparse_attention_b300_v2(
                    q,
                    kv.unsqueeze(2),
                    topk_idxs.unsqueeze(2),
                    self.softmax_scale,
                    attn_sink=self.core_attention.attn_sink,
                )
            elif os.environ.get("MILES_DSA_B300", "0") == "1" and q.is_cuda:
                from miles.kernels.attention.dsa.sparse_attention_b300 import sparse_attention_b300

                o = sparse_attention_b300(
                    q,
                    kv.unsqueeze(2),
                    topk_idxs.unsqueeze(2),
                    self.softmax_scale,
                    attn_sink=self.core_attention.attn_sink,
                )
            else:
                o = sparse_attention(
                    q,
                    kv.unsqueeze(2),
                    topk_idxs.unsqueeze(2),
                    self.softmax_scale,
                    attn_sink=self.core_attention.attn_sink,
                )
        with _V41_PROF.span("attn_out_proj"):
            o_is_flat = False
            if (
                os.environ.get("MILES_DSV41_O_GROUP_FP8_SM90", "0") == "1"
                and self.n_local_groups == 1
                and self.head_dim == 512
                and rd == 64
                and (bsz * seqlen) % 128 == 0
            ):
                from miles.kernels.attention.o_group_proj_fp8_sm90 import fused_inv_rope_o_group_proj_fp8_sm90

                o = fused_inv_rope_o_group_proj_fp8_sm90(o, self.linear_o_group_proj, freqs_cis)
            else:
                if os.environ.get("MILES_DSV41_B300_ROPE", "0") == "1" and o.is_cuda:
                    from miles.kernels.position.rope_b300 import apply_rotary_emb_tail_copy_b300

                    o = apply_rotary_emb_tail_copy_b300(o, freqs_cis, rd, inverse=True)
                else:
                    o = torch.cat((o[..., :-rd], apply_rotary_emb(o[..., -rd:].clone(), freqs_cis, inverse=True)), dim=-1)

                use_o_group_mxfp8 = (
                    os.environ.get("MILES_DSV41_B300_O_GROUP_MXFP8", "0") == "1"
                    or os.environ.get("MILES_DSV41_B300_DENSE_MXFP8_EXTRA", "0") == "1"
                )
                if self.n_local_groups >= 1 and use_o_group_mxfp8 and o.is_cuda:
                    from miles.kernels.linear.b300_wave16_fusions import b300_o_group_mxfp8_linear

                    o = b300_o_group_mxfp8_linear(o, self.linear_o_group_proj, self.n_local_groups)
                    o_is_flat = True
                elif self.n_local_groups >= 1 and os.environ.get("MILES_DSV41_ZERO_COPY_O_GROUP", "0") == "1":
                    from miles.kernels.linear.b300_wave16_fusions import b300_o_group_zero_copy_bf16_linear

                    o = b300_o_group_zero_copy_bf16_linear(o, self.linear_o_group_proj, self.n_local_groups)
                    o_is_flat = True
                else:
                    o = self.o_group_matmul(o.view(bsz, seqlen, self.n_local_groups, -1), self.linear_o_group_proj)
            o_flat = o if o_is_flat else o.flatten(2)
            if os.environ.get("MILES_DSV41_B300_DENSE_MXFP8", "0") == "1" and o_flat.is_cuda:
                from miles.kernels.linear.dense_mxfp8_b300 import b300_dense_mxfp8_linear

                out_local = b300_dense_mxfp8_linear(o_flat, self.linear_proj.weight)
                output = einops.rearrange(out_local, "b s d -> s b d")
                if self.sequence_parallel:
                    output = reduce_scatter_to_sequence_parallel_region(output, group=self.tp_group)
                else:
                    output = reduce_from_tensor_model_parallel_region(output, group=self.tp_group)
            else:
                out, _ = self.linear_proj(o_flat)
                output = einops.rearrange(out, "b s d -> s b d")
                if self.sequence_parallel:
                    output = scatter_to_sequence_parallel_region(output, group=self.tp_group)
        return output, None


def _dsv41_attention_module_spec(config, backend=None):
    return ModuleSpec(module=DeepSeekV41Attention, submodules=None, metainfo={"fuse_input_layernorm": False})


def _install_patches(config):
    V41ActiveContext.register_fallback(config)
    if getattr(
        GPTModel.forward, "v41_patched", False
    ):  # config-access-exempt: patch installation marker is attached to GPTModel.forward at runtime
        return

    original_contract = _transformer_block.learned_output_contract

    def output_contract(hidden_states, head_fn, base, scale, n, eps):
        active_cfg = V41ActiveContext.current_config() or config
        if hidden_states.shape[-1] == active_cfg.hidden_size:
            return hidden_states
        return original_contract(hidden_states, head_fn, base, scale, n, eps)

    _transformer_block.learned_output_contract = output_contract

    original_forward = GPTModel.forward

    def forward(self, *args, **kwargs):
        vp_stage = getattr(self, "vp_stage", None)
        if vp_stage is None:
            decoder = getattr(self, "decoder", None)
            if decoder is not None and hasattr(decoder, "layers") and len(decoder.layers) > 0:
                vp_stage = _resolve_vp_stage(self.config, layer_id=getattr(decoder.layers[0], "layer_number", 1) - 1)
        rt = get_runtime(self.config, vp_stage=vp_stage)
        # Keep cross-microbatch Engram FIFO intact across PP/VPP 1F1B warmup microbatches
        rt.reset(clear_engram=self.config.pipeline_model_parallel_size == 1)
        rt.input_ids = kwargs.get("input_ids", args[0] if args else None)
        rt.saved_input_ids = rt.input_ids
        _psp = kwargs.get("packed_seq_params")
        _cu = getattr(_psp, "cu_seqlens_q", None) if _psp is not None else None
        rt.cu_seqlens = _cu
        rt.saved_cu_seqlens = _cu
        if _V41_PROF.active():
            if _V41_PROF.events or _V41_PROF.cpu_ms:
                _V41_PROF.flush("bwd_end")
            _V41_PROF.fwd_start_wall = time.perf_counter()
            _V41_PROF.in_fwd = True
        try:
            with V41ActiveContext.push(self.config), _push_v41_vp_stage(vp_stage):
                out = original_forward(self, *args, **kwargs)
        finally:
            _V41_PROF.in_fwd = False
        if _V41_PROF.active():
            _V41_PROF.flush("fwd_end")
        return out

    forward.v41_patched = True
    GPTModel.forward = forward

    original_input_expand = HyperConnectionModule.input_expand

    def input_expand(hidden_states, n):
        expanded = original_input_expand(hidden_states, n)
        active_cfg = V41ActiveContext.current_config() or config
        rt = get_runtime(active_cfg)
        if (
            getattr(active_cfg, "v41_carry_state", False)
            and not getattr(active_cfg, "v41_dedup_carry", False)
            and rt.input_ids is not None
        ):  # config-access-exempt: Megatron configurations without V4.1 carry support omit this extension
            expanded = v41_pack_carry(expanded, rt, V41IdsOnlyPlan)
        return expanded

    HyperConnectionModule.input_expand = staticmethod(input_expand)

    original_block_init = TransformerBlock.__init__

    def block_init(self, *args, **kwargs):
        original_block_init(self, *args, **kwargs)
        for name in ("hc_head_fn", "hc_head_base", "hc_head_scale"):
            if name in self._parameters:
                self._parameters[name] = None

    TransformerBlock.__init__ = block_init

    original_ckpt_forward = TransformerBlock._checkpointed_forward

    def _v41_checkpointed_forward(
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
        offload_on = os.environ.get("MILES_DSV41_OFFLOAD_CKPT_INPUT", "0") == "1" and torch.is_grad_enabled()
        skip_mlp_layers = int(os.environ.get("MILES_DSV41_SKIP_MLP_RECOMPUTE_LAYERS", "0"))
        offload_mlp_tensors = os.environ.get("MILES_DSV41_OFFLOAD_MLP_TENSORS", "1") == "1"
        from miles.kernels.linear.b300_wave16_fusions import resolve_per_pp_rank_int

        skip_tail_layers = resolve_per_pp_rank_int("MILES_DSV41_SKIP_RECOMPUTE_TAIL_LAYERS", self, default=0)
        _adaptive_max_t = None
        if os.environ.get("MILES_DSV41_ADAPTIVE_SLOCAL_CKPT", "0") == "1" and torch.is_grad_enabled():
            from miles.backends.training_utils.data.varlen_wave20 import resolve_adaptive_slocal_policy

            _s_local = int(hidden_states.shape[0]) if isinstance(hidden_states, torch.Tensor) and hidden_states.ndim >= 1 else 0
            offload_on, skip_tail_layers, _adaptive_max_t = resolve_adaptive_slocal_policy(
                _s_local,
                block=self,
                hidden_states=hidden_states,
                default_offload=offload_on,
                default_skip=skip_tail_layers,
                default_max_t=int(os.environ.get("MILES_DSV41_OFFLOAD_CKPT_MAX_TENSORS", "0")),
            )
        _v41_uniform_ckpt_ok = (
            torch.is_grad_enabled()
            and self.config.recompute_method == "uniform"
            and self.config.recompute_num_layers == 1
            and not extract_layer_indices
            and str(getattr(self.config, "cuda_graph_impl", "none")) == "none"
            and self.num_layers_per_pipeline_rank > 0
            and isinstance(self._get_layer(0), V41TransformerLayer)
        )
        split_on = (
            (os.environ.get("MILES_DSV41_SPLIT_ATTN_MLP_CKPT", "1") == "1" or skip_mlp_layers > 0)
            and _v41_uniform_ckpt_ok
            and getattr(self.config, "v41_dedup_carry", False)
        )
        skip_tail_on = skip_tail_layers > 0 and _v41_uniform_ckpt_ok
        if not offload_on and not split_on and not skip_tail_on:
            return original_ckpt_forward(
                self,
                hidden_states,
                attention_mask,
                context,
                context_mask,
                rotary_pos_emb,
                attention_bias,
                packed_seq_params,
                use_inner_quantization_context,
                padding_mask=padding_mask,
                extract_layer_indices=extract_layer_indices,
                layer_offset=layer_offset,
                input_ids=input_ids,
            )

        min_bytes = int(os.environ.get("MILES_DSV41_OFFLOAD_CKPT_MIN_MB", "64")) * 1024 * 1024
        max_offload_tensors = (
            _adaptive_max_t
            if _adaptive_max_t is not None
            else int(os.environ.get("MILES_DSV41_OFFLOAD_CKPT_MAX_TENSORS", "0"))
        )
        pinned = os.environ.get("MILES_DSV41_OFFLOAD_CKPT_PINNED", "0") == "1"
        # Single-slot `pool[slot]` indexed by per-forward `stats[2]` is ONLY safe when PP == 1
        # (only 1 microbatch in flight). Under PP > 1 1F1B, concurrent microbatches overwrite each
        # other's saved activations (corrupting bit-packed carry `input_ids` / `IndexKernel` OOB);
        # PP > 1 must use `_PPFreeListSlot` via `maybe_install_h20_pp_opts()`.
        async_pool = (
            os.environ.get("MILES_DSV41_OFFLOAD_CKPT_ASYNC_POOL", "0") == "1"
            and getattr(self.config, "pipeline_model_parallel_size", 1) <= 1
        )
        # stats = [ckpt_count, total_bytes, pool_slot_count, mlp_count]
        stats = [0, 0, 0, 0]
        import weakref

        # Map (data_ptr, offset, shape, stride, dtype) -> (weakref(t), t._version, packed_entry).
        # Weakref guarantees we ONLY dedup when the original GPU tensor is STILL ALIVE
        # (never colliding with a recycled CUDA allocator address across layers!).
        seen_packed: dict[tuple, tuple] = {}

        if async_pool:
            pool = getattr(self, "_v41_pinned_offload_pool", None)
            if pool is None:
                pool = []
                self._v41_pinned_offload_pool = pool
            try:
                from miles.kernels.moe.deepgemm_grouped_mlp_sm90 import register_pp_offload_pool_block

                register_pp_offload_pool_block(self)
            except Exception:
                pass
            d2h_stream = getattr(self, "_v41_offload_d2h_stream", None)
            if d2h_stream is None:
                d2h_stream = torch.cuda.Stream()
                self._v41_offload_d2h_stream = d2h_stream
        else:
            pool = None
            d2h_stream = None

        def _pack(t: torch.Tensor):
            in_skip_mlp = _V41_SKIP_MLP_CTX[0]
            should_offload = (
                (in_skip_mlp and offload_mlp_tensors)
                or (not in_skip_mlp and (max_offload_tensors <= 0 or stats[0] < max_offload_tensors))
            )
            if (
                offload_on
                and should_offload
                and isinstance(t, torch.Tensor)
                and not isinstance(t, nn.Parameter)
                and t.is_cuda
                and t.numel() * t.element_size() >= min_bytes
            ):
                # Safe dedup: only reuse packed copy if original tensor is still alive & unmutated
                dedup_key = (t.data_ptr(), t.storage_offset(), t.shape, t.stride(), t.dtype)
                cached = seen_packed.get(dedup_key)
                if cached is not None:
                    ref, ver, entry = cached
                    orig = ref()
                    if (
                        orig is not None
                        and orig.data_ptr() == t.data_ptr()
                        and orig._version == ver
                        and t._version == ver
                    ):
                        return entry
                    seen_packed.pop(dedup_key, None)
                t0 = time.perf_counter() if _V41_PROF.active() else 0.0
                carry_hdr = v41_lookup_carry_header(t) if v41_zero_sync_carry_header_enabled() else None
                if async_pool:
                    slot = stats[2]
                    nbytes = t.numel() * t.element_size()
                    while len(pool) <= slot:
                        pool.append(None)
                    buf = pool[slot]
                    if buf is None or buf.numel() < nbytes:
                        # Fixed reusable pinned staging slab; zero CachingHostAllocator growth
                        buf = torch.empty(nbytes, dtype=torch.uint8, device="cpu", pin_memory=True)
                        pool[slot] = buf
                    cpu_t = buf[:nbytes].view(t.dtype).view(t.shape)
                    cur = torch.cuda.current_stream(t.device)
                    d2h_stream.wait_stream(cur)
                    with torch.cuda.stream(d2h_stream):
                        cpu_t.copy_(t, non_blocking=True)
                    ev = torch.cuda.Event()
                    ev.record(d2h_stream)
                    # Keep GPU tensor alive only until async D2H completes on d2h_stream
                    t.record_stream(d2h_stream)
                    if t0:
                        _V41_PROF.add_cpu("ckpt_pack_d2h", time.perf_counter() - t0)
                    stats[2] += 1
                    if in_skip_mlp:
                        stats[3] += 1
                    else:
                        stats[0] += 1
                    stats[1] += nbytes
                    entry = (True, cpu_t, t.device, ev, carry_hdr)
                    try:
                        def _evict(_w, _k=dedup_key):
                            cur_v = seen_packed.get(_k)
                            if cur_v is not None and cur_v[0] is _w:
                                seen_packed.pop(_k, None)
                        seen_packed[dedup_key] = (weakref.ref(t, _evict), t._version, entry)
                    except TypeError:
                        pass
                    return entry
                cpu_t = torch.empty(t.shape, dtype=t.dtype, device="cpu", pin_memory=pinned)
                cpu_t.copy_(t, non_blocking=False)
                if t0:
                    _V41_PROF.add_cpu("ckpt_pack_d2h", time.perf_counter() - t0)
                stats[2] += 1
                if in_skip_mlp:
                    stats[3] += 1
                else:
                    stats[0] += 1
                stats[1] += t.numel() * t.element_size()
                entry = (True, cpu_t, t.device, None, carry_hdr)
                try:
                    def _evict2(_w, _k=dedup_key):
                        cur_v = seen_packed.get(_k)
                        if cur_v is not None and cur_v[0] is _w:
                            seen_packed.pop(_k, None)
                    seen_packed[dedup_key] = (weakref.ref(t, _evict2), t._version, entry)
                except TypeError:
                    pass
                return entry
            return (False, t, None, None, None)

        def _unpack(packed):
            offloaded, t, dev, ev, carry_hdr = packed
            if offloaded:
                t0 = time.perf_counter() if _V41_PROF.active() else 0.0
                if ev is not None:
                    torch.cuda.current_stream(dev).wait_event(ev)
                    res = t.to(dev, non_blocking=True)
                else:
                    res = t.to(dev, non_blocking=False)
                if carry_hdr is not None:
                    v41_register_carry_header(res, carry_hdr)
                if t0:
                    _V41_PROF.add_cpu("ckpt_unpack_h2d", time.perf_counter() - t0)
                return res
            return t

        def _run_split():
            from contextlib import nullcontext

            nonlocal hidden_states, context
            is_dual_rope = isinstance(rotary_pos_emb, (tuple, list))
            rope_pair = rotary_pos_emb if is_dual_rope else (None, rotary_pos_emb)

            def _quant_ctx(layer):
                if not use_inner_quantization_context:
                    return nullcontext()
                if self.config.fp8:
                    return _transformer_block.get_fp8_context(self.config, layer.layer_number - 1)
                if self.config.fp4:
                    return _transformer_block.get_fp4_context(self.config, layer.layer_number - 1)
                return nullcontext()

            def _ckpt_call(fn, *t_args):
                if self.config.fp8 or self.config.fp4:
                    return _transformer_block.te_checkpoint(
                        fn,
                        self.config.distribute_saved_activations,
                        _transformer_block.tensor_parallel.random.get_cuda_rng_tracker,
                        self.pg_collection.tp,
                        *t_args,
                    )
                return _transformer_block.tensor_parallel.checkpoint(
                    fn,
                    self.config.distribute_saved_activations,
                    *t_args,
                )

            for idx in range(self.num_layers_per_pipeline_rank):
                layer = self._get_layer(idx)

                def _make_attn(l):
                    def _fn(hs, am, ctx, cm, rl, rg, pm=None):
                        rpe = (rl, rg) if is_dual_rope else rg
                        with _quant_ctx(l):
                            return l.v41_forward_attn(
                                hs,
                                attention_mask=am,
                                context=ctx,
                                context_mask=cm,
                                rotary_pos_emb=rpe,
                                attention_bias=attention_bias,
                                packed_seq_params=packed_seq_params,
                                padding_mask=pm,
                                input_ids=input_ids,
                            )

                    return _fn

                def _make_mlp(l):
                    def _fn(hs, pm=None):
                        with _quant_ctx(l):
                            return l.v41_forward_mlp(
                                hs,
                                padding_mask=pm,
                                input_ids=input_ids,
                                packed_seq_params=packed_seq_params,
                            )

                    return _fn

                if skip_tail_on and idx >= self.num_layers_per_pipeline_rank - skip_tail_layers:
                    hidden_states, context = _make_attn(layer)(
                        hidden_states,
                        attention_mask,
                        context,
                        context_mask,
                        *rope_pair,
                        padding_mask,
                    )
                    hidden_states = _make_mlp(layer)(hidden_states, padding_mask)
                else:
                    hidden_states, context = _ckpt_call(
                        _make_attn(layer),
                        hidden_states,
                        attention_mask,
                        context,
                        context_mask,
                        *rope_pair,
                        padding_mask,
                    )
                    if skip_mlp_layers > 0 and idx >= self.num_layers_per_pipeline_rank - skip_mlp_layers:
                        _V41_SKIP_MLP_CTX[0] = True
                        try:
                            hidden_states = _make_mlp(layer)(hidden_states, padding_mask)
                        finally:
                            _V41_SKIP_MLP_CTX[0] = False
                    else:
                        hidden_states = _ckpt_call(_make_mlp(layer), hidden_states, padding_mask)

            return hidden_states

        def _run_skip_tail_full():
            from contextlib import nullcontext

            nonlocal hidden_states, context
            is_dual_rope = isinstance(rotary_pos_emb, (tuple, list))
            rope_pair = rotary_pos_emb if is_dual_rope else (None, rotary_pos_emb)

            def _quant_ctx(layer):
                if not use_inner_quantization_context:
                    return nullcontext()
                if self.config.fp8:
                    return _transformer_block.get_fp8_context(self.config, layer.layer_number - 1)
                if self.config.fp4:
                    return _transformer_block.get_fp4_context(self.config, layer.layer_number - 1)
                return nullcontext()

            def _ckpt_call(fn, *t_args):
                if self.config.fp8 or self.config.fp4:
                    return _transformer_block.te_checkpoint(
                        fn,
                        self.config.distribute_saved_activations,
                        _transformer_block.tensor_parallel.random.get_cuda_rng_tracker,
                        self.pg_collection.tp,
                        *t_args,
                    )
                return _transformer_block.tensor_parallel.checkpoint(
                    fn,
                    self.config.distribute_saved_activations,
                    *t_args,
                )

            for idx in range(self.num_layers_per_pipeline_rank):
                layer = self._get_layer(idx)

                def _make_full(l):
                    def _fn(hs, am, ctx, cm, rl, rg, pm=None):
                        rpe = (rl, rg) if is_dual_rope else rg
                        with _quant_ctx(l):
                            return l(
                                hidden_states=hs,
                                attention_mask=am,
                                context=ctx,
                                context_mask=cm,
                                rotary_pos_emb=rpe,
                                attention_bias=attention_bias,
                                packed_seq_params=packed_seq_params,
                                padding_mask=pm,
                                input_ids=input_ids,
                            )

                    return _fn

                if idx >= self.num_layers_per_pipeline_rank - skip_tail_layers:
                    hidden_states, context = _make_full(layer)(
                        hidden_states,
                        attention_mask,
                        context,
                        context_mask,
                        *rope_pair,
                        padding_mask,
                    )
                else:
                    hidden_states, context = _ckpt_call(
                        _make_full(layer),
                        hidden_states,
                        attention_mask,
                        context,
                        context_mask,
                        *rope_pair,
                        padding_mask,
                    )
            return hidden_states

        from contextlib import nullcontext as _nullctx

        if offload_on and v41_zero_sync_carry_header_enabled() and self.num_layers_per_pipeline_rank > 0:
            _l0 = self._get_layer(0)
            if isinstance(_l0, V41TransformerLayer):
                v41_prefetch_carry_header(hidden_states, _l0.v41_base_cols)

        hook_ctx = torch.autograd.graph.saved_tensors_hooks(_pack, _unpack) if offload_on else _nullctx()
        with hook_ctx:
            if split_on:
                out = _run_split()
            elif skip_tail_on:
                out = _run_skip_tail_full()
            else:
                out = original_ckpt_forward(
                    self,
                    hidden_states,
                    attention_mask,
                    context,
                    context_mask,
                    rotary_pos_emb,
                    attention_bias,
                    packed_seq_params,
                    use_inner_quantization_context,
                    padding_mask=padding_mask,
                    extract_layer_indices=extract_layer_indices,
                    layer_offset=layer_offset,
                    input_ids=input_ids,
                )
        if os.environ.get("MILES_DSV41_MEM_DEBUG", "0") == "1" and (
            not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0
        ):
            print(
                f"[V41-CKPT-OFFLOAD] split={split_on} skip_mlp={skip_mlp_layers} "
                f"packed={stats[2]} tensors (ckpt={stats[0]}, mlp={stats[3]}, {stats[1]/1024**3:.2f} GiB), "
                f"alloc={torch.cuda.memory_allocated()/1024**3:.2f} GiB, "
                f"resv={torch.cuda.memory_reserved()/1024**3:.2f} GiB",
                flush=True,
            )
        return out

    TransformerBlock._checkpointed_forward = _v41_checkpointed_forward

    if _V41_PROF.enabled:
        from megatron.core.transformer.moe.moe_layer import MoELayer

        for _mname, _span, _bwd_track in (
            ("route", "moe_route", False),
            ("preprocess", "moe_preproc", False),
            ("dispatch", "moe_dispatch", True),
            ("routed_experts_compute", "moe_experts", True),
            ("combine", "moe_combine", False),
            ("postprocess", "moe_postproc", False),
        ):
            if hasattr(MoELayer, _mname):
                _orig_m = getattr(MoELayer, _mname)

                def _make_wrap(_fn, _s, _bt):
                    def _wrapped(self, *a, **kw):
                        prof_bwd = _bt and _V41_PROF.active() and torch.is_grad_enabled()
                        if prof_bwd and len(a) > 0 and isinstance(a[0], torch.Tensor) and a[0].requires_grad:
                            a = (_ProfBwdMark.apply(a[0], _s, False),) + a[1:]
                        with _V41_PROF.span(_s):
                            res = _fn(self, *a, **kw)
                        if prof_bwd:
                            if isinstance(res, tuple) and len(res) > 0 and isinstance(res[0], torch.Tensor) and res[0].requires_grad:
                                res = (_ProfBwdMark.apply(res[0], _s, True),) + res[1:]
                            elif isinstance(res, torch.Tensor) and res.requires_grad:
                                res = _ProfBwdMark.apply(res, _s, True)
                        return res

                    return _wrapped

                setattr(MoELayer, _mname, _make_wrap(_orig_m, _span, _bwd_track))

        # Instrument optimizer step wall time on rank 0
        try:
            from megatron.core.optimizer.distrib_optimizer import DistributedOptimizer

            if not getattr(DistributedOptimizer.step, "_v41_prof_wrapped", False):
                _orig_opt_step = DistributedOptimizer.step

                def _prof_opt_step(self, *a, **kw):
                    if _V41_PROF.active():
                        if _V41_PROF.events or _V41_PROF.cpu_ms:
                            _V41_PROF.flush("bwd_end")
                        t0 = time.perf_counter()
                        res = _orig_opt_step(self, *a, **kw)
                        torch.cuda.synchronize()
                        print(f"[V41-PROF opt_step wall={time.perf_counter() - t0:.2f}s]", flush=True)
                        return res
                    return _orig_opt_step(self, *a, **kw)

                _prof_opt_step._v41_prof_wrapped = True
                DistributedOptimizer.step = _prof_opt_step
        except Exception:
            pass

    from megatron.core.transformer.moe.experts import TEGroupedMLP

    original_te_grouped_mlp_forward = TEGroupedMLP.forward
    _moe_chunk_logged = [False]

    def _partition_expert_chunks(counts: list[int], chunk_tokens: int):
        total = sum(counts)
        chunks = []
        rem = list(counts)
        offset = 0
        e_idx = 0
        num_e = len(rem)
        while offset < total:
            sub = [0] * num_e
            budget = chunk_tokens
            while e_idx < num_e and budget > 0:
                take = rem[e_idx] if rem[e_idx] <= budget else budget
                sub[e_idx] = take
                rem[e_idx] -= take
                budget -= take
                if rem[e_idx] == 0:
                    e_idx += 1
            take_total = chunk_tokens - budget
            chunks.append((offset, offset + take_total, sub))
            offset += take_total
        return chunks

    def _v41_run_single_grouped_mlp(
        self,
        permuted_local_hidden_states: torch.Tensor,
        tokens_per_expert: torch.Tensor,
        permuted_probs: torch.Tensor,
    ):
        b300_mode = os.environ.get("MILES_MOE_B300_BACKEND", "off").strip().lower()
        if (
            b300_mode in ("bf16_gmm", "mxfp8", "bf16")
            and self.config.gated_linear_unit
            and not self.config.add_bias_linear
            and not getattr(self.config, "moe_apply_probs_on_input", False)
            and not getattr(self.config, "moe_combine_in_fp32", False)
            and permuted_local_hidden_states.dtype == torch.bfloat16
            and permuted_local_hidden_states.is_cuda
        ):
            from miles.kernels.moe.grouped_mlp_b300 import b300_grouped_mlp, b300_grouped_mlp_cached

            E = self.num_local_experts
            w1_list = [getattr(self.linear_fc1, f"weight{e}") for e in range(E)]
            w2_list = [getattr(self.linear_fc2, f"weight{e}") for e in range(E)]
            clamp_val = float(getattr(self.config, "activation_func_clamp_value", None) or 10.0)
            wcache_mode = os.environ.get("MILES_MOE_WEIGHT_CACHE", "0").strip().lower()
            store_cache = wcache_mode in ("1", "both", "fwd", "true")
            cache_trans = wcache_mode in ("1", "both", "true")
            use_v4 = os.environ.get("MILES_MOE_B300_V4", "0") == "1"
            if b300_mode == "mxfp8" and (use_v4 or store_cache):
                if use_v4:
                    from miles.kernels.moe.grouped_mlp_b300_v4 import b300_grouped_mlp_cached_v4

                    out = b300_grouped_mlp_cached_v4(
                        permuted_local_hidden_states,
                        w1_list,
                        w2_list,
                        permuted_probs.view(-1),
                        tokens_per_expert,
                        cache_key=id(self),
                        cache_trans=cache_trans,
                        clamp_val=clamp_val,
                    )
                else:
                    out = b300_grouped_mlp_cached(
                        permuted_local_hidden_states,
                        w1_list,
                        w2_list,
                        permuted_probs.view(-1),
                        tokens_per_expert,
                        cache_key=id(self),
                        cache_trans=cache_trans,
                        clamp_val=clamp_val,
                    )
                return out, None
            w1 = torch.stack(w1_list, dim=0)
            w2 = torch.stack(w2_list, dim=0)
            out = b300_grouped_mlp(
                permuted_local_hidden_states,
                w1,
                w2,
                permuted_probs.view(-1),
                tokens_per_expert,
                clamp_val=clamp_val,
                mode=b300_mode,
            )
            return out, None
        return original_te_grouped_mlp_forward(
            self, permuted_local_hidden_states, tokens_per_expert, permuted_probs
        )

    def _v41_te_grouped_mlp_forward(
        self,
        permuted_local_hidden_states: torch.Tensor,
        tokens_per_expert: torch.Tensor,
        permuted_probs: torch.Tensor,
    ):
        chunk_tokens = int(os.environ.get("MILES_MOE_EXPERT_CHUNK_TOKENS", "0"))
        ckpt_experts = (
            _V41_SKIP_MLP_CTX[0]
            and os.environ.get("MILES_DSV41_MOE_CKPT_EXPERTS", "0") == "1"
            and torch.is_grad_enabled()
        )
        total_tokens = permuted_local_hidden_states.shape[0]
        if (chunk_tokens <= 0 or total_tokens <= chunk_tokens or getattr(self, "_with_fused_impl", False)) and not ckpt_experts:
            return _v41_run_single_grouped_mlp(
                self, permuted_local_hidden_states, tokens_per_expert, permuted_probs
            )

        if ckpt_experts and (chunk_tokens <= 0 or total_tokens <= chunk_tokens or getattr(self, "_with_fused_impl", False)):
            fp8_on = False
            fp8_recipe = None
            te_autocast = None
            if self.config.fp8 or self.config.fp4:
                from transformer_engine.pytorch import autocast as te_autocast
                from transformer_engine.pytorch.fp8 import FP8GlobalStateManager

                fp8_on = FP8GlobalStateManager.is_fp8_enabled()
                fp8_recipe = FP8GlobalStateManager.get_fp8_recipe() if fp8_on else None

            def _run_full(h_c, p_c, _tpe=tokens_per_expert):
                if fp8_on and te_autocast is not None:
                    with te_autocast(enabled=True, recipe=fp8_recipe):
                        y, _ = _v41_run_single_grouped_mlp(self, h_c, _tpe, p_c)
                else:
                    y, _ = _v41_run_single_grouped_mlp(self, h_c, _tpe, p_c)
                return y

            out = torch.utils.checkpoint.checkpoint(
                _run_full,
                permuted_local_hidden_states,
                permuted_probs,
                use_reentrant=False,
            )
            return out, None

        counts = tokens_per_expert.tolist()
        chunks = _partition_expert_chunks(counts, chunk_tokens)
        if len(chunks) <= 1 and not ckpt_experts:
            return _v41_run_single_grouped_mlp(
                self, permuted_local_hidden_states, tokens_per_expert, permuted_probs
            )

        if os.environ.get("MILES_DSV41_MEM_DEBUG", "0") == "1" and not _moe_chunk_logged[0]:
            _moe_chunk_logged[0] = True
            rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
            print(
                f"[MOE-CHUNK rank={rank}] total_tokens={total_tokens} -> {len(chunks)} chunks "
                f"(chunk_tokens={chunk_tokens}, grad={torch.is_grad_enabled()}, max_expert={max(counts)})",
                flush=True,
            )

        if not torch.is_grad_enabled():
            out = torch.empty_like(permuted_local_hidden_states)
            for s, e, sub in chunks:
                sub_t = torch.tensor(sub, dtype=tokens_per_expert.dtype, device=tokens_per_expert.device)
                c_out, _ = _v41_run_single_grouped_mlp(
                    self, permuted_local_hidden_states[s:e], sub_t, permuted_probs[s:e]
                )
                out[s:e].copy_(c_out)
            return out, None

        fp8_on = False
        fp8_recipe = None
        te_autocast = None
        if self.config.fp8 or self.config.fp4:
            from transformer_engine.pytorch import autocast as te_autocast
            from transformer_engine.pytorch.fp8 import FP8GlobalStateManager

            fp8_on = FP8GlobalStateManager.is_fp8_enabled()
            fp8_recipe = FP8GlobalStateManager.get_fp8_recipe() if fp8_on else None

        out_chunks = []
        for s, e, sub in chunks:
            sub_t = torch.tensor(sub, dtype=tokens_per_expert.dtype, device=tokens_per_expert.device)

            def _run_chunk(h_c, p_c, _sub=sub_t):
                if fp8_on and te_autocast is not None:
                    with te_autocast(enabled=True, recipe=fp8_recipe):
                        y, _ = _v41_run_single_grouped_mlp(self, h_c, _sub, p_c)
                else:
                    y, _ = _v41_run_single_grouped_mlp(self, h_c, _sub, p_c)
                return y

            out_chunks.append(
                torch.utils.checkpoint.checkpoint(
                    _run_chunk,
                    permuted_local_hidden_states[s:e],
                    permuted_probs[s:e],
                    use_reentrant=False,
                )
            )
        return torch.cat(out_chunks, dim=0), None

    TEGroupedMLP.forward = _v41_te_grouped_mlp_forward

    from megatron.core.transformer.moe.moe_layer import MoELayer as _V41MoELayer

    if hasattr(_V41MoELayer, "shared_experts_compute") and not getattr(
        _V41MoELayer.shared_experts_compute, "_v41_ckpt_wrapped", False
    ):
        _orig_shared_compute = _V41MoELayer.shared_experts_compute

        def _v41_shared_experts_compute(self, hidden_states: torch.Tensor):
            if (
                _V41_SKIP_MLP_CTX[0]
                and os.environ.get("MILES_DSV41_MOE_CKPT_EXPERTS", "0") == "1"
                and torch.is_grad_enabled()
                and self.use_shared_expert
                and not self.shared_expert_overlap
            ):
                fp8_on = False
                fp8_recipe = None
                te_autocast = None
                if self.config.fp8 or self.config.fp4:
                    from transformer_engine.pytorch import autocast as te_autocast
                    from transformer_engine.pytorch.fp8 import FP8GlobalStateManager

                    fp8_on = FP8GlobalStateManager.is_fp8_enabled()
                    fp8_recipe = FP8GlobalStateManager.get_fp8_recipe() if fp8_on else None

                def _run_sh(h):
                    if fp8_on and te_autocast is not None:
                        with te_autocast(enabled=True, recipe=fp8_recipe):
                            return _orig_shared_compute(self, h)
                    return _orig_shared_compute(self, h)

                return torch.utils.checkpoint.checkpoint(_run_sh, hidden_states, use_reentrant=False)
            return _orig_shared_compute(self, hidden_states)

        _v41_shared_experts_compute._v41_ckpt_wrapped = True
        _V41MoELayer.shared_experts_compute = _v41_shared_experts_compute


def get_dsv41_spec(args, config, vp_stage):
    assert args.dsv4_impl == "miles", "DeepSeek-V4.1 is only supported with --dsv4-impl miles"
    hf_config = load_hf_config(args.hf_checkpoint)
    apply_v41_config(config, hf_config)
    config.v41_vision_enabled = getattr(
        args, "dsv41_image_sft", False
    )  # config-access-exempt: only the V4.1 image provider adds this runtime flag to its provider view
    if config.v41_vision_enabled:
        config.v41_image_token_id = hf_config.image_token_id
    vp_key = 0 if vp_stage is None else int(vp_stage)
    bounds = v41_pipeline_bounds(config, vp_stage)
    config.v41_stage_bounds = bounds
    if not hasattr(config, "v41_stage_bounds_by_vp") or config.v41_stage_bounds_by_vp is None:
        config.v41_stage_bounds_by_vp = {}
    config.v41_stage_bounds_by_vp[vp_key] = bounds
    if not hasattr(config, "v41_layer_to_vp") or config.v41_layer_to_vp is None:
        config.v41_layer_to_vp = {}
    if isinstance(bounds, (tuple, list)) and len(bounds) == 2:
        for _lid in range(int(bounds[0]), int(bounds[1])):
            config.v41_layer_to_vp[_lid] = vp_key
    config.v41_carry_state = config.pipeline_model_parallel_size > 1 or config.recompute_granularity == "full"
    if config.pipeline_model_parallel_size > 1 and config.v41_carry_state:
        # Carry width varies across VPP/PP chunk boundaries; dynamic shape P2P is required
        config.variable_seq_lengths = True
    config.v41_dedup_carry = (
        config.pipeline_model_parallel_size == 1
        and config.recompute_granularity == "full"
        and os.environ.get("MILES_DSV41_DEDUP_CARRY", "1") == "1"
    )
    config.v41_hf_checkpoint = args.hf_checkpoint
    if not hasattr(config, "v41_runtimes") or config.v41_runtimes is None:
        config.v41_runtimes = {}
    if vp_key not in config.v41_runtimes:
        config.v41_runtimes[vp_key] = V41Runtime()
    config.v41_runtime = config.v41_runtimes[vp_key]
    config.miles_dsa_topk_backend = args.miles_dsa_topk_backend
    if os.environ.get("MILES_CLAMPED_SWIGLU_CUDA", "1") == "1":
        from miles.kernels.moe_swiglu import clamped_swiglu_cuda as _clamped_swiglu_cuda

        if _clamped_swiglu_cuda.maybe_install() and getattr(config, "activation_func_clamp_value", None):
            config.bias_activation_fusion = True
    _install_patches(config)
    if os.environ.get("MILES_MOE_EPLB", "0") == "1":
        from miles.kernels.moe.eplb_perm import maybe_install_moe_eplb

        maybe_install_moe_eplb(config)
    if os.environ.get("MILES_MOE_B300_M03", "0") == "1":
        from miles.kernels.moe.m03_dispatcher_hook import maybe_install_b300_m03_hook

        maybe_install_b300_m03_hook()
    if (
        os.environ.get("MILES_DSV41_B300_SHARED_EXPERT_MXFP8", "0") == "1"
        or os.environ.get("MILES_DSV41_B300_DENSE_MXFP8_EXTRA", "0") == "1"
    ):
        from miles.kernels.linear.b300_kineto_fusions import maybe_install_b300_shared_expert_mxfp8_hook

        maybe_install_b300_shared_expert_mxfp8_hook()
    if (
        int(os.environ.get("MILES_DSV41_CPU_OPT_THREADS", "0")) > 0
        or os.environ.get("MILES_DSV41_PP_RELEASE_POOL_BEFORE_OPT", "0") == "1"
        or os.environ.get("MILES_DSV41_FAST_CPU_OPT_H2D", "0") == "1"
    ):
        from miles.kernels.linear.b300_wave16_fusions import maybe_install_cpu_opt_threads_hook

        maybe_install_cpu_opt_threads_hook()
    if os.environ.get("MILES_DSV41_HDO_FAST_H2D", "0").strip().lower() not in ("0", "", "false", "off", "no"):
        from miles.kernels.linear.b300_wave17_fusions import maybe_install_hdo_fast_h2d_hook

        maybe_install_hdo_fast_h2d_hook()
    if os.environ.get("MILES_DSV41_HDO_FAST_BUCKETS", "0") == "1":
        from miles.kernels.moe_router.hdo_fast_buckets import maybe_install as _install_hdo_buckets

        _install_hdo_buckets()
    if os.environ.get("MILES_DSV41_MOE_ROUTER_FAST", "0") == "1":
        from miles.kernels.moe_router.moe_router_fast import maybe_install_moe_router_fast

        maybe_install_moe_router_fast()
    if os.environ.get("MILES_MOE_DEEPGEMM_SM90", "0") == "1":
        from miles.kernels.moe.deepgemm_grouped_mlp_sm90 import maybe_install_te_grouped_mlp_sm90

        maybe_install_te_grouped_mlp_sm90()
    elif (
        os.environ.get("MILES_DSV41_PP_OPT_CKPT", "0") == "1"
        or os.environ.get("MILES_DSV41_OFFLOAD_CKPT_INPUT", "0") == "1"
    ) and config.pipeline_model_parallel_size > 1:
        from miles.kernels.moe.deepgemm_grouped_mlp_sm90 import maybe_install_h20_pp_opts

        maybe_install_h20_pp_opts()

    maybe_install_zb1p_schedule_hooks()
    # Invalidate step-level caches, Engram PP/VPP FIFOs, and flush ZB1P WeightGradStore on step boundaries
    if (
        os.environ.get("MILES_MOE_WEIGHT_CACHE", "0").strip().lower() in ("1", "both", "fwd", "true")
        or os.environ.get("MILES_MOE_B300_M03", "0") == "1"
        or os.environ.get("MILES_DSV41_B300_DENSE_MXFP8", "0") == "1"
        or os.environ.get("MILES_DSV41_B300_DENSE_MXFP8_EXTRA", "0") == "1"
        or os.environ.get("MILES_DSV41_B300_O_GROUP_MXFP8", "0") == "1"
        or os.environ.get("MILES_DSV41_B300_SHARED_EXPERT_MXFP8", "0") == "1"
        or os.environ.get("MILES_DSV41_B300_Q_DOWN_MXFP8", "0") == "1"
        or os.environ.get("MILES_DSV41_B300_ENGRAM_MXFP8", "0") == "1"
        or os.environ.get("MILES_DSV41_ZB1P", "0") == "1"
        or config.pipeline_model_parallel_size > 1
    ):
        try:
            from megatron.core.distributed import DistributedDataParallel as _MCoreDDP

            if not getattr(_MCoreDDP.zero_grad_buffer, "_v41_wcache_hooked", False):
                _orig_zgb = _MCoreDDP.zero_grad_buffer

                def _v41_zero_grad_buffer(self, *args, **kwargs):
                    try:
                        from miles.kernels.moe.grouped_mlp_b300 import clear_b300_moe_weight_cache

                        clear_b300_moe_weight_cache()
                    except Exception:
                        pass
                    try:
                        from miles.kernels.linear.dense_mxfp8_b300 import clear_b300_dense_mxfp8_cache

                        clear_b300_dense_mxfp8_cache()
                    except Exception:
                        pass
                    try:
                        from miles.kernels.moe.deepgemm_grouped_mlp_sm90 import clear_sm90_moe_weight_cache

                        clear_sm90_moe_weight_cache()
                    except Exception:
                        pass
                    get_weight_grad_store().flush()
                    mod_cfg = getattr(self, "config", None)
                    if mod_cfg is not None:
                        for _rt in get_all_runtimes(mod_cfg):
                            _rt.reset(clear_engram=True)
                    return _orig_zgb(self, *args, **kwargs)

                _v41_zero_grad_buffer._v41_wcache_hooked = True
                _MCoreDDP.zero_grad_buffer = _v41_zero_grad_buffer
        except Exception:
            pass

    _orig_get_spec = _eav_specs.get_experimental_attention_variant_module_spec

    def _patched_get_spec(config, backend=None):
        if config.experimental_attention_variant == "dsv4":
            return _dsv41_attention_module_spec(config, backend)
        return _orig_get_spec(config, backend)

    _eav_specs.get_experimental_attention_variant_module_spec = _patched_get_spec
    try:
        block_spec = get_transformer_block_with_experimental_attention_variant_spec(config, vp_stage=vp_stage)
    finally:
        _eav_specs.get_experimental_attention_variant_module_spec = _orig_get_spec

    for layer_spec in block_spec.layer_specs:
        layer_spec.module = V41TransformerLayer
        layer_spec.submodules.self_attention_hyper_connection = V41HyperConnection
        layer_spec.submodules.mlp_hyper_connection = V41HyperConnection
        if config.v41_vision_enabled:
            from miles_plugins.models.deepseek_v4_1.router import DeepSeekV41VisionRouter

            layer_spec.submodules.mlp.keywords["submodules"].router = DeepSeekV41VisionRouter
    return block_spec
