import json
import logging
import mmap
import os
import warnings
from collections import OrderedDict
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.utils.checkpoint
import triton
import triton.language as tl
from megatron.core.extensions.transformer_engine import TELinear
from megatron.core.tensor_parallel.mappings import (
    gather_from_sequence_parallel_region,
    scatter_to_sequence_parallel_region,
)
from megatron.core.transformer.module import MegatronModule, mark_keep_in_fp32
from megatron.core.transformer.transformer_config import TransformerConfig

logger = logging.getLogger(__name__)

_TOKEN_MAP_CACHE: dict[str, tuple[list[int], int]] = {}
_LAYOUT_CACHE: dict[tuple, "EngramLayout"] = {}


def find_next_prime(start: int, seen_primes: set[int]) -> int:
    from sympy import isprime

    candidate = start + 1
    while not isprime(candidate) or candidate in seen_primes:
        candidate += 1
    return candidate


def build_compressed_token_map(tokenizer) -> tuple[list[int], int]:
    from tokenizers import Regex, normalizers

    sentinel = "\ue000"
    normalizer = normalizers.Sequence(
        [
            normalizers.NFKC(),
            normalizers.NFD(),
            normalizers.StripAccents(),
            normalizers.Lowercase(),
            normalizers.Replace(Regex(r"[ \t\r\n]+"), " "),
            normalizers.Replace(Regex(r"^ $"), sentinel),
            normalizers.Strip(),
            normalizers.Replace(sentinel, " "),
        ]
    )
    backend = tokenizer.backend_tokenizer
    key_to_new: dict[str, int] = {}
    lookup = [0] * len(tokenizer)
    for token_id in range(len(tokenizer)):
        text = backend.decode([token_id], skip_special_tokens=False)
        if "\ufffd" in text:
            key = backend.id_to_token(token_id)
        else:
            normalized = normalizer.normalize_str(text)
            key = normalized if normalized else text
        new_id = key_to_new.get(key)
        if new_id is None:
            new_id = len(key_to_new)
            key_to_new[key] = new_id
        lookup[token_id] = new_id
    return lookup, len(key_to_new)


def get_compressed_token_map(hf_checkpoint: str) -> tuple[list[int], int]:
    if hf_checkpoint not in _TOKEN_MAP_CACHE:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(hf_checkpoint, trust_remote_code=True)
        _TOKEN_MAP_CACHE[hf_checkpoint] = build_compressed_token_map(tokenizer)
    return _TOKEN_MAP_CACHE[hf_checkpoint]


def compute_hash_multipliers(layer_ids, max_ngram_size: int, vocab_size: int) -> torch.Tensor:
    max_long = np.iinfo(np.int64).max
    multiplier_bound = max(1, (max_long // vocab_size) // 2)
    rows = []
    for layer_id in layer_ids:
        generator = np.random.default_rng(10007 * layer_id)
        values = generator.integers(low=0, high=multiplier_bound, size=(max_ngram_size,), dtype=np.int64)
        rows.append(torch.tensor(values * 2 + 1))
    return torch.stack(rows)


def _mmap_rows(path: str, name: str, row_start: int, row_end: int, row_bytes: int) -> torch.Tensor:
    """Rows [row_start, row_end) of a 2-D uint8 safetensors tensor, memory-mapped read-only."""
    import struct

    import numpy as np

    with open(path, "rb") as f:
        header_len = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(header_len))
    begin, _ = header[name]["data_offsets"]
    n = max(0, row_end - row_start)
    if n == 0:
        return torch.zeros(0, row_bytes, dtype=torch.uint8)
    offset = 8 + header_len + begin + row_start * row_bytes
    mm = np.memmap(path, dtype=np.uint8, mode="r", offset=offset, shape=(n, row_bytes))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return torch.from_numpy(mm)


def _attach_shm_rows(
    tensor_name: str,
    row_start: int,
    row_end: int,
    row_bytes: int,
    manifest_path: str,
    keepalive: list,
) -> torch.Tensor | None:
    """Attach read-only to a memfd-backed shared RAM Engram table if daemon is live."""
    if not manifest_path or not os.path.exists(manifest_path):
        return None
    try:
        with open(manifest_path) as f:
            manifest = json.load(f)
        entry = manifest.get("tensors", {}).get(tensor_name)
        if not entry:
            return None
        pid = int(entry["pid"])
        src_fd = int(entry["fd"])
        size_bytes = int(entry["size_bytes"])
        proc_fd_path = f"/proc/{pid}/fd/{src_fd}"
        if not os.path.exists(proc_fd_path):
            return None
        n = max(0, row_end - row_start)
        if n == 0:
            return torch.zeros(0, row_bytes, dtype=torch.uint8)
        fd = os.open(proc_fd_path, os.O_RDONLY)
        try:
            mm = mmap.mmap(fd, size_bytes, mmap.MAP_SHARED, mmap.PROT_READ)
        finally:
            os.close(fd)
        keepalive.append(mm)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            t = torch.frombuffer(
                mm,
                dtype=torch.uint8,
                count=n * row_bytes,
                offset=row_start * row_bytes,
            ).view(n, row_bytes)
        return t
    except Exception as exc:
        logger.warning("[ENGRAM-SHM] Failed to attach %s from %s (%s); falling back to CPFS mmap", tensor_name, manifest_path, exc)
        return None


@dataclass(frozen=True)
class EngramLayout:
    max_ngram_size: int
    layer_ids: tuple
    num_embeddings: tuple
    primes: tuple
    n_heads: int
    head_dim: int


def build_engram_layout(config: TransformerConfig) -> EngramLayout | None:
    layer_ids = tuple(config.v41_engram_layer_ids)
    if not layer_ids:
        return None
    key = (
        layer_ids,
        tuple(config.v41_engram_num_embeddings),
        config.v41_engram_max_ngram_size,
        config.v41_engram_n_heads,
        config.v41_engram_head_dim,
        config.v41_engram_vocab_size,
    )
    if key not in _LAYOUT_CACHE:
        primes, seen = [], set()
        for _ in layer_ids:
            per_ngram = []
            for _ in range(config.v41_engram_max_ngram_size - 1):
                sizes, current = [], config.v41_engram_vocab_size - 1
                for _ in range(config.v41_engram_n_heads):
                    current = find_next_prime(current, seen)
                    seen.add(current)
                    sizes.append(current)
                per_ngram.append(tuple(sizes))
            primes.append(tuple(per_ngram))
        _LAYOUT_CACHE[key] = EngramLayout(
            max_ngram_size=config.v41_engram_max_ngram_size,
            layer_ids=layer_ids,
            num_embeddings=tuple(config.v41_engram_num_embeddings),
            primes=tuple(primes),
            n_heads=config.v41_engram_n_heads,
            head_dim=config.v41_engram_head_dim,
        )
    return _LAYOUT_CACHE[key]


ENGRAM_GATE_CHUNK = int(os.environ.get("MILES_DSV41_ENGRAM_GATE_CHUNK", "4096"))
ENGRAM_GATE_FUSED = os.environ.get("MILES_DSV41_ENGRAM_FUSED", "1").strip().lower() not in ("0", "false", "off", "no")
ENGRAM_HOST_TABLE = os.environ.get("MILES_DSV41_ENGRAM_HOST_TABLE", "sharded")
ENGRAM_GATHER_THREADS = int(os.environ.get("MILES_DSV41_ENGRAM_GATHER_THREADS", "16"))
ENGRAM_SHM_ENABLE = os.environ.get("MILES_DSV41_ENGRAM_SHM", "1").strip().lower() not in ("0", "false", "off", "no")
ENGRAM_SHM_MANIFEST = os.environ.get("MILES_DSV41_ENGRAM_SHM_MANIFEST", "/tmp/dsv41_engram_shm.json")
ENGRAM_RECOMPUTE_CACHE_SLOTS = int(os.environ.get("MILES_DSV41_ENGRAM_RECOMPUTE_CACHE_SLOTS", "16"))
assert ENGRAM_HOST_TABLE in ("sharded", "shared"), ENGRAM_HOST_TABLE


@triton.jit
def _engram_gate_fwd_kernel(
    x_ptr,
    kv_ptr,
    qw_ptr,
    kw_ptr,
    out_ptr,
    rstd_h_ptr,
    rstd_k_ptr,
    dot_ptr,
    gate_ptr,
    eps,
    clamp_value,
    inv_sqrt_d,
    inv_d,
    N: tl.constexpr,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    t = pid // N
    n = pid % N

    x_base = pid * D
    k_base = (t * (N + 1) + n) * D
    v_base = (t * (N + 1) + N) * D
    w_base = n * D

    sum_h2 = tl.zeros([BLOCK_D], dtype=tl.float32)
    sum_k2 = tl.zeros([BLOCK_D], dtype=tl.float32)
    sum_p = tl.zeros([BLOCK_D], dtype=tl.float32)

    for d0 in range(0, D, BLOCK_D):
        offs = d0 + tl.arange(0, BLOCK_D)
        mask = offs < D
        h = tl.load(x_ptr + x_base + offs, mask=mask, other=0.0).to(tl.float32)
        k = tl.load(kv_ptr + k_base + offs, mask=mask, other=0.0).to(tl.float32)
        qw = tl.load(qw_ptr + w_base + offs, mask=mask, other=0.0).to(tl.float32)
        kw = tl.load(kw_ptr + w_base + offs, mask=mask, other=0.0).to(tl.float32)
        sum_h2 += h * h
        sum_k2 += k * k
        sum_p += h * (qw * kw) * k

    r_h = tl.rsqrt(tl.sum(sum_h2, axis=0) * inv_d + eps)
    r_k = tl.rsqrt(tl.sum(sum_k2, axis=0) * inv_d + eps)
    dot = tl.sum(sum_p, axis=0) * (r_h * r_k) * inv_sqrt_d
    abs_dot = tl.abs(dot)
    sq = tl.sqrt(tl.maximum(abs_dot, clamp_value))
    signed_sq = tl.where(dot < 0.0, -sq, sq)
    gate = tl.sigmoid(signed_sq)

    tl.store(rstd_h_ptr + pid, r_h)
    tl.store(rstd_k_ptr + pid, r_k)
    tl.store(dot_ptr + pid, dot)
    tl.store(gate_ptr + pid, gate)

    for d0 in range(0, D, BLOCK_D):
        offs = d0 + tl.arange(0, BLOCK_D)
        mask = offs < D
        h = tl.load(x_ptr + x_base + offs, mask=mask, other=0.0).to(tl.float32)
        v = tl.load(kv_ptr + v_base + offs, mask=mask, other=0.0).to(tl.float32)
        out = h + gate * v
        tl.store(out_ptr + x_base + offs, out.to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _engram_gate_bwd_scalar_dv_kernel(
    dy_ptr,
    kv_ptr,
    rstd_h_ptr,
    rstd_k_ptr,
    dot_ptr,
    gate_ptr,
    dkv_ptr,
    alpha_ptr,
    betah_ptr,
    betak_ptr,
    clamp_value,
    inv_sqrt_d,
    inv_d,
    N: tl.constexpr,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    t = tl.program_id(0).to(tl.int64)
    v_base = (t * (N + 1) + N) * D
    ns = tl.arange(0, N)
    g_vec = tl.load(gate_ptr + t * N + ns)
    dg = tl.zeros([N], dtype=tl.float32)

    for d0 in range(0, D, BLOCK_D):
        offs = d0 + tl.arange(0, BLOCK_D)
        mask = offs < D
        v = tl.load(kv_ptr + v_base + offs, mask=mask, other=0.0).to(tl.float32)
        dv = tl.zeros([BLOCK_D], dtype=tl.float32)
        for n in tl.static_range(N):
            dy = tl.load(dy_ptr + (t * N + n) * D + offs, mask=mask, other=0.0).to(tl.float32)
            g_n = tl.load(gate_ptr + t * N + n)
            dv += g_n * dy
            dg_n = tl.sum(dy * v, axis=0)
            dg += tl.where(ns == n, dg_n, 0.0)
        tl.store(dkv_ptr + v_base + offs, dv.to(dkv_ptr.dtype.element_ty), mask=mask)

    r_h = tl.load(rstd_h_ptr + t * N + ns)
    r_k = tl.load(rstd_k_ptr + t * N + ns)
    dot = tl.load(dot_ptr + t * N + ns)
    abs_dot = tl.abs(dot)
    d_dot = tl.where(
        abs_dot > clamp_value,
        dg * g_vec * (1.0 - g_vec) * (0.5 * tl.rsqrt(tl.maximum(abs_dot, clamp_value))),
        0.0,
    )
    alpha = d_dot * (r_h * r_k) * inv_sqrt_d
    beta_h = -d_dot * dot * (r_h * r_h) * inv_d
    beta_k = -d_dot * dot * (r_k * r_k) * inv_d
    tl.store(alpha_ptr + t * N + ns, alpha)
    tl.store(betah_ptr + t * N + ns, beta_h)
    tl.store(betak_ptr + t * N + ns, beta_k)


@triton.jit
def _engram_gate_bwd_dx_dk_dw_kernel(
    dy_ptr,
    x_ptr,
    kv_ptr,
    qw_ptr,
    kw_ptr,
    alpha_ptr,
    betah_ptr,
    betak_ptr,
    dx_ptr,
    dkv_ptr,
    dw_part_ptr,
    T_total,
    CHUNK_T: tl.constexpr,
    N: tl.constexpr,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid_dn = tl.program_id(0)
    chunk_id = tl.program_id(1).to(tl.int64)
    n_d_tiles = tl.cdiv(D, BLOCK_D)
    n = pid_dn // n_d_tiles
    d_tile = pid_dn % n_d_tiles

    offs = d_tile * BLOCK_D + tl.arange(0, BLOCK_D)
    mask = offs < D
    w_base = n * D
    qw = tl.load(qw_ptr + w_base + offs, mask=mask, other=0.0).to(tl.float32)
    kw = tl.load(kw_ptr + w_base + offs, mask=mask, other=0.0).to(tl.float32)
    w = qw * kw

    t_start = chunk_id * CHUNK_T
    t_end = tl.minimum(t_start + CHUNK_T, T_total)
    dw_acc = tl.zeros([BLOCK_D], dtype=tl.float32)

    for t in range(t_start, t_end):
        tn = t * N + n
        alpha = tl.load(alpha_ptr + tn)
        beta_h = tl.load(betah_ptr + tn)
        beta_k = tl.load(betak_ptr + tn)

        x_off = tn * D + offs
        k_off = (t * (N + 1) + n) * D + offs
        dy = tl.load(dy_ptr + x_off, mask=mask, other=0.0).to(tl.float32)
        h = tl.load(x_ptr + x_off, mask=mask, other=0.0).to(tl.float32)
        k = tl.load(kv_ptr + k_off, mask=mask, other=0.0).to(tl.float32)

        aw = alpha * w
        dx = dy + aw * k + beta_h * h
        dk = aw * h + beta_k * k
        dw_acc += alpha * (h * k)

        tl.store(dx_ptr + x_off, dx.to(dx_ptr.dtype.element_ty), mask=mask)
        tl.store(dkv_ptr + k_off, dk.to(dkv_ptr.dtype.element_ty), mask=mask)

    tl.store(dw_part_ptr + (chunk_id * N + n) * D + offs, dw_acc, mask=mask)


class _FusedEngramGate(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, kv, q_weight, k_weight, eps, clamp_value):
        hc_mult, dim = x.shape[-2], x.shape[-1]
        T = x.numel() // (hc_mult * dim)
        x_c = x.contiguous()
        kv_c = kv.contiguous()
        qw_c = q_weight.contiguous()
        kw_c = k_weight.contiguous()

        out = torch.empty_like(x_c)
        rstd_h = torch.empty((T, hc_mult), dtype=torch.float32, device=x.device)
        rstd_k = torch.empty((T, hc_mult), dtype=torch.float32, device=x.device)
        dot = torch.empty((T, hc_mult), dtype=torch.float32, device=x.device)
        gate = torch.empty((T, hc_mult), dtype=torch.float32, device=x.device)

        if T > 0:
            _engram_gate_fwd_kernel[(T * hc_mult,)](
                x_c,
                kv_c,
                qw_c,
                kw_c,
                out,
                rstd_h,
                rstd_k,
                dot,
                gate,
                float(eps),
                float(clamp_value),
                float(dim**-0.5),
                float(1.0 / dim),
                N=hc_mult,
                D=dim,
                BLOCK_D=1024,
                num_warps=4,
            )
        ctx.save_for_backward(x_c, kv_c, qw_c, kw_c, rstd_h, rstd_k, dot, gate)
        ctx.clamp_value = float(clamp_value)
        ctx.dims = (T, hc_mult, dim)
        return out

    @staticmethod
    def backward(ctx, grad_out):
        x_c, kv_c, qw_c, kw_c, rstd_h, rstd_k, dot, gate = ctx.saved_tensors
        T, hc_mult, dim = ctx.dims
        dy_c = grad_out.contiguous()
        dx = torch.empty_like(x_c)
        dkv = torch.empty_like(kv_c)
        if T == 0:
            return dx, dkv, torch.zeros_like(qw_c), torch.zeros_like(kw_c), None, None

        alpha = torch.empty((T, hc_mult), dtype=torch.float32, device=x_c.device)
        beta_h = torch.empty((T, hc_mult), dtype=torch.float32, device=x_c.device)
        beta_k = torch.empty((T, hc_mult), dtype=torch.float32, device=x_c.device)

        _engram_gate_bwd_scalar_dv_kernel[(T,)](
            dy_c,
            kv_c,
            rstd_h,
            rstd_k,
            dot,
            gate,
            dkv,
            alpha,
            beta_h,
            beta_k,
            ctx.clamp_value,
            float(dim**-0.5),
            float(1.0 / dim),
            N=hc_mult,
            D=dim,
            BLOCK_D=1024,
            num_warps=4,
        )

        block_d = 256
        chunk_t = 1024 if T >= 8192 else max(64, triton.next_power_of_2(max(1, T // 16)))
        num_chunks = triton.cdiv(T, chunk_t)
        dw_part = torch.empty((num_chunks, hc_mult, dim), dtype=torch.float32, device=x_c.device)
        grid = (triton.cdiv(dim, block_d) * hc_mult, num_chunks)
        _engram_gate_bwd_dx_dk_dw_kernel[grid](
            dy_c,
            x_c,
            kv_c,
            qw_c,
            kw_c,
            alpha,
            beta_h,
            beta_k,
            dx,
            dkv,
            dw_part,
            T,
            CHUNK_T=chunk_t,
            N=hc_mult,
            D=dim,
            BLOCK_D=block_d,
            num_warps=4,
        )
        dw = dw_part.sum(dim=0)
        dqw = (dw * kw_c.float()).to(qw_c.dtype)
        dkw = (dw * qw_c.float()).to(kw_c.dtype)
        return dx, dkv, dqw, dkw, None, None


def engram_gate(x, kv, q_weight, k_weight, eps, clamp_value, chunk: int | None = None):
    if ENGRAM_GATE_FUSED and x.is_cuda and (x.shape[-2] & (x.shape[-2] - 1)) == 0:
        return _FusedEngramGate.apply(x, kv, q_weight, k_weight, eps, clamp_value)
    chunk = ENGRAM_GATE_CHUNK if chunk is None else chunk
    seqlen = x.shape[0]
    if not chunk or seqlen <= chunk:
        return _engram_gate(x, kv, q_weight, k_weight, eps, clamp_value)
    if not torch.is_grad_enabled():
        out = torch.empty_like(x)
        for s in range(0, seqlen, chunk):
            out[s : s + chunk] = _engram_gate(
                x[s : s + chunk], kv[s : s + chunk], q_weight, k_weight, eps, clamp_value
            )
        return out
    # one fp32 view of each weight for all chunks, so their gradients accumulate in fp32
    q32, k32 = q_weight.float(), k_weight.float()
    outs = [
        torch.utils.checkpoint.checkpoint(
            _engram_gate, x[s : s + chunk], kv[s : s + chunk], q32, k32, eps, clamp_value, use_reentrant=False
        )
        for s in range(0, seqlen, chunk)
    ]
    return torch.cat(outs, dim=0)


def _engram_gate(x, kv, q_weight, k_weight, eps, clamp_value):
    hc_mult, dim = x.shape[-2:]
    key, value = kv.split([hc_mult * dim, dim], dim=-1)
    key = key.float().unflatten(-1, (hc_mult, dim))
    weight = q_weight.float() * k_weight.float()
    h = x.float()
    rstd = torch.rsqrt(h.square().mean(-1) + eps) * torch.rsqrt(key.square().mean(-1) + eps)
    dot = (h * weight * key).sum(-1) * rstd * dim**-0.5
    gate = torch.sigmoid(torch.copysign(dot.abs().clamp_min(clamp_value).sqrt(), dot))
    return (h + gate.unsqueeze(-1) * value.float().unsqueeze(-2)).to(x.dtype)


class DeepSeekV41Engram(MegatronModule):
    def __init__(self, config: TransformerConfig, layer_id: int, tp_group, cp_group=None):
        super().__init__(config=config)
        self.cp_group = cp_group
        self.cp_size = cp_group.size() if cp_group is not None else 1
        layout = build_engram_layout(config)
        self.layer_id = layer_id
        self.layer_hash_index = layout.layer_ids.index(layer_id)
        self.hc_mult = config.num_residual_streams
        self.dim = config.hidden_size
        self.head_dim = layout.head_dim
        self.max_ngram_size = layout.max_ngram_size
        self.eps = config.layernorm_epsilon
        self.clamp_value = 1e-6
        self.tp_group = tp_group
        self.tp_size = tp_group.size() if tp_group is not None else 1
        tp_rank = tp_group.rank() if tp_group is not None else 0
        rows = layout.num_embeddings[self.layer_hash_index]
        self.rows = rows
        self.shared_table = ENGRAM_HOST_TABLE == "shared"
        shard_count = 1 if self.shared_table else self.tp_size
        shard_rank = 0 if self.shared_table else tp_rank
        self.rows_local = -(-rows // shard_count)
        self.row_start = shard_rank * self.rows_local
        self.rows_avail = max(0, min(self.row_start + self.rows_local, rows) - self.row_start)
        self.table = None
        self.table_scale = None
        self._shm_mmaps: list[mmap.mmap] = []
        self._stage = None
        self._table_loaded = False
        from miles.backends.megatron_utils.v41_vpp_zb import V41EngramFIFOCache

        _pp = getattr(config, "pipeline_model_parallel_size", 1) or 1
        _vpp = getattr(config, "virtual_pipeline_model_parallel_size", None) or 1
        self._pp_fifo_cache = (
            V41EngramFIFOCache(max_slots=max(24, _pp * _vpp + 8)) if _pp > 1 else None
        )
        self._recompute_cache: OrderedDict[tuple, torch.Tensor] = OrderedDict()
        _lmap = getattr(config, "v41_layer_to_vp", None)
        _rts = getattr(config, "v41_runtimes", None)
        if _lmap is not None and _rts is not None and layer_id in _lmap and _lmap[layer_id] in _rts:
            rt = _rts[_lmap[layer_id]]
        else:
            rt = getattr(
                config, "v41_runtime", None
            )  # config-access-exempt: V4.1 configs built outside get_dsv41_spec omit v41_runtime
        if rt is not None and hasattr(rt, "register_engram_clear"):
            rt.register_engram_clear(self.clear_recompute_cache)

        n_hash_cols = (layout.max_ngram_size - 1) * layout.n_heads
        self.linear_wkv = TELinear(
            n_hash_cols * layout.head_dim,
            self.dim * (self.hc_mult + 1),
            config=config,
            init_method=config.init_method,
            bias=False,
            skip_bias_add=False,
            skip_weight_param_allocation=False,
            parallel_mode="duplicated",
        )
        self.q_weight = nn.Parameter(torch.ones(self.hc_mult, self.dim, dtype=torch.float32))
        self.k_weight = nn.Parameter(torch.ones(self.hc_mult, self.dim, dtype=torch.float32))
        mark_keep_in_fp32(self.q_weight)
        mark_keep_in_fp32(self.k_weight)

        self.sequence_parallel = config.sequence_parallel
        for p in self.parameters():
            p.sequence_parallel = False
        token_map, vocab_size = get_compressed_token_map(config.v41_hf_checkpoint)
        assert vocab_size == config.v41_engram_compressed_vocab_size, (
            vocab_size,
            config.v41_engram_compressed_vocab_size,
        )
        self.pad_id = token_map[config.v41_engram_pad_token_id]
        flat = [p for per_ngram in layout.primes[self.layer_hash_index] for p in per_ngram]
        offsets = np.cumsum([0, *flat[:-1]])
        multipliers = compute_hash_multipliers(layout.layer_ids, layout.max_ngram_size, vocab_size)
        self.register_buffer("token_map", torch.tensor(token_map, dtype=torch.int64), persistent=False)
        self.register_buffer("multipliers", multipliers[self.layer_hash_index].clone(), persistent=False)
        self.register_buffer(
            "primes", torch.tensor(layout.primes[self.layer_hash_index], dtype=torch.int64), persistent=False
        )
        self.register_buffer("offsets", torch.tensor(np.array(offsets), dtype=torch.int64), persistent=False)
        self._load_table()

    def _load_table(self):
        ckpt = self.config.v41_hf_checkpoint
        end = self.row_start + self.rows_avail
        w_key = f"layers.{self.layer_id}.engram.embed.weight"
        s_key = f"layers.{self.layer_id}.engram.embed.scale"
        if ENGRAM_SHM_ENABLE:
            shm_w = _attach_shm_rows(w_key, self.row_start, end, self.head_dim, ENGRAM_SHM_MANIFEST, self._shm_mmaps)
            shm_s = _attach_shm_rows(
                s_key, self.row_start, end, self.head_dim // 32, ENGRAM_SHM_MANIFEST, self._shm_mmaps
            )
            if shm_w is not None and shm_s is not None:
                self.table = shm_w
                self.table_scale = shm_s
                self._table_loaded = True
                if self.tp_group.rank() == 0:
                    print(
                        f"[ENGRAM-SHM] Attached layer={self.layer_id} rows=[{self.row_start}:{end}) "
                        f"from {ENGRAM_SHM_MANIFEST} (mode={ENGRAM_HOST_TABLE}, zero CPFS I/O)",
                        flush=True,
                    )
                return
        index = json.load(open(os.path.join(ckpt, "model.safetensors.index.json")))["weight_map"]
        self.table = _mmap_rows(
            os.path.join(ckpt, index[w_key]),
            w_key,
            self.row_start,
            end,
            self.head_dim,
        )
        self.table_scale = _mmap_rows(
            os.path.join(ckpt, index[s_key]),
            s_key,
            self.row_start,
            end,
            self.head_dim // 32,
        )
        self._table_loaded = True

    def hash_ids(self, input_ids: torch.Tensor, doc_pos_ids: torch.Tensor | None = None) -> torch.Tensor:
        batch, seqlen = input_ids.shape
        compressed = self.token_map[input_ids]
        if getattr(
            self.config, "v41_vision_enabled", False
        ):  # config-access-exempt: V4.1 configs built outside get_dsv41_spec omit the image extension
            compressed = compressed.masked_fill(input_ids == self.config.v41_image_token_id, -1)
        positions = torch.arange(seqlen, device=input_ids.device).expand(batch, seqlen)
        dpos = (
            doc_pos_ids.to(device=input_ids.device, dtype=positions.dtype).view(1, seqlen).expand(batch, seqlen)
            if doc_pos_ids is not None
            else positions
        )
        tokens, blocked = [], torch.zeros_like(positions, dtype=torch.bool)
        for shift in range(self.max_ngram_size):
            source = compressed.gather(1, (positions - shift).clamp_min(0))
            blocked = blocked | (dpos < shift) | (source == -1)
            tokens.append(torch.where(blocked, self.pad_id, source))
        tokens = torch.stack(tokens, dim=-1)
        products = tokens * self.multipliers
        rolling, hashes = products[..., 0], []
        for i in range(1, self.max_ngram_size):
            rolling = torch.bitwise_xor(rolling, products[..., i])
            hashes.append(rolling.unsqueeze(-1) % self.primes[i - 1])
        return torch.cat(hashes, dim=-1) + self.offsets

    def _staging(self, n: int):
        """Pinned buffers the host gather writes into, reused across forwards."""
        if self._stage is None or self._stage[0].shape[0] < n:
            self._stage = (
                torch.empty(n, self.head_dim, dtype=torch.uint8).pin_memory(),
                torch.empty(n, self.head_dim // 32, dtype=torch.uint8).pin_memory(),
                torch.cuda.Event(),
            )
        rows, scales, done = self._stage
        # the previous forward's copy out of these buffers must have landed before they are refilled
        done.synchronize()
        return rows[:n], scales[:n], done

    def _staging_ids(self, n: int, use_int32: bool) -> torch.Tensor:
        """Reusable pinned CPU buffer for index D2H in `lookup()`, eliminating pageable DtoH stalls."""
        want_dtype = torch.int32 if use_int32 else torch.int64
        buf = getattr(self, "_ids_stage_buf", None)
        if buf is None or buf.dtype != want_dtype or buf.numel() < n:
            buf = torch.empty(n, dtype=want_dtype, device="cpu", pin_memory=torch.cuda.is_available())
            self._ids_stage_buf = buf
        return buf[:n]

    def lookup(self, ids: torch.Tensor) -> torch.Tensor:
        if not self._table_loaded:
            self._load_table()
        local = ids - self.row_start
        owned = (local >= 0) & (local < self.rows_avail)
        local = local.masked_fill(~owned, 0)
        if os.environ.get("MILES_DSV41_ENGRAM_PINNED_LOOKUP", "0") == "1" and local.is_cuda:
            flat_local = local.reshape(-1)
            use_int32 = self.rows_avail < (1 << 31)
            local_cpu = self._staging_ids(flat_local.numel(), use_int32)
            local_cpu.copy_(flat_local.to(torch.int32) if use_int32 else flat_local, non_blocking=False)
        else:
            local_cpu = local.reshape(-1).to("cpu")
        row_buf, scale_buf, done = self._staging(local_cpu.numel())
        prev_threads = torch.get_num_threads()
        # ray gives an actor one intra-op thread, which leaves the GPU idle through this gather
        torch.set_num_threads(ENGRAM_GATHER_THREADS)
        try:
            torch.index_select(self.table, 0, local_cpu, out=row_buf)
            torch.index_select(self.table_scale, 0, local_cpu, out=scale_buf)
        finally:
            torch.set_num_threads(prev_threads)
        rows = row_buf.to(ids.device, non_blocking=True).view(*ids.shape, -1)
        scales = scale_buf.to(ids.device, non_blocking=True).view(*ids.shape, -1)
        done.record()
        rows = rows.view(torch.float8_e4m3fn).float().unflatten(-1, (-1, 32))
        scales = scales.view(torch.float8_e8m0fnu).float().unsqueeze(-1)
        values = (rows * scales).flatten(-2).to(torch.bfloat16)
        if self.shared_table:
            return values
        values = values.masked_fill(~owned.unsqueeze(-1), 0)
        if self.tp_size > 1:
            torch.distributed.all_reduce(values, group=self.tp_group)
        return values

    def clear_recompute_cache(self):
        self._recompute_cache.clear()
        if self._pp_fifo_cache is not None:
            self._pp_fifo_cache.clear()

    def _input_ids_fingerprint(
        self, input_ids: torch.Tensor, doc_pos_ids: torch.Tensor | None = None
    ) -> tuple:
        seqlen = input_ids.shape[1]
        pos = torch.arange(1, seqlen + 1, device=input_ids.device, dtype=torch.int64)
        ids64 = input_ids.to(torch.int64)
        total_sum_t = ids64.sum()
        weighted_sum_t = (ids64 * pos).sum()
        cp_rank = self.cp_group.rank() if self.cp_size > 1 and self.cp_group is not None else 0
        if doc_pos_ids is not None:
            dp_sum_t = doc_pos_ids.to(torch.int64).sum()
            total_sum, weighted_sum, dp_sum = torch.stack([total_sum_t, weighted_sum_t, dp_sum_t]).tolist()
            return (tuple(input_ids.shape), cp_rank, int(total_sum), int(weighted_sum), int(dp_sum))
        total_sum, weighted_sum = torch.stack([total_sum_t, weighted_sum_t]).tolist()
        return (tuple(input_ids.shape), cp_rank, int(total_sum), int(weighted_sum))

    def hash_ids_cp(self, input_ids: torch.Tensor, doc_pos_ids: torch.Tensor | None = None) -> torch.Tensor:
        """Compute local n-gram hash IDs [B, seqlen, n_hash_cols] with minimal CP halo exchange.

        Exchanges only `max_ngram_size - 1` (= 3) trailing tokens across CP ranks when
        `seqlen >= max_ngram_size - 1`, avoiding full-sequence all_gather and redundant hashing.
        """
        if self.cp_size <= 1 or self.cp_group is None:
            return self.hash_ids(input_ids, doc_pos_ids=doc_pos_ids)
        bsz, seqlen = input_ids.shape
        halo = self.max_ngram_size - 1
        cp_rank = self.cp_group.rank()
        if halo <= 0:
            return self.hash_ids(input_ids, doc_pos_ids=doc_pos_ids)
        if seqlen < halo:
            chunks = [torch.empty_like(input_ids) for _ in range(self.cp_size)]
            torch.distributed.all_gather(chunks, input_ids.contiguous(), group=self.cp_group)
            full_dpos = None
            if doc_pos_ids is not None:
                d_chunks = [torch.empty_like(doc_pos_ids) for _ in range(self.cp_size)]
                torch.distributed.all_gather(d_chunks, doc_pos_ids.contiguous(), group=self.cp_group)
                full_dpos = torch.cat(d_chunks, dim=0)
            start = cp_rank * seqlen
            return self.hash_ids(torch.cat(chunks, dim=1), doc_pos_ids=full_dpos)[:, start : start + seqlen]

        tail = input_ids[:, -halo:].contiguous()
        tails = [torch.empty_like(tail) for _ in range(self.cp_size)]
        torch.distributed.all_gather(tails, tail, group=self.cp_group)
        if cp_rank == 0:
            return self.hash_ids(input_ids, doc_pos_ids=doc_pos_ids)
        extended = torch.cat([tails[cp_rank - 1], input_ids], dim=1)
        ext_dpos = None
        if doc_pos_ids is not None:
            ext_dpos = torch.cat(
                [torch.zeros((halo,), dtype=doc_pos_ids.dtype, device=doc_pos_ids.device), doc_pos_ids], dim=0
            )
        return self.hash_ids(extended, doc_pos_ids=ext_dpos)[:, halo:]

    def forward(
        self,
        hidden_states: torch.Tensor,
        input_ids: torch.Tensor,
        doc_pos_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.sequence_parallel:
            hidden_states = gather_from_sequence_parallel_region(
                hidden_states, tensor_parallel_output_grad=False, group=self.tp_group
            )
        seqlen, bsz, _ = hidden_states.shape
        assert input_ids is not None and input_ids.shape[0] == bsz and input_ids.shape[1] == seqlen
        grad_enabled = torch.is_grad_enabled()
        use_cache = (
            os.environ.get("MILES_DSV41_ENGRAM_RECOMPUTE_CACHE", "1") == "1"
            and self.training
            and getattr(self.config, "recompute_granularity", None) == "full"
        )
        rows = None
        fp = None
        with torch.no_grad():
            if use_cache:
                fp = self._input_ids_fingerprint(input_ids, doc_pos_ids=doc_pos_ids)
                if grad_enabled:
                    if self._pp_fifo_cache is not None:
                        rows = self._pp_fifo_cache.try_pop(fp, hidden_states.device)
                    elif fp in self._recompute_cache:
                        rows = self._recompute_cache.pop(fp)
            if rows is None:
                ids = self.hash_ids_cp(input_ids, doc_pos_ids=doc_pos_ids).transpose(0, 1)
                rows = self.lookup(ids)
                if use_cache and not grad_enabled:
                    if self._pp_fifo_cache is not None:
                        self._pp_fifo_cache.put(fp, rows)
                    else:
                        self._recompute_cache[fp] = rows
                        while len(self._recompute_cache) > ENGRAM_RECOMPUTE_CACHE_SLOTS:
                            self._recompute_cache.popitem(last=False)
        use_b300_engram_mxfp8 = (
            os.environ.get("MILES_DSV41_B300_ENGRAM_MXFP8", "0") == "1"
            or os.environ.get("MILES_DSV41_B300_DENSE_MXFP8_EXTRA", "0") == "1"
        )
        if use_b300_engram_mxfp8 and rows.is_cuda:
            from miles.kernels.linear.dense_mxfp8_b300 import b300_dense_mxfp8_linear

            kv = b300_dense_mxfp8_linear(rows.flatten(-2), self.linear_wkv.weight)
        else:
            kv, _ = self.linear_wkv(rows.flatten(-2))
        x = hidden_states.view(seqlen, bsz, self.hc_mult, self.dim)
        out = engram_gate(x, kv, self.q_weight, self.k_weight, self.eps, self.clamp_value).view(
            seqlen, bsz, self.hc_mult * self.dim
        )
        if getattr(
            self.config, "v41_vision_enabled", False
        ):  # config-access-exempt: V4.1 configs built outside get_dsv41_spec omit the image extension
            # Images neither join n-grams nor receive an Engram residual.
            image_mask = (input_ids == self.config.v41_image_token_id).transpose(0, 1).unsqueeze(-1)
            out = torch.where(image_mask, hidden_states, out)
        if self.sequence_parallel:
            out = scatter_to_sequence_parallel_region(out, group=self.tp_group)
        return out
