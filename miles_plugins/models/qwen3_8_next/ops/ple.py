"""Qwen3.8-Next PLE: n-gram hashing, token-id side channel, frozen table, layer.

Hashing is Megatron-free (unit-tested vs sglang). The side channel has no silent
default: PLE with nothing published raises. The 102GB table is host-resident,
TP-row-sharded, and deliberately NOT a checkpointed parameter.
"""

import json
import logging
import struct
import threading

import torch
from megatron.core.extensions.transformer_engine import TELinear
from megatron.core.transformer.module import MegatronModule
from megatron.core.transformer.transformer_config import TransformerConfig
from torch import Tensor

from miles.kernels.embedding.ple_gate_conv import ple_gate_conv
from miles.kernels.embedding.ple_gather import gather_ple_rows

logger = logging.getLogger(__name__)


def shift_right_ignore_eos(tokens: Tensor, n: int, eos_token_id: int) -> Tensor:
    """Shift right by ``n`` without letting context cross an EOS boundary."""
    if n == 0:
        return tokens
    batch_size, seq_len = tokens.shape
    idx = torch.arange(seq_len, device=tokens.device, dtype=torch.long)

    eos_pos = torch.where(tokens == eos_token_id, idx, torch.full_like(idx, -1))
    prev_eos_inclusive = torch.cummax(eos_pos, dim=1).values
    prev_eos = torch.cat([eos_pos.new_full((batch_size, 1), -1), prev_eos_inclusive[:, :-1]], dim=1)
    pos_in_segment = idx.unsqueeze(0) - (prev_eos + 1)

    src_idx = idx - n
    gathered = tokens.gather(dim=1, index=torch.clamp(src_idx, min=0).unsqueeze(0).expand(batch_size, -1))
    valid = (pos_in_segment >= n) & (src_idx.unsqueeze(0) >= 0)
    return torch.where(valid, gathered, tokens.new_full((), eos_token_id))


def ngram_hash_ids(
    contexts: Tensor,
    layer_multipliers: Tensor,
    head_vocab_sizes: Tensor,
    head_offsets: Tensor,
    ngram_size: int,
    heads_per_ngram: int,
    eos_token_id: int,
) -> Tensor:
    """Row ids into the flat PLE table, one per hash head."""
    shifted = [contexts]
    for shift in range(1, ngram_size):
        shifted.append(shift_right_ignore_eos(contexts, shift, eos_token_id))

    blocks = []
    for ngram in range(2, ngram_size + 1):
        start = (ngram - 2) * heads_per_ngram
        end = start + heads_per_ngram
        mix = shifted[0] * layer_multipliers[0]
        for pos in range(1, ngram):
            mix = torch.bitwise_xor(mix, shifted[pos] * layer_multipliers[pos])
        ids = torch.remainder(mix[:, -1:].unsqueeze(-1), head_vocab_sizes[start:end].view(1, 1, -1))
        blocks.append((ids + head_offsets[start:end].view(1, 1, -1))[:, 0])
    return torch.cat(blocks, dim=-1)


def build_ngram_contexts(tokens: Tensor, ngram_size: int, eos_token_id: int) -> Tensor:
    """``[T]`` token ids -> ``[T, ngram_size]`` sliding windows, one row per token."""
    assert tokens.dim() == 1, f"expected a 1-D token sequence, got {tuple(tokens.shape)}"
    pad = tokens.new_full((ngram_size - 1,), eos_token_id)
    return torch.cat([pad, tokens]).unfold(0, ngram_size, 1)


def build_ngram_contexts_packed(
    tokens: Tensor,
    cu_seqlens: Tensor | None,
    ngram_size: int,
    eos_token_id: int,
    cu_seqlens_host: tuple[int, ...] | None = None,
) -> Tensor:
    """``build_ngram_contexts`` for a packed (THD) batch.

    ``cu_seqlens_host``, the same boundaries as host ints, spares reading ``cu_seqlens`` back (a host sync).
    """
    if cu_seqlens is None:
        return build_ngram_contexts(tokens, ngram_size, eos_token_id)
    if cu_seqlens_host is not None and len(cu_seqlens_host) == cu_seqlens.numel():
        bounds = [int(b) for b in cu_seqlens_host]
    else:
        bounds = cu_seqlens.tolist()
    parts = [
        build_ngram_contexts(tokens[lo:hi], ngram_size, eos_token_id)
        for lo, hi in zip(bounds[:-1], bounds[1:], strict=True)
        if hi > lo
    ]
    return torch.cat(parts, dim=0)


def window_cu_seqlens(cu_seqlens: Tensor | None, total: int, start: int, length: int, device=None) -> Tensor:
    """Segment bounds of the token window ``[start, start + length)`` of a packed sequence of ``total`` tokens.

    Bounds are shifted to window coordinates and clipped to ``[0, length]``, so no packed row
    leaks into another and a row that began before the window starts at window index 0 (only the
    window's own leading tokens read past it, and their outputs are dropped). A window that starts
    before token 0 (``start < 0``, the first SP rank) gets a separate leading segment for its
    ``-start`` filler rows, which the real tokens never read. Clipped rows become zero-length
    segments, which the PLE conv skips. Stays on the device: no host sync.
    """
    if cu_seqlens is None:
        bounds = torch.tensor([0, total], dtype=torch.long, device=device)
    else:
        bounds = cu_seqlens.to(torch.long)
    inner = (bounds - start).clamp(0, length)
    head = inner.new_zeros(1)
    tail = inner.new_full((1,), length)
    return torch.cat([head, inner, tail]).to(torch.int32)


_state = threading.local()


def current_ple_batch():
    batch = getattr(
        _state, "batch", None
    )  # config-access-exempt: thread-local batch state exists only inside the forward context
    if batch is None:
        raise RuntimeError(
            "PLE ran with no n-gram ids published; publish_ple_batch(ngram_ids, "
            "cu_seqlens) must run before the forward (model_provider hooks do this). "
            "Skipping PLE silently would change the logits without failing."
        )
    return batch


def publish_ple_batch(ngram_ids: torch.Tensor, cu_seqlens: torch.Tensor | None = None) -> None:
    """Pre-hook/post-hook publication (no scope survives between paired hooks)."""
    _state.batch = (ngram_ids, cu_seqlens)


def clear_ple_batch() -> None:
    _state.batch = None


_WEIGHT_MAP_CACHE: dict[str, dict] = {}


def _weight_map(hf_checkpoint: str) -> dict:
    """The checkpoint's name->file map, parsed once per path per process."""
    if hf_checkpoint not in _WEIGHT_MAP_CACHE:
        with open(f"{hf_checkpoint}/model.safetensors.index.json") as f:
            _WEIGHT_MAP_CACHE[hf_checkpoint] = json.load(f)["weight_map"]
    return _WEIGHT_MAP_CACHE[hf_checkpoint]


def _safetensors_slice(path: str, name: str, header_cache: dict) -> tuple[int, int, list[int]]:
    """Byte range and shape of one tensor, from the safetensors header."""
    if path not in header_cache:
        with open(path, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            header_cache[path] = (json.loads(f.read(n)), 8 + n)
    header, base = header_cache[path]
    meta = header[name]
    start, end = meta["data_offsets"]
    return base + start, base + end, meta["shape"]


class Qwen38NextFrozenNGramEmbedding(MegatronModule):
    """Frozen host-resident n-gram table, row-sharded over TP."""

    def __init__(self, config: TransformerConfig, layer_number: int, tp_group=None):
        super().__init__(config)
        self.layer_number = layer_number
        self.hf_layer_index = layer_number - 1
        heads = (config.qwen3_8_next_ngram_size - 1) * config.qwen3_8_next_heads_per_ngram
        self.embedding_dim = config.qwen3_8_next_ple_embed_dim // heads
        self.num_shards = config.qwen3_8_next_split_ngram_parts
        self.ngram_size = config.qwen3_8_next_ngram_size
        self._heads_per_ngram = config.qwen3_8_next_heads_per_ngram
        self.eos_token_id = getattr(
            config, "qwen3_8_next_eos_token_id", 0
        )  # config-access-exempt: the Qwen3.8-Next bridge sets qwen3_8_next_eos_token_id only for that model family
        self.tp_group = tp_group

        tp_size = tp_group.size() if tp_group is not None else 1
        tp_rank = tp_group.rank() if tp_group is not None else 0
        if self.num_shards % tp_size:
            raise ValueError(
                f"split_ngram_parts={self.num_shards} must be divisible by the "
                f"tensor-parallel size {tp_size}: shards are assigned whole so that "
                "changing TP only changes which of the fixed HF shards a rank reads."
            )
        self.shards_per_rank = self.num_shards // tp_size
        self.shard_ids = list(range(tp_rank * self.shards_per_rank, (tp_rank + 1) * self.shards_per_rank))

        self.rows_per_shard = getattr(
            config, "qwen3_8_next_ngram_rows_per_shard", None
        )  # config-access-exempt: the Qwen3.8-Next bridge sets qwen3_8_next_ngram_rows_per_shard only for that model family
        if self.rows_per_shard is None:
            hf = getattr(
                config, "qwen3_8_next_hf_checkpoint", None
            )  # config-access-exempt: the Qwen3.8-Next bridge sets qwen3_8_next_hf_checkpoint only for that model family
            if hf is None:
                raise ValueError(
                    "PLE shard height unknown: neither qwen3_8_next_ngram_rows_per_shard "
                    "nor qwen3_8_next_hf_checkpoint is set on the config; deriving it "
                    "from ngram_vocab_size_base drifts 12 rows/shard."
                )
            name = f"model.language_model.layers.{layer_number - 1}.ple.ple_embedding.ngram_embedding.shard_0.weight"
            index = _weight_map(hf)
            _, _, shape = _safetensors_slice(f"{hf}/{index[name]}", name, {})
            self.rows_per_shard = int(shape[0])
        self.row_start = self.shard_ids[0] * self.rows_per_shard
        self.row_end = (self.shard_ids[-1] + 1) * self.rows_per_shard

        self.table = torch.empty(
            (self.row_end - self.row_start, self.embedding_dim),
            dtype=torch.bfloat16,
            device="cpu",
            pin_memory=True,
        )
        self._loaded = False
        self._hf_checkpoint = getattr(
            config, "qwen3_8_next_hf_checkpoint", None
        )  # config-access-exempt: the Qwen3.8-Next bridge sets qwen3_8_next_hf_checkpoint only for that model family

        self.register_buffer("layer_multipliers", torch.zeros(self.ngram_size, dtype=torch.long), persistent=False)
        self.register_buffer("ngram_heads_vocab_sizes", torch.zeros(heads, dtype=torch.long), persistent=False)
        self.register_buffer("ngram_heads_offsets", torch.zeros(heads, dtype=torch.long), persistent=False)

        if self._hf_checkpoint is not None:
            self.load_metadata_from_hf(self._hf_checkpoint)

    def load_metadata_from_hf(self, hf_checkpoint: str) -> None:
        """Load the three integer tensors that parameterise the hash."""
        index = _weight_map(hf_checkpoint)
        prefix = f"model.language_model.layers.{self.hf_layer_index}.ple.ple_embedding"
        cache: dict = {}
        for buf_name in ("layer_multipliers", "ngram_heads_vocab_sizes", "ngram_heads_offsets"):
            name = f"{prefix}.{buf_name}"
            path = f"{hf_checkpoint}/{index[name]}"
            start, end, shape = _safetensors_slice(path, name, cache)
            expected_bytes = end - start
            with open(path, "rb") as f:
                f.seek(start)
                raw = f.read(expected_bytes)
            if len(raw) != expected_bytes:
                raise RuntimeError(
                    f"Short read loading PLE metadata {name} from {path}: "
                    f"read {len(raw)} of {expected_bytes} bytes"
                )
            vals = torch.frombuffer(bytearray(raw), dtype=torch.int64).clone()
            getattr(self, buf_name).copy_(
                vals.reshape(shape)
            )  # config-access-exempt: attribute selected at runtime from buf_name

    def load_from_hf(self, hf_checkpoint: str) -> None:
        """Fill the table from the HF safetensors, failing closed on any size mismatch or short read."""
        self._loaded = False
        index = _weight_map(hf_checkpoint)
        prefix = f"model.language_model.layers.{self.hf_layer_index}.ple.ple_embedding"
        cache: dict = {}
        for i, shard_id in enumerate(self.shard_ids):
            name = f"{prefix}.ngram_embedding.shard_{shard_id}.weight"
            path = f"{hf_checkpoint}/{index[name]}"
            start, end, shape = _safetensors_slice(path, name, cache)
            rows = i * self.rows_per_shard
            dst = self.table[rows : rows + shape[0]]
            assert tuple(dst.shape) == tuple(shape), f"{name}: {tuple(dst.shape)} vs {shape}"
            expected_bytes = dst.numel() * dst.element_size()
            if end - start != expected_bytes:
                raise RuntimeError(
                    f"Byte size mismatch loading PLE shard {name} from {path}: "
                    f"safetensors slice is {end - start} bytes, tensor expects {expected_bytes} bytes"
                )
            with open(path, "rb") as f:
                f.seek(start)
                mv = memoryview(dst.view(torch.uint8).reshape(-1).numpy())  # type: ignore[arg-type]
                read_total = 0
                while read_total < expected_bytes:
                    n = f.readinto(mv[read_total:])
                    if not n:
                        raise RuntimeError(
                            f"Short read loading PLE shard {name} from {path}: "
                            f"read {read_total} of {expected_bytes} bytes (unexpected EOF)"
                        )
                    read_total += n

        self._loaded = True

    def compute_ngram_ids(self, contexts: Tensor) -> Tensor:
        """``[T, ngram_size]`` sliding windows -> ``[T, n_heads]`` row ids."""
        return ngram_hash_ids(
            contexts,
            self.layer_multipliers,
            self.ngram_heads_vocab_sizes,
            self.ngram_heads_offsets,
            self.ngram_size,
            self._heads_per_ngram,
            self.eos_token_id,
        )

    def forward(self, ids: Tensor) -> Tensor:
        """``[T, n_heads]`` int64 -> ``[T, n_heads * embedding_dim]`` bf16."""
        if not self._loaded:
            if self._hf_checkpoint is None:
                raise RuntimeError(
                    "PLE table never loaded and config.qwen3_8_next_hf_checkpoint "
                    "is unset; a zero table changes logits without failing."
                )
            self.load_from_hf(self._hf_checkpoint)
        assert self.table.device.type == "cpu", (
            f"PLE table must stay on the host, found {self.table.device}. Something "
            "moved it -- most likely by registering it as a buffer again."
        )
        assert self.table.is_pinned(), "PLE table lost its pinning"
        rows = gather_ple_rows(self.table, ids, self.row_start, self.row_end)
        out = rows.flatten(start_dim=-2)
        if self.tp_group is not None and self.tp_group.size() > 1:
            torch.distributed.all_reduce(out, group=self.tp_group)
        return out


class Qwen38NextPLE(MegatronModule):
    """PLE increment for the hyper-connection state."""

    def __init__(self, config: TransformerConfig, layer_number: int, tp_group=None):
        super().__init__(config)
        self.layer_number = layer_number
        self.n = config.num_residual_streams
        self.hidden_size = config.hidden_size
        self.norm_eps = config.layernorm_epsilon
        self.embed_dim = config.qwen3_8_next_ple_embed_dim
        wide = self.n * self.hidden_size

        self.ple_embedding = Qwen38NextFrozenNGramEmbedding(config, layer_number=layer_number, tp_group=tp_group)

        self.key_proj = TELinear(
            self.embed_dim,
            wide,
            config=config,
            init_method=config.init_method,
            bias=False,
            skip_bias_add=False,
            skip_weight_param_allocation=False,
            parallel_mode="duplicated",
        )
        self.value_proj = TELinear(
            self.embed_dim,
            self.hidden_size,
            config=config,
            init_method=config.init_method,
            bias=False,
            skip_bias_add=False,
            skip_weight_param_allocation=False,
            parallel_mode="duplicated",
        )

        dtype = config.params_dtype
        self.norm_key = torch.nn.Parameter(torch.zeros(wide, dtype=dtype))
        self.norm_query = torch.nn.Parameter(torch.zeros(wide, dtype=dtype))
        self.norm_conv = torch.nn.Parameter(torch.zeros(wide, dtype=dtype))

        kernel = config.qwen3_8_next_ple_conv_kernel_size
        # sglang dilates the short conv by the n-gram size; the checkpoint has no separate field
        self.conv_dilation = config.qwen3_8_next_ngram_size
        self.conv1d_weight = torch.nn.Parameter(torch.zeros(wide, 1, kernel, dtype=dtype))

        for p in (self.norm_key, self.norm_query, self.norm_conv, self.conv1d_weight):
            p.sequence_parallel = config.sequence_parallel
        # --qwen38-ple-deterministic-conv-grad: conv weight grad without fp32 atomics (bitwise reproducible)
        self.deterministic_conv_grad = bool(
            getattr(config, "qwen3_8_next_ple_deterministic_conv_grad", True)
        )  # config-access-exempt: hand-built test configs may omit the knob

    @property
    def conv_lookback(self) -> int:
        """Tokens the causal conv reads back: ``(kernel - 1) * dilation``."""
        return (self.conv1d_weight.shape[-1] - 1) * self.conv_dilation

    def embed(self, ngram_ids: Tensor) -> Tensor:
        """``[T, n_heads]`` row ids -> ``[T, embed_dim]``, all-reduced over TP (the table is row-sharded)."""
        return self.ple_embedding(ngram_ids)

    def increment(self, hc_state: Tensor, embeddings: Tensor, cu_seqlens: Tensor | None = None) -> Tensor:
        """``hc_state`` ``[T, n*C]`` and its tokens' ``embeddings`` ``[T, embed_dim]`` -> increment ``[T, n*C]``."""
        key, _ = self.key_proj(embeddings)
        value, _ = self.value_proj(embeddings)

        if hc_state.shape[-1] != self.n * self.hidden_size:
            raise RuntimeError(
                "PLE hidden size does not match the hyper-connection layout: expected "
                f"{self.n * self.hidden_size}, got {hc_state.shape[-1]}"
            )

        return ple_gate_conv(
            hc_state,
            key,
            value,
            self.norm_key,
            self.norm_query,
            self.norm_conv,
            self.conv1d_weight,
            self.n,
            self.norm_eps,
            self.conv_dilation,
            cu_seqlens,
            deterministic_conv_grad=self.deterministic_conv_grad,
        )

    def forward(self, hc_state: Tensor, ngram_ids: Tensor, cu_seqlens: Tensor | None = None) -> Tensor:
        """``hc_state`` ``[T, n*C]``, ``ngram_ids`` ``[T, n_heads]`` -> increment ``[T, n*C]``."""
        if hc_state.dim() != 2 or ngram_ids.dim() != 2:
            raise RuntimeError(
                "PLE takes a flat token axis: expected hc_state [T, n*C] and ngram_ids "
                f"[T, heads], got {tuple(hc_state.shape)} and {tuple(ngram_ids.shape)}"
            )
        if hc_state.shape[0] != ngram_ids.shape[0]:
            raise RuntimeError(f"PLE token counts differ: state {hc_state.shape[0]} vs ids {ngram_ids.shape[0]}")

        return self.increment(hc_state, self.embed(ngram_ids), cu_seqlens)
