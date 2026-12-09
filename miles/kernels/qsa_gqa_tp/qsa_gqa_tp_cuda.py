from miles.kernels._arch import find_kernel_so, is_sm103a
"""P9B: 2-Rank GQA Subgroup Fused QKVG Unpack/Pack for Megatron SelfAttention (MILES_QSA_GQA_FAST_TP=1).

When num_query_groups < tp_size (e.g. Qwen3.8 QSA: num_query_groups=2, TP=4):
  - Replaces Megatron's 4-rank AllGather(13312) + slice + SplitAlongDim + 2x slice + 3x SliceBackward0
    + aten::zeros + SplitWithSizesBackward0 + tp_pack_rs_last + 4-rank ReduceScatter(13312)
  - With a 2-rank TP subgroup AllGather(6656) + 1 single 128-bit CUDA unpack kernel (fwd)
    and 1 single 128-bit CUDA pack+zero kernel + 2-rank subgroup ReduceScatter(6656) (bwd).
  - 100.000% BIT-EXACT math, 2x less NCCL, 2x less peak HBM, 0 SliceBackward0, 32-node deadlock-free!
"""

import ctypes
import os
from pathlib import Path

import torch
import torch.distributed as dist

_LIB = None
_INSTALLED = False
_SUBGROUP_CACHE: dict[tuple[int, int], tuple[dist.ProcessGroup, int, int]] = {}
_SO_PATH = find_kernel_so(Path(__file__).resolve().parent / "lib_qsa_gqa_tp_cuda.so")


def is_enabled() -> bool:
    return is_sm103a() and (os.environ.get("MILES_QSA_GQA_FAST_TP", "1") == "1" and _SO_PATH.is_file())


def _get_lib():
    global _LIB
    if _LIB is None:
        lib = ctypes.CDLL(str(_SO_PATH))
        lib.launch_gqa_unpack_qkvg_bf16.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int64, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p,
        ]
        lib.launch_gqa_unpack_qkvg_bf16.restype = ctypes.c_int

        lib.launch_gqa_pack_dqkvg_bf16.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int64, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p,
        ]
        lib.launch_gqa_pack_dqkvg_bf16.restype = ctypes.c_int
        _LIB = lib
    return _LIB


def get_or_create_gqa_subgroup(tp_group: dist.ProcessGroup, num_query_groups: int, *, allow_create: bool = True):
    """Deadlock-free creation of sub_tp = tp_size // num_query_groups NCCL subgroups across ANY world topology."""
    my_tp_ranks = tuple(dist.get_process_group_ranks(tp_group))
    key = (my_tp_ranks, int(num_query_groups))
    cached = _SUBGROUP_CACHE.get(key)
    if cached is not None:
        return cached
    if not allow_create:
        return None
    tp_size = len(my_tp_ranks)
    assert tp_size % num_query_groups == 0
    sub_tp = tp_size // num_query_groups
    my_global = dist.get_rank()
    my_tp_idx = my_tp_ranks.index(my_global)
    sub_rank = my_tp_idx % sub_tp

    world_size = dist.get_world_size()
    gathered_groups = [None] * world_size
    dist.all_gather_object(gathered_groups, my_tp_ranks)
    unique_tp_groups = sorted(set(gathered_groups))

    my_subgroup = None
    for grp_ranks in unique_tp_groups:
        for g in range(num_query_groups):
            sub_ranks = list(grp_ranks[g * sub_tp : (g + 1) * sub_tp])
            pg = dist.new_group(ranks=sub_ranks, backend="nccl")
            if my_global in sub_ranks:
                my_subgroup = pg

    assert my_subgroup is not None
    _SUBGROUP_CACHE[key] = (my_subgroup, sub_tp, sub_rank)
    if my_global == 0:
        print(
            f"[QSA-GQA-TP] Created {len(unique_tp_groups) * num_query_groups} {sub_tp}-rank NCCL subgroups "
            f"(TP={tp_size}, G={num_query_groups})",
            flush=True,
        )
    return _SUBGROUP_CACHE[key]


class _FastGQASubgroupQKV(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        local_mixed_qkv: torch.Tensor,
        kv_subgroup: dist.ProcessGroup,
        sub_tp: int,
        sub_rank: int,
        num_q_heads_local: int,
        head_dim: int,
        has_gate: bool,
    ):
        sq, b, d_local = local_mixed_qkv.shape
        T = sq * b
        local_c = local_mixed_qkv.contiguous()
        gathered = torch.empty((sub_tp, sq, b, d_local), dtype=local_c.dtype, device=local_c.device)
        dist.all_gather_into_tensor(gathered, local_c, group=kv_subgroup)

        q = torch.empty((sq, b, num_q_heads_local, head_dim), dtype=local_c.dtype, device=local_c.device)
        g = torch.empty((sq, b, num_q_heads_local, head_dim), dtype=local_c.dtype, device=local_c.device) if has_gate else None
        k = torch.empty((sq, b, 1, head_dim), dtype=local_c.dtype, device=local_c.device)
        v = torch.empty((sq, b, 1, head_dim), dtype=local_c.dtype, device=local_c.device)

        q_my = num_q_heads_local * head_dim
        if T > 0:
            stream = torch.cuda.current_stream(local_c.device).cuda_stream
            rc = _get_lib().launch_gqa_unpack_qkvg_bf16(
                gathered.data_ptr(),
                q.data_ptr(),
                g.data_ptr() if has_gate else 0,
                k.data_ptr(),
                v.data_ptr(),
                int(T),
                int(sub_tp),
                int(sub_rank),
                int(d_local),
                int(q_my),
                int(head_dim),
                1 if has_gate else 0,
                ctypes.c_void_p(stream),
            )
            if rc != 0:
                raise RuntimeError(f"launch_gqa_unpack_qkvg_bf16 failed rc={rc}")

        ctx.kv_subgroup = kv_subgroup
        ctx.meta = (sq, b, d_local, sub_tp, sub_rank, q_my, head_dim, has_gate)
        if has_gate:
            return q, g, k, v
        return q, k, v

    @staticmethod
    def backward(ctx, *grads):
        sq, b, d_local, sub_tp, sub_rank, q_my, head_dim, has_gate = ctx.meta
        T = sq * b
        if has_gate:
            dq, dg, dk, dv = grads
        else:
            dq, dk, dv = grads
            dg = None

        dev = dq.device
        dt = dq.dtype
        dq_c = dq.contiguous()
        dg_c = dg.contiguous() if has_gate else None
        dk_c = dk.contiguous()
        dv_c = dv.contiguous()

        rs_buf = torch.empty((sub_tp, sq, b, d_local), dtype=dt, device=dev)
        if T > 0:
            stream = torch.cuda.current_stream(dev).cuda_stream
            rc = _get_lib().launch_gqa_pack_dqkvg_bf16(
                dq_c.data_ptr(),
                dg_c.data_ptr() if has_gate else 0,
                dk_c.data_ptr(),
                dv_c.data_ptr(),
                rs_buf.data_ptr(),
                int(T),
                int(sub_tp),
                int(sub_rank),
                int(d_local),
                int(q_my),
                int(head_dim),
                1 if has_gate else 0,
                ctypes.c_void_p(stream),
            )
            if rc != 0:
                raise RuntimeError(f"launch_gqa_pack_dqkvg_bf16 failed rc={rc}")

        d_local_out = torch.empty((sq, b, d_local), dtype=dt, device=dev)
        dist.reduce_scatter_tensor(d_local_out, rs_buf, group=ctx.kv_subgroup)
        return d_local_out, None, None, None, None, None, None


@torch.compiler.disable
def _apply_fast_gqa_qkv(
    mixed_qkv, kv_subgroup, sub_tp_c, sub_rank, num_q_heads_local, head_dim, output_gate
):
    return _FastGQASubgroupQKV.apply(
        mixed_qkv, kv_subgroup, sub_tp_c, sub_rank, num_q_heads_local, head_dim, output_gate
    )


def maybe_install(num_query_groups: int | None = None) -> bool:
    """Install fast 2-rank subgroup GQA QKVG pack/unpack on SelfAttention.get_query_key_value_tensors."""
    global _INSTALLED
    if _INSTALLED or not is_enabled():
        return _INSTALLED
    try:
        from megatron.core.transformer.attention import SelfAttention
        from megatron.core.typed_torch import apply_module
    except Exception as exc:
        print(f"[QSA-GQA-TP] Install failed: {exc!r}", flush=True)
        return False
    _get_lib()

    orig_fn = SelfAttention.get_query_key_value_tensors

    def _fast_get_qkv(
        self,
        hidden_states,
        key_value_states=None,
        output_gate=False,
        head_wise_gate=False,
        split_qkv=True,
    ):
        cfg = self.config
        tp_group = getattr(getattr(self, "pg_collection", None), "tp", None)
        if tp_group is None:
            from megatron.core import parallel_state
            tp_group = parallel_state.get_tensor_model_parallel_group()
        tp_size = tp_group.size()

        sub_tp = (tp_size // cfg.num_query_groups) if (cfg.num_query_groups and tp_size % cfg.num_query_groups == 0) else 0
        _w_qkv = getattr(self.linear_qkv, "weight", None)
        _d_local_est = int(_w_qkv.shape[0]) if _w_qkv is not None else 0
        _sub_entry = (
            get_or_create_gqa_subgroup(tp_group, cfg.num_query_groups, allow_create=False)
            if (sub_tp > 1 and dist.is_initialized())
            else None
        )
        if (
            _sub_entry is not None
            and split_qkv
            and not head_wise_gate
            and cfg.num_query_groups is not None
            and cfg.num_query_groups < tp_size
            and (tp_size % cfg.num_query_groups) == 0
            and getattr(self, "num_query_groups_per_partition", 1) == 1
            and (self.num_attention_heads_per_partition % sub_tp) == 0
            and hidden_states.is_cuda
            and hidden_states.dtype == torch.bfloat16
            and (self.hidden_size_per_attention_head % 8) == 0
            and _d_local_est > 0
            and (_d_local_est % 8) == 0
        ):
            mixed_qkv, _ = apply_module(self.linear_qkv)(hidden_states)
            d_local = mixed_qkv.shape[-1]
            num_q_heads_local = self.num_attention_heads_per_partition // sub_tp
            if (d_local % 8) == 0 and mixed_qkv.dtype == torch.bfloat16:
                kv_subgroup, sub_tp_c, sub_rank = _sub_entry
                if output_gate:
                    query, gate, key, value = _apply_fast_gqa_qkv(
                        mixed_qkv, kv_subgroup, sub_tp_c, sub_rank,
                        num_q_heads_local, self.hidden_size_per_attention_head, True,
                    )
                else:
                    query, key, value = _apply_fast_gqa_qkv(
                        mixed_qkv, kv_subgroup, sub_tp_c, sub_rank,
                        num_q_heads_local, self.hidden_size_per_attention_head, False,
                    )
                    gate = None
                if self.q_layernorm is not None:
                    query = apply_module(self.q_layernorm)(query)
                if self.k_layernorm is not None:
                    key = apply_module(self.k_layernorm)(key)
                if self.config.test_mode:
                    self.run_realtime_tests()
                if output_gate:
                    return query, key, value, gate
                return query, key, value

        return orig_fn(
            self,
            hidden_states,
            key_value_states=key_value_states,
            output_gate=output_gate,
            head_wise_gate=head_wise_gate,
            split_qkv=split_qkv,
        )

    SelfAttention.get_query_key_value_tensors = _fast_get_qkv
    if num_query_groups is not None and dist.is_initialized():
        try:
            from megatron.core import parallel_state
            tp_group = parallel_state.get_tensor_model_parallel_group()
            tp_size = tp_group.size()
            if num_query_groups < tp_size and (tp_size % num_query_groups) == 0:
                get_or_create_gqa_subgroup(tp_group, num_query_groups)
        except Exception as exc:
            print(f"[QSA-GQA-TP] Deferred subgroup init: {exc}", flush=True)
    _INSTALLED = True
    print(f"[QSA-GQA-TP] Installed sm_103a 2-rank subgroup GQA QKVG unpack/pack ({_SO_PATH}) (pid={os.getpid()})", flush=True)
    return True
