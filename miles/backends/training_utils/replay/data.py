from concurrent.futures import ThreadPoolExecutor
import os
from typing import Protocol

import torch

from miles.backends.training_utils.data.context_parallel import slice_with_cp
from miles.backends.training_utils.data.dsv41_doc_packing import (
    align_up,
    get_doc_packing_align,
    is_doc_packing_enabled,
)
from miles.backends.training_utils.data.selective_cp import (
    compute_dynamic_bshd_seqlen,
    is_dynamic_bshd_seqlen_enabled,
)
from miles.backends.training_utils.parallel import get_parallel_state


class RegisterReplayListFunc(Protocol):
    def __call__(self, replay_list: list, replay_data: torch.Tensor, **kwargs) -> None: ...


def register_replay_list_sequential(replay_list, replay_data, **_kwargs):
    """Map replay streams to registered modules.

    Each replay records `replay_data[:, replay.stream_idx]` if `stream_idx` is
    set (used for sparse layer layouts under PP/VPP, where the global replay
    tensor contains more streams than this rank registered). Otherwise falls
    back to 1:1 enumeration order.
    """
    for replay_idx, replay in enumerate(replay_list):
        stream_idx = replay.stream_idx if replay.stream_idx is not None else replay_idx
        if not 0 <= stream_idx < replay_data.shape[1]:
            raise AssertionError(
                f"replay stream_idx {stream_idx} out of range " f"(replay_data has {replay_data.shape[1]} streams)"
            )
        replay.record(replay_data[:, stream_idx])


def fill_replay_data(
    *,
    args,
    models,
    data_iterator,
    num_microbatches,
    rollout_data,
    data_key: str,
    replay_list: list,
    register_replay_list_func: RegisterReplayListFunc,
    if_sp_region=True,
    indices_are_token_positions=False,
    sequence_first=False,
    kept_in_train_dump=False,
):
    """Load rollout replay tensors into module replay queues.

    `rollout_data[data_key]` contains one tensor per sample with shape
    `[num_tokens - 1, num_streams, topk]`. This function replays the training
    data iterator to process those tensors in the same microbatch order as
    log-prob and train forwards, pads/slices them to match the local CP/SP
    token layout, and then delegates stream-to-module mapping to
    `register_replay_list_func`.

    For `bshd`, `sequence_first` selects Megatron MoE's `[S, B]` token order;
    indexer replay consumes the default `[B, S]` order.
    """
    if data_key not in rollout_data:
        raise ValueError(f"{data_key} is required in rollout_data for replay.")

    for iterator in data_iterator:
        iterator.reset()

    parallel_state = get_parallel_state()
    tp_rank = parallel_state.tp.rank
    tp_size = parallel_state.tp.size
    qkv_format = args.qkv_format
    pad_multiplier = getattr(args, "data_pad_size_multiplier", 128)
    iter_rollout_data = getattr(data_iterator[0], "rollout_data", None) or {}
    selective_mbs = iter_rollout_data.get("selective_cp_microbatches")
    max_compress_ratio = int(iter_rollout_data.get("max_compress_ratio", 2) or 0)
    has_total_lengths = "total_lengths" in rollout_data

    # Capture tensor shape/dtype/device for synthesizing zero-contribution dummy replay entries
    # when Selective CP inserts a padding microbatch (`sel_mb.is_padding`).
    sample_replay_proto = rollout_data[data_key][0] if rollout_data[data_key] else None

    def pad_func(data, pad):
        if pad <= 0:
            return data
        _, num_layers, topk = data.shape
        pad_tensor = torch.full(
            (pad, num_layers, topk),
            fill_value=-1,
            device=data.device,
            dtype=data.dtype,
        )
        return torch.cat([data, pad_tensor], dim=0)

    fetch_keys = [data_key, "tokens", "max_seq_lens"]
    if has_total_lengths:
        fetch_keys.append("total_lengths")

    total_mbs = sum(num_microbatches)
    fast_fill_enabled = (
        os.environ.get("MILES_DSV41_FAST_REPLAY_FILL", "1") == "1"
        and qkv_format == "bshd"
        and bool(args.allgather_cp)
        and parallel_state.cp.size > 1
        and register_replay_list_func is register_replay_list_sequential
        and len(replay_list) > 0
        and sample_replay_proto is not None
        and sample_replay_proto.device.type == "cpu"
        and total_mbs > 0
    )

    if fast_fill_enabled:
        # Pass 1: Lightweight metadata plan (pure integer math, ~1 ms for 600+ microbatches).
        # If any microbatch has B > 1 without doc packing, fall back transparently to legacy path.
        cp_size = parallel_state.cp.size
        cp_rank = parallel_state.cp.rank
        sp_enabled = args.train_backend == "megatron" and args.backend.sequence_parallel and if_sp_region
        doc_packing_on = is_doc_packing_enabled()
        dyn_bshd_on = is_dynamic_bshd_seqlen_enabled()
        doc_align = get_doc_packing_align(max(2, max_compress_ratio))
        idx_div = (
            max(1, max_compress_ratio)
            if getattr(args, "model_name", None) == "deepseekv41"
            else 1
        )
        _, num_layers_proto, topk_proto = sample_replay_proto.shape
        proto_dtype = sample_replay_proto.dtype
        stream_indices = [
            replay.stream_idx if replay.stream_idx is not None else replay_idx
            for replay_idx, replay in enumerate(replay_list)
        ]
        for s_idx in stream_indices:
            if not 0 <= s_idx < num_layers_proto:
                raise AssertionError(
                    f"replay stream_idx {s_idx} out of range (replay_data has {num_layers_proto} streams)"
                )
        is_contiguous_streams = (
            len(stream_indices) > 0
            and stream_indices == list(range(stream_indices[0], stream_indices[0] + len(stream_indices)))
        )

        # Plan entries: (mb_out_offset, out_len, win_start, win_end, segments)
        # where each segment is (doc_start, valid_len, src_tensor, pos_shift).
        mb_plans: list[tuple[int, int, int, int, list[tuple[int, int, torch.Tensor, int]]]] = []
        total_out_tokens = 0
        fallback_needed = False

        for _ in range(total_mbs):
            sel_mb = selective_mbs[data_iterator[0].offset] if selective_mbs is not None else None
            if sel_mb is not None and sel_mb.is_padding:
                data_iterator[0].offset += 1
                dummy_global_len = compute_dynamic_bshd_seqlen(
                    128 * cp_size,
                    cp_size=cp_size,
                    tp_size=tp_size,
                    pad_multiplier=pad_multiplier,
                    max_compress_ratio=max_compress_ratio,
                    allgather_cp=args.allgather_cp,
                )
                local_len = dummy_global_len // cp_size
                if sp_enabled:
                    assert local_len % tp_size == 0
                    out_len = local_len // tp_size
                else:
                    out_len = local_len
                mb_plans.append((total_out_tokens, out_len, 0, 0, []))
                total_out_tokens += out_len
                continue

            batch = data_iterator[0].get_next(fetch_keys)
            replay_batch = batch[data_key]
            tokens = batch["tokens"]
            assert len(replay_batch) == len(tokens)
            for a, b in zip(replay_batch, tokens, strict=False):
                assert a.shape[0] == b.shape[0] - 1, f"{a.shape}, {b.shape}"

            if len(tokens) > 1 and not doc_packing_on:
                fallback_needed = True
                break

            doc_packed = len(tokens) > 1 and doc_packing_on
            segments: list[tuple[int, int, torch.Tensor, int]] = []
            if doc_packed:
                total_lengths = batch["total_lengths"] if has_total_lengths else [int(t.size(0)) for t in tokens]
                cu_offset = 0
                for r, tl in zip(replay_batch, total_lengths, strict=True):
                    rl = int(tl)
                    al = align_up(rl, doc_align)
                    valid_len = min(rl, int(r.shape[0]))
                    pos_shift = (cu_offset // idx_div) if (indices_are_token_positions and cu_offset > 0) else 0
                    if valid_len > 0:
                        segments.append((cu_offset, valid_len, r, pos_shift))
                    cu_offset += al
                raw_max = cu_offset
            else:
                r0 = replay_batch[0]
                if r0.shape[0] > 0:
                    segments.append((0, int(r0.shape[0]), r0, 0))
                raw_max = int(r0.shape[0]) + 1

            if dyn_bshd_on or sel_mb is not None or doc_packed:
                max_seqlen = compute_dynamic_bshd_seqlen(
                    raw_max,
                    cp_size=cp_size,
                    tp_size=tp_size,
                    pad_multiplier=pad_multiplier,
                    max_compress_ratio=max_compress_ratio,
                    allgather_cp=args.allgather_cp,
                )
            else:
                max_seqlen = int(batch["max_seq_lens"][0])

            assert max_seqlen % cp_size == 0, f"max_seqlen {max_seqlen} must be divisible by cp_size {cp_size}"
            local_len = max_seqlen // cp_size
            cp_start = cp_rank * local_len
            if sp_enabled:
                assert local_len % tp_size == 0
                out_len = local_len // tp_size
                win_start = cp_start + tp_rank * out_len
            else:
                out_len = local_len
                win_start = cp_start
            win_end = win_start + out_len
            mb_plans.append((total_out_tokens, out_len, win_start, win_end, segments))
            total_out_tokens += out_len

        if not fallback_needed:
            # Pass 2: Allocate ONE contiguous pinned slab per local replay stream (e.g., 20 cudaHostAlloc
            # instead of 612 * 20 = 12,240), and fill only the exact [win_start, win_end) x local_streams
            # intersection (16x less CPU memcpy under PP=2, CP=8!).
            use_pin = torch.cuda.is_available()
            slabs: list[torch.Tensor] = []
            for _ in stream_indices:
                slab = torch.empty((total_out_tokens, topk_proto), dtype=proto_dtype, device="cpu", pin_memory=use_pin)
                slab.fill_(-1)
                slabs.append(slab)

            s0 = stream_indices[0]
            s1 = s0 + len(stream_indices)
            n_streams = len(stream_indices)

            def _fill_one_mb(plan_entry):
                mb_off, _out_len, win_start, win_end, segments = plan_entry
                if not segments:
                    return
                for doc_s, valid_len, r, pos_shift in segments:
                    ov_s = win_start if win_start > doc_s else doc_s
                    doc_e = doc_s + valid_len
                    ov_e = win_end if win_end < doc_e else doc_e
                    if ov_e <= ov_s:
                        continue
                    src_s = ov_s - doc_s
                    src_e = ov_e - doc_s
                    dst_s = mb_off + (ov_s - win_start)
                    dst_e = mb_off + (ov_e - win_start)
                    if is_contiguous_streams:
                        sub = r[src_s:src_e, s0:s1]
                        if pos_shift > 0:
                            sub = torch.where(sub != -1, sub + pos_shift, sub)
                        # Single cache-friendly transpose [ov_len, n_streams, topk] -> [n_streams, ov_len, topk]
                        sub_t = sub.transpose(0, 1).contiguous()
                        for li in range(n_streams):
                            slabs[li][dst_s:dst_e].copy_(sub_t[li])
                    else:
                        sub_rows = r[src_s:src_e]
                        for li, s_idx in enumerate(stream_indices):
                            part = sub_rows[:, s_idx]
                            if pos_shift > 0:
                                part = torch.where(part != -1, part + pos_shift, part)
                            slabs[li][dst_s:dst_e].copy_(part)

            default_threads = min(8, max(1, (os.cpu_count() or 8) // 8))
            n_threads = int(os.environ.get("MILES_DSV41_REPLAY_FILL_THREADS", str(default_threads)))
            if n_threads > 1 and len(mb_plans) > 1:
                with ThreadPoolExecutor(max_workers=min(n_threads, len(mb_plans))) as pool:
                    list(pool.map(_fill_one_mb, mb_plans))
            else:
                for plan_entry in mb_plans:
                    _fill_one_mb(plan_entry)

            # Pass 3: Append contiguous pinned views directly into each layer's Replay queue.
            for mb_off, out_len, _ws, _we, _segs in mb_plans:
                for li, replay in enumerate(replay_list):
                    replay.record(slabs[li][mb_off : mb_off + out_len])

            if not (kept_in_train_dump and args.save_debug_train_data is not None):
                del rollout_data[data_key]
            for iterator in data_iterator:
                iterator.reset()
            return

        # Fallback: reset iterators before running legacy path.
        for iterator in data_iterator:
            iterator.reset()

    for _ in range(total_mbs):
        sel_mb = selective_mbs[data_iterator[0].offset] if selective_mbs is not None else None
        cp_size = parallel_state.cp.size
        cp_rank = parallel_state.cp.rank

        if sel_mb is not None and sel_mb.is_padding:
            # Mirror `get_batch` Selective CP padding microbatch so replay queues stay aligned.
            data_iterator[0].offset += 1
            assert sample_replay_proto is not None, f"Cannot build padding replay for empty {data_key}"
            _, num_layers, topk = sample_replay_proto.shape
            dummy_global_len = compute_dynamic_bshd_seqlen(
                128 * cp_size,
                cp_size=cp_size,
                tp_size=tp_size,
                pad_multiplier=pad_multiplier,
                max_compress_ratio=max_compress_ratio,
                allgather_cp=args.allgather_cp,
            )
            local_len = dummy_global_len // cp_size
            replay_data = torch.full(
                (local_len, num_layers, topk),
                fill_value=-1,
                device=sample_replay_proto.device,
                dtype=sample_replay_proto.dtype,
            )
            if args.train_backend == "megatron" and args.backend.sequence_parallel and if_sp_region:
                seqlen = replay_data.size(0)
                assert seqlen % tp_size == 0
                start, end = seqlen // tp_size * tp_rank, seqlen // tp_size * (tp_rank + 1)
                replay_data = replay_data[start:end]
            register_replay_list_func(replay_list, replay_data, models=models)
            continue

        batch = data_iterator[0].get_next(fetch_keys)
        replay_data = batch[data_key]
        tokens = batch["tokens"]
        assert len(replay_data) == len(tokens)
        for a, b in zip(replay_data, tokens, strict=False):
            assert a.shape[0] == b.shape[0] - 1, f"{a.shape}, {b.shape}"

        # Pad replay data to align with the token batch's final token. The padded token is masked from loss.
        # TODO: fuse this padding with the following slice_with_cp to reduce memory copy.
        replay_data = [pad_func(r, 1) for r in replay_data]
        # TODO: maybe extract a common process function for here and get_batch?

        if qkv_format == "bshd":
            doc_packed = False
            if len(tokens) > 1 and is_doc_packing_enabled():
                # Mirror `get_batch`'s leakage-free BSHD multi-document packing into ONE B=1 sequence.
                doc_align = get_doc_packing_align(max(2, max_compress_ratio))
                total_lengths = batch["total_lengths"] if has_total_lengths else [int(t.size(0)) for t in tokens]
                idx_div = (
                    max(1, max_compress_ratio)
                    if getattr(args, "model_name", None) == "deepseekv41"
                    else 1
                )
                aligned_replays: list[torch.Tensor] = []
                cu_offset = 0
                for r, tl in zip(replay_data, total_lengths, strict=True):
                    rl = int(tl)
                    al = align_up(rl, doc_align)
                    r_slice = r[:rl]
                    if indices_are_token_positions and cu_offset > 0:
                        pos_shift = cu_offset // idx_div
                        r_slice = torch.where(r_slice != -1, r_slice + pos_shift, r_slice)
                    if al > rl:
                        r_slice = pad_func(r_slice, al - rl)
                    aligned_replays.append(r_slice)
                    cu_offset += al
                replay_data = [torch.cat(aligned_replays, dim=0)]
                doc_packed = True

            if is_dynamic_bshd_seqlen_enabled() or sel_mb is not None or doc_packed:
                raw_max = max(r.size(0) for r in replay_data)
                max_seqlen = compute_dynamic_bshd_seqlen(
                    raw_max,
                    cp_size=cp_size,
                    tp_size=tp_size,
                    pad_multiplier=pad_multiplier,
                    max_compress_ratio=max_compress_ratio,
                    allgather_cp=args.allgather_cp,
                )
            else:
                max_seqlen = batch["max_seq_lens"][0]

            if args.allgather_cp and cp_size > 1:
                assert max_seqlen % cp_size == 0, f"max_seqlen {max_seqlen} must be divisible by cp_size {cp_size}"
                local_len = max_seqlen // cp_size
                start = cp_rank * local_len
                replay_data = [pad_func(r, max_seqlen - r.size(0))[start : start + local_len] for r in replay_data]
            else:
                replay_data = [slice_with_cp(r, pad_func, qkv_format, max_seqlen) for r in replay_data]
            replay_data = torch.stack(replay_data, dim=0)
            batch_size, seqlen, num_layers, topk = replay_data.shape
            if sequence_first:
                replay_data = replay_data.transpose(0, 1)
            replay_data = replay_data.reshape(batch_size * seqlen, num_layers, topk)
        else:
            pad_size = parallel_state.tp.size * args.data_pad_size_multiplier
            if args.allgather_cp and cp_size > 1:
                replay_data = torch.cat(replay_data, dim=0)
                global_pad_size = cp_size * pad_size
                pad = (global_pad_size - replay_data.size(0) % global_pad_size) % global_pad_size
                if pad != 0:
                    replay_data = pad_func(replay_data, pad)
                replay_data = replay_data.chunk(cp_size, dim=0)[cp_rank]
            else:
                replay_data = [slice_with_cp(r, pad_func, qkv_format) for r in replay_data]
                if indices_are_token_positions:
                    # map indices to thd format
                    offset = 0
                    for i, r in enumerate(replay_data):
                        replay_data[i] = torch.where(r != -1, r + offset, r)
                        offset += r.shape[0]
                replay_data = torch.cat(replay_data, dim=0)
                pad = (pad_size - replay_data.size(0) % pad_size) % pad_size
                if pad != 0:
                    replay_data = pad_func(replay_data, pad)

        # sequence_parallel is Megatron-only; FSDP has tp_size == 1 so the slice is a no-op there.
        if args.train_backend == "megatron" and args.backend.sequence_parallel and if_sp_region:
            seqlen = replay_data.size(0)
            assert seqlen % tp_size == 0
            start, end = seqlen // tp_size * tp_rank, seqlen // tp_size * (tp_rank + 1)
            replay_data = replay_data[start:end]

        register_replay_list_func(replay_list, replay_data, models=models)

    # A train-data dump, written after training, keeps the column so it holds what replay consumed.
    if not (kept_in_train_dump and args.save_debug_train_data is not None):
        del rollout_data[data_key]

    for iterator in data_iterator:
        iterator.reset()
