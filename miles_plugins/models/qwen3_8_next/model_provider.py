"""Custom provider: miles' default model + forward hooks publishing the PLE
n-gram side channel (input token ids never reach a transformer layer).
"""

import logging
from typing import TYPE_CHECKING

from megatron.core.models.gpt import GPTModel

from miles_plugins.models.qwen3_8_next.ops.cp import cp_enabled, gather_sequence_no_grad
from miles_plugins.models.qwen3_8_next.ops.ple import (
    Qwen38NextFrozenNGramEmbedding,
    build_ngram_contexts_packed,
    clear_ple_batch,
    publish_ple_batch,
)

if TYPE_CHECKING:
    from miles.utils.args.runtime import TrainerConfig

logger = logging.getLogger(__name__)


def _find_ple_embedding(model):
    for _, module in model.named_modules():
        if isinstance(module, Qwen38NextFrozenNGramEmbedding):
            return module
    return None


def _install_ple_context_hooks(model: GPTModel) -> None:
    ple_embedding = _find_ple_embedding(model)
    if ple_embedding is None:
        return

    def pre_hook(_module, args, kwargs):
        input_ids = kwargs.get("input_ids")
        if input_ids is None and args:
            input_ids = args[0]
        if input_ids is None:
            return
        packed = kwargs.get("packed_seq_params")
        cu_seqlens = (
            getattr(packed, "cu_seqlens_q", None) if packed is not None else None
        )  # config-access-exempt: packed-sequence implementations may omit cumulative lengths
        cu_seqlens_host = (
            getattr(packed, "cu_seqlens_host", None) if packed is not None else None
        )  # config-access-exempt: only miles' PackedSeqParamsWithHostCuSeqlens carries the host copy
        flat = input_ids.reshape(-1)
        if cp_enabled(ple_embedding.config):
            # cu_seqlens is global under allgather-CP, so the contexts have to be too. An n-gram
            # also reads ngram_size-1 tokens back, which at a piece boundary live on the previous
            # rank; building on the whole sequence covers that boundary instead of padding over
            # it. The PLE layer slices the rows of its own shard back out.
            flat = gather_sequence_no_grad(flat)
        contexts = build_ngram_contexts_packed(
            flat, cu_seqlens, ple_embedding.ngram_size, ple_embedding.eos_token_id, cu_seqlens_host=cu_seqlens_host
        )
        ngram_ids = ple_embedding.compute_ngram_ids(contexts)
        publish_ple_batch(ngram_ids, cu_seqlens)

    def post_hook(_module, _args, _output):
        clear_ple_batch()

    model.register_forward_pre_hook(pre_hook, with_kwargs=True)
    model.register_forward_hook(post_hook)
    logger.info("PLE n-gram context hooks installed on the stage hosting the PLE layer")


def assert_qsa_indexers_frozen(model) -> None:
    """Fail if any QSA indexer parameter would reach the optimizer."""
    trainable = [name for name, p in model.named_parameters() if ".indexer." in name and p.requires_grad]
    if trainable:
        raise RuntimeError(
            f"QSA indexer parameters require grad: {trainable[:4]}{'...' if len(trainable) > 4 else ''}. "
            "They have no training objective; left trainable, weight decay shrinks them every step."
        )


def get_qwen3_8_next_model_provider(
    pre_process: bool = True, post_process: bool = True, vp_stage=None, *, args: "TrainerConfig"
):
    from miles.backends.megatron_utils.model_provider import get_model_provider_func

    base_provider = get_model_provider_func(
        type(args).model_validate(dict(args) | {"custom_model_provider_path": None})
    )

    model = base_provider(pre_process=pre_process, post_process=post_process, vp_stage=vp_stage)
    _install_ple_context_hooks(model)
    assert_qsa_indexers_frozen(model)
    _install_qwen38_perf_hooks(model)
    return model


def _install_qwen38_perf_hooks(model) -> None:
    """Install validated Qwen3.8 B300 CUDA/runtime optimizations (used by both text and vision providers)."""
    from miles.kernels.moe_router.moe_router_fast import maybe_install_moe_router_fast
    maybe_install_moe_router_fast()
    from miles.kernels.moe_router.moe_chunk_sort import maybe_install as maybe_install_moe_chunk_sort
    maybe_install_moe_chunk_sort()
    from miles.kernels.moe_router.tp_last_dim_pack import maybe_install as maybe_install_tp_pack
    maybe_install_tp_pack()
    from miles.kernels.moe_router.hdo_fast_buckets import maybe_install as maybe_install_hdo_buckets
    maybe_install_hdo_buckets()
    from miles.kernels.moe_swiglu.moe_weighted_swiglu_cuda import maybe_install as maybe_install_moe_swiglu
    maybe_install_moe_swiglu()
    from miles.kernels.qsa_gqa_tp.qsa_gqa_tp_cuda import maybe_install as maybe_install_qsa_gqa_tp
    nqg = getattr(getattr(model, "config", None), "num_query_groups", None)
    maybe_install_qsa_gqa_tp(num_query_groups=nqg)
    from miles.kernels.moe_router.shared_expert_gate_cuda import maybe_install as maybe_install_shared_gate
    maybe_install_shared_gate()
    from miles.kernels.gdn_norm.gdn_rms_norm_gated_cuda import maybe_install as maybe_install_gdn_norm
    maybe_install_gdn_norm()
    from miles.kernels.rope.fused_rope_thd_cuda import maybe_install as maybe_install_rope_thd
    maybe_install_rope_thd()
    from miles.kernels.adaptive_recompute import maybe_install as maybe_install_adaptive_recompute
    maybe_install_adaptive_recompute()
