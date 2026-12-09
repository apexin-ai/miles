#!/usr/bin/env bash
# Build all Qwen3.8 Blackwell B300 (sm_103a) CUDA kernels with strict IEEE FP32 (-O3, NO --use_fast_math).
# Usage:
#   bash miles/kernels/build_sm103a_kernels.sh                 # build in-place alongside .cu files
#   bash miles/kernels/build_sm103a_kernels.sh /path/to/outdir # build flat into a shared directory (e.g. CPFS)
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT_DIR="${1:-}"
NVCC="${NVCC:-nvcc}"
COMMON_FLAGS="-O3 -gencode arch=compute_103a,code=sm_103a --shared -Xcompiler -fPIC -lineinfo"

if [[ -n "${OUT_DIR}" ]]; then
  mkdir -p "${OUT_DIR}"
fi

build() {
  local src="$1"
  local rel_out="$2"
  shift 2
  local dst
  if [[ -n "${OUT_DIR}" ]]; then
    dst="${OUT_DIR}/$(basename "${rel_out}")"
  else
    dst="${SCRIPT_DIR}/${rel_out}"
  fi
  echo "[BUILD] ${src} -> ${dst}"
  "${NVCC}" ${COMMON_FLAGS} "$@" "${SCRIPT_DIR}/${src}" -o "${dst}"
}

build attention/qsa/cuda/qsa_fwd_tcgen05.cu       attention/qsa/cuda/lib_qsa_fwd.so         -lcuda
build attention/qsa/cuda/qsa_bwd_dq.cu            attention/qsa/cuda/lib_qsa_dq.so          -lcuda
build attention/qsa/cuda/qsa_bwd_dkdv.cu          attention/qsa/cuda/lib_qsa_dkdv.so        -lcuda
build attention/qsa/cuda/qsa_bwd_dkdv_v3.cu       attention/qsa/cuda/lib_qsa_dkdv_v3.so     -lcuda
build attention/qsa/cuda/qsa_bwd_dkdv_splitq.cu   attention/qsa/cuda/lib_qsa_dkdv_splitq.so -lcuda
build attention/qsa/cuda/qsa_indexer_topk.cu      attention/qsa/cuda/lib_qsa_indexer_topk.so
build attention/qsa/cuda/qsa_mark_v2.cu           attention/qsa/cuda/lib_qsa_mark_v2.so
build hyper_connection/hc_fused_cuda.cu           hyper_connection/lib_hc_fused_cuda.so
build gdn_conv/gdn_conv1d_split_qkv_cuda.cu       gdn_conv/lib_gdn_conv1d_split_qkv.so
build gdn_layout/gdn_layout_cuda.cu               gdn_layout/lib_gdn_layout_cuda.so
build gdn_norm/gdn_rms_norm_gated_cuda.cu         gdn_norm/lib_gdn_rms_norm_gated.so
build rope/fused_rope_thd_cuda.cu                 rope/lib_fused_rope_thd_cuda.so
build qsa_gqa_tp/qsa_gqa_tp_cuda.cu               qsa_gqa_tp/lib_qsa_gqa_tp_cuda.so
build moe_router/moe_topk512_fp32.cu              moe_router/lib_moe_topk512.so
build moe_router/router_split_hilo.cu             moe_router/lib_router_split_hilo.so
build moe_router/moe_chunk_sort.cu                moe_router/lib_moe_chunk_sort.so
build moe_router/shared_expert_gate_cuda.cu       moe_router/lib_shared_expert_gate_cuda.so
build moe_router/tp_last_dim_pack.cu              moe_router/lib_tp_last_dim_pack.so
build moe_swiglu/moe_weighted_swiglu_cuda.cu      moe_swiglu/lib_moe_weighted_swiglu.so

echo "[BUILD] All 19 sm_103a CUDA kernels built successfully!"
