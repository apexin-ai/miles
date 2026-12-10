#!/usr/bin/env bash
# Build all 19 Qwen3.8 Blackwell B300 (sm_103a) CUDA kernels with strict IEEE FP32 (-O3, NO --use_fast_math)
# into an immutable content-addressed directory (<base_dir>/<cu_tree_sha16>/) via atomic temp dir + mv + chmod 0555/0444.
# Usage:
#   bash miles/kernels/build_sm103a_kernels.sh                     # build into default immutable CPFS base dir
#   bash miles/kernels/build_sm103a_kernels.sh /path/to/base_dir   # build into <base_dir>/<cu_tree_sha16>/
#   bash miles/kernels/build_sm103a_kernels.sh --in-place          # build alongside .cu files + local MANIFEST.json
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
ARG="${1:-/root/shared_data/zhoujunwei/qwen38/libs/qwen38-sm103a-kernels-by-sha}"
NVCC="${NVCC:-nvcc}"
PYTHON="${PYTHON:-python3}"
COMMON_FLAGS="-O3 -gencode arch=compute_103a,code=sm_103a --shared -Xcompiler -fPIC -lineinfo"

CU_TREE_SHA256="$("${PYTHON}" -c "import sys; sys.path.insert(0, '${REPO_ROOT}'); from miles.kernels._arch import compute_cu_tree_sha256; print(compute_cu_tree_sha256())")"
CU_TREE_SHA16="${CU_TREE_SHA256:0:16}"
SRC_COMMIT="$(git -C "${REPO_ROOT}" rev-parse HEAD 2>/dev/null || echo unknown)"
NVCC_VER="$("${NVCC}" --version | grep -oE 'release [0-9]+\.[0-9]+' | head -n 1 | awk '{print $2}' || echo unknown)"
CUDA_MAJOR="${NVCC_VER%%.*}"

IN_PLACE=0
if [[ "${ARG}" == "--in-place" ]]; then
  IN_PLACE=1
  FINAL_DIR=""
  STAGE_DIR=""
else
  BASE_DIR="${ARG}"
  mkdir -p "${BASE_DIR}"
  FINAL_DIR="${BASE_DIR}/${CU_TREE_SHA16}"
  if [[ -d "${FINAL_DIR}" && -f "${FINAL_DIR}/MANIFEST.json" ]]; then
    echo "[BUILD] Immutable kernel dir already exists: ${FINAL_DIR} (not overwriting in-place!)"
    exit 0
  fi
  STAGE_DIR="${BASE_DIR}/.build-${CU_TREE_SHA16}-$$"
  rm -rf "${STAGE_DIR}"
  mkdir -p "${STAGE_DIR}"
  trap 'rm -rf "${STAGE_DIR}"' ERR
fi

build() {
  local src="$1"
  local rel_out="$2"
  shift 2
  local dst
  if [[ "${IN_PLACE}" == "1" ]]; then
    local target="${SCRIPT_DIR}/${rel_out}"
    local tmp="${target}.tmp.$$"
    echo "[BUILD] ${src} -> ${target}"
    "${NVCC}" ${COMMON_FLAGS} "$@" "${SCRIPT_DIR}/${src}" -o "${tmp}"
    mv -f "${tmp}" "${target}"
  else
    dst="${STAGE_DIR}/$(basename "${rel_out}")"
    echo "[BUILD] ${src} -> ${dst}"
    "${NVCC}" ${COMMON_FLAGS} "$@" "${SCRIPT_DIR}/${src}" -o "${dst}"
  fi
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

if [[ "${IN_PLACE}" == "0" ]]; then
  cat > "${STAGE_DIR}/BUILD_INFO.txt" <<EOF
built_at=$(date -u +%Y-%m-%dT%H:%M:%SZ)
source_commit=${SRC_COMMIT}
cu_tree_sha256=${CU_TREE_SHA256}
cu_tree_sha16=${CU_TREE_SHA16}
arch=sm_103a (compute_103a)
cuda_version=${NVCC_VER}
cuda_major=${CUDA_MAJOR}
$("${NVCC}" --version)
EOF

  "${PYTHON}" - "${REPO_ROOT}" "${STAGE_DIR}" "${CU_TREE_SHA256}" "${SRC_COMMIT}" "${NVCC_VER}" "${CUDA_MAJOR}" <<'PYM'
import json, os, sys
from pathlib import Path
repo_root, stage_dir, tree_sha, commit, nvcc_ver, cuda_major = sys.argv[1:7]
sys.path.insert(0, repo_root)
from miles.kernels._arch import KERNEL_CU_SOURCES, sha256_file

stage = Path(stage_dir)
kroot = Path(repo_root) / "miles" / "kernels"
kernels = {}
sums = []
for so_name in sorted(KERNEL_CU_SOURCES):
    rel_cu = KERNEL_CU_SOURCES[so_name]
    so_path = stage / so_name
    cu_path = kroot / rel_cu
    assert so_path.is_file(), f"missing built {so_path}"
    so_sha = sha256_file(so_path)
    cu_sha = sha256_file(cu_path)
    kernels[so_name] = {
        "cu_relpath": rel_cu,
        "cu_sha256": cu_sha,
        "so_sha256": so_sha,
        "size_bytes": so_path.stat().st_size,
    }
    sums.append(f"{so_sha}  {so_name}")

manifest = {
    "schema_version": 1,
    "arch": "sm_103a",
    "cuda_version": nvcc_ver,
    "cuda_major": int(cuda_major) if cuda_major.isdigit() else None,
    "source_commit": commit,
    "cu_tree_sha256": tree_sha,
    "cu_tree_sha16": tree_sha[:16],
    "kernels": kernels,
}
mpath = stage / "MANIFEST.json"
mpath.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
(stage / "SHA256SUMS").write_text("\n".join(sums) + "\n", encoding="utf-8")
for p in stage.iterdir():
    if p.is_file():
        with p.open("rb") as fh:
            os.fsync(fh.fileno())
        os.chmod(p, 0o444)
PYM

  chmod 0555 "${STAGE_DIR}"
  if mv -nT "${STAGE_DIR}" "${FINAL_DIR}" 2>/dev/null && [[ -d "${FINAL_DIR}" && -f "${FINAL_DIR}/MANIFEST.json" && ! -d "${STAGE_DIR}" ]]; then
    echo "[BUILD] Atomically published immutable sm_103a kernels to: ${FINAL_DIR}"
  else
    chmod 0755 "${STAGE_DIR}" 2>/dev/null || true
    rm -rf "${STAGE_DIR}"
    if [[ -d "${FINAL_DIR}" && -f "${FINAL_DIR}/MANIFEST.json" ]]; then
      echo "[BUILD] Target ${FINAL_DIR} already published concurrently; cleaned stage dir."
    else
      echo "[BUILD] ERROR: Failed to atomically publish ${FINAL_DIR} (missing MANIFEST.json)" >&2
      exit 1
    fi
  fi
else
  "${PYTHON}" - "${SCRIPT_DIR}" "${CU_TREE_SHA256}" "${SRC_COMMIT}" "${NVCC_VER}" "${CUDA_MAJOR}" << 'PYM_INPLACE'
import hashlib, json, os, sys
from collections import defaultdict
from pathlib import Path

script_dir = Path(sys.argv[1])
tree_sha = sys.argv[2]
commit = sys.argv[3]
nvcc_ver = sys.argv[4]
cuda_major = sys.argv[5]

sys.path.insert(0, str(script_dir.parent.parent))
from miles.kernels._arch import KERNEL_CU_SOURCES

def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

by_dir = defaultdict(dict)
sums_by_dir = defaultdict(list)
for so_name, rel_cu in sorted(KERNEL_CU_SOURCES.items()):
    cu_path = script_dir / rel_cu
    so_path = cu_path.parent / so_name
    if not so_path.is_file():
        raise SystemExit(f"Missing built in-place kernel: {so_path}")
    so_sha = sha256_file(so_path)
    cu_sha = sha256_file(cu_path)
    by_dir[so_path.parent][so_name] = {
        "cu_relpath": rel_cu,
        "cu_sha256": cu_sha,
        "so_sha256": so_sha,
        "size_bytes": so_path.stat().st_size,
    }
    sums_by_dir[so_path.parent].append(f"{so_sha}  {so_name}")

for d, kernels in by_dir.items():
    manifest = {
        "schema_version": 1,
        "arch": "sm_103a",
        "cuda_version": nvcc_ver,
        "cuda_major": int(cuda_major) if cuda_major.isdigit() else None,
        "source_commit": commit,
        "cu_tree_sha256": tree_sha,
        "cu_tree_sha16": tree_sha[:16],
        "kernels": kernels,
    }
    m_tmp = d / f"MANIFEST.json.tmp.{os.getpid()}"
    m_tmp.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(m_tmp, d / "MANIFEST.json")
    s_tmp = d / f"SHA256SUMS.tmp.{os.getpid()}"
    s_tmp.write_text("\n".join(sums_by_dir[d]) + "\n", encoding="utf-8")
    os.replace(s_tmp, d / "SHA256SUMS")
PYM_INPLACE
  echo "[BUILD] All 19 sm_103a CUDA kernels built in-place with per-directory MANIFEST.json!"
fi
