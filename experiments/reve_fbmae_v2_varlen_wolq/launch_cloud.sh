#!/usr/bin/env bash
set -euo pipefail

SCRIPT_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
EXP_ROOT="${REVE_VARLEN_EXP_ROOT:-$SCRIPT_ROOT}"
export REVE_VARLEN_EXP_ROOT="$EXP_ROOT"
export REVE_VARLEN_ALLOWED_CFS_ROOT="${REVE_VARLEN_ALLOWED_CFS_ROOT:-$EXP_ROOT}"

# The successful reference variable-length pretraining job used the image's
# default `python3`.  Allow an explicit override, but do not silently prefer a
# downstream-evaluation virtualenv with a different package set.
if [[ -n "${REVE_PYTHON_BIN:-}" ]]; then
    PYTHON_BIN="$REVE_PYTHON_BIN"
else
    PYTHON_BIN=$(command -v python3)
fi
if [[ ! -x "$PYTHON_BIN" ]]; then
    echo "Missing executable Python interpreter: $PYTHON_BIN" >&2
    exit 2
fi

# The copied REVE source is bundled with this experiment; do not depend on a
# chenx PYTHONPATH inherited from another job.
UPSTREAM_SRC="$EXP_ROOT/upstream/src"
if [[ ! -f "$UPSTREAM_SRC/utils/stable_adamw.py" ]]; then
    echo "Missing bundled REVE source: $UPSTREAM_SRC/utils/stable_adamw.py" >&2
    exit 2
fi
export PATH="$(dirname "$PYTHON_BIN"):$PATH"
export PYTHONPATH="$UPSTREAM_SRC:$EXP_ROOT/scripts${PYTHONPATH:+:$PYTHONPATH}"
if [[ $# -lt 1 ]]; then
    echo "Usage: $0 <output_dir> [train args...]" >&2
    exit 2
fi
OUTPUT=$1
shift

if [[ "$OUTPUT" == *".."* || "$OUTPUT" != "$EXP_ROOT/"* ]]; then
    echo "Refusing unapproved output directory outside $EXP_ROOT: $OUTPUT" >&2
    exit 2
fi
RESOLVED_OUTPUT=$(realpath -m -- "$OUTPUT")
case "$RESOLVED_OUTPUT" in
    "$EXP_ROOT"|"$EXP_ROOT/."* |"$EXP_ROOT/scripts"|"$EXP_ROOT/scripts/"*|"$EXP_ROOT/review-stage"|"$EXP_ROOT/review-stage/"*|"$EXP_ROOT/index_generations"|"$EXP_ROOT/index_generations/"*|"$EXP_ROOT/data_index"* )
        echo "Refusing reserved or hidden directory as output: $RESOLVED_OUTPUT" >&2
        exit 2
        ;;
    "$EXP_ROOT/"*)
        if [[ "$RESOLVED_OUTPUT" == *"/."* ]]; then
            echo "Refusing hidden path component in output: $RESOLVED_OUTPUT" >&2
            exit 2
        fi
        OUTPUT="$RESOLVED_OUTPUT"
        ;;
    *)
        echo "Refusing resolved output outside $EXP_ROOT: $RESOLVED_OUTPUT" >&2
        exit 2
        ;;
esac

# Map TiONE multi-node distributed environment variables -> torchrun args.
NNODES="${NNODES:-${WORLD_SIZE:-1}}"
NODE_RANK="${NODE_RANK:-${RANK:-0}}"
MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
MASTER_PORT="${MASTER_PORT:-29500}"
NGPU="${NGPU:-8}"

RUN_RUNTIME="$OUTPUT/.runtime/node_${NODE_RANK}"
export TMPDIR="$RUN_RUNTIME/tmp"
export TMP="$TMPDIR"
export TEMP="$TMPDIR"
export XDG_CACHE_HOME="$RUN_RUNTIME/cache"
export HF_HOME="$XDG_CACHE_HOME/huggingface"
export HF_MODULES_CACHE="$HF_HOME/modules"
export TORCH_HOME="$XDG_CACHE_HOME/torch"
export TORCHINDUCTOR_CACHE_DIR="$XDG_CACHE_HOME/torchinductor"
export TRITON_CACHE_DIR="$XDG_CACHE_HOME/triton"
export CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda"
export NUMBA_CACHE_DIR="$XDG_CACHE_HOME/numba"
export PIP_CACHE_DIR="$XDG_CACHE_HOME/pip"
export MPLCONFIGDIR="$XDG_CACHE_HOME/matplotlib"
export MNE_DONTWRITE_HOME=true

export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export WANDB_MODE=disabled
export WANDB_DISABLED=true

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export RAYON_NUM_THREADS=4
export LANCE_CPU_THREADS=4
export LANCE_IO_THREADS=8
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# RoCE RDMA + NCCL optimization (preserve platform-injected HCA/GID/IFNAME vars if present).
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export TORCH_NCCL_ENABLE_MONITORING=1
export NCCL_DEBUG=WARN
export NCCL_CROSS_NIC="${NCCL_CROSS_NIC:-1}"
export NCCL_IB_QPS_PER_CONNECTION="${NCCL_IB_QPS_PER_CONNECTION:-4}"
export NCCL_IB_TIMEOUT="${NCCL_IB_TIMEOUT:-22}"
export NCCL_IB_RETRY_CNT="${NCCL_IB_RETRY_CNT:-7}"
if [[ -d /sys/class/infiniband ]] && [[ -n "$(ls -A /sys/class/infiniband 2>/dev/null || true)" ]]; then
    export NCCL_IB_DISABLE="${NCCL_IB_DISABLE:-0}"
fi

# Raise open-file limit cleanly for multi-dataset Lance streaming (never fails if cap is lower).
ulimit -n 65536 2>/dev/null || ulimit -n 16384 2>/dev/null || true

# Unset all proxy & legacy TOS variables before COS/S3 access.
while IFS='=' read -r _var _; do
    case "${_var,,}" in
        *proxy*|tos_*) unset "$_var" || true ;;
    esac
done < <(env)
export no_proxy="sts.info,metadata.tencentyun.com,169.254.0.0/16"
export NO_PROXY="$no_proxy"

mkdir -p "$OUTPUT" "$TMPDIR" "$XDG_CACHE_HOME" "$HF_MODULES_CACHE"
NODE_LOG="$OUTPUT/node_${NODE_RANK}.log"
if [[ "$NODE_RANK" == "0" ]]; then
    LOG_TARGETS=("$NODE_LOG" "$OUTPUT/container.log")
else
    LOG_TARGETS=("$NODE_LOG")
fi

cd "$EXP_ROOT"

{
    echo "============================================================"
    echo "REVE-FBMAE V2 Variable-Length 16-GPU Launcher | node=${NODE_RANK}/${NNODES} | host=$(hostname 2>/dev/null || echo unknown)"
    echo "Master=${MASTER_ADDR}:${MASTER_PORT} | NGPU=${NGPU} | Output=${OUTPUT}"
    echo "IB devices: $(ls /sys/class/infiniband/ 2>/dev/null | tr '\n' ' ' || echo none)"
    echo "RDMA links: $(rdma link show 2>/dev/null | tr '\n' '; ' || echo none)"
    echo "NICs: $(ip -br addr show 2>/dev/null | grep -v 'lo' | awk '{print $1,$3}' | tr '\n' '; ' || echo unknown)"
    echo "NCCL env: IB_DISABLE=${NCCL_IB_DISABLE:-unset} IB_HCA=${NCCL_IB_HCA:-unset} GID=${NCCL_IB_GID_INDEX:-unset} SOCKET_IFNAME=${NCCL_SOCKET_IFNAME:-unset} QPS=${NCCL_IB_QPS_PER_CONNECTION:-unset}"
    echo "============================================================"
    "$PYTHON_BIN" -B - <<'PY'
import importlib
import importlib.util
from importlib.metadata import PackageNotFoundError, version
from packaging.version import Version

required = {
    "torch": None,
    "lance": ("pylance", "7.0.0"),
    "pyarrow": ("pyarrow", None),
    "einops": ("einops", None),
    "transformers": ("transformers", None),
    "safetensors": ("safetensors", None),
    "packaging": ("packaging", None),
}
errors = []
versions = {}
for mod_name, pkg_spec in required.items():
    if importlib.util.find_spec(mod_name) is None:
        errors.append(f"missing module {mod_name}")
        continue
    dist_name = pkg_spec[0] if pkg_spec is not None else "torch"
    try:
        dist_ver = version(dist_name)
    except PackageNotFoundError:
        # Some production images contain a valid `lance` module without the
        # `pylance` dist-info directory.  The runtime module version is the
        # authoritative compatibility signal in that packaging layout.
        module = importlib.import_module(mod_name)
        dist_ver = getattr(module, "__version__", None)
        if not dist_ver:
            errors.append(f"{mod_name} is importable but has no package or module version")
            continue
    versions[dist_name] = dist_ver
    if pkg_spec is not None and pkg_spec[1] is not None and Version(dist_ver) < Version(pkg_spec[1]):
        errors.append(f"{dist_name}=={dist_ver} < required {pkg_spec[1]}")
if errors:
    raise RuntimeError("Incompatible container image environment (pip install disabled): " + "; ".join(errors))
print("Python ready; packages:", versions, flush=True)
PY
    nvidia-smi --query-gpu=index,name,memory.total,power.limit --format=csv
} 2>&1 | tee -a "${LOG_TARGETS[@]}"

BASE_MASTER_PORT="$MASTER_PORT"
LAUNCH_TAG="${LAUNCH_ID:-${MASTER_ADDR//[^a-zA-Z0-9]/_}_${BASE_MASTER_PORT}}"
LAUNCH_TAG="${LAUNCH_TAG//[^a-zA-Z0-9._-]/_}"
COORD_DIR="$OUTPUT/.runtime/coord_${LAUNCH_TAG}"
mkdir -p "$COORD_DIR"

IS_RESUME=0
for _arg in "$@"; do
    if [[ "$_arg" == "--resume" || "$_arg" == --resume=* ]]; then
        IS_RESUME=1
        break
    fi
done

EXTRA_EXCLUDE_BUDGETS=()
MAX_PROBE_OOM_RETRIES=3
ATTEMPT=0

set +e
while true; do
    CUR_PORT=$((BASE_MASTER_PORT + ATTEMPT))
    ATTEMPT_LOG="$COORD_DIR/attempt_${ATTEMPT}_node_${NODE_RANK}.log"
    : > "$ATTEMPT_LOG"
    CMD_ARGS=(--output "$OUTPUT" "$@")
    if [[ ${#EXTRA_EXCLUDE_BUDGETS[@]} -gt 0 ]]; then
        CMD_ARGS+=(--exclude-budgets "${EXTRA_EXCLUDE_BUDGETS[@]}")
    fi
    if [[ "$NNODES" -gt 1 ]]; then
        "$PYTHON_BIN" -m torch.distributed.run \
            --nnodes="$NNODES" \
            --node_rank="$NODE_RANK" \
            --nproc_per_node="$NGPU" \
            --master_addr="$MASTER_ADDR" \
            --master_port="$CUR_PORT" \
            --rdzv_backend=static \
            "$EXP_ROOT/scripts/train_v2_varlen_16gpu.py" \
            "${CMD_ARGS[@]}" \
            2>&1 | tee -a "${LOG_TARGETS[@]}" "$ATTEMPT_LOG"
        rc=${PIPESTATUS[0]}
    else
        "$PYTHON_BIN" -m torch.distributed.run \
            --standalone \
            --nproc_per_node="$NGPU" \
            "$EXP_ROOT/scripts/train_v2_varlen_16gpu.py" \
            "${CMD_ARGS[@]}" \
            2>&1 | tee -a "${LOG_TARGETS[@]}" "$ATTEMPT_LOG"
        rc=${PIPESTATUS[0]}
    fi

    printf '%s\n' "$rc" > "$COORD_DIR/done_${ATTEMPT}_node_${NODE_RANK}.tmp"
    mv -f "$COORD_DIR/done_${ATTEMPT}_node_${NODE_RANK}.tmp" "$COORD_DIR/done_${ATTEMPT}_node_${NODE_RANK}"

    if [[ "$rc" -eq 0 ]]; then
        exit 0
    fi
    if [[ "$IS_RESUME" -eq 1 || "$ATTEMPT" -ge "$MAX_PROBE_OOM_RETRIES" ]]; then
        exit "$rc"
    fi

    DECISION_FILE="$COORD_DIR/decision_${ATTEMPT}.json"
    if [[ "$NODE_RANK" -eq 0 ]]; then
        "$PYTHON_BIN" -B - "$COORD_DIR" "$ATTEMPT" "$NNODES" "$DECISION_FILE" <<'PY'
import json, os, re, sys, time
from pathlib import Path

coord = Path(sys.argv[1])
attempt = int(sys.argv[2])
nnodes = int(sys.argv[3])
dec_path = Path(sys.argv[4])

deadline = time.monotonic() + 60.0
while time.monotonic() < deadline:
    if all((coord / f"done_{attempt}_node_{n}").is_file() for n in range(nnodes)):
        break
    time.sleep(0.5)

n0_log = coord / f"attempt_{attempt}_node_0.log"
probed = []
formal_started = False
if n0_log.is_file():
    for line in n0_log.read_text(encoding="utf-8", errors="ignore").splitlines():
        s = line.strip()
        if not s.startswith("{"):
            continue
        try:
            obj = json.loads(s)
        except Exception:
            continue
        ev = obj.get("event")
        if ev == "formal_training_started":
            formal_started = True
            break
        if ev == "probe_start" and isinstance(obj.get("token_budget"), int):
            probed.append(int(obj["token_budget"]))

oom_re = re.compile(r"OutOfMemoryError|CUDA out of memory", re.IGNORECASE)
has_oom = False
for n in range(nnodes):
    p = coord / f"attempt_{attempt}_node_{n}.log"
    if p.is_file() and oom_re.search(p.read_text(encoding="utf-8", errors="ignore")[-200000:]):
        has_oom = True
        break

decision = {
    "retry": bool((not formal_started) and probed and has_oom),
    "failed_budget": int(probed[-1]) if ((not formal_started) and probed and has_oom) else None,
}
# Node 0 is the sole writer; write + fsync a temporary file, then atomically publish via os.replace.
tmp_path = dec_path.with_name(f"{dec_path.name}.tmp.{os.getpid()}")
with tmp_path.open("w", encoding="utf-8") as handle:
    handle.write(json.dumps(decision) + "\n")
    handle.flush()
    os.fsync(handle.fileno())
os.replace(tmp_path, dec_path)
PY
    else
        "$PYTHON_BIN" -B - "$DECISION_FILE" <<'PY'
import sys, time
from pathlib import Path

dec_path = Path(sys.argv[1])
deadline = time.monotonic() + 300.0
while time.monotonic() < deadline:
    if dec_path.is_file():
        sys.exit(0)
    time.sleep(0.5)
sys.exit(0)
PY
    fi

    FAILED_BUDGET=$("$PYTHON_BIN" -B - "$DECISION_FILE" <<'PY'
import json, sys
from pathlib import Path

p = Path(sys.argv[1])
if not p.is_file():
    sys.exit(1)
obj = json.loads(p.read_text(encoding="utf-8"))
if obj.get("retry") and isinstance(obj.get("failed_budget"), int):
    print(obj["failed_budget"])
else:
    sys.exit(1)
PY
)
    if [[ -n "$FAILED_BUDGET" ]]; then
        EXTRA_EXCLUDE_BUDGETS+=("$FAILED_BUDGET")
        ATTEMPT=$((ATTEMPT + 1))
        echo "[launch_cloud.sh] Coordinated probe-stage OOM downgrade on node ${NODE_RANK}: token_budget=${FAILED_BUDGET} (attempt ${ATTEMPT}/${MAX_PROBE_OOM_RETRIES}, excluding: ${EXTRA_EXCLUDE_BUDGETS[*]})" | tee -a "${LOG_TARGETS[@]}"
        continue
    fi
    exit "$rc"
done
