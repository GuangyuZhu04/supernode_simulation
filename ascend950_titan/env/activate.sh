#!/usr/bin/env bash
# Source in the training shell. Do not change the caller's shell options.
if [[ ${BASH_SOURCE[0]} == "$0" ]]; then
    echo 'Run: source env/activate.sh' >&2
    exit 2
fi

_titan_activate() {
    local base cann runtime had_u=0 status=0
    base=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P) || return 1
    cann=${ASCEND_SET_ENV_PATH:-/usr/local/Ascend/cann/set_env.sh}
    runtime="$base/.runtime/torchtitan-npu"
    if [[ ! -r $cann ]]; then
        echo "Missing CANN setup ($cann). Use env/container.sh run or set ASCEND_SET_ENV_PATH." >&2
        return 1
    fi

    if [[ ${TTNPU_CANN_SOURCED:-} != "$cann" ]]; then
        # Some vendor scripts reference optional unset variables.
        if [[ $- == *u* ]]; then had_u=1; set +u; fi
        source "$cann" || status=$?
        if (( had_u )); then set -u; fi
        if (( status )); then return "$status"; fi
        export TTNPU_CANN_SOURCED="$cann"
    fi
    python3 "$base/env/runtime.py" || return 1
    if [[ ${PYTHONPATH:-} != "$runtime" && ${PYTHONPATH:-} != "$runtime:"* ]]; then
        export PYTHONPATH="$runtime${PYTHONPATH:+:$PYTHONPATH}"
    fi
    export TORCHTITAN_NPU_HOME="$runtime"
    export PYTHONUNBUFFERED=1
    export PYTORCH_NPU_ALLOC_CONF="${PYTORCH_NPU_ALLOC_CONF:-expandable_segments:True}"
    export TASK_QUEUE_ENABLE="${TASK_QUEUE_ENABLE:-2}"
    export STREAMS_PER_DEVICE="${STREAMS_PER_DEVICE:-32}"
    export MULTI_STREAM_MEMORY_RESERVE="${MULTI_STREAM_MEMORY_RESERVE:-1}"
    export CPU_AFFINITY_CONF="${CPU_AFFINITY_CONF:-1,turbo:auto}"
    export TORCHINDUCTOR_NPU_BACKEND="${TORCHINDUCTOR_NPU_BACKEND:-ascendc}"
}

_titan_activate || { unset -f _titan_activate; return 1; }
unset -f _titan_activate
