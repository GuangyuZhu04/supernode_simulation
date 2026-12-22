#!/usr/bin/env bash
# Run on the Linux host. The image and model weights are never downloaded by 'run'.
set -euo pipefail
project=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
root=$(dirname -- "$project")
name=dsv4_1_flash_torchtitan_a5_cann_master_newest_1116.tar.xz
url="https://cann-ai.obs.cn-north-4.myhuaweicloud.com/cann-quantization/deepseek_train/$name"
image=${IMAGE:-dsv4_1_flash_train_a5:cann_master_newest_1116}
archive=${IMAGE_ARCHIVE:-$project/downloads/$name}
bytes=2672291808

fail() { echo "Error: $*" >&2; exit 1; }
verify_image() {
    local file=$1
    [[ -f $file ]] || fail "Missing $file. Run bash env/container.sh fetch first."
    if [[ -n ${IMAGE_SHA256:-} ]]; then
        [[ $IMAGE_SHA256 =~ ^[[:xdigit:]]{64}$ ]] || fail "Invalid IMAGE_SHA256"
        [[ $(sha256sum <"$file" | cut -d' ' -f1) == "${IMAGE_SHA256,,}" ]] || fail "SHA256 mismatch: $file"
    else
        [[ $(wc -c <"$file") == "$bytes" ]] || fail "Expected $bytes bytes for the official image at $file"
        echo "No IMAGE_SHA256 set. Verified size only. Local SHA256:" >&2
        sha256sum -- "$file"
    fi
}

fetch_image() {
    local tmp="$archive.part"
    if [[ -f $archive ]]; then verify_image "$archive"; return; fi
    mkdir -p -- "$(dirname -- "$archive")"
    if [[ ! -f $tmp || $(wc -c <"$tmp") != "$bytes" ]]; then
        curl --fail --show-error --location --proto '=https' --proto-redir '=https' \
            --retry 4 --continue-at - --output "$tmp" "$url"
    fi
    verify_image "$tmp"
    mv -- "$tmp" "$archive"
    echo "Saved $archive"
}

launch() {
    [[ $(uname -s) == Linux && $(uname -m) == aarch64 ]] || fail "The A5 image requires Linux aarch64."
    docker image inspect "$image" >/dev/null || fail "Load the image first: bash env/container.sh load"
    local -a options ids
    local id path smi devices=${DEVICES:-}
    options=(--rm -i --pull=never --network=host --ipc=host --ulimit nproc=65535:65535
             --mount "type=bind,src=$root,dst=/workspace" -w /workspace/ascend950_titan)
    if [[ -t 0 && -t 1 ]]; then options+=(-t); fi
    if [[ -z $devices ]]; then
        for path in /dev/davinci[0-9]*; do
            [[ -c $path && $path =~ ^/dev/davinci[0-9]+$ ]] || continue
            devices+="${devices:+,}${path##*/davinci}"
        done
    fi
    [[ $devices =~ ^[0-9]+(,[0-9]+)*$ ]] || fail "No device found or invalid DEVICES. Example: DEVICES=0,1"
    IFS=, read -ra ids <<< "$devices"
    local seen=,
    for id in "${ids[@]}"; do
        [[ $seen != *",$id,"* ]] || fail "Duplicate device $id"
        [[ -c /dev/davinci$id ]] || fail "Missing /dev/davinci$id"
        options+=("--device=/dev/davinci$id")
        seen+="$id,"
    done
    options+=(--env "ASCEND_RT_VISIBLE_DEVICES=$devices")
    for path in /dev/davinci_manager /dev/devmm_svm /dev/hisi_hdc; do
        [[ -c $path ]] || fail "Missing driver device $path"
        options+=("--device=$path")
    done
    smi=$(command -v npu-smi) || fail "Install the matching HDK and verify npu-smi info first."
    options+=(--mount "type=bind,src=$(readlink -f "$smi"),dst=/usr/local/sbin/npu-smi,readonly")
    for path in /usr/local/Ascend/driver /usr/local/dcmi; do
        [[ -d $path ]] || fail "Missing driver directory $path"
        options+=(--mount "type=bind,src=$path,dst=$path,readonly")
    done
    if [[ -n ${DATA_DIR:-} ]]; then
        [[ $DATA_DIR = /* && -d $DATA_DIR ]] || fail "DATA_DIR must be an existing absolute directory."
        options+=(--mount "type=bind,src=$DATA_DIR,dst=/data")
    fi
    if (( $# == 0 )); then set -- /bin/bash --noprofile --norc; fi
    exec docker run "${options[@]}" --entrypoint /bin/bash "$image" \
        -c 'source env/activate.sh && exec "$@"' titan-a5 "$@"
}

case ${1:-help} in
    fetch) fetch_image ;;
    load)
        verify_image "$archive"
        docker load -i "$archive"
        docker image inspect --format '{{.Id}}' "$image"
        ;;
    check) shift; launch python3 env/check.py "$@" ;;
    run) shift; launch "$@" ;;
    help|-h|--help)
        echo 'bash env/container.sh {fetch|load|check|run [command ...]}'
        echo 'Options via env: IMAGE, IMAGE_ARCHIVE, IMAGE_SHA256, DEVICES=0,1, DATA_DIR=/path'
        ;;
    *) fail "Unknown operation. See bash env/container.sh help." ;;
esac
