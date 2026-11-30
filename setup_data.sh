#!/usr/bin/env bash
set -euo pipefail

repo_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
data_dir="$repo_dir/data"
base_url=https://storage.googleapis.com/cvdf-datasets/mnist

mkdir -p -- "$data_dir"
temp_dir=$(mktemp -d "$data_dir/.mnist.XXXXXX")
trap 'rm -f -- "$temp_dir/download.gz" "$temp_dir/download.idx"; rmdir -- "$temp_dir"' EXIT

matches_checksum() {
    printf '%s  %s\n' "$1" "$2" | sha256sum --check --status
}

download_file() {
    local name=$1 checksum=$2
    local destination="$data_dir/$name"

    if [[ -f "$destination" ]]; then
        if matches_checksum "$checksum" "$destination"; then
            printf 'Already present: %s\n' "$name"
            return
        fi
        printf 'Unexpected checksum: %s. Move it aside and rerun.\n' "$destination" >&2
        return 1
    fi

    printf 'Downloading %s\n' "$name"
    curl --fail --location --silent --show-error --retry 3 \
        --connect-timeout 15 --max-time 120 \
        --output "$temp_dir/download.gz" "$base_url/$name.gz"
    gzip -dc -- "$temp_dir/download.gz" > "$temp_dir/download.idx"
    if ! matches_checksum "$checksum" "$temp_dir/download.idx"; then
        printf 'Download checksum mismatch: %s\n' "$name" >&2
        return 1
    fi
    mv -- "$temp_dir/download.idx" "$destination"
}

download_file train-images-idx3-ubyte ba891046e6505d7aadcbbe25680a0738ad16aec93bde7f9b65e87a2fc25776db
download_file train-labels-idx1-ubyte 65a50cbbf4e906d70832878ad85ccda5333a97f0f4c3dd2ef09a8a9eef7101c5
download_file t10k-images-idx3-ubyte 0fa7898d509279e482958e8ce81c8e77db3f2f8254e26661ceb7762c4d494ce7
download_file t10k-labels-idx1-ubyte ff7bcfd416de33731a308c3f266cc351222c34898ecbeaf847f06e48f7ec33f2

printf 'MNIST ready in %s\n' "$data_dir"
