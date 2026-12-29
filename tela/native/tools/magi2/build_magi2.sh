#!/usr/bin/env bash
# Source build only. Does not run ctest, generate video or download checkpoints.
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
build="${1:-$root/build-magi2}"
jobs="${TELA_BUILD_JOBS:-4}"
arch="${TELA_CUDA_ARCH:-120}"
cmake -S "$root/native" -B "$build" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES="$arch" \
  -DTELA_MAGI2_EXPERIMENTAL=ON -DTELA_TESTS=OFF
cmake --build "$build" --target tela-magi2-forward tela-magi2-wan tela-magi2-inspect --parallel "$jobs"
