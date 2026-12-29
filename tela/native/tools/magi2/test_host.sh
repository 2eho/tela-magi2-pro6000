#!/usr/bin/env bash
# Host-only entry point: no CUDA toolkit, driver, or checkpoint weights required.
set -euo pipefail
native="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
out="$(mktemp -d)"
trap 'rm -rf "$out"' EXIT
cxx="${CXX:-g++}"
args=(-std=c++20 -O2 -Wall -Wextra -Werror -I "$native/src" -I "$native/third_party" "$native/src/models/magi2/contract.cpp")
"$cxx" "${args[@]}" "$native/tests/cpu/models/magi2_contract.cpp" -o "$out/test"
"$out/test"
"$cxx" "${args[@]}" "$native/apps/magi2_inspect/main.cpp" -o "$out/inspect"
if [[ $# -ne 0 && $# -ne 3 && $# -ne 6 ]]; then
  echo "usage: $0 [upstream-config.json base-index.json nvfp4-index.json [base-header.json nvfp4-header.json expert-tile.bin]]" >&2; exit 2
fi
if [[ $# -ge 3 ]]; then
  "$out/inspect" "$1" "$2" bf16
  "$out/inspect" "$1" "$3" nvfp4
fi
if [[ $# -eq 6 ]]; then
  "$out/inspect" "$1" "$2" bf16 "$4" 2
  "$out/inspect" "$1" "$3" nvfp4 "$5" 2
  "$out/test" "$6"
fi
