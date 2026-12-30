#!/usr/bin/env bash
# Run from the verified source directory containing native/ and tests/.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd -P)
test -s tests/sampling.cpp
test -s native/sampling.hpp
out=$(mktemp -d)
trap 'rm -rf -- "$out"' EXIT
sed '/^int main()/,$d' tests/sampling.cpp > "$out/reference.cpp"
c++ -std=c++17 -O3 -Itests -I. "$out/reference.cpp" "$here/full_vocab.cpp" -o "$out/full"
"$out/full"
