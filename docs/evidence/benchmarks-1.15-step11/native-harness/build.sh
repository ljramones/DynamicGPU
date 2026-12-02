#!/bin/sh
set -eu
cd "$(dirname "$0")"
clang++ -O2 -std=c++17 -fobjc-arc -Wall -Wextra -Werror -I"${1:-../../step10/reference}" -I/opt/homebrew/include -L/opt/homebrew/lib \
  -Wl,-rpath,/opt/homebrew/lib role.cpp metal_clock.mm -framework Metal -framework Foundation \
  -lllama -lggml -lggml-base -o role
