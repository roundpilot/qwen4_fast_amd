#!/usr/bin/env bash
# Argument checks of the gfx1100 engine; every case fails before any device call.
set -u
exe=${1:-./qwen4_fast_amd}
err=$(mktemp)
trap 'rm -f "$err"' EXIT
fail=0

# check <name> <line|has> <stderr text> <engine args...>: exit 1, no signal, stderr has the text
check() {
  local name=$1 how=$2 msg=$3
  shift 3
  "$exe" "$@" > /dev/null 2> "$err"
  local rc=$? flag=-qF
  [ "$how" = line ] && flag=-qxF
  if [ "$rc" -ge 128 ]; then
    echo "FAIL $name: killed by signal $((rc - 128))"; fail=1
  elif [ "$rc" -ne 1 ]; then
    echo "FAIL $name: exit status $rc, want 1"; cat "$err"; fail=1
  elif ! grep $flag -- "$msg" "$err"; then
    echo "FAIL $name: stderr lacks: $msg"; cat "$err"; fail=1
  else
    echo "ok   $name"
  fi
}

check ple_io_ram     line 'ERROR: --ple-io ram is not available in this build' --ple-io ram
check pf_chunk_3000  line 'ERROR: --pf-chunk expects 256, 512, 1024, 2048, 4096 or 8192' --pf-chunk 3000
check pf_chunk_512   line 'ERROR: file not found: /nonexistent' --pf-chunk 512 --model /nonexistent
check snap_load      has  '/nonexistent' --snap-load /nonexistent
check trace_dir      has  '/proc/nonexistent/x' --trace /proc/nonexistent/x
exit $fail
