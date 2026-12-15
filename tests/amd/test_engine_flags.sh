#!/usr/bin/env bash
# Argument checks of the gfx1100 engine; every case fails before any device call.
set -u
exe=${1:-./qwen4_fast_amd}
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
err=$tmp/err
: > "$tmp/m"  # any existing file passes the model, PLE and drafter file checks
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

# snap <path> <kv_mode> <cur_pos> <df_ctx_len>: snapshot for max_seq 65536 with one df_ctx_len section
snap() {
  python3 - "$@" <<'EOF'
import struct, sys
path, kv, cur, dcl = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
data = struct.pack("<i", dcl)
h = 0xcbf29ce484222325
for b in data:
    h = ((h ^ b) * 0x100000001b3) & (2**64 - 1)
hdr = (b"Q4SNAP01" + struct.pack("<IIQQI", 1, kv, cur, 65536, 1)).ljust(64, b"\0")
ent = b"df_ctx_len".ljust(24, b"\0") + struct.pack("<QQQ", 128, len(data), h)
with open(path, "wb") as f:
    f.write((hdr + ent).ljust(128, b"\0") + data)
EOF
}

check ple_io_ram      line 'ERROR: --ple-io ram is not available in this build' --ple-io ram
check pf_chunk_3000   line 'ERROR: --pf-chunk expects 256, 512, 1024, 2048, 4096 or 8192' --pf-chunk 3000
check pf_chunk_512    line 'ERROR: file not found: /nonexistent' --pf-chunk 512 --model /nonexistent
check snap_load       has  '/nonexistent' --snap-load /nonexistent
check trace_dir       has  '/proc/nonexistent/x' --trace /proc/nonexistent/x --model "$tmp/m" --ple-gguf "$tmp/m"
check tree_dir        has  '/proc/nonexistent/x' --trace-tree /proc/nonexistent/x --model "$tmp/m" --ple-gguf "$tmp/m"
check tree_greedy     line 'ERROR: --trace-tree needs greedy decoding' --trace-tree "$tmp" --temp 0.7

check model_empty     line 'ERROR: --model needs a path' --model '' --ple-gguf "$tmp/m"
check ple_no_value    line 'ERROR: --ple-gguf needs a path' --model "$tmp/m" --ple-gguf

check trace_u_alone   line 'ERROR: --trace-u and --trace-layers-step need --trace' --trace-u
check layers_alone    line 'ERROR: --trace-u and --trace-layers-step need --trace' --trace-layers-step 0
check router_needs_u  line 'ERROR: --trace-router needs --trace-u' --trace "$tmp" --trace-router
check tree_ex_no_u    line 'ERROR: --trace-tree-experts needs --trace-tree, --trace and --trace-u' \
  --trace-tree "$tmp" --trace "$tmp" --trace-tree-experts
check tree_ex_no_tree line 'ERROR: --trace-tree-experts needs --trace-tree, --trace and --trace-u' \
  --trace "$tmp" --trace-u --trace-tree-experts
check idx_elide       line 'ERROR: --dump-idx cannot be used with --pf-elide-last' --pf-elide-last --dump-idx "$tmp"
check idx_at_text     line 'ERROR: --dump-idx-at expects comma-separated non-negative integers' --dump-idx-at 65536,x
check idx_at_trailing line 'ERROR: --dump-idx-at expects comma-separated non-negative integers' --dump-idx-at 65536,
check elide_profile   line 'ERROR: --pf-elide-last cannot be used with --dump-expert-profile' --pf-elide-last --dump-expert-profile "$tmp/p"
check elide_logits    line 'ERROR: --pf-elide-last cannot be used with --dump-logits' --pf-elide-last --dump-logits "$tmp/l"
check elide_layers    line 'ERROR: --pf-elide-last cannot be used with --trace-layers-step' --pf-elide-last --trace "$tmp" --trace-layers-step 0
check elide_model     line 'ERROR: file not found: /nonexistent' --pf-elide-last --model /nonexistent
check snap_save_alone line 'ERROR: --snap-save and --snap-at go together' --snap-save "$tmp/s.q4snap"
check snap_at_alone   line 'ERROR: --snap-save and --snap-at go together' --snap-at 4
check snap_at_neg     line 'ERROR: --snap-at expects a non-negative integer' --snap-at -1
check snap_at_text    line 'ERROR: --snap-at expects a non-negative integer' --snap-at 4x
check snap_at_big     line 'ERROR: --snap-at expects a non-negative integer' --snap-at 2147483648
check layers_text     line 'ERROR: --trace-layers-step expects a non-negative integer' --trace-layers-step abc
check layers_no_value line 'ERROR: --trace-layers-step expects a non-negative integer' --trace-layers-step

check snap_serve      line 'ERROR: --snap-load does not work with --serve-stdin' --snap-load /nonexistent --serve-stdin
snap "$tmp/kv2.q4snap" 2 8 8
check snap_header     line 'ERROR: snapshot has kv_mode 2, max_seq 65536; this run has kv_mode 1, max_seq 65536' \
  --snap-load "$tmp/kv2.q4snap"
snap "$tmp/dcl0.q4snap" 1 8 0
check snap_df_stale   line "ERROR: $tmp/dcl0.q4snap: df_ctx_len 0 does not match cur_pos 8" \
  --snap-load "$tmp/dcl0.q4snap" --dflash "$tmp/m"
check snap_df_nospec  line 'ERROR: file not found: /nonexistent' \
  --snap-load "$tmp/dcl0.q4snap" --dflash "$tmp/m" --mode nospec --model /nonexistent

mkdir "$tmp/tr"
echo keep > "$tmp/tr/steps.jsonl"
check trace_kept      line 'ERROR: file not found: /nonexistent' --trace "$tmp/tr" --model /nonexistent
[ "$(cat "$tmp/tr/steps.jsonl")" = keep ] || { echo "FAIL trace_kept: steps.jsonl was truncated"; fail=1; }

mkdir "$tmp/tt"
echo keep > "$tmp/tt/tree.jsonl"
check tree_kept       line 'ERROR: file not found: /nonexistent' --trace-tree "$tmp/tt" --model /nonexistent
[ "$(cat "$tmp/tt/tree.jsonl")" = keep ] || { echo "FAIL tree_kept: tree.jsonl was truncated"; fail=1; }

# the dump directory is checked after the model files and before steps.jsonl is opened
mkdir "$tmp/ti"
echo keep > "$tmp/ti/steps.jsonl"
check idx_dir         line 'ERROR: not a directory: /proc/nonexistent/x' \
  --dump-idx /proc/nonexistent/x --trace "$tmp/ti" --model "$tmp/m" --ple-gguf "$tmp/m"
[ "$(cat "$tmp/ti/steps.jsonl")" = keep ] || { echo "FAIL idx_dir: steps.jsonl was truncated"; fail=1; }

# --caps exits 0, so it is checked outside check()
"$exe" --caps > "$tmp/caps" 2> "$err"
rc=$?
if [ "$rc" -ne 0 ] || ! printf 'AMD_CAPS trace-tree trace-router pf-elide-last pf-head tree-experts dump-idx\n' | cmp -s - "$tmp/caps"; then
  echo "FAIL caps: exit status $rc, stdout:"; cat "$tmp/caps" "$err"; fail=1
else
  echo "ok   caps"
fi
exit $fail
