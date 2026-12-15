#!/usr/bin/env bash
# selftest_amd command-line checks that need no GPU. Usage: test_selftest_cli.sh [path/to/selftest_amd]
set -u
exe="${1:-./selftest_amd}"
fail() { echo "FAIL: $*"; exit 1; }

out=$("$exe" --list); rc=$?
[ "$rc" -eq 0 ] || fail "--list exited $rc"
[ "$out" = "r0 r1 r1b r2 r3a r3b r4 r5 r11" ] || fail "--list printed: $out"

out=$("$exe" --check r99 2>&1); rc=$?
[ "$rc" -eq 2 ] || fail "--check r99 exited $rc"
case "$out" in *"unknown check"*) ;; *) fail "--check r99 printed: $out" ;; esac

out=$("$exe" --check r0 2>/dev/null); rc=$?
[ "$rc" -eq 1 ] || fail "--check r0 without a device exited $rc"
[ "$(printf '%s\n' "$out" | wc -l)" -eq 1 ] || fail "--check r0 printed more than one line: $out"
printf '%s\n' "$out" | python3 -c '
import json, sys
d = json.loads(sys.stdin.read())
assert d["check"] == "R0" and d["pass"] is False and isinstance(d["metrics"], dict), d
assert isinstance(d["note"], str) and d["note"], d
' || fail "--check r0 line: $out"
case "$out" in *'"pass": false'*) ;; *) fail "--check r0 line lacks \"pass\": false: $out" ;; esac

out=$("$exe" --check r1b --minutes 0 2>&1); rc=$?
[ "$rc" -eq 2 ] || fail "--minutes 0 exited $rc"
case "$out" in *"--minutes must be at least 1"*) ;; *) fail "--minutes 0 printed: $out" ;; esac

echo "selftest CLI: 4 cases OK"
