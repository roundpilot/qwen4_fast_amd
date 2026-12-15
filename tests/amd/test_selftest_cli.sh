#!/usr/bin/env bash
# selftest_amd command-line checks that need no GPU. Usage: test_selftest_cli.sh [path/to/selftest_amd]
set -u
exe="${1:-./selftest_amd}"
n=0 errs=0
fail() { echo "FAIL: $*"; errs=$((errs + 1)); }

# bad <name> <text> <args...>: exit 2 and the output has the text
bad() {
  local name=$1 msg=$2 out rc
  shift 2
  n=$((n + 1))
  out=$("$exe" "$@" 2>&1); rc=$?
  [ "$rc" -eq 2 ] || { fail "$name exited $rc: $out"; return; }
  case "$out" in *"$msg"*) ;; *) fail "$name printed: $out" ;; esac
}

n=$((n + 1))
out=$("$exe" --list); rc=$?
[ "$rc" -eq 0 ] || fail "--list exited $rc"
[ "$out" = "r0 r1 r1b r2 r3a r3b r4 r5 r5n r11 r11c" ] || fail "--list printed: $out"

bad unknown_check "unknown check" --check r99

n=$((n + 1))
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

# with no device every other check is refused, record-only r1 included, and the exit status is 1
n=$((n + 1))
out=$("$exe" --check r0,r5,r1 2>/dev/null); rc=$?
[ "$rc" -eq 1 ] || fail "--check r0,r5,r1 without a device exited $rc"
printf '%s\n' "$out" | python3 -c '
import json, sys
d = [json.loads(l) for l in sys.stdin.read().splitlines()]
assert [x["check"] for x in d] == ["R0", "R5", "R1"], d
for x in d[1:]:
    assert x["pass"] is False and x["note"] == "refused: " + d[0]["note"], x
' || fail "--check r0,r5,r1 lines: $out"

# the new checks are refused the same way
n=$((n + 1))
out=$("$exe" --check r0,r5n,r11c 2>/dev/null); rc=$?
[ "$rc" -eq 1 ] || fail "--check r0,r5n,r11c without a device exited $rc"
printf '%s\n' "$out" | python3 -c '
import json, sys
d = [json.loads(l) for l in sys.stdin.read().splitlines()]
assert [x["check"] for x in d] == ["R0", "R5n", "R11c"], d
for x in d[1:]:
    assert x["pass"] is False and x["note"] == "refused: " + d[0]["note"], x
' || fail "--check r0,r5n,r11c lines: $out"

for v in '' abc 0 1441 4294967297 ' 5' +5 5m; do
  bad "--minutes '$v'" "--minutes expects an integer from 1 to 1440" --check r1b --minutes "$v"
done
for v in '' 0 1000001 abc 1,,2 ' 4' 4,; do
  bad "--workgroups '$v'" "--workgroups expects integers from 1 to 1000000" --check r1b --workgroups "$v"
done
bad minutes_no_value    "usage:" --check r1b --minutes
bad workgroups_no_value "usage:" --check r1b --workgroups
bad check_no_value      "usage:" --check

[ "$errs" -eq 0 ] || { echo "selftest CLI: $errs of $n cases failed"; exit 1; }
echo "selftest CLI: $n cases OK"
