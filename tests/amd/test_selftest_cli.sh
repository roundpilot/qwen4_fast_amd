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
[ "$out" = "r0 r1 r1b r1m r2 r3a r3b r4 r5 r5n r11 r11c r12 dot2 cgemm primeq handoff ntload phase iu4ord hwid paging" ] ||
  fail "--list printed: $out"

bad unknown_check "unknown check" --check r99
bad coissue_gone  "unknown check" --check coissue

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

# the registry's checks with no device: R0, then a stub's "not built" or a built check's refusal; r* names keep the R label
# a task that builds a check deletes its own line from stubs (blank lines keep parallel deletions from conflicting)
stubs=(

  r12

  dot2

  cgemm

  primeq

  handoff

  ntload

  phase

  iu4ord

  hwid

  paging
)
for name in r1m r12 dot2 cgemm primeq handoff ntload phase iu4ord hwid paging; do
  case " ${stubs[*]} " in *" $name "*) want="not built" ;; *) want="refused" ;; esac
  n=$((n + 1))
  out=$("$exe" --check "r0,$name" --allow-overcommit 2>/dev/null); rc=$?
  [ "$rc" -eq 1 ] || fail "--check r0,$name without a device exited $rc"
  printf '%s\n' "$out" | python3 -c '
import json, sys
name, want = sys.argv[1:]
d = [json.loads(l) for l in sys.stdin.read().splitlines()]
assert [x["check"] for x in d] == ["R0", "R" + name[1:] if name[0] == "r" else name], d
assert d[0]["pass"] is False and d[1]["pass"] is False and d[1]["metrics"] == {}, d
assert d[1]["note"] == ("not built" if want == "not built" else "refused: " + d[0]["note"]), d[1]
' "$name" "$want" || fail "--check r0,$name lines (want $want): $out"
done

# paging needs the flag: without it the line is refused before the device is asked
n=$((n + 1))
out=$("$exe" --check paging 2>/dev/null); rc=$?
[ "$rc" -eq 1 ] || fail "--check paging without the flag exited $rc"
printf '%s\n' "$out" | python3 -c '
import json, sys
d = [json.loads(l) for l in sys.stdin.read().splitlines()]
assert len(d) == 1 and d[0]["check"] == "paging" and d[0]["pass"] is False, d
assert d[0]["note"] == "needs --allow-overcommit" and d[0]["metrics"] == {}, d
' || fail "--check paging lines: $out"

# the new options accept their bounds; --table and --table-mib are alternatives
for opts in "--table-mib 64 --hold-mib 0" "--table some.gguf --hold-mib 65536"; do
  n=$((n + 1))
  out=$("$exe" --check r0,r1m $opts --paging-from-mib 1024 --paging-to-mib 1025 --allow-overcommit 2>&1); rc=$?
  [ "$rc" -eq 1 ] || fail "new options at their bounds ($opts) exited $rc: $out"
  [ "$(printf '%s\n' "$out" | wc -l)" -eq 2 ] || fail "new options at their bounds ($opts) printed: $out"
done

for v in '' abc 0 1 63 4294967297 ' 64' +64 64m; do
  bad "--table-mib '$v'" "--table-mib expects an integer of at least 64" --check r1m --table-mib "$v"
done
for o in --paging-from-mib --paging-to-mib; do
  for v in '' abc 0 1023 4294967297 ' 2048' +2048 2048m; do
    bad "$o '$v'" "$o expects an integer of at least 1024" --check paging "$o" "$v"
  done
done
bad paging_from_eq_to  "--paging-from-mib must be below --paging-to-mib" --check paging --paging-from-mib 20000 --paging-to-mib 20000
bad paging_from_gt_to  "--paging-from-mib must be below --paging-to-mib" --check paging --paging-from-mib 30000
bad paging_to_eq_from  "--paging-from-mib must be below --paging-to-mib" --check paging --paging-to-mib 19456
bad table_empty        "--table expects a file path" --check r1m --table ''
bad table_and_mib      "use --table or --table-mib, not both" --check r1m --table a --table-mib 64
bad table_mib_and_file "use --table or --table-mib, not both" --check r1m --table-mib 64 --table a
for v in '' abc -1 65537 4294967297 ' 5' +5 5m; do
  bad "--hold-mib '$v'" "--hold-mib expects an integer from 0 to 65536" --check r1m --hold-mib "$v"
done

# r1m: --minutes is checked as for r1b; with no device a missing --table is refused, never opened or created
bad r1m_minutes_0 "--minutes expects an integer from 1 to 1440" --check r1m --minutes 0
n=$((n + 1)); out=$("$exe" --check r1m --minutes 1 --table /nonexistent 2>/dev/null); rc=$?
[ "$rc" -eq 1 ] && [ ! -e /nonexistent ] && case "$out" in '{"check": "R1m", "pass": false, "metrics": {}, "note": "refused: '*) ;; *) false ;; esac || fail "r1m with a missing table: rc $rc: $out"

for v in '' abc 0 1441 4294967297 ' 5' +5 5m; do
  bad "--minutes '$v'" "--minutes expects an integer from 1 to 1440" --check r1b --minutes "$v"
done
for v in '' 0 1000001 abc 1,,2 ' 4' 4,; do
  bad "--workgroups '$v'" "--workgroups expects integers from 1 to 1000000" --check r1b --workgroups "$v"
done
bad minutes_no_value    "usage:" --check r1b --minutes
bad workgroups_no_value "usage:" --check r1b --workgroups
bad check_no_value      "usage:" --check
bad table_no_value      "usage:" --check r1m --table
bad table_mib_no_value  "usage:" --check r1m --table-mib
bad hold_mib_no_value   "usage:" --check r1m --hold-mib
bad paging_from_no_value "usage:" --check paging --paging-from-mib
bad paging_to_no_value  "usage:" --check paging --paging-to-mib

[ "$errs" -eq 0 ] || { echo "selftest CLI: $errs of $n cases failed"; exit 1; }
echo "selftest CLI: $n cases OK"
