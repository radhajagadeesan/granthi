#!/usr/bin/env bash
# Full reproduction driver for Granthi v1.0.x.
#
# Covers the complete verification surface:
#   1. dune build
#   2. dune runtest --force  (all OCaml suites: unit/property tests, the
#      frontend compile-pass/reject harness, the 33-row Source counterpart
#      coverage harness, datatype invariants, compiled doc examples)
#   3. EVERY demo listed in ocaml/demos/manifest.tsv:
#        - a `golden` demo must run AND byte-match its committed
#          ocaml/demos/<name>.output  → GOLDEN-PASS
#          The byte comparison covers everything EXCEPT the delimited
#          "optimized realization" blocks (see OPT_BEGIN/OPT_END below):
#          those print the output optimizer's selected circuit, whose
#          gate realization is machine-dependent (pytket synthesis breaks
#          floating-point ties differently on different CPUs) even though
#          its unitary is exact.  For those blocks the check is semantic:
#          the fresh output must carry the same number of blocks, and
#          every block header must state that the strict exact-unitary
#          oracle verified the printed circuit ON THIS MACHINE.  A block
#          whose gate count differs from the committed one is reported
#          as information (OPT-REALIZATION-DIFFERS), not as a failure.
#        - a `none` demo (intentional no-fixture dump) must run cleanly
#          → NO-FIXTURE-OK
#        - a `golden` demo whose .output file is MISSING is a FAILURE
#          (missing goldens must not pass silently)
#   4. The full Python regression suite.
#
# Exit code: 0 only if every category above succeeds; otherwise the
# number of failures (min 1).

set -uo pipefail

cd "$(dirname "$0")/.."
ROOT="$(pwd)"
RESULTS="$ROOT/artifact/results"
mkdir -p "$RESULTS"

if command -v opam >/dev/null 2>&1; then
    eval "$(opam env)"
fi

export PYTHONPATH="$ROOT/python/src${PYTHONPATH:+:$PYTHONPATH}"

MANIFEST="$ROOT/ocaml/demos/manifest.tsv"

# Delimiters printed by ocaml/bridge.py around an optimized-realization
# block (OPTIMIZED_BLOCK_BEGIN is a line PREFIX; OPTIMIZED_BLOCK_END is a
# whole line).  The verified phrase is what the bridge prints only when the
# strict oracle actually accepted the selected circuit.
OPT_BEGIN="--- optimized realization (machine-dependent gate choice; "
OPT_END="--- end optimized realization ---"
OPT_VERIFIED="exact-unitary verified on this machine"

# Everything outside the optimized blocks: the byte-compared part.
strip_opt_blocks() {
    awk -v b="$OPT_BEGIN" -v e="$OPT_END" '
        index($0, b) == 1 { skip = 1; next }
        $0 == e           { skip = 0; next }
        !skip             { print }
    ' "$1"
}

# One line per optimized block: "<header>|<gate-count line>".
opt_blocks() {
    awk -v b="$OPT_BEGIN" -v e="$OPT_END" '
        index($0, b) == 1 { hdr = $0; want = 1; next }
        want == 1         { print hdr "|" $0; want = 0; next }
        $0 == e           { next }
    ' "$1"
}

opt_info=0

pass_golden=0
pass_nofixture=0
fail=0

hr() { printf '%s\n' "----------------------------------------------------------------"; }

echo "=========================================================="
echo "  Granthi — full reproduction (v1.0.x verification surface)"
echo "=========================================================="
echo "Working directory: $ROOT"
echo "Results directory: $RESULTS"
echo ""

# --- 1. build ---------------------------------------------------------------
echo "[1] dune build"
if ! (cd ocaml && dune build) 2>&1 | tee "$RESULTS/_dune_build.log" >/dev/null; then
    echo "  dune build FAILED. Aborting; see $RESULTS/_dune_build.log"
    exit 99
fi
echo "  ok"
echo ""

# --- 2. complete OCaml test surface ----------------------------------------
echo "[2] dune runtest --force  (unit suites + frontend harness + counterparts)"
if ! (cd ocaml && dune runtest --force) 2>&1 | tee "$RESULTS/_dune_test.log" >/dev/null; then
    printf '  %-34s  %s\n' "dune runtest" "FAIL"
    echo "  see $RESULTS/_dune_test.log"
    fail=$((fail + 1))
else
    printf '  %-34s  %s\n' "dune runtest" "PASS"
fi
echo ""

# --- 3. every demo in the manifest ------------------------------------------
if [ ! -f "$MANIFEST" ]; then
    echo "manifest missing: $MANIFEST"
    exit 99
fi

echo "[3] demo battery (all rows of ocaml/demos/manifest.tsv)"
printf '  %-32s  %s\n' "DEMO" "OUTCOME"
hr

# Skip the header line; fields are tab-separated: executable, classification,
# fixture, note.
while IFS=$'\t' read -r demo _classification fixture _note; do
    [ "$demo" = "executable" ] && continue
    [ -z "$demo" ] && continue

    committed="ocaml/demos/${demo}.output"
    fresh="$RESULTS/${demo}.out"

    if ! (cd ocaml && dune exec "demos/${demo}.exe") >"$fresh" 2>&1; then
        printf '  %-32s  %s\n' "$demo" "RUNTIME-ERROR"
        fail=$((fail + 1))
        continue
    fi

    case "$fixture" in
        golden)
            if [ ! -f "$committed" ]; then
                printf '  %-32s  %s\n' "$demo" "MISSING-GOLDEN (FAIL)"
                fail=$((fail + 1))
            elif ! diff -q <(strip_opt_blocks "$committed") \
                           <(strip_opt_blocks "$fresh") >/dev/null 2>&1; then
                printf '  %-32s  %s\n' "$demo" "DIFF (FAIL)"
                fail=$((fail + 1))
            else
                # The compiler emission matched byte-for-byte.  Now the
                # optimized blocks: same count, and every fresh block
                # verified on this machine.
                n_committed=$(opt_blocks "$committed" | wc -l)
                n_fresh=$(opt_blocks "$fresh" | wc -l)
                n_verified=$(opt_blocks "$fresh" | grep -c -F -- "$OPT_VERIFIED" || true)
                if [ "$n_committed" -ne "$n_fresh" ]; then
                    printf '  %-32s  %s\n' "$demo" \
                        "OPT-BLOCK-COUNT $n_committed->$n_fresh (FAIL)"
                    fail=$((fail + 1))
                elif [ "$n_verified" -ne "$n_fresh" ]; then
                    printf '  %-32s  %s\n' "$demo" \
                        "OPT-UNVERIFIED $((n_fresh - n_verified))/$n_fresh (FAIL)"
                    fail=$((fail + 1))
                else
                    # Realization differences are information, not failures:
                    # compare the gate-count line of each block in order.
                    realization_note=""
                    if ! diff -q <(opt_blocks "$committed" | cut -d'|' -f2) \
                                 <(opt_blocks "$fresh" | cut -d'|' -f2) >/dev/null 2>&1; then
                        realization_note=" (OPT-REALIZATION-DIFFERS: $(paste -d'~' \
                            <(opt_blocks "$committed" | cut -d'|' -f2) \
                            <(opt_blocks "$fresh" | cut -d'|' -f2) \
                            | awk -F'~' '$1 != $2 { printf "%s[committed: %s | here: %s]", sep, $1, $2; sep="; " }'))"
                        opt_info=$((opt_info + 1))
                    fi
                    printf '  %-32s  %s%s\n' "$demo" "GOLDEN-PASS" "$realization_note"
                    pass_golden=$((pass_golden + 1))
                fi
            fi
            ;;
        none)
            printf '  %-32s  %s\n' "$demo" "NO-FIXTURE-OK"
            pass_nofixture=$((pass_nofixture + 1))
            ;;
        *)
            printf '  %-32s  %s\n' "$demo" "UNKNOWN-FIXTURE-KIND '$fixture' (FAIL)"
            fail=$((fail + 1))
            ;;
    esac
done < "$MANIFEST"

hr
echo ""

# --- 4. Python regression suite ---------------------------------------------
echo "[4] pytest -q --run-optimization python/tests"
if pytest -q --run-optimization python/tests >"$RESULTS/_pytest.log" 2>&1; then
    printf '  %-34s  %s\n' "pytest suite" "PASS"
else
    printf '  %-34s  %s\n' "pytest suite" "FAIL"
    echo "  see $RESULTS/_pytest.log"
    fail=$((fail + 1))
fi
echo ""

# --- Summary -----------------------------------------------------------------
echo "=========================================================="
printf 'Summary: %d golden demos passed (compiler emission byte-identical, optimized blocks verified), %d intentional no-fixture dumps ran, %d failures\n' \
    "$pass_golden" "$pass_nofixture" "$fail"
if [ "$opt_info" -gt 0 ]; then
    printf 'Note: %d demo(s) printed a different (exact, verified) gate realization of an optimized circuit than the committed golden; see OPT-REALIZATION-DIFFERS above.\n' "$opt_info"
fi
echo "Expected baseline: 31 golden, 2 no-fixture, 0 failures."
echo "=========================================================="

if [ "$fail" -eq 0 ] && [ "$pass_golden" -eq 31 ] && [ "$pass_nofixture" -eq 2 ]; then
    echo "Full reproduction succeeded."
    exit 0
fi
if [ "$fail" -eq 0 ]; then
    # Everything ran, but the category counts moved (e.g., a demo was added).
    # Surface it rather than silently passing.
    echo "Category counts differ from the expected baseline; inspect above."
    exit 1
fi
echo "See $RESULTS/ for per-demo output."
exit "$fail"
