#!/usr/bin/env bash
# Compare one demo's fresh output against its committed golden.
#
#   artifact/golden_check.sh <committed.output> <fresh.out>
#
# Prints ONE outcome token on stdout, optionally followed by " (note)":
#   GOLDEN-PASS                      everything checked out
#   GOLDEN-PASS (OPT-REALIZATION-DIFFERS: ...)
#                                    passed; an optimized block or count
#                                    differs from the committed one (a
#                                    verified alternate realization)
#   DIFF (FAIL)                      the compiler emission (everything
#                                    outside the verified regions) differs
#   OPT-BLOCK-DELIMITER (FAIL)       begin/end delimiters do not pair up IN
#                                    ORDER (every begin closed by the next
#                                    end, none unterminated, no stray end)
#   OPT-BLOCK-COUNT a->b (FAIL)      different number of optimized blocks
#   OPT-UNVERIFIED k/n (FAIL)        a block HEADER lacks the oracle verdict
#                                    (a verdict in the payload does not count)
#   OPT-SPAN-COUNT a->b (FAIL)       different number of inline count spans
#   OPT-SPAN-MALFORMED k/n (FAIL)    an inline count span is not exactly
#                                    `[[N gates, optimized; <verdict>]]`
# Exit status: 0 on either GOLDEN-PASS form, 1 otherwise.
#
# The verified regions are produced by ocaml/bridge.py:
#   * an optimized-realization BLOCK: a line starting with OPT_BEGIN (its
#     header, ending with the strict oracle's verdict) up to the OPT_END
#     line, holding the optimizer's selected circuit;
#   * an inline gate-count SPAN `[[N gates, optimized; <verdict>]]` where a
#     demo quotes the optimized count in its own summary line.
# Their gate realizations are machine-dependent (pytket synthesis resolves
# floating-point ties per CPU), so they are checked by their recorded
# verdict, not by bytes; everything else is byte-compared.

set -u

committed="$1"
fresh="$2"

OPT_BEGIN="--- optimized realization (machine-dependent gate choice; "
OPT_END="--- end optimized realization ---"
OPT_VERIFIED="exact-unitary verified on this machine"
SPAN_RE='\[\[[^]]*\]\]'
SPAN_VALID_RE="^\[\[[0-9]+ gates, optimized; ${OPT_VERIFIED}\]\]\$"

# Everything outside the verified regions, with inline spans blanked.
strip_verified() {
    awk -v b="$OPT_BEGIN" -v e="$OPT_END" '
        index($0, b) == 1 { skip = 1; next }
        $0 == e           { skip = 0; next }
        !skip             { print }
    ' "$1" | sed -E "s/${SPAN_RE}/[[span]]/g"
}

# One line per block: "<header>|<gate-count line>".
opt_blocks() {
    awk -v b="$OPT_BEGIN" -v e="$OPT_END" '
        index($0, b) == 1 { hdr = $0; want = 1; next }
        want == 1         { print hdr "|" $0; want = 0; next }
        $0 == e           { next }
    ' "$1"
}

# One line per inline span.
opt_spans() {
    grep -o -E "$SPAN_RE" "$1" || true
}

count_lines() { awk 'END { print NR }'; }

# Delimiters must alternate begin, end, begin, end ... and close by EOF.
delimiters_paired() {
    awk -v b="$OPT_BEGIN" -v e="$OPT_END" '
        index($0, b) == 1 { if (open) bad = 1; open = 1; next }
        $0 == e           { if (!open) bad = 1; open = 0; next }
        END { exit (bad || open) ? 1 : 0 }
    ' "$1"
}
for f in "$committed" "$fresh"; do
    if ! delimiters_paired "$f"; then
        echo "OPT-BLOCK-DELIMITER (FAIL)"
        exit 1
    fi
done

if ! diff -q <(strip_verified "$committed") <(strip_verified "$fresh") >/dev/null 2>&1; then
    echo "DIFF (FAIL)"
    exit 1
fi

n_committed=$(opt_blocks "$committed" | count_lines)
n_fresh=$(opt_blocks "$fresh" | count_lines)
if [ "$n_committed" -ne "$n_fresh" ]; then
    echo "OPT-BLOCK-COUNT $n_committed->$n_fresh (FAIL)"
    exit 1
fi
# The verdict must be in the HEADER (field 1), never in the payload.
n_verified=$(opt_blocks "$fresh" | cut -d'|' -f1 | grep -c -F -- "$OPT_VERIFIED" || true)
if [ "$n_verified" -ne "$n_fresh" ]; then
    echo "OPT-UNVERIFIED $((n_fresh - n_verified))/$n_fresh (FAIL)"
    exit 1
fi

s_committed=$(opt_spans "$committed" | count_lines)
s_fresh=$(opt_spans "$fresh" | count_lines)
if [ "$s_committed" -ne "$s_fresh" ]; then
    echo "OPT-SPAN-COUNT $s_committed->$s_fresh (FAIL)"
    exit 1
fi
# Every span must have the full gate-count format, verdict included.
s_valid=$(opt_spans "$fresh" | grep -c -E -- "$SPAN_VALID_RE" || true)
if [ "$s_valid" -ne "$s_fresh" ]; then
    echo "OPT-SPAN-MALFORMED $((s_fresh - s_valid))/$s_fresh (FAIL)"
    exit 1
fi

# Realization differences are information, not failures.
note=""
blocks_note=$(paste -d'~' \
    <(opt_blocks "$committed" | cut -d'|' -f2) \
    <(opt_blocks "$fresh" | cut -d'|' -f2) \
    | awk -F'~' '$1 != $2 { printf "%s[block committed: %s | here: %s]", sep, $1, $2; sep="; " }')
spans_note=$(paste -d'~' <(opt_spans "$committed") <(opt_spans "$fresh") \
    | awk -F'~' '$1 != $2 { printf "%s[count committed: %s | here: %s]", sep, $1, $2; sep="; " }')
if [ -n "$blocks_note$spans_note" ]; then
    sep=""
    [ -n "$blocks_note" ] && [ -n "$spans_note" ] && sep="; "
    note=" (OPT-REALIZATION-DIFFERS: ${blocks_note}${sep}${spans_note})"
fi
echo "GOLDEN-PASS$note"
exit 0
