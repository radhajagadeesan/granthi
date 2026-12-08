"""artifact/golden_check.sh: the demo-golden contract.

Byte-compare everything outside the verified regions; inside them (the
optimized-realization blocks and the inline `[[N gates, optimized; ...]]`
count spans) require the strict oracle's verdict and the same number of
regions. An alternate VERIFIED realization or count passes; a missing
delimiter, an unverified header or a changed compiler emission fails.
"""
import os
import subprocess
import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
SCRIPT = os.path.join(ROOT, "artifact", "golden_check.sh")
BEGIN = ("--- optimized realization (machine-dependent gate choice; "
         "exact-unitary verified on this machine, exact_matrix, "
         "max |dU| = 2.989e-16 <= atol 1e-09, phase included; portfolio "
         "full_exact_cx_v2, pytket 2.11.0) ---")
END = "--- end optimized realization ---"


def demo_text(block_gates=8, block_body=("TK1 q[0]", "CX q[0, 2]"),
              summary_gates=8, verified_header=True, verified_span=True,
              end=True, emission="H q[0]"):
    hdr = BEGIN if verified_header else BEGIN.replace(
        "exact-unitary verified on this machine", "not verified")
    span = (f"[[{summary_gates} gates, optimized; exact-unitary verified on "
            f"this machine]]" if verified_span
            else f"[[{summary_gates} gates, optimized; unverified]]")
    lines = ["Part 1", "4 qubits, 1 gates", f"  {emission}", "  perm: [0, 1, 2, 3]",
             hdr, f"4 qubits, {block_gates} gates"]
    lines += [f"  {b}" for b in block_body]
    lines += ["  perm: [0, 1, 2, 3]"]
    if end:
        lines.append(END)
    lines.append(f"Demo: OK gates={span} wires=4")
    return "\n".join(lines) + "\n"


def run(tmp_path, committed, fresh):
    c, f = tmp_path / "c.output", tmp_path / "f.out"
    c.write_text(committed)
    f.write_text(fresh)
    r = subprocess.run(["bash", SCRIPT, str(c), str(f)], capture_output=True,
                       text=True)
    return r.returncode, r.stdout.strip()


def test_identical_outputs_pass(tmp_path):
    code, out = run(tmp_path, demo_text(), demo_text())
    assert (code, out) == (0, "GOLDEN-PASS")


def test_alternate_verified_realization_and_count_pass_with_a_note(tmp_path):
    """The failed runner printed 294 -> 295 and 57 -> 60: a different but
    verified realization. That passes, and the note names both numbers."""
    code, out = run(tmp_path, demo_text(block_gates=294, summary_gates=294),
                    demo_text(block_gates=295, summary_gates=295,
                              block_body=("TK1 q[1]", "CX q[0, 2]", "TK1 q[0]")))
    assert code == 0 and out.startswith("GOLDEN-PASS (OPT-REALIZATION-DIFFERS")
    assert "294 gates" in out and "295 gates" in out


def test_changed_compiler_emission_fails(tmp_path):
    code, out = run(tmp_path, demo_text(), demo_text(emission="S q[0]"))
    assert (code, out) == (1, "DIFF (FAIL)")


def test_missing_end_delimiter_fails(tmp_path):
    code, out = run(tmp_path, demo_text(), demo_text(end=False))
    assert code == 1 and out == "OPT-BLOCK-DELIMITER (FAIL)"


def test_unverified_block_header_fails(tmp_path):
    code, out = run(tmp_path, demo_text(), demo_text(verified_header=False))
    assert code == 1 and out == "OPT-UNVERIFIED 1/1 (FAIL)"


def test_unverified_inline_count_fails(tmp_path):
    code, out = run(tmp_path, demo_text(), demo_text(verified_span=False))
    assert code == 1 and out == "OPT-SPAN-MALFORMED 1/1 (FAIL)"


def test_verdict_in_the_payload_does_not_count(tmp_path):
    """Header without the verdict; the verified phrase appears on the first
    payload line instead. Only the header is the oracle's statement."""
    fresh = demo_text(verified_header=False).replace(
        "4 qubits, 8 gates\n  TK1 q[0]",
        "4 qubits, 8 gates exact-unitary verified on this machine\n  TK1 q[0]")
    assert "exact-unitary verified on this machine\n" in fresh
    code, out = run(tmp_path, demo_text(), fresh)
    assert code == 1 and out == "OPT-UNVERIFIED 1/1 (FAIL)"


def test_delimiters_out_of_order_fail(tmp_path):
    """Closing delimiter before the opening one: the counts match, but the
    block is unterminated."""
    good = demo_text()
    lines = good.splitlines()
    b, e = lines.index(BEGIN), lines.index(END)
    lines[b], lines[e] = lines[e], lines[b]
    fresh = "\n".join(lines) + "\n"
    assert fresh.count(BEGIN) == fresh.count(END) == 1
    code, out = run(tmp_path, good, fresh)
    assert code == 1 and out == "OPT-BLOCK-DELIMITER (FAIL)"


def test_malformed_count_span_fails(tmp_path):
    """A span carrying the verified phrase but not the gate-count format."""
    fresh = demo_text().replace(
        "[[8 gates, optimized; exact-unitary verified on this machine]]",
        "[[arbitrary text exact-unitary verified on this machine]]")
    assert "[[arbitrary text" in fresh
    code, out = run(tmp_path, demo_text(), fresh)
    assert code == 1 and out == "OPT-SPAN-MALFORMED 1/1 (FAIL)"


def test_missing_block_fails(tmp_path):
    committed = demo_text()
    fresh = "\n".join(l for l in committed.splitlines()
                      if not (l.startswith("--- ") or l.startswith("4 qubits, 8")
                              or l.startswith("  TK1") or l.startswith("  CX")))
    fresh = fresh.replace("  perm: [0, 1, 2, 3]\n  perm: [0, 1, 2, 3]",
                          "  perm: [0, 1, 2, 3]") + "\n"
    code, out = run(tmp_path, committed, fresh)
    assert code == 1 and out.endswith("(FAIL)")


def test_a_plain_count_is_byte_compared(tmp_path):
    """A deterministic count (no optimizer, or source fallback) is printed
    as plain digits and compared like any other byte."""
    plain = lambda n: f"4 qubits, 1 gates\n  H q[0]\n  perm: [0]\nDemo: OK gates={n}\n"
    assert run(tmp_path, plain(4), plain(4)) == (0, "GOLDEN-PASS")
    assert run(tmp_path, plain(4), plain(5)) == (1, "DIFF (FAIL)")
