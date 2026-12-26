"""An eager lambda operand of an abstract head is placed on the head's
recorded domain ports.

`λ(y, b, x, r). (case b {x | x}, r (λt. CX(y, t)))` with
`r : (Q ⊸ Q ⊗ Q) ⊸ Q`. The operand is a function VALUE handed to `r`: it
must be realized on r's own domain slot -- the question line r sends is the
operand's input `t`, the answer positions its output -- with its captured
context `y` carried separately. Before the fix the eager lambda took the
wires at the operand's current offset; after the coherent block that offset
held r's own result wire, and the compiler either refused
(`route r_1^-: wire placed twice`) or, when the chart happened to balance,
accepted the term and put the CX on r's operand OUTPUT wire (wire 4 here) --
a silently wrong circuit. The fix targets the operand INPUT wire (3).

Oracle: the gate list is exactly one CX on (y, r's question line), and the
full operator is that CX followed by routing only, with the complete output
routing pinned: the result `((b, x), r's answer)` at the result positions,
with the two outputs of the CX delivered to r's two answer ports. The
other positions carry the displaced neutral lines, in both routing modes.
"""

import numpy as np
import pytest

from compile.to_pytket import compile
from lang.terms import CX, Apply, Arrow, Lam, Pair, Seq, Var
from lang.types import Q, Ten
from test_continuation_lowering import (
    ATOL, CX_M, MODES, TAG, _data_program, embed, full, perm_matrix, source_case,
)

q = Q()
qq = Ten(q, q)
R = Arrow(Arrow(q, qq), q)

# input layout of the data program: y=0, b=1, x=2, r=(3: question, 4-5:
# answer slot, 6: result); 7-9 are the fresh lines of the register
Y, B, X, R_Q, R_A1, R_A2, R_OUT = range(7)
# Each connection exchanges a source with its consumer's neutral port:
# y and the question go to R_A1 and R_A2, while B, X, R_OUT go to 7,8,9.
ROUTING = [R_A1, 7, 8, R_A2, Y, R_Q, 9, B, X, R_OUT]


def _program():
    lam = Lam("t", q, qq, Seq(Pair(Var("y", q), Var("t", q)), CX(0, 1, qq)))
    case_xx = source_case([("x", q)], "b", [lambda v: v, lambda v: v], q)
    return _data_program(["y", "b", "x", "r"], [q, TAG, q, R],
                         Pair(case_xx, Apply(Var("r", R), lam)))


def _gates(r):
    return [(c.op.get_name(), [w.index[0] for w in c.qubits])
            for c in r.circuit.get_commands() if c.op.get_name() != "SWAP"]


@pytest.mark.parametrize("materialize", MODES)
def test_the_cx_targets_the_operand_input_wire(materialize):
    r = compile(_program(), materialize=materialize)
    assert r.circuit.n_qubits == 10
    assert _gates(r) == [("CX", [Y, R_Q])]


@pytest.mark.parametrize("materialize", MODES)
def test_full_operator_is_the_cx_and_the_pinned_routing(materialize):
    r = compile(_program(), materialize=materialize)
    expected = perm_matrix(ROUTING) @ embed(10, CX_M, [Y, R_Q])
    np.testing.assert_allclose(full(r), expected, atol=ATOL, rtol=0)


@pytest.mark.parametrize("materialize", MODES)
def test_operand_first_in_the_pair(materialize):
    # the operand's slot now holds the case's inputs instead of r's result
    lam = Lam("t", q, qq, Seq(Pair(Var("y", q), Var("t", q)), CX(0, 1, qq)))
    case_xx = source_case([("x", q)], "b", [lambda v: v, lambda v: v], q)
    program = _data_program(["y", "b", "x", "r"], [q, TAG, q, R],
                            Pair(Apply(Var("r", R), lam), case_xx))
    r = compile(program, materialize=materialize)
    assert _gates(r) == [("CX", [Y, R_Q])]
    U = full(r)
    P = U @ embed(10, CX_M, [Y, R_Q]).conj().T
    # routing only after the CX: P is a permutation matrix
    assert np.allclose(np.abs(P).sum(axis=0), 1, atol=ATOL)
    assert np.allclose(np.abs(P).sum(axis=1), 1, atol=ATOL)
    assert np.allclose(P @ P.conj().T, np.eye(P.shape[0]), atol=ATOL)
