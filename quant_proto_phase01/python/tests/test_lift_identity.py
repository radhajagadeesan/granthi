"""Cut identity of lifted frame-default faces.

`λ(x, y, a, b). ((λt. CX(x, t)) a, (λt. CX(y, t)) b)`: both applications
β-reduce correctly, and each premise's frame-default chart is lifted into
the pair's register (`frames._lift_chart`). The lifted factor's id must be
the identity of the cut it re-presents (the port's origin cut), not the
display label the two premises share (`(Q ⊗ Q)=frame@cut`): with the label
as id the pair saw one presenter twice and correctly refused
(`par egress: result faces repeat a presenter`). The duplicate check stays;
the ids are now distinct.

Oracle: the exact full matrix, built from the gates alone -- CX(x, a) and
CX(y, b) on their input wires, the result ordered (x, a, y, b) -- in both
permutation modes.
"""

import numpy as np
import pytest

from compile.to_pytket import compile
from lang.terms import CX, Apply, Lam, Pair, Seq, Var
from lang.types import Q, Ten
from test_continuation_lowering import (
    ATOL, CX_M, MODES, _data_program, carrier, data_map, full,
)

q = Q()
qq = Ten(q, q)


def _cx_lam(ctx):
    return Lam("t", q, qq, Seq(Pair(Var(ctx, q), Var("t", q)), CX(0, 1, qq)))


@pytest.mark.parametrize("materialize", MODES)
def test_two_independent_applications_in_one_pair(materialize):
    program = _data_program(
        ["x", "y", "a", "b"], [q, q, q, q],
        Pair(Apply(_cx_lam("x"), Var("a", q)), Apply(_cx_lam("y"), Var("b", q))))
    expected = carrier(data_map(4, [(CX_M, (0, 2)), (CX_M, (1, 3))],
                                out=(0, 2, 1, 3)))
    r = compile(program, materialize=materialize)
    np.testing.assert_allclose(full(r), expected, atol=ATOL, rtol=0)


@pytest.mark.parametrize("materialize", MODES)
def test_two_applications_beside_data(materialize):
    # the same two presenters under a nested pair, with a data component
    program = _data_program(
        ["x", "y", "a", "b", "c"], [q] * 5,
        Pair(Var("c", q),
             Pair(Apply(_cx_lam("x"), Var("a", q)),
                  Apply(_cx_lam("y"), Var("b", q)))))
    expected = carrier(data_map(5, [(CX_M, (0, 2)), (CX_M, (1, 3))],
                                out=(4, 0, 2, 1, 3)))
    r = compile(program, materialize=materialize)
    np.testing.assert_allclose(full(r), expected, atol=ATOL, rtol=0)
