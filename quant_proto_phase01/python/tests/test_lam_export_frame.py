"""A lambda export publishes the chart its body actually places.

`λs. λx. dist_left (s, x)` on `((Q ⊗ Q) ⊕ Q) ⊗ Q` emits zero distributor
gates and keeps the shared layout (in the narrower summand the wider
summand's payload wire is unused). The bare `DistL` already reported that
chart; the enclosing cut and lambda export reported the canonical chart of
the result type instead, so legal column 144 landed on row 9 while the chart
required row 10 (the architect's `first_order_leaf_frame.ml ordinary`
reproduction, 2026-12-09). The published `output_frame` and
`selected_boundary.egress` are read in the coordinates of the circuit
returned: in deferred mode the pending route is applied to them once; in
materialized mode they are the materialized coordinates.
"""
import numpy as np
import pytest
from pytket.circuit import OpType

from lang.types import Q, Ten, Plus, Arrow
from lang.terms import Lam, Var, Pair, Seq, DistL
from compile.to_pytket import compile
from compile.frames import distl_transported_frame

ATOL = 1e-12
q = Q()
A = Ten(q, q)
SUM = Plus(A, q)
RES = Plus(Ten(A, q), Ten(q, q))


def _program():
    return Lam("s", SUM, Arrow(q, RES), Lam("x", q, RES,
               Seq(Pair(Var("s", SUM), Var("x", q)), DistL(A, q, q))))


# logical input [tag, A0, A1, x]; in sector 1 A1 is padding, so the legal
# input words are 0..7 and 8, 9, 12, 13; the public carrier has the four
# input positions first and the four result positions last
LEGAL = tuple(w << 4 for w in (*range(8), 8, 9, 12, 13))


@pytest.mark.parametrize("materialize", [False, True])
def test_lambda_export_reports_the_shared_distributor_chart(materialize):
    r = compile(_program(), materialize=materialize)
    assert r.circuit.n_qubits == 8
    assert all(c.op.type == OpType.SWAP for c in r.circuit.get_commands())
    if not materialize:
        assert not r.circuit.get_commands()
    U = r.circuit.get_unitary()
    frame = r.output_frame
    sb = r.selected_boundary
    assert frame.n_qubits == 8 and len(frame.codes) == 144
    assert tuple(sb.egress.codes) == tuple(frame.codes)
    assert tuple(sb.ingress.codes) == (0,)
    # the result factor of the [s | x | result] carrier with s = x = 0: the
    # first twelve codes, in the order of the legal input words
    expected_rows = frame.codes[:len(LEGAL)]
    for column, row in zip(LEGAL, expected_rows):
        got = int(np.argmax(np.abs(U[:, column])))
        assert abs(U[got, column]) > 1 - ATOL
        assert got == row, f"legal column {column}: emitted row {got}, chart row {row}"
    # the chart is the distributor's own shared layout, not the canonical
    # chart of the result type
    shared = distl_transported_frame(A, q, q).codes
    if materialize:
        assert tuple(frame.codes[:12]) == tuple(shared)
    else:
        # result position 4 + j shows raw qubit new_to_old[4 + j]
        nto = list(r.perm.new_to_old)
        raw = tuple(sum(((c >> (3 - j)) & 1) << (7 - nto[4 + j]) for j in range(4)) for c in shared)
        assert tuple(frame.codes[:12]) == raw


def test_bare_distributor_and_lambda_agree_on_the_result_chart():
    bare = compile(DistL(A, q, q))
    lam = compile(_program(), materialize=True)
    assert tuple(bare.output_frame.codes) == tuple(lam.output_frame.codes[:12])


# --- the body's EFFECTIVE chart, cut transports included ---------------------
#
# `λs. λx. twist_plus (dist_left (s, x))`: the twist is entered through the
# alignment of the distributor's shared chart to its canonical ingress, and
# its egress is transported by that alignment (A†; X; A), so the body's
# effective chart is not the twist's own canonical egress. The lambda must
# publish the effective one: every legal column lands where the published
# chart says (the architect's `review_frame_1036045.ml ordinary`).

AC = Ten(A, q)
BC = Ten(q, q)
RES2 = Plus(BC, AC)


def _twisted():
    from lang.terms import TwistPlus
    return Lam("s", SUM, Arrow(q, RES2), Lam("x", q, RES2,
               Seq(Seq(Pair(Var("s", SUM), Var("x", q)), DistL(A, q, q)), TwistPlus(AC, BC))))


@pytest.mark.parametrize("materialize", [False, True])
def test_lambda_export_reports_the_bodys_effective_chart(materialize):
    r = compile(_twisted(), materialize=materialize)
    assert r.circuit.n_qubits == 8
    U = r.circuit.get_unitary()
    codes = r.output_frame.codes
    assert len(codes) == 144
    assert tuple(r.selected_boundary.egress.codes) == tuple(codes)
    # the twist sends the left summand (labels 0..7) after the right (4)
    for k, column in enumerate(LEGAL):
        label = k + 4 if k < 8 else k - 8
        got = int(np.argmax(np.abs(U[:, column])))
        assert abs(U[got, column]) > 1 - ATOL
        assert got == codes[label], f"legal column {column}: emitted row {got}, chart row {codes[label]}"
