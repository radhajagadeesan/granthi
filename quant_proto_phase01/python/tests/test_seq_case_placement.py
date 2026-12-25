"""A case reads the result of a composition in its actual wire order."""
import numpy as np
import pytest

from backends.materialize import apply_swaps, swaps_for_perm
from compile.to_pytket import compile as lower
from lang.terms import DistR, Id, Inverse, LetPair, Pair, PlusMap, Seq, UndistL, Var
from lang.types import Plus, Q, Ten, Unit


@pytest.mark.parametrize("materialize", [False, True])
@pytest.mark.parametrize("rewrite", [False, True])
def test_case_after_routing_and_its_return(materialize, rewrite):
    # Source shape: let (ctl,w) = split input in
    #   let y = undo (rotate w) in case ctl ~zero:y ~one_:(undo y)
    # A three-cycle distinguishes both directions from identity. The
    # connection is on (b,c,a), but the value delivered to case is (a,b,c).
    q, unit = Q(), Unit()
    bit, pair = Plus(unit, unit), Ten(q, q)
    cell = Ten(q, pair)

    def rotate(src):
        return LetPair("a", "bc", q, pair, src,
                       LetPair("b", "c", q, q, Var("bc", pair),
                               Pair(Var("b", q), Pair(Var("c", q), Var("a", q)))))

    undo = Inverse(rotate(Id(cell)))
    operand = Ten(cell, unit)

    def arm(active):
        x = Var("x", cell)
        return LetPair("x", "unit", cell, unit, Id(operand),
                       Pair(Var("unit", unit), Seq(x, undo) if active else x))

    ctx = Seq(rotate(Var("w", cell)), undo)
    body = Seq(Pair(ctx, Var("ctl", bit)), DistR(cell, unit, unit),
               PlusMap(operand, operand, arm(False), arm(True)),
               UndistL(unit, unit, cell))
    term = LetPair("ctl", "w", bit, cell, Id(Ten(bit, cell)), body)
    result = lower(term, materialize=materialize, rewrite=rewrite)
    c = result.circuit.copy()
    apply_swaps(c, swaps_for_perm(result.physical_perm))
    expected = np.zeros((16, 16))
    for x in range(8):
        expected[x, x] = 1
        expected[8 + (x >> 1) + ((x & 1) << 2), 8 + x] = 1
    np.testing.assert_allclose(c.get_unitary(), expected, atol=1e-12)
