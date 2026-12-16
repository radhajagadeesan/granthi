"""Exact relative phase across operations with very different angles."""

from math import cos, sin

import numpy as np
import pytest

from compile.operation_rewrites import fuse_adjacent
from compile.to_pytket import compile
from lang.terms import ExpInvolution, PhasedControl, Seq, Z
from lang.types import Plus, Q, Unit


@pytest.mark.parametrize("materialize", [False, True])
def test_exponential_keeps_small_rotation_after_large_one(materialize):
    q = Q()
    huge = float(2**54)
    small = 0.3
    left = ExpInvolution(huge, Z(0, q), q)
    right = ExpInvolution(small, Z(0, q), q)
    assert huge + small == huge
    assert fuse_adjacent(left, right) is None

    compiled = compile(Seq(left, right), materialize=materialize, rewrite=True)
    phase = complex(cos(huge), sin(huge)) * complex(cos(small), sin(small))
    np.testing.assert_allclose(compiled.circuit.get_unitary(),
                               np.diag([phase, phase.conjugate()]),
                               atol=1e-12, rtol=0.0)


def test_phase_by_fusion_checks_each_tag_word():
    tag = Plus(Plus(Unit(), Unit()), Unit())
    left = PhasedControl("test", 3, [0.1, float(2**54), 0.0], tag, Q())
    right = PhasedControl("test", 3, [0.2, 0.3, 0.2], tag, Q())
    assert fuse_adjacent(left, right) is None
