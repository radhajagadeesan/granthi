"""Local compilation may be shared. Occurrences and their controls may not."""
from collections import Counter
from math import pi

import numpy as np
import pytest

import compile.to_pytket as cp
from compile.local_templates import local_template
from lang.analysis import analysis_scope
from lang.terms import DatatypeControl, GlobalPhase, Id, Seq, TenTerm, Var, X
from lang.types import Plus, Q, Unit

from .test_closed_specialization import _physical, _view


def _conditional(angle):
    q = Q()
    return DatatypeControl("bit", 2, Plus(Unit(), Unit()), q,
                           (Id(q), Seq(X(0, q), GlobalPhase(angle, q))))


def _counts(monkeypatch):
    stats = Counter()
    def traced(term, mode, build):
        stats[mode, "requests"] += 1
        def counted():
            stats[mode, "builds"] += 1
            return build()
        return local_template(term, mode, counted)
    monkeypatch.setattr(cp, "local_template", traced)
    return stats


@pytest.mark.parametrize("opposite", (False, True))
def test_closed_control_shares_local_gates_but_not_tag_phase_or_placement(
        opposite, monkeypatch):
    stats = _counts(monkeypatch)
    a, b = pi/4, -pi/4 if opposite else pi/4
    term = TenTerm(_conditional(a), _conditional(b))

    def expected(angle):
        u = np.eye(4, dtype=complex)
        u[2:, 2:] = np.exp(1j * angle) * np.array([[0, 1], [1, 0]])
        return u

    for _ in range(2):
        stats.clear()
        result, cuts = cp.compile_with_artifacts(term, rewrite=True)
        # Equal terms from different nodes, with separate controls. The
        # original and rewritten candidates share this one compilation.
        assert stats["controlled", "builds"] == (3 if opposite else 2)
        assert stats["controlled", "requests"] > 4
        assert len({c.cut_id for c in cuts}) == len(cuts)
        np.testing.assert_allclose(_physical(result).get_unitary(),
                                   np.kron(expected(a), expected(b)), atol=1e-11, rtol=0)


def test_specialized_rewrites_share_compilation_only(monkeypatch):
    term, *_ = _view()
    stats = _counts(monkeypatch)
    winning, cuts = cp.compile_with_artifacts(term, rewrite=True, clean_workspace=0,
                                              explain=True)
    # No unspecialized candidate. Only the specialized return needs a block.
    assert stats["block", "builds"] == stats["block", "requests"] == 1
    assert 0 < stats["controlled", "builds"] < stats["controlled", "requests"]
    assert any("Selected closed specialization" in line for line in winning.log)
    assert cuts[0].input_frame == winning.input_frame
    monkeypatch.setattr(cp, "local_template", lambda t, mode, build: build()[0])
    independent = cp.compile(term, rewrite=True, clean_workspace=0)
    assert independent.perm == winning.perm
    np.testing.assert_allclose(_physical(winning).get_unitary(),
                               _physical(independent).get_unitary(), atol=1e-11, rtol=0)


@analysis_scope
def test_local_cache_rejects_open_audited_and_failed_builds(monkeypatch):
    monkeypatch.setattr(cp, "_CS_PLANNED", [])
    token = cp._CS_COMPILE_DEPTH.set(1)
    try:
        def fresh():
            return object(), 1
        def audited():
            cp._CS_PLANNED.append(object())
            return fresh()
        def refused():
            raise ValueError("refused")
        def local(t, f=fresh, mode="block"):
            return local_template(t, mode, f)

        q = Q()
        v = Var("unplaced", q)
        assert local(v) is not local(v)
        assert local(Id(q), audited) is not local(Id(q), audited)
        assert len(cp._CS_PLANNED) == 2
        with pytest.raises(ValueError, match="refused"):
            local(Id(q), refused)
        first = local(Id(q))
        assert local(Id(q)) is first
        assert local(Id(Unit())) is not first
        assert local(Id(q), mode="leaf") is not first
        # bool and int compare equal in Python. They are different typed fields.
        assert local(X(0, q)) is not local(X(False, q))
    finally:
        cp._CS_COMPILE_DEPTH.reset(token)
