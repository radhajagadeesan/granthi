"""An occurrence owns its chart even when its numerical proof is shared."""
from dataclasses import replace

import pytest

from compile.code_layout import product_codes, valid_codes
from compile.frames import BoundaryChart, ChartFactor, ChartRoute, ProvenanceError
from lang.analysis import analysis_scope, facts
from lang.types import Arrow, Dual, Plus, Q, Ten, Unit, width


@analysis_scope
def test_width_follows_the_flat_sum_with_nested_payloads():
    q, one = Q(), Unit()
    shared = Plus(q, Plus(one, Ten(q, q)))
    assert width(shared) == 4
    assert width(Plus(shared, one)) == 4
    assert width(Plus(Ten(shared, q), one)) == 6
    assert width(Arrow(Dual(shared), Ten(shared, one))) == 8


@analysis_scope
def test_proofs_are_typed_and_width_sensitive():
    original = (0, 2)
    assert valid_codes(original, 2)
    assert not valid_codes(original, 1)
    assert not valid_codes((False, 2), 2)
    assert not valid_codes((0, 2.0), 2)
    mutable = list(original)
    assert valid_codes(mutable, 2)
    mutable[1] = 0
    assert not valid_codes(mutable, 2)
    assert product_codes(((original, (0, 2)),), 3) == (0, 4)
    assert product_codes(((original, (2, 0)),), 3) == (0, 1)
    assert product_codes(((original, (0, 2)),), 4) == (0, 8)
    assert product_codes((((2, 0), (0, 2)),), 3) == (4, 0)
    with pytest.raises(ValueError):
        product_codes((((False, 2), (0, 2)),), 3)


@analysis_scope
def test_numerical_reuse_requires_rechecking_each_occurrence(monkeypatch):
    calls = []
    original = ChartRoute.decode_ambient

    def spy(self, code):
        calls.append(code)
        return original(self, code)

    monkeypatch.setattr(ChartRoute, 'decode_ambient', spy)
    p = ChartFactor('p', 1, 2, (0, 1, 3), factor_id='p')
    q = ChartFactor('q', 1, 1, (1, 0), factor_id='q')
    codes = (2, 0, 6, 4, 7, 5)
    r = ChartRoute('one', (p, q), codes, 'scatter', ((2, 0), (1,)), 3)

    def validate(route):
        return BoundaryChart(3, route.embed, route=route).validate_joint()

    assert validate(r)
    assert calls == list(codes)
    other = replace(p, owner=2, factor_id='different')
    assert validate(replace(r, parts=(other, q)))
    assert calls == list(codes)
    with pytest.raises(ProvenanceError, match='rebuilding'):
        validate(replace(r, embed=tuple(reversed(codes))))
    with pytest.raises(ProvenanceError, match='placed twice'):
        validate(replace(r, placements=((2, 0), (0,))))
    with pytest.raises(ProvenanceError, match='rebuilding'):
        validate(replace(r, placements=((0, 2), (1,))))
    with pytest.raises(ProvenanceError, match='rebuilding'):
        validate(replace(r, parts=(replace(p, codes=(3, 1, 0)), q)))
    with pytest.raises(ProvenanceError, match='repeats a code'):
        validate(replace(r, parts=(replace(p, codes=(0, 1, 1)), q)))


def test_eviction_and_teardown():
    @analysis_scope
    def fill():
        for i in range(4097):
            assert product_codes((((i,), range(13)),), 13) == (i,)
        assert len(facts(product_codes)) <= 256
        assert len(facts(valid_codes)) <= 1024
        assert product_codes((((0,), range(13)),), 13) == (0,)

    fill()
    assert facts(product_codes) is None and facts(valid_codes) is None


@analysis_scope
def test_matching_scatter_does_not_authorize_a_correlated_join():
    from compile.frames import JoinRoute
    parts = tuple(ChartFactor(x, 1, 1, (0, 1), factor_id=x) for x in 'pq')
    places = ((0,), (1,))
    full = (0, 1, 2, 3)
    scatter = ChartRoute('ok', parts, full, 'scatter', places, 2)
    assert BoundaryChart(2, full, route=scatter).validate_joint()
    rows = ((0, 0), (1, 1))
    codes = (0, 3)
    joined = JoinRoute('correlated', parts, places, rows, rows, codes, (0, 1), 2)
    assert BoundaryChart(2, codes, route=joined).validate_joint()
    with pytest.raises(ProvenanceError, match='relation row'):
        wrong = replace(joined, rows=((0, 0), (0, 1)))
        BoundaryChart(2, codes, route=wrong).validate_joint()
