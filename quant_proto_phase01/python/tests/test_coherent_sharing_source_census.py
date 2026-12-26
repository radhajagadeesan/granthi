"""Execution-certificate census for every sealed Source CS occurrence."""

import pytest

import compile.to_pytket as TP
from compile.to_pytket import compile_with_artifacts
from lang.terms import DistR
from source_fixture_manifest import SEALED_SOURCE_EMIT_FIXTURES
from test_coherent_sharing_acceptance import (
    _assert_public_execution,
    _clear_cs_audits,
)
from test_lam_direct_boundary import _context_block, _fixture
from test_normalizer_conformance import _walk

MODES = (False, True)

# Exact normalized-AST census within the authoritative 21-fixture manifest.
# Each of these contains one canonical Source coherent-sharing occurrence;
# the other nine fixtures contain none.
SEALED_SOURCE_CS_FIXTURES = (
    "qswitch_abstract_sealed",
    "qswitch_eta_sealed",
    "qswitch_hs_specialized",
    "qswitch_xz_specialized",
    "cs_switch2_specialized",
    "cs_switch2_direct",
    "te_case_then_split",
    "te_case_reference",
    "qswitch_partial_fH",
    "qswitch_partial_direct",
    "cs_shared_comp_specialized",
    "cs_shared_comp_direct",
)


def _recognized_shapes(name):
    normalized = TP._normalize(_fixture(name))
    return tuple(
        shape for node in _walk(normalized)
        if (shape := TP._recognize_cs_shape(node)) is not None)


def test_sealed_source_cs_fixture_census_is_exact():
    observed = []
    for name in SEALED_SOURCE_EMIT_FIXTURES:
        shapes = _recognized_shapes(name)
        if shapes:
            observed.append(name)
            assert len(shapes) == 1, name
            assert shapes[0].orientation == "R", name
            assert shapes[0].shared_side == "left", name
            assert isinstance(shapes[0].original_delta, DistR), name
    assert tuple(observed) == SEALED_SOURCE_CS_FIXTURES


@pytest.mark.parametrize("materialize", MODES)
@pytest.mark.parametrize("name", SEALED_SOURCE_CS_FIXTURES)
def test_every_sealed_source_cs_occurrence_certifies_direct_execution(
        name, materialize):
    shapes = _recognized_shapes(name)
    assert len(shapes) == 1

    _clear_cs_audits()
    _result, artifacts = _context_block(
        _fixture(name), materialize=materialize)
    _assert_public_execution(artifacts)

    certificate = TP._CS_EXECUTED[0]
    assert certificate.plan.orientation == shapes[0].orientation == "R"
    assert certificate.plan.shared_side == shapes[0].shared_side == "left"
    assert isinstance(certificate.plan.original_delta, DistR)


# Public higher-order roots connect applications rather than exporting
# a branch-local CS block. Require one receipt per actual open call.
OPEN_CALLS = {
    "qswitch_abstract_sealed": 4, "qswitch_eta_sealed": 6,
    "qswitch_partial_fH": 2, "qswitch_partial_direct": 2,
    "cs_shared_comp_specialized": 2, "cs_shared_comp_direct": 2,
}


@pytest.mark.parametrize("materialize", MODES)
@pytest.mark.parametrize("name", SEALED_SOURCE_CS_FIXTURES)
def test_public_case_evidence(name, materialize):
    from lang.terms import Apply
    _, artifacts = compile_with_artifacts(_fixture(name), materialize=materialize)
    if name not in OPEN_CALLS:
        _assert_public_execution(artifacts)
        return
    root, *cuts = artifacts
    assert root.cut_id == ("cutgraph", "root")
    assert all(isinstance(c.term, Apply) for c in cuts)
    assert [c.cut_id for c in cuts] == [
        ("cutgraph", i, "appcut") for i in range(OPEN_CALLS[name])]
