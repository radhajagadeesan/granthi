"""Closed-to-abstract coherent-sharing context-cardinality ladder."""

import pytest

import compile.to_pytket as TP
from compile.to_pytket import compile_with_artifacts, select_frames
from test_coherent_sharing_acceptance import (
    _assert_public_execution,
    _clear_cs_audits,
)
from test_coherent_sharing_orientation_l import _orientation_l_cs_term
from test_lam_direct_boundary import _fixture, _root_fn_ports

MODES = (False, True)


def _case_term(name):
    if name == "orientation_l_closed":
        return _orientation_l_cs_term()
    return _fixture(name)


@pytest.mark.parametrize("materialize", MODES)
@pytest.mark.parametrize("name, expected_width, expected_delta", (
    ("orientation_l_closed", 1, 0),
    ("qswitch_hs_specialized", 4, 1),
    ("qswitch_partial_fH", 6, 2),
    ("qswitch_abstract_sealed", 8, 3),
))
def test_emit_cs_delta_cardinality_and_identity(
        name, expected_width, expected_delta, materialize):
    term = _case_term(name)
    selected_in, selected_out = select_frames(term)
    assert selected_in.n_qubits == selected_out.n_qubits == expected_width

    _clear_cs_audits()
    result, artifacts = compile_with_artifacts(
        term, materialize=materialize)
    assert result.circuit.n_qubits == expected_width
    assert result.input_frame.n_qubits == expected_width
    assert result.output_frame.n_qubits == expected_width
    assert _root_fn_ports(result) == []
    _assert_public_execution(artifacts)

    certificate = TP._CS_EXECUTED[0]
    delta = tuple(certificate.plan.delta_bindings)
    assert len(delta) == expected_delta
    delta_owners = tuple(binding.owner_id for binding in delta)
    assert certificate.context_owners[2] == delta_owners
    assert tuple(certificate.plan.shared_bindings) == tuple(
        (binding.name, binding.logical) for binding in delta)

    # Gamma is empty in this exact ladder, so each M_i must retain the
    # original delta TypedBinding objects, in order, as its whole used
    # context. Equal names/types or reminted owners are not substitutes.
    assert certificate.plan.gamma_bindings == ((), ())
    for completed in certificate.completed_branches:
        used = tuple(completed.used_bindings)
        assert len(used) == expected_delta
        assert all(got is want for got, want in zip(used, delta))
        assert tuple(completed.uses) == delta_owners
