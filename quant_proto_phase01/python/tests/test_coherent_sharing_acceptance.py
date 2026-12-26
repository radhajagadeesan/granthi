"""End-to-end acceptance for the two formerly xfailed Source witnesses."""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(__file__))

import compile.to_pytket as TP
from compile.to_pytket import compile_with_artifacts, select_frames
from lang.terms import Id, Seq
from lang.types import Q, Unit
from typing_.check import TypeCheckError
from test_lam_direct_boundary import (
    _context_block,
    _fixture,
    _framed_columns,
    _full_operator,
    _root_fn_ports,
)

MODES = (False, True)
ATOL = 1e-9


def _clear_cs_audits():
    for name in ("_CS_PLANNED", "_CS_EXECUTED", "_CS_UNSUPPORTED"):
        audit = getattr(TP, name, None)
        if audit is not None:
            audit.clear()


def _assert_public_execution(artifacts):
    assert len(TP._CS_PLANNED) == 1
    assert len(TP._CS_EXECUTED) == 1
    assert TP._CS_UNSUPPORTED == []

    certified = [artifact for artifact in artifacts
                 if artifact.cs_execution is not None]
    assert len(certified) == 1
    artifact = certified[0]
    certificate = TP._CS_EXECUTED[0]
    assert isinstance(certificate, TP.CSExecutionCertificate)
    assert artifact.cs_execution is certificate
    assert certificate.validate() is True
    assert certificate.plan is TP._CS_PLANNED[0]
    assert artifact.term is certificate.occurrence
    assert artifact.occurrence == certificate.occurrence_id
    assert artifact.cut_id == certificate.occurrence_cut
    assert certificate.authority is certificate.plan.authority
    assert certificate.authority.validate() is True

    owner_groups = certificate.context_owners
    owners = tuple(owner for group in owner_groups for owner in group)
    assert all(owner is not None for owner in owners)
    assert len(owners) == len(set(owners))


def _assert_six_qubit_value(result, name):
    assert result.circuit.n_qubits == 6, name
    assert result.input_frame.n_qubits == 6, name
    assert result.output_frame.n_qubits == 6, name
    assert abs(result.global_phase) < 1e-12, name
    _semantic, leak = _framed_columns(result)
    assert leak < ATOL, f"{name}: leakage {leak}"
    assert _root_fn_ports(result) == [], name


def _assert_exact_pair(specialized_name, direct_name, materialize):
    direct_term = _fixture(direct_name)
    specialized_term = _fixture(specialized_name)
    for name, term in ((direct_name, direct_term),
                       (specialized_name, specialized_term)):
        selected_in, selected_out = select_frames(term)
        assert selected_in.n_qubits == selected_out.n_qubits == 6, name

    # The independently authored reference is compiled first so a broken
    # reference cannot be masked by a specialization failure.
    reference, _ = compile_with_artifacts(direct_term, materialize=materialize)
    result, _ = compile_with_artifacts(specialized_term, materialize=materialize)
    _assert_six_qubit_value(reference, direct_name)
    _assert_six_qubit_value(result, specialized_name)
    np.testing.assert_allclose(_full_operator(result), _full_operator(reference),
                               atol=ATOL, rtol=0.0)

    # Also compare the branch blocks and verify their CS certificates.
    _clear_cs_audits()
    reference, reference_artifacts = _context_block(
        direct_term, materialize=materialize)
    _assert_six_qubit_value(reference, direct_name)
    _assert_public_execution(reference_artifacts)

    _clear_cs_audits()
    result, artifacts = _context_block(
        specialized_term, materialize=materialize)
    _assert_six_qubit_value(result, specialized_name)
    _assert_public_execution(artifacts)
    np.testing.assert_allclose(_full_operator(result),
                               _full_operator(reference),
                               atol=ATOL, rtol=0.0)


@pytest.mark.parametrize("materialize", MODES)
def test_partial_specialization_f_H_g_live(materialize):
    _assert_exact_pair(
        "qswitch_partial_fH", "qswitch_partial_direct", materialize)


@pytest.mark.parametrize("materialize", MODES)
def test_shared_computation_witness(materialize):
    _assert_exact_pair(
        "cs_shared_comp_specialized", "cs_shared_comp_direct", materialize)


@pytest.mark.parametrize("materialize", MODES)
def test_cs_audits_are_scoped_to_each_public_compile(materialize):
    term = _fixture("qswitch_hs_specialized")

    def counts():
        return tuple(len(audit) for audit in
                     (TP._CS_PLANNED, TP._CS_EXECUTED, TP._CS_UNSUPPORTED))

    TP.compile(term, materialize=materialize)
    assert counts() == (1, 1, 0)
    TP.compile(term, materialize=materialize)
    assert counts() == (1, 1, 0)
    TP.compile(Id(Q()), materialize=materialize)
    assert counts() == (0, 0, 0)
    with pytest.raises(TypeCheckError):
        TP.compile(Seq(Id(Q()), Id(Unit())), materialize=materialize)
    TP.compile(term, materialize=materialize)
    assert counts() == (1, 1, 0)
