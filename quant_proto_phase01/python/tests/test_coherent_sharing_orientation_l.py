"""Direct Emit-CS acceptance for the left distributivity orientation."""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(__file__))

import compile.to_pytket as TP
from compile.to_pytket import compile_with_artifacts, select_frames
from lang.terms import (Apply, DistL, H, Id, Lam, LetPair, Pair, PlusMap,
                        S, Seq, TenTerm, UndistL, Var)
from lang.types import Arrow, Plus, Q, Ten, Unit
from test_lam_direct_boundary import (
    _framed_columns,
    _full_operator,
    _root_fn_ports,
)

MODES = (False, True)
ATOL = 1e-9
I = Unit()
QUBIT = Q()
BOOL = Plus(I, I)
QSUM = Plus(QUBIT, QUBIT)
QOP = Arrow(QUBIT, QUBIT)
SHARED = Ten(QUBIT, QOP)


def _h_value():
    return Lam("h_arg", QUBIT, QUBIT,
               Seq(Var("h_arg", QUBIT), H(0, QUBIT)))


def _left_branch(label, before_h=None):
    value = f"value_{label}"
    operation = f"operation_{label}"
    argument = Var(value, QUBIT)
    if before_h is not None:
        argument = Seq(argument, before_h)
    branch = LetPair(
        value, operation, QUBIT, QOP, Id(Ten(QUBIT, QOP)),
        Apply(Var(operation, QOP), argument))
    return Pair(Id(I), branch)


def _orientation_l_cs_term():
    """A closed direct-CS occurrence with its shared context on the right."""
    producer = Pair(Id(BOOL), Id(I))
    summand = Ten(I, I)
    branches = PlusMap(
        summand, summand, Id(summand), Id(summand))
    return Seq(
        producer,
        Seq(DistL(I, I, I), Seq(branches, UndistL(I, I, I))))


def _first_order_reference():
    """Independently authored first-order identity in left orientation."""
    payload = Ten(I, I)
    branches = PlusMap(payload, payload, Id(payload), Id(payload))
    return Seq(
        DistL(I, I, I), Seq(branches, UndistL(I, I, I)))


def _clear_cs_audits():
    TP._CS_PLANNED.clear()
    TP._CS_EXECUTED.clear()
    TP._CS_UNSUPPORTED.clear()


def _assert_one_qubit_value(result, name):
    assert result.circuit.n_qubits == 1, name
    assert result.input_frame.n_qubits == 1, name
    assert result.output_frame.n_qubits == 1, name
    assert abs(result.global_phase) < 1e-12, name
    _semantic, leak = _framed_columns(result)
    assert leak < ATOL, f"{name}: leakage {leak}"
    assert _root_fn_ports(result) == [], name


def _assert_left_execution(artifacts):
    assert len(TP._CS_PLANNED) == 1
    assert len(TP._CS_EXECUTED) == 1
    assert TP._CS_UNSUPPORTED == []

    certified = [artifact for artifact in artifacts
                 if artifact.cs_execution is not None]
    assert len(certified) == 1
    artifact = certified[0]
    certificate = TP._CS_EXECUTED[0]
    assert artifact.cs_execution is certificate
    assert isinstance(certificate, TP.CSExecutionCertificate)
    assert certificate.validate() is True
    assert certificate.plan is TP._CS_PLANNED[0]
    assert artifact.term is certificate.occurrence
    assert artifact.occurrence == certificate.occurrence_id
    assert artifact.cut_id == certificate.occurrence_cut
    assert certificate.authority is certificate.plan.authority
    assert certificate.authority.validate() is True
    assert certificate.plan.orientation == "L"
    assert certificate.plan.shared_side == "right"
    assert isinstance(certificate.plan.original_delta, DistL)
    assert isinstance(certificate.plan.original_tail, UndistL)

    owner_groups = certificate.context_owners
    assert len(owner_groups) == 4
    owners = tuple(owner for group in owner_groups for owner in group)
    assert all(owner is not None for owner in owners)
    assert len(owners) == len(set(owners))


@pytest.mark.parametrize("materialize", MODES)
def test_direct_emit_cs_orientation_l_exact(materialize):
    term = _orientation_l_cs_term()
    reference_term = _first_order_reference()
    selected_in, selected_out = select_frames(term)
    assert selected_in.n_qubits == selected_out.n_qubits == 1

    # Establish the independently authored first-order action first. It is
    # deliberately not a coherent-sharing occurrence.
    _clear_cs_audits()
    reference, _reference_artifacts = compile_with_artifacts(
        reference_term, materialize=materialize)
    _assert_one_qubit_value(reference, "orientation-L reference")
    assert TP._CS_PLANNED == []
    assert TP._CS_EXECUTED == []
    assert TP._CS_UNSUPPORTED == []

    _clear_cs_audits()
    result, artifacts = compile_with_artifacts(
        term, materialize=materialize)
    _assert_one_qubit_value(result, "orientation-L Emit-CS")
    _assert_left_execution(artifacts)
    np.testing.assert_allclose(
        _full_operator(result), _full_operator(reference),
        atol=ATOL, rtol=0.0)
