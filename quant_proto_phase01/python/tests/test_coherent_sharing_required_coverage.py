"""Exact witnesses for the remaining direct Emit-CS coverage obligations."""

import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(__file__))

import compile.to_pytket as TP
from compile.frames import canonical_frame
from compile.to_pytket import compile_with_artifacts
from lang.terms import (DistL, DistR, Id, LetPair, Pair, PhasedPlusMap,
                        PlusMap, Seq, TenTerm, TwistPlus, TwistTen, UndistL, Var, WireIdentity)
from lang.types import Plus, Q, Ten, Unit
from typing_.check import assert_well_typed, type_of
from test_coherent_sharing_acceptance import (
    _assert_public_execution,
    _clear_cs_audits,
)
from test_lam_direct_boundary import _full_operator


MODES = (False, True)
ATOL = 1e-9


def _assert_exact(term, reference, materialize, *, env=None,
                  reference_env=None):
    """Compile the non-CS reference first, then the exact CS occurrence."""
    _clear_cs_audits()
    expected, _ = compile_with_artifacts(
        reference, materialize=materialize, env=reference_env)
    assert TP._CS_PLANNED == []
    assert TP._CS_EXECUTED == []
    assert TP._CS_UNSUPPORTED == []

    _clear_cs_audits()
    actual, artifacts = compile_with_artifacts(
        term, materialize=materialize, env=env)
    _assert_public_execution(artifacts)
    np.testing.assert_allclose(
        _full_operator(actual), _full_operator(expected), atol=ATOL, rtol=0.0)
    return actual, TP._CS_EXECUTED[0]


def _phased_closed_witness(theta):
    i = Unit()
    tag = Plus(i, i)
    payload = Ten(i, i)
    producer = Pair(Id(tag), Id(i))
    delta = DistL(i, i, i)
    mapped = PhasedPlusMap(theta, payload, payload, Id(payload), Id(payload))
    continuation = Seq(delta, Seq(mapped, UndistL(i, i, i)))
    return Seq(producer, continuation), continuation


@pytest.mark.parametrize("materialize", MODES)
def test_nontrivial_static_phase_authority(materialize):
    theta = math.pi / 3.0
    term, reference = _phased_closed_witness(theta)
    assert_well_typed(term)
    _actual, certificate = _assert_exact(
        term, reference, materialize)
    assert certificate.plan.alpha == theta
    assert certificate.authority.alpha == theta
    assert certificate.plan.beta == certificate.authority.beta == 0.0
    assert certificate.static_phases[0][0] == 0
    assert certificate.static_phases[1] == (1, 0.0)
    assert certificate.static_phases[0][1] == pytest.approx(theta / math.pi)


def _compounded_structural_tail_witness():
    i = Unit()
    q = Q()
    payload = Ten(q, i)
    result = Plus(payload, payload)
    tail = Seq(
        WireIdentity(result, Ten(q, q)),
        Seq(TwistTen(q, q), WireIdentity(Ten(q, q), result)))
    mapped = PlusMap(payload, payload, Id(payload), Id(payload))
    continuation = Seq(DistL(q, q, i), Seq(mapped, tail))
    producer = Pair(Id(Plus(q, q)), Id(i))
    return Seq(producer, continuation), continuation


@pytest.mark.parametrize("materialize", MODES)
def test_compounded_pure_wire_structural_tail_exact(materialize):
    term, reference = _compounded_structural_tail_witness()
    assert_well_typed(term)
    _actual, certificate = _assert_exact(term, reference, materialize)
    assert certificate.validate() is True


def _sparse_result_witness():
    i = Unit()
    q = Q()
    inner_left = Plus(i, q)
    inner_right = Plus(q, i)
    summand = Ten(inner_left, i)
    payload = Ten(summand, i)
    def result_branch(prefix, transform=None):
        x, u = prefix + "_x", prefix + "_unit"
        value = Var(x, summand)
        if transform is not None:
            value = Seq(value, transform)
        return LetPair(
            x, u, summand, i, Id(payload),
            Pair(value, Var(u, i)))

    left = result_branch("left")
    right_transform = TenTerm(TwistPlus(i, q), Id(i))
    right = result_branch("right", right_transform)
    producer = Pair(Id(Plus(summand, summand)), Id(i))
    delta = DistL(summand, summand, i)
    mapped = PlusMap(payload, payload, left, right)
    continuation = Seq(delta, mapped)
    return (Seq(producer, continuation), continuation,
            (type_of(left)[1], type_of(right)[1]))


@pytest.mark.parametrize("materialize", MODES)
def test_sparse_and_reordered_branch_result_alphabets(materialize):
    term, reference, result_types = _sparse_result_witness()
    assert_well_typed(term)
    _actual, certificate = _assert_exact(
        term, reference, materialize)
    left_codes = tuple(canonical_frame(result_types[0]).codes)
    right_codes = tuple(canonical_frame(result_types[1]).codes)
    assert left_codes == (0, 2, 3)
    assert right_codes == (0, 1, 2)
    assert left_codes != right_codes
    projections = tuple(
        branch.egress_projection for branch in certificate.completed_branches)
    assert tuple(projections[0].alphabet) == left_codes
    assert tuple(projections[1].alphabet) == right_codes


def _gamma_branch(prefix, gamma_names):
    i = Unit()
    q = Q()
    x, y = prefix + "_left", prefix + "_right"
    gamma_value = Var(gamma_names[0], i)
    for gamma_name in gamma_names[1:]:
        gamma_value = Pair(gamma_value, Var(gamma_name, i))
    payload = Ten(q, i)
    return LetPair(
        x, y, q, i, Id(payload), Pair(Pair(gamma_value, Var(x, q)), Var(y, i)))


def _asymmetric_gamma_witness():
    i = Unit()
    q = Q()
    tag = Plus(i, i)
    payload = Ten(q, i)
    producer = Pair(Var("delta", q), Var("omega", tag))
    left = _gamma_branch("branch_1", ("gamma_1",))
    right = _gamma_branch("branch_2", ("gamma_2a", "gamma_2b"))
    delta = DistR(q, i, i)
    mapped = PlusMap(payload, payload, left, right)
    continuation = Seq(delta, mapped)
    term = Seq(producer, continuation)
    env = {
        "delta": (0,), "omega": (1,), "gamma_1": (),
        "gamma_2a": (), "gamma_2b": (),
    }
    return term, continuation, env


@pytest.mark.parametrize("materialize", MODES)
def test_asymmetric_gamma_with_shared_delta(materialize):
    term, reference, env = _asymmetric_gamma_witness()
    assert_well_typed(term)
    assert_well_typed(reference)
    _actual, certificate = _assert_exact(
        term, reference, materialize, env=env, reference_env=env)
    authority = certificate.authority
    gamma_1, gamma_2 = authority.gamma_bindings
    delta = authority.delta_bindings
    omega = authority.omega_bindings
    assert tuple(binding.name for binding in gamma_1) == ("gamma_1",)
    assert tuple(binding.name for binding in gamma_2) == ("gamma_2a", "gamma_2b")
    assert tuple(binding.name for binding in delta) == ("delta",)
    assert tuple(binding.name for binding in omega) == ("omega",)
    expected_used = (gamma_1 + delta, gamma_2 + delta)
    for completed, expected in zip(certificate.completed_branches, expected_used):
        used = tuple(completed.used_bindings)
        assert len(used) == len(expected)
        assert all(got is want for got, want in zip(used, expected))
    inactive = tuple(certificate.completed_branches)
    assert all(got is want for got, want in zip(inactive[0].inactive, gamma_2))
    assert all(got is want for got, want in zip(inactive[1].inactive, gamma_1))
    omega_owners = {binding.owner_id for binding in omega}
    branch_owners = {
        binding.owner_id for completed in certificate.completed_branches
        for binding in completed.used_bindings + completed.inactive}
    assert omega_owners.isdisjoint(branch_owners)
