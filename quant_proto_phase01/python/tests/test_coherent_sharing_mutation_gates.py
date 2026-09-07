"""Focused mutation gates for the direct coherent-sharing executor.

These tests perturb retained proof objects, never compiler inputs after the
fact. Certificate validation must reject every changed derivation identity,
and an execution-time refusal must discard the transactional stage.
"""

from dataclasses import replace

import pytest
from pytket.circuit import Circuit

import compile.to_pytket as TP
from compile.frames import ProvenanceError, ProvenanceScope
from lang.types import Ten, Unit
from lang.terms import PlusMap, Seq
from typing_.check import TypeCheckError
from test_lam_direct_boundary import _fixture
from test_coherent_sharing_orientation_l import _orientation_l_cs_term
from test_coherent_sharing_required_coverage import (
    _asymmetric_gamma_witness,
)


REFUSALS = (ProvenanceError, TypeCheckError)


def _clear_cs_audits():
    TP._CS_PLANNED.clear()
    TP._CS_EXECUTED.clear()
    TP._CS_UNSUPPORTED.clear()


@pytest.fixture(scope="module")
def gamma_authority():
    term, _reference, env = _asymmetric_gamma_witness()
    _clear_cs_audits()
    _result, _artifacts = TP.compile_with_artifacts(term, env=env)
    assert len(TP._CS_EXECUTED) == 1
    assert TP._CS_UNSUPPORTED == []
    authority = TP._CS_EXECUTED[0].authority
    gamma_1, gamma_2 = authority.gamma_bindings
    assert len(gamma_1) == 1 and len(gamma_2) == 2
    assert len(authority.delta_bindings) == 1
    assert authority.validate() is True
    return authority


@pytest.fixture(scope="module")
def delta_execution():
    term = _fixture("qswitch_hs_specialized")
    _clear_cs_audits()
    result, artifacts = TP.compile_with_artifacts(term)
    assert result.circuit.n_qubits == 4
    assert len(TP._CS_EXECUTED) == 1
    assert TP._CS_UNSUPPORTED == []
    certificate = TP._CS_EXECUTED[0]
    assert len(certificate.authority.delta_bindings) == 1
    assert certificate.validate() is True
    return term, tuple(artifacts), certificate


def _mutate_context_authority(authority, mutation):
    gamma_1, gamma_2 = authority.gamma_bindings
    delta = authority.delta_bindings
    assert len(gamma_1) == 1 and len(gamma_2) == 2 and len(delta) == 1

    if mutation == "remint-shared-owner":
        reminted = replace(
            delta[0], owner_id=ProvenanceScope((991,)).owner())
        return replace(authority, delta_bindings=(reminted,))
    if mutation == "drop-delta":
        return replace(authority, delta_bindings=())
    if mutation == "duplicate-delta":
        return replace(authority, delta_bindings=delta + (delta[0],))
    if mutation == "drop-gamma-1":
        return replace(authority, gamma_bindings=((), gamma_2))
    if mutation == "duplicate-gamma-2":
        return replace(
            authority, gamma_bindings=(gamma_1, gamma_2 + (gamma_2[0],)))
    if mutation == "swap-gammas":
        return replace(authority, gamma_bindings=(gamma_2, gamma_1))
    if mutation == "swap-orientation":
        return replace(authority, orientation="L")
    raise AssertionError(f"unknown mutation {mutation}")


@pytest.mark.parametrize("mutation", (
    "remint-shared-owner",
    "drop-delta",
    "duplicate-delta",
    "drop-gamma-1",
    "duplicate-gamma-2",
    "swap-gammas",
    "swap-orientation",
))
def test_context_authority_mutations_are_refused(gamma_authority, mutation):
    bad = _mutate_context_authority(gamma_authority, mutation)
    with pytest.raises(REFUSALS):
        bad.validate(complete=False)


def test_delta_cannot_be_made_inactive(delta_execution):
    _term, _artifacts, certificate = delta_execution
    branch = certificate.completed_branches[0]
    delta = certificate.authority.delta_bindings[0]
    assert delta.owner_id in branch.uses
    with pytest.raises(ProvenanceError, match="both used and inactive"):
        replace(branch, inactive=branch.inactive + (delta,))


def test_completed_polarities_cannot_be_swapped(delta_execution):
    _term, _artifacts, certificate = delta_execution
    branch_0, branch_1 = certificate.completed_branches
    ingress = branch_0.ingress_projection
    bad_ingress = replace(ingress, polarity="egress")
    bad_branch = replace(branch_0, ingress_projection=bad_ingress)
    bad_block = replace(
        certificate.block_plan, branches=(bad_branch, branch_1))
    bad_certificate = replace(
        certificate, completed_branches=(bad_branch, branch_1),
        block_plan=bad_block)
    with pytest.raises(ProvenanceError, match="wrong polarity"):
        bad_certificate.validate()


def test_frame_interface_order_cannot_be_changed(delta_execution):
    _term, _artifacts, certificate = delta_execution
    ingress, egress = certificate.frame_authority.interface_ordering
    assert len(ingress) > 1
    changed = (tuple(reversed(ingress)), egress)
    assert changed != certificate.frame_authority.interface_ordering
    bad_frame = replace(
        certificate.frame_authority, interface_ordering=changed)
    with pytest.raises(ProvenanceError, match="retained ordering"):
        replace(certificate, frame_authority=bad_frame).validate()


def test_fresh_equal_occurrence_object_is_refused(delta_execution):
    _term, _artifacts, certificate = delta_execution
    occurrence = certificate.occurrence
    fresh_occurrence = Seq(occurrence.f, occurrence.g)
    assert fresh_occurrence == certificate.occurrence
    assert fresh_occurrence is not certificate.occurrence
    with pytest.raises(ProvenanceError, match="occurrence"):
        replace(certificate, occurrence=fresh_occurrence).validate()


def test_cut_provenance_uses_value_equality(delta_execution):
    _term, _artifacts, certificate = delta_execution
    same_identifier = (" " + certificate.occurrence_cut)[1:]
    assert same_identifier == certificate.occurrence_cut
    assert replace(
        certificate, occurrence_cut=same_identifier).validate() is True

    different_identifier = ProvenanceScope((992,)).cut()
    assert different_identifier != certificate.occurrence_cut
    with pytest.raises(ProvenanceError, match="occurrence"):
        replace(
            certificate, occurrence_cut=different_identifier).validate()


@pytest.mark.parametrize(("field", "bad_value"), (
    ("m1_emissions", 2),
    ("m2_emissions", 0),
    ("scrutinee_emissions", 2),
    ("complete_count", 1),
    ("block_cs_count", 2),
    ("classified_splice_count", 0),
    ("frame_count", 2),
    ("frame_gate_count", 1),
    ("synthetic_delta_count", 1),
    ("synthetic_map_count", 1),
    ("generic_tail_count", 1),
))
def test_certificate_rejects_wrong_execution_counts(
        delta_execution, field, bad_value):
    _term, _artifacts, certificate = delta_execution
    with pytest.raises(ProvenanceError):
        replace(certificate, **{field: bad_value}).validate()


def test_same_typed_wrong_branch_term_is_refused(delta_execution):
    _term, _artifacts, certificate = delta_execution
    first, second = certificate.branch_artifacts
    assert TP.type_of(first.term) == TP.type_of(second.term)
    assert first.term is not second.term
    wrong_first = first._replace(term=second.term)
    with pytest.raises(ProvenanceError):
        replace(
            certificate,
            branch_artifacts=(wrong_first, second)).validate()


def test_equal_width_wrong_formal_type_is_refused(delta_execution):
    _term, _artifacts, certificate = delta_execution
    name, expected = certificate.plan.formal_ports[0]
    wrong = Ten(Unit(), Unit())
    assert wrong != expected
    assert TP.width(wrong) == TP.width(expected)
    assert TP.semantic_dim(wrong) == TP.semantic_dim(expected)
    bad_ports = (
        ((name, wrong),) + certificate.plan.formal_ports[1:])
    bad_plan = replace(certificate.plan, formal_ports=bad_ports)
    with pytest.raises(TypeCheckError, match="formal port type disagrees"):
        replace(certificate, plan=bad_plan).validate()


def test_execution_trace_rejects_every_omitted_or_duplicated_event(
        delta_execution):
    _term, _artifacts, certificate = delta_execution
    trace = certificate.execution_trace
    assert len(trace) == 8
    for position, event in enumerate(trace):
        omitted = trace[:position] + trace[position + 1:]
        duplicated = trace[:position] + (event,) + trace[position:]
        for changed in (omitted, duplicated):
            with pytest.raises(ProvenanceError):
                replace(certificate, execution_trace=changed).validate()


def test_executor_helper_calls_and_t_artifact_are_exactly_once(monkeypatch):
    """Independent spies back the certificate's self-reported counters."""
    seen = {
        "branch": [],
        "complete": [],
        "block": [],
        "splice": [],
        "frame": [],
        "emit_block": [],
    }

    def wrap(name, key, predicate=lambda _args, _kwargs: True):
        original = getattr(TP, name)

        def spy(*args, **kwargs):
            result = original(*args, **kwargs)
            if predicate(args, kwargs):
                seen[key].append((args, kwargs, result))
            return result

        monkeypatch.setattr(TP, name, spy)

    wrap("_compile_branch_artifact", "branch")
    wrap("complete_branch", "complete")
    wrap("plan_use_block", "block")
    wrap(
        "seq_cut", "splice",
        lambda _args, kwargs:
            kwargs.get("label") == "cs:producer-first-splice")
    wrap("CSFrameAuthority", "frame")
    wrap("_emit_open_use_block", "emit_block")

    _clear_cs_audits()
    _result, artifacts = TP.compile_with_artifacts(_orientation_l_cs_term())
    assert {key: len(calls) for key, calls in seen.items()} == {
        "branch": 2,
        "complete": 2,
        "block": 1,
        "splice": 1,
        "frame": 1,
        "emit_block": 1,
    }
    assert len(TP._CS_EXECUTED) == 1
    certificate = TP._CS_EXECUTED[0]
    authority = certificate.authority
    for index, (args, kwargs, returned) in enumerate(seen["branch"]):
        normalized = certificate.plan.normalized_branches[index]
        formal = certificate.plan.formal_ports[index]
        parameter = certificate.branch_parameters[index]
        context = (tuple(authority.gamma_bindings[index])
                   + tuple(authority.delta_bindings))
        context_names = {binding.name for binding in context}
        assert args[0] is normalized
        assert returned is certificate.branch_artifacts[index]
        assert returned.term is args[0]
        assert returned.parameter is parameter
        assert tuple(returned.port_roots) == tuple(kwargs["port_roots"].items())
        assert kwargs["already_normalized"] is True
        assert kwargs["parameter"] is parameter
        assert parameter.logical == authority.ordered_summands[index]
        assert tuple(parameter.ingress_placement) == tuple(
            range(TP.width(authority.ordered_summands[index])))
        assert set(kwargs["env"]) == context_names
        assert set(kwargs["typed_env"]) == context_names
        retained_views = dict(returned.typed_inputs)
        roots = kwargs["port_roots"]
        assert set(retained_views) == context_names
        expected_root_keys = {
            ("payload", "ingress"), ("payload", "egress")}
        expected_root_keys.update(
            ("fibre", binding.owner_id) for binding in context)
        assert set(roots) == expected_root_keys
        for binding in context:
            view = kwargs["typed_env"][binding.name]
            assert retained_views[binding.name] is view
            assert (
                view.name, view.logical, view.owner_id,
                view.intro_cut, tuple(view.codes)) == (
                binding.name, binding.logical, binding.owner_id,
                binding.intro_cut, tuple(binding.codes))
            assert tuple(view.wires) == tuple(kwargs["env"][binding.name])
            assert roots[("fibre", binding.owner_id)] == binding.owner_id
        for polarity in ("ingress", "egress"):
            assert roots[("payload", polarity)] == (
                authority.branch_projections[index]
                [polarity].roles.payload[0])
        assert formal[0] not in kwargs["env"]
        assert formal[0] not in kwargs["typed_env"]
        free = tuple(TP._ordered_free_vars(args[0]))
        assert tuple(
            entry for entry in free if entry[0] == formal[0]) == (formal,)

    assert all(
        call[2] is completed
        for call, completed in zip(
            seen["complete"], certificate.completed_branches))
    assert seen["block"][0][2] is certificate.block_plan
    splice_result = seen["splice"][0][2]
    assert splice_result[0] is certificate.splice_boundary
    assert splice_result[1] is certificate.splice_ingress_face
    assert splice_result[2] is certificate.splice_egress_face
    _frame_args, frame_kwargs, frame_result = seen["frame"][0]
    assert frame_result is certificate.frame_authority
    assert frame_kwargs["source_boundary"] is certificate.splice_boundary
    assert frame_kwargs["framed_boundary"] is certificate.framed_boundary
    assert frame_kwargs["gate_count"] == certificate.frame_gate_count == 0
    assert seen["emit_block"][0][2] is certificate.block_plan
    splice_event = next(
        event for event in certificate.execution_trace
        if event.operation == "Splice")
    assert splice_event.detail[1] is splice_result[1]
    assert splice_event.detail[2] is splice_result[2]
    frame_event = next(
        event for event in certificate.execution_trace
        if event.operation == "Frame")
    assert frame_event.subject is frame_result
    assert frame_event.detail is certificate.framed_boundary
    assert frame_event.gate_count == frame_kwargs["gate_count"]

    t_artifacts = [
        artifact for artifact in artifacts
        if artifact.term is certificate.plan.scrutinee
    ]
    assert (
        certificate.m1_emissions, certificate.m2_emissions,
        certificate.scrutinee_emissions, certificate.complete_count,
        certificate.block_cs_count, certificate.classified_splice_count,
        certificate.frame_count) == (
        1, 1, len(t_artifacts), len(seen["complete"]),
        len(seen["block"]), len(seen["splice"]), len(seen["frame"]))
    assert t_artifacts == [certificate.scrutinee_artifact]
    assert certificate.validate() is True


def test_late_refusal_discards_stage_before_parent_commit(monkeypatch):
    """Even the last proof gate runs before the scratch circuit is appended."""
    term = _orientation_l_cs_term()
    created = []
    parent_commits = []
    real_circuit = TP.Circuit
    real_append = Circuit.append

    def circuit_factory(*args, **kwargs):
        circuit = real_circuit(*args, **kwargs)
        created.append(circuit)
        return circuit

    def append_spy(self, other):
        if created and self is created[0]:
            parent_commits.append(other)
        return real_append(self, other)

    class LateRefusal(Exception):
        pass

    def reject_certificate(_certificate):
        raise LateRefusal("certificate mutation sentinel")

    monkeypatch.setattr(TP, "Circuit", circuit_factory)
    monkeypatch.setattr(Circuit, "append", append_spy)
    monkeypatch.setattr(
        TP.CSExecutionCertificate, "validate", reject_certificate)
    _clear_cs_audits()

    with pytest.raises(TP.CSUnsupported) as error:
        TP.compile(term)
    assert isinstance(error.value.__cause__, LateRefusal)
    assert created
    assert created[0].n_gates == 0
    assert float(created[0].phase) == 0.0
    assert parent_commits == []
    assert TP._CS_PLANNED == []
    assert TP._CS_EXECUTED == []
    assert len(TP._CS_UNSUPPORTED) == 1


def test_missing_recognized_authority_never_downgrades(
        monkeypatch, delta_execution):
    _outer, _artifacts, baseline = delta_execution
    term = baseline.occurrence
    env = {
        binding.name: binding.wires
        for binding in baseline.authority.occurrence_bindings
    }
    shape = TP._recognize_cs_shape(term)
    assert shape is not None

    def reject_authority(_authority, complete=True):
        raise ProvenanceError("missing retained authority sentinel")

    monkeypatch.setattr(
        TP.CSContextAuthority, "validate", reject_authority)
    _clear_cs_audits()
    with pytest.raises(
            TP.CSUnsupported,
            match="recognized Emit-CS occurrence is unsupported") as error:
        TP.compile(term, env=env)
    assert isinstance(error.value.__cause__, ProvenanceError)
    assert TP._CS_PLANNED == []
    assert TP._CS_EXECUTED == []
    assert len(TP._CS_UNSUPPORTED) == 1


def test_obsolete_ast_path_and_distributor_emission_are_dead(monkeypatch):
    """Arm the removed constructors while a recognized occurrence executes."""
    occurrence = TP._normalize(_orientation_l_cs_term())
    shape = TP._recognize_cs_shape(occurrence)
    assert shape is not None
    assert shape.original_tail is not None
    original_normalize = TP._normalize
    original_seq_init = Seq.__init__

    class ObsoletePath(Exception):
        pass

    def preserve_occurrence(term):
        if term is occurrence:
            return occurrence
        return original_normalize(term)

    def forbid_delta(*_args, **_kwargs):
        raise ObsoletePath("synthetic distributor constructed")

    def forbid_map(*_args, **_kwargs):
        raise ObsoletePath("synthetic sum map constructed")

    def guard_seq(self, *args, **kwargs):
        first = args[0] if args else kwargs.get("f")
        if first is shape.scrutinee:
            raise ObsoletePath("synthetic Seq(T, ...) constructed")
        return original_seq_init(self, *args, **kwargs)

    monkeypatch.setattr(TP, "_normalize", preserve_occurrence)
    monkeypatch.setattr(
        type(shape.original_delta), "__init__", forbid_delta)
    monkeypatch.setattr(PlusMap, "__init__", forbid_map)
    monkeypatch.setattr(Seq, "__init__", guard_seq)

    _clear_cs_audits()
    result, artifacts = TP.compile_with_artifacts(occurrence)
    assert len(TP._CS_EXECUTED) == 1
    assert TP._CS_UNSUPPORTED == []
    certificate = TP._CS_EXECUTED[0]
    assert certificate.occurrence is occurrence
    assert result.circuit.n_gates == 0
    assert float(result.circuit.phase) == 0.0

    retained_leaves = tuple(
        record.leaf for record in certificate.authority.endpoint_transports)
    assert retained_leaves == (shape.original_tail,)
    forbidden = (
        shape.original_delta, shape.original_map, shape.original_tail)
    assert all(
        artifact.term is not leaf
        for artifact in artifacts for leaf in forbidden)
    assert certificate.synthetic_delta_count == 0
    assert certificate.synthetic_map_count == 0
    assert certificate.generic_tail_count == 0
    assert certificate.frame_gate_count == 0
