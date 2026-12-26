"""Focused, adversarial, mutation, and selection tests for the opt-in
post-compilation pytket output optimizer (`backends.optimize`).

Every semantic comparison is EXACT: full-matrix, rtol=0, no phase quotient.
"""

import json
import math
import os
import subprocess
import sys

import numpy as np
import pytest
from pytket.circuit import Circuit, OpType, Qubit
import pytket.passes

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "ocaml"))

import compile.to_pytket as TP  # noqa: E402
import backends.optimize as OPT  # noqa: E402
from backends.optimize import (  # noqa: E402
    AttemptRecord, BaselineRecord, CandidateRejected, FingerprintSchemaError,
    HARD_EXCLUDED_PASSES, Metrics, NoValidatedTargetError, OptimizationConfig,
    OptimizationConfigError, OptimizationInputError, OptimizerInvariantError,
    PassStep, build_portfolio, circuit_fingerprint, exact_oracle_admitted,
    full_cx_config, optimize_compiled, resolve_pass_constructor,
    score_target_circuit, select_winner, strip_nondeterministic_uuid_ids,
    validate_materialized_unitary_baseline, validate_semantics,
    validate_structure,
)
from core.perm import WirePerm  # noqa: E402
from lang.terms import GlobalPhase, Id, PlusMap, Seq, X as Xg  # noqa: E402
from lang.types import Q  # noqa: E402
from test_lam_direct_boundary import _fixture  # noqa: E402

SRC = os.path.join(os.path.dirname(__file__), "..", "src")
PY = sys.executable
ATOL = 1e-9

# Slow: skipped by default; run with `pytest --run-optimization`.
pytestmark = pytest.mark.optimization

# The 35 transformed attempts of full_exact_cx_v2 (the handoff section-9
# table minus the non-reproducible OptimisePhaseGadgets rows), in order.
EXPECTED_PROFILE_IDS = [
    "rr",
    "commute_rr", "debox__commute_rr",
    "synth_tket_rr", "debox__synth_tket_rr",
    "synth_tk_rr", "debox__synth_tk_rr",
    "peephole2q_noswap_rr", "debox__peephole2q_noswap_rr",
    "full_cx_noswap_rr", "debox__full_cx_noswap_rr",
    "full_tk2_noswap_lower_rr", "debox__full_tk2_noswap_lower_rr",
    "clifford_cx_noswap_full_rr", "debox__clifford_cx_noswap_full_rr",
    "clifford_tk2_noswap_full_lower_rr",
    "debox__clifford_tk2_noswap_full_lower_rr",
    "kak_cx_noswap_rr", "debox__kak_cx_noswap_rr",
    "kak_tk2_noswap_lower_rr", "debox__kak_tk2_noswap_lower_rr",
    "threeq_noswap_rr", "debox__threeq_noswap_rr",
    "full_cx_swap_repair_rr", "debox__full_cx_swap_repair_rr",
    "full_tk2_swap_repair_lower_rr", "debox__full_tk2_swap_repair_lower_rr",
    "clifford_cx_swap_repair_full_rr", "debox__clifford_cx_swap_repair_full_rr",
    "clifford_tk2_swap_repair_full_lower_rr",
    "debox__clifford_tk2_swap_repair_full_lower_rr",
    "kak_cx_swap_repair_rr", "debox__kak_cx_swap_repair_rr",
    "kak_tk2_swap_repair_lower_rr", "debox__kak_tk2_swap_repair_lower_rr",
]
FINALIZER_NAMES = ["RemoveImplicitQubitPermutation", "DecomposeBoxes",
                   "AutoRebase", "SquashTK1", "RemoveRedundancies",
                   "RemoveImplicitQubitPermutation"]
TRUSTED_LABEL = "trusted-pytket-2.11-implementation"


class _Stub:
    """A Compiled-shaped source: materialized identity WirePerm by default."""

    def __init__(self, circuit, perm=None):
        self.circuit = circuit
        self.perm = perm if perm is not None else WirePerm(
            list(range(circuit.n_qubits)))
        self.log = ["stub"]
        self.input_frame = None
        self.output_frame = None
        self.input_ports = ()
        self.output_ports = ()
        self.selected_boundary = object()
        self.root_cut_id = "stub-cut"
        self.factorization = ()
        self.global_phase = float(circuit.phase)


def _exact(a, b):
    return np.allclose(a, b, rtol=0.0, atol=ATOL)


def _identity_map(c):
    return all(v == k for k, v in c.implicit_qubit_permutation().items())


def _compiled(name):
    return TP.compile(_fixture(name), materialize=True)


def _swap3():
    return Circuit(2).CX(0, 1).CX(1, 0).CX(0, 1)


def _redundant():
    """Only a commuting pass can see this: Rz on the control commutes through
    the CX pair, which then cancels.  Plain RemoveRedundancies cannot."""
    return Circuit(2).CX(0, 1).Rz(0.3, 0).CX(0, 1)


# ===========================================================================
# Configuration gates
# ===========================================================================

def test_default_config_validates_and_round_trips():
    cfg = full_cx_config()
    js = cfg.to_json()
    assert json.loads(json.dumps(js)) == js
    assert js["optimizer_schema_version"] == "qpl-pytket-output-optimization-v1"
    assert js["portfolio_id"] == "full_exact_cx_v2"
    assert js["target_id"] == "cx_tk1_v1"
    assert js["cost_model_id"] == "cx_tk1_lex_v1"
    assert js["verification"] == "strict_exact_matrix"
    assert js["include_repaired_swap_profiles"] is True
    assert js["candidate_timeout_seconds"] is None
    assert js["candidate_parallelism"] == 1
    assert js["failure_policy"] == "fallback_source"
    assert js["cost_objective"] == ["n_2qb_gates", "depth_2q", "n_gates", "depth"]


@pytest.mark.parametrize("override", [
    {"portfolio_id": "reduced_v1"},
    {"target_id": "tk2_native_v1"},
    {"cost_model_id": "hardware_v1"},
    {"verification": "audited_standard_passes"},
    {"include_repaired_swap_profiles": False},
    {"candidate_parallelism": 2},
    {"candidate_timeout_seconds": 5.0},
    {"optimizer_schema_version": "qpl-pytket-output-optimization-v2"},
    {"failure_policy": "ignore"},
    {"exact_atol": 0.5},
    {"candidate_command_limit": 0},
    {"exact_matrix_hard_qubit_cap": 0},
])
def test_fixed_fields_reject_overrides(override):
    with pytest.raises(OptimizationConfigError):
        full_cx_config(**override)


def test_non_config_object_rejected_before_any_work():
    with pytest.raises(OptimizationConfigError):
        optimize_compiled(_Stub(Circuit(1)), config={"optimize": True})


def test_command_limit_formula():
    assert OPT.default_command_limit(12) == 4096
    assert OPT.default_command_limit(0) == 4096
    assert OPT.default_command_limit(200) == 6400
    assert OPT.default_command_limit(200000) == 200000
    assert full_cx_config(candidate_command_limit=7).command_limit_for(500) == 7


# ===========================================================================
# Input and immutability gates
# ===========================================================================

def test_materialized_identity_wireperm_accepted():
    out = optimize_compiled(_compiled("ho_direct_h"), config=full_cx_config())
    assert out.report.target_satisfied is True


def test_deferred_output_survives_optimizer_and_strict_mode_stays_strict():
    from backends.wiring import logical_matrix
    r = TP.compile(_fixture("ho_direct_h"), materialize=False)
    assert list(r.perm.new_to_old) != list(range(len(r.perm.new_to_old)))
    with pytest.raises(OptimizationInputError):
        validate_materialized_unitary_baseline(r)
    out = optimize_compiled(r, config=full_cx_config())
    assert out.target_satisfied
    assert out.circuit.n_gates_of_type(OpType.CX) == 0
    np.testing.assert_allclose(logical_matrix(out.circuit, out.physical_perm),
                               logical_matrix(r.circuit, r.physical_perm), atol=ATOL, rtol=0)


def test_source_with_implicit_permutation_rejected():
    c = _swap3()
    pytket.passes.FullPeepholeOptimise(
        allow_swaps=True, target_2qb_gate=OpType.CX).apply(c)
    assert not _identity_map(c)
    with pytest.raises(OptimizationInputError):
        optimize_compiled(_Stub(c), config=full_cx_config())


def test_source_with_bits_or_nonunitary_ops_rejected():
    m = Circuit(1, 1)
    m.Measure(0, 0)
    with pytest.raises(OptimizationInputError):
        validate_materialized_unitary_baseline(_Stub(m))
    r = Circuit(1)
    r.Reset(0)
    with pytest.raises(OptimizationInputError):
        validate_materialized_unitary_baseline(_Stub(r))


def test_each_candidate_gets_a_distinct_fresh_copy(monkeypatch):
    src = _redundant()
    copies = []
    original_copy = Circuit.copy

    def counting_copy(self):
        c = original_copy(self)
        if self is src:
            copies.append(c)
        return c
    monkeypatch.setattr(Circuit, "copy", counting_copy)
    out = optimize_compiled(_Stub(src), config=full_cx_config())
    # one scoring-baseline copy + 35 candidate copies, all distinct objects
    assert len(copies) == 36
    assert len({id(c) for c in copies}) == 36
    assert out.circuit is not src
    for a in out.report.attempts:
        if a.circuit is not None:
            assert a.circuit is not src


def _raw_state(c):
    return (json.dumps(c.to_dict(), sort_keys=True), float(c.phase),
            list(c.qubits), list(c.bits), repr(c.get_commands()),
            [(k, v) for k, v in c.implicit_qubit_permutation().items()])


def test_source_unchanged_after_success_rejection_and_pass_exception(monkeypatch):
    src = _compiled("qswitch_hs_specialized")
    before = _raw_state(src.circuit)
    out = optimize_compiled(src, config=full_cx_config())
    assert out.report.status == "improved"
    assert _raw_state(src.circuit) == before

    class Boom:
        def to_dict(self):
            return {"fake": "CommuteThroughMultis"}

        def apply(self, unit, safety_mode=None):
            raise RuntimeError("boom")
    monkeypatch.setattr(pytket.passes, "CommuteThroughMultis", lambda: Boom())
    out2 = optimize_compiled(src, config=full_cx_config())
    assert _raw_state(src.circuit) == before
    rejected = {a.profile_id for a in out2.report.attempts if a.status == "rejected"
                and a.reason == "pass-exception" and "boom" in str(a.detail)}
    assert rejected == {"commute_rr", "debox__commute_rr"}


def _with_fresh_control_box(circuit):
    # A controlled exchange in a compiled switch can now be native.
    box = pytket.circuit.QControlBox(pytket.circuit.Op.create(OpType.SWAP), 1)
    return circuit.add_qcontrolbox(box, [0, 1, 2])


def test_fingerprint_stable_across_independent_compilations():
    a = _compiled("qswitch_abstract_sealed").circuit
    b = _compiled("qswitch_abstract_sealed").circuit
    assert circuit_fingerprint(a) == circuit_fingerprint(b)
    a, b = _with_fresh_control_box(a), _with_fresh_control_box(b)
    assert "QControlBox" in {cmd.op.type.name for cmd in a.get_commands()}
    # raw dicts differ (fresh box UUIDs) ...
    assert json.dumps(a.to_dict(), sort_keys=True) != json.dumps(
        b.to_dict(), sort_keys=True)
    # ... normalized fingerprints agree
    assert circuit_fingerprint(a) == circuit_fingerprint(b)
    # a phase change, a command change, a box payload change all show
    p = a.copy()
    p.add_phase(0.25)
    assert circuit_fingerprint(p) != circuit_fingerprint(a)
    g = a.copy()
    g.H(0)
    assert circuit_fingerprint(g) != circuit_fingerprint(a)
    h1 = Circuit(2)
    h1.add_qcontrolbox(
        pytket.circuit.QControlBox(pytket.circuit.Op.create(OpType.H), 1), [0, 1])
    s1 = Circuit(2)
    s1.add_qcontrolbox(
        pytket.circuit.QControlBox(pytket.circuit.Op.create(OpType.S), 1), [0, 1])
    assert circuit_fingerprint(h1) != circuit_fingerprint(s1)


def test_uuid_stripping_is_box_scoped_and_fails_closed():
    some_uuid = "76397c21-ecbc-418e-8ef3-9aa30bdcaf6a"
    # UUID-shaped id without a *Box sibling type is retained verbatim
    kept = strip_nondeterministic_uuid_ids(
        {"type": "CX", "id": some_uuid, "args": [1, 2]})
    assert kept == {"type": "CX", "id": some_uuid, "args": [1, 2]}
    # box id stripped, nested boxes too, list order retained
    stripped = strip_nondeterministic_uuid_ids(
        {"commands": [{"op": {"type": "QControlBox", "box": {
            "type": "QControlBox", "id": some_uuid,
            "op": {"type": "CircBox", "box": {"type": "CircBox", "id": some_uuid,
                                              "circuit": {"commands": [3, 1, 2]}}}}}}]})
    assert stripped == {"commands": [{"op": {"type": "QControlBox", "box": {
        "type": "QControlBox",
        "op": {"type": "CircBox", "box": {"type": "CircBox",
                                          "circuit": {"commands": [3, 1, 2]}}}}}}]}
    with pytest.raises(FingerprintSchemaError):
        strip_nondeterministic_uuid_ids({"type": "QControlBox", "id": "not-a-uuid"})
    with pytest.raises(FingerprintSchemaError):
        strip_nondeterministic_uuid_ids({"type": "Unitary1qBox", "id": 7})


def test_retained_authority_objects_unchanged_by_identity():
    src = _compiled("cs_switch2_specialized")
    retained = {name: getattr(src, name) for name in (
        "log", "input_frame", "output_frame", "input_ports", "output_ports",
        "selected_boundary", "factorization")}
    cut = src.root_cut_id
    out = optimize_compiled(src, config=full_cx_config())
    assert out.source is src
    for name, obj in retained.items():
        assert getattr(out.source, name) is obj, name
    assert out.source.root_cut_id == cut
    assert out.source.perm is src.perm
    assert list(out.source.perm.new_to_old) == list(range(src.circuit.n_qubits))


def test_optimizer_does_not_touch_cs_registries_or_certificates():
    from test_lam_direct_boundary import _context_block
    src, _ = _context_block(_fixture("qswitch_partial_fH"), materialize=True)
    assert (len(TP._CS_PLANNED), len(TP._CS_EXECUTED), len(TP._CS_UNSUPPORTED)) \
        == (1, 1, 0)
    cert = TP._CS_EXECUTED[0]
    plan = TP._CS_PLANNED[0]
    blocks = list(TP._USE_BLOCK_OBSERVED)
    out = optimize_compiled(src, config=full_cx_config())
    assert out.report.status == "improved"
    assert (len(TP._CS_PLANNED), len(TP._CS_EXECUTED), len(TP._CS_UNSUPPORTED)) \
        == (1, 1, 0)
    assert TP._CS_EXECUTED[0] is cert
    assert TP._CS_PLANNED[0] is plan
    assert list(TP._USE_BLOCK_OBSERVED) == blocks
    assert cert.validate() is True


def test_optimizer_never_calls_compile(monkeypatch):
    src = _compiled("qswitch_hs_specialized")
    calls = []
    original = TP.compile

    def counting(*a, **k):
        calls.append(1)
        return original(*a, **k)
    monkeypatch.setattr(TP, "compile", counting)
    optimize_compiled(src, config=full_cx_config())
    assert calls == []


# ===========================================================================
# Exact phase gates
# ===========================================================================

def test_identity_versus_minus_identity_is_rejected():
    src = Circuit(1)
    cand = Circuit(1)
    cand.add_phase(1.0)  # -I
    assert np.allclose(src.get_unitary() * -1, cand.get_unitary())
    with pytest.raises(CandidateRejected) as e:
        validate_semantics(src.get_unitary(), cand, full_cx_config())
    assert e.value.reason == "exact-unitary-mismatch"


def test_ix_ix_stays_minus_identity_through_optimization():
    iX = Seq(Xg(0, Q()), GlobalPhase(math.pi / 2, Q()))
    src = TP.compile(Seq(iX, iX), materialize=True)
    assert _exact(src.circuit.get_unitary(), -np.eye(2))
    out = optimize_compiled(src, config=full_cx_config())
    assert _exact(out.circuit.get_unitary(), -np.eye(2))
    assert not _exact(out.circuit.get_unitary(), np.eye(2))


def test_controlled_payload_global_phase_is_relative_and_preserved():
    src = TP.compile(PlusMap(Q(), Q(), GlobalPhase(math.pi, Q()), Id(Q())),
                     materialize=True)
    U = src.circuit.get_unitary()
    assert _exact(np.diag(U), np.array([-1, -1, 1, 1], complex))
    out = optimize_compiled(src, config=full_cx_config())
    assert _exact(out.circuit.get_unitary(), U)
    # a candidate that drops the relative phase is projectively wrong too
    # but, more to the point, exactly wrong: it must be rejected.
    with pytest.raises(CandidateRejected):
        validate_semantics(U, Circuit(2), full_cx_config())


def test_phase_relocation_with_same_matrix_is_accepted():
    # Rz(2) = -I, so TK1(0,0,2.5) with circuit phase +1.0 equals
    # TK1(0,0,0.5) exactly while the raw phase fields differ.
    src = Circuit(1).TK1(0, 0, 0.5, 0)
    cand = Circuit(1).TK1(0, 0, 2.5, 0)
    cand.add_phase(1.0)
    assert float(src.phase) != float(cand.phase)
    validate_structure(src, cand)
    verdict = validate_semantics(src.get_unitary(), cand, full_cx_config())
    assert verdict.verification_class == "independently-exact-verified"
    assert verdict.max_error < ATOL


def test_projectively_correct_phase_wrong_candidate_rejected():
    c = (Circuit(3).CX(1, 0).V(2).CX(1, 0).CX(2, 0).S(2).CX(2, 0))
    d = c.copy()
    # NOT registered in production; used only to prove the oracle bites.
    pytket.passes.CliffordResynthesis(allow_swaps=False).apply(d)
    U, V = c.get_unitary(), d.get_unitary()
    assert _exact(U * 1j, V)            # equal up to a factor of i ...
    assert not _exact(U, V)             # ... and therefore NOT equal
    with pytest.raises(CandidateRejected) as e:
        validate_semantics(U, d, full_cx_config())
    assert e.value.reason == "exact-unitary-mismatch"


def test_selected_output_reports_the_selected_circuit_phase():
    src = _compiled("ho_direct_h")
    out = optimize_compiled(src, config=full_cx_config())
    assert out.global_phase == float(out.circuit.phase)
    # The CX/TK1 rebase moves phase into the scalar: a copied source phase
    # would be wrong here.
    assert float(src.circuit.phase) == 0.0
    assert out.global_phase != float(src.circuit.phase)
    assert _exact(out.circuit.get_unitary(), src.circuit.get_unitary())


# ===========================================================================
# Permutation gates
# ===========================================================================

def test_three_cx_swap_is_never_scored_with_a_hidden_permutation():
    s = _swap3()
    hidden = s.copy()
    pytket.passes.FullPeepholeOptimise(
        allow_swaps=True, target_2qb_gate=OpType.CX).apply(hidden)
    assert hidden.n_gates == 0 and not _identity_map(hidden)

    out = optimize_compiled(_Stub(s), config=full_cx_config())
    rec = next(a for a in out.report.attempts
               if a.profile_id == "full_cx_swap_repair_rr")
    assert rec.status == "accepted"
    names = [p.name for p in rec.passes]
    assert names[:2] == ["FullPeepholeOptimise", "RemoveImplicitQubitPermutation"]
    assert rec.passes[0].commands_after == 0        # hidden-perm form ...
    assert rec.passes[1].commands_after == 1        # ... made explicit (SWAP)
    assert rec.metrics.score == (3, 3, 3, 3)        # scored AFTER repair+rebase
    assert _exact(rec.circuit.get_unitary(), s.get_unitary())
    assert _identity_map(rec.circuit)
    # cheaper-before-repair is not cheaper-after: the baseline wins the tie
    assert out.report.winner.kind == "scoring_baseline"
    assert out.report.scoring_baseline.metrics.score == (3, 3, 3, 3)


def test_final_permutation_materialization_runs_for_noswap_profiles():
    out = optimize_compiled(_Stub(_redundant()), config=full_cx_config())
    for a in out.report.attempts:
        if a.status == "accepted":
            names = [p.name for p in a.passes]
            assert names[-6:] == FINALIZER_NAMES, a.profile_id
            assert a.finalizer.implicit_after_finalizer == \
                [[["q", [i]], ["q", [i]]] for i in range(2)]


def test_three_wire_non_involutive_permutation_direction():
    cyc = Circuit(3).SWAP(0, 1).SWAP(1, 2)
    hidden = cyc.copy()
    pytket.passes.FullPeepholeOptimise(
        allow_swaps=True, target_2qb_gate=OpType.CX).apply(hidden)
    assert hidden.n_gates == 0
    perm = hidden.implicit_qubit_permutation()
    assert perm[Qubit(0)] != Qubit(0) and perm[perm[Qubit(0)]] != Qubit(0)
    out = optimize_compiled(_Stub(cyc), config=full_cx_config())
    assert _exact(out.circuit.get_unitary(), cyc.get_unitary())
    for a in out.report.attempts:
        if a.status == "accepted":
            assert _exact(a.circuit.get_unitary(), cyc.get_unitary()), a.profile_id


def test_unit_id_changes_rejected_even_when_dimensions_agree():
    src = Circuit(2).CX(0, 1)
    renamed = Circuit()
    renamed.add_q_register("r", 2)
    renamed.CX(Qubit("r", 0), Qubit("r", 1))
    assert renamed.get_unitary().shape == src.get_unitary().shape
    with pytest.raises(CandidateRejected) as e:
        validate_structure(src, renamed)
    assert e.value.reason == "interface-changed"


def test_optimizer_returns_assignment_without_mutating_source_authority():
    src = _compiled("te_equal_typed")
    perm_before = list(src.perm.new_to_old)
    fin, fout = src.input_frame, src.output_frame
    out = optimize_compiled(src, config=full_cx_config())
    assert list(src.perm.new_to_old) == perm_before
    assert out.source.input_frame is fin and out.source.output_frame is fout
    assert out.perm == src.perm and out.output_frame is fout


# ===========================================================================
# Portfolio, scoring, and failure gates
# ===========================================================================

def test_portfolio_is_exactly_the_35_normative_attempts():
    profiles = build_portfolio(full_cx_config())
    assert [p.profile_id for p in profiles] == EXPECTED_PROFILE_IDS
    assert [p.attempt_index for p in profiles] == list(range(35))
    assert sum(1 for p in profiles if not p.early_debox) == 18
    assert sum(1 for p in profiles if p.early_debox) == 17
    for p in profiles:
        assert (p.steps[0].name == "DecomposeBoxes") == p.early_debox
        for s in p.steps:
            assert s.name not in HARD_EXCLUDED_PASSES
            if s.name == "KAKDecomposition":
                assert dict(s.kwargs)["cx_fidelity"] == 1.0
            if s.name == "DecomposeTK2":
                assert dict(s.kwargs) == {"allow_swaps": False}


def test_report_emits_all_35_records_and_never_stops_early():
    out = optimize_compiled(_compiled("qswitch_hs_specialized"),
                            config=full_cx_config())
    assert out.report.status == "improved"
    assert [a.profile_id for a in out.report.attempts] == EXPECTED_PROFILE_IDS
    assert all(a.status in ("accepted", "rejected") for a in out.report.attempts)
    assert len(out.report.accepted_attempts()) > 1


def test_pass_exception_rejects_only_that_candidate(monkeypatch):
    class Boom:
        def to_dict(self):
            return {"fake": True}

        def apply(self, unit, safety_mode=None):
            raise RuntimeError("synthetic pass failure")
    monkeypatch.setattr(pytket.passes, "SynthesiseTK", lambda: Boom())
    out = optimize_compiled(_Stub(_redundant()), config=full_cx_config())
    by_id = {a.profile_id: a for a in out.report.attempts}
    assert by_id["synth_tk_rr"].status == "rejected"
    assert by_id["synth_tk_rr"].reason == "pass-exception"
    assert by_id["debox__synth_tk_rr"].status == "rejected"
    assert by_id["rr"].status == "accepted"
    assert by_id["commute_rr"].status == "accepted"
    assert len(out.report.attempts) == 35
    assert out.report.target_satisfied


def test_predicate_failure_on_boxes_rejects_only_that_candidate():
    boxed = _with_fresh_control_box(Circuit(3))
    out = optimize_compiled(_Stub(boxed), config=full_cx_config())
    by_id = {a.profile_id: a for a in out.report.attempts}
    # box-bearing source: the non-debox synthesis cores fail their
    # predicates, their debox variants succeed, and `rr` always succeeds
    assert by_id["full_cx_noswap_rr"].status == "rejected"
    assert by_id["full_cx_noswap_rr"].reason == "pass-exception"
    assert by_id["debox__full_cx_noswap_rr"].status == "accepted"
    assert by_id["threeq_noswap_rr"].status == "rejected"
    assert by_id["rr"].status == "accepted"
    assert out.report.status == "improved"


def test_command_growth_limit_rejects_only_that_candidate():
    src = _swap3()
    # the baseline finalizer never exceeds 3 commands on this source; some
    # synthesis cores do and are rejected individually
    out = optimize_compiled(_Stub(src),
                            config=full_cx_config(candidate_command_limit=3))
    assert out.report.scoring_baseline.status == "accepted"
    by_id = {a.profile_id: a for a in out.report.attempts}
    assert by_id["rr"].status == "accepted"
    limited = [a for a in out.report.attempts
               if a.reason == "command-limit-exceeded"]
    assert limited, "expected at least one candidate over the limit"
    for a in limited:
        assert a.status == "rejected"
        assert a.detail["limit"] == 3
    assert out.report.target_satisfied


def test_structure_rejections():
    src = Circuit(2).CX(0, 1)
    with pytest.raises(CandidateRejected) as e:
        validate_structure(src, Circuit(2).H(0))
    assert e.value.reason == "target-invalid"
    with pytest.raises(CandidateRejected) as e:
        validate_structure(src, Circuit(3).CX(0, 1))
    assert e.value.reason == "interface-changed"
    extra_bit = Circuit(2, 1).CX(0, 1)
    with pytest.raises(CandidateRejected) as e:
        validate_structure(src, extra_bit)
    assert e.value.reason == "interface-changed"
    nonunitary = Circuit(2).CX(0, 1)
    nonunitary.Reset(0)
    with pytest.raises(CandidateRejected) as e:
        validate_structure(src, nonunitary)
    assert e.value.reason == "nonunitary-surface"
    hidden = _swap3()
    pytket.passes.FullPeepholeOptimise(
        allow_swaps=True, target_2qb_gate=OpType.CX).apply(hidden)
    with pytest.raises(CandidateRejected) as e:
        validate_structure(src, hidden)
    assert e.value.reason == "residual-implicit-permutation"
    # a box has no declared lowering cost in cx_tk1_v1: target-invalid
    boxed = Circuit(2)
    boxed.add_qcontrolbox(
        pytket.circuit.QControlBox(pytket.circuit.Op.create(OpType.H), 1), [0, 1])
    with pytest.raises(CandidateRejected) as e:
        validate_structure(src, boxed)
    assert e.value.reason == "target-invalid"


def test_baseline_and_candidates_share_the_finalizer_and_basis():
    out = optimize_compiled(_compiled("qswitch_hs_specialized"),
                            config=full_cx_config())
    assert [p.name for p in out.report.scoring_baseline.passes] == FINALIZER_NAMES
    for a in out.report.accepted_attempts():
        assert [p.name for p in a.passes][-6:] == FINALIZER_NAMES
        assert {name for name, _ in a.metrics.gate_histogram} <= {"CX", "TK1"}
        assert a.metrics.score == score_target_circuit(a.circuit)
    assert {name for name, _ in out.report.scoring_baseline.metrics.gate_histogram} \
        <= {"CX", "TK1"}


def test_raw_tk2_counts_are_never_the_score():
    out = optimize_compiled(_compiled("qswitch_hs_specialized"),
                            config=full_cx_config())
    tk2 = [a for a in out.report.accepted_attempts()
           if "tk2" in a.profile_id]
    assert tk2
    for a in tk2:
        assert "TK2" not in dict(a.metrics.gate_histogram)
        assert all(cmd.op.type in (OpType.CX, OpType.TK1)
                   for cmd in a.circuit.get_commands())


def _fake_attempt(index, profile_id, score):
    m = Metrics(score, 2, [["CX", score[0]]], f"sha256:{profile_id}", 0.0)
    return AttemptRecord(index, profile_id, False, "accepted", "validated",
                         {}, (), None, None, m, Circuit(2))


def _fake_baseline(score):
    m = Metrics(score, 2, [["CX", score[0]]], "sha256:baseline", 0.0)
    return BaselineRecord("accepted", "target-finalized", {}, (), None, None,
                          m, Circuit(2))


def test_scoring_baseline_wins_ties_and_strict_improvement_is_required():
    base = _fake_baseline((2, 2, 3, 3))
    tie = [_fake_attempt(0, "rr", (2, 2, 3, 3)),
           _fake_attempt(1, "x", (2, 2, 3, 4))]
    winner, chosen = select_winner(base, tie)
    assert winner.kind == "scoring_baseline" and chosen is base
    assert "tie" in winner.tie_break
    better = tie + [_fake_attempt(5, "y", (2, 2, 2, 2))]
    winner, chosen = select_winner(base, better)
    assert winner.kind == "transformed" and winner.profile_id == "y"
    assert winner.score == (2, 2, 2, 2)


def test_equal_transformed_scores_break_on_attempt_index_not_order():
    base = _fake_baseline((9, 9, 9, 9))
    a = _fake_attempt(7, "late_profile", (1, 1, 1, 1))
    b = _fake_attempt(3, "early_profile", (1, 1, 1, 1))
    for order in ([a, b], [b, a]):
        winner, chosen = select_winner(base, order)
        assert winner.attempt_index == 3 and chosen is b
        assert "3" in winner.tie_break


def test_selected_score_is_the_minimum_over_everything():
    base = _fake_baseline((4, 4, 4, 4))
    attempts = [_fake_attempt(i, f"p{i}", s) for i, s in enumerate(
        [(5, 1, 1, 1), (4, 4, 4, 4), (3, 9, 9, 9), (3, 8, 1, 1), (6, 0, 0, 0)])]
    winner, _ = select_winner(base, attempts)
    assert winner.score == min([base.metrics.score] + [a.metrics.score
                                                       for a in attempts])
    assert winner.profile_id == "p3"


def test_small_redundant_circuit_strictly_improves():
    out = optimize_compiled(_Stub(_redundant()), config=full_cx_config())
    assert out.report.scoring_baseline.metrics.score == (2, 2, 3, 3)
    assert out.report.status == "improved"
    assert out.report.winner.score < out.report.scoring_baseline.metrics.score
    assert out.report.winner.score[0] == 0
    assert _exact(out.circuit.get_unitary(), _redundant().get_unitary())
    assert out.report.pytket_version == pytket.__version__


def test_repeated_sweeps_are_deterministic():
    src = _compiled("qswitch_hs_specialized")
    r1 = optimize_compiled(src, config=full_cx_config()).report.to_json()
    r2 = optimize_compiled(src, config=full_cx_config()).report.to_json()
    assert r1 == r2
    assert json.loads(json.dumps(r1)) == r1
    assert "runtime" not in json.dumps(r1)


def test_all_candidates_rejected_returns_validated_baseline(monkeypatch):
    original = OPT._Runner.run

    def run(self, circuit, step, *, phase):
        if phase == "core":
            raise CandidateRejected("forced-rejection", {"step": step.name})
        return original(self, circuit, step, phase=phase)
    monkeypatch.setattr(OPT._Runner, "run", run)
    out = optimize_compiled(_Stub(_redundant()), config=full_cx_config())
    assert out.report.status == "scoring-baseline-selected"
    assert out.report.target_satisfied
    assert all(a.status == "rejected" and a.reason == "forced-rejection"
               for a in out.report.attempts)
    assert len(out.report.attempts) == 35
    assert out.circuit is out.report.scoring_baseline.circuit
    assert _exact(out.circuit.get_unitary(), _redundant().get_unitary())


def test_hard_exclusions_cannot_be_registered():
    for name in ("CliffordResynthesis", "PauliSimp", "ZXGraphlikeOptimisation",
                 "RemovePhaseOps", "RoundAngles", "SimplifyInitial", "RepeatPass"):
        assert name in HARD_EXCLUDED_PASSES
        with pytest.raises(OptimizerInvariantError):
            resolve_pass_constructor(name)
        with pytest.raises(OptimizerInvariantError):
            OPT._build_pass(PassStep(name))
    names = {s.name for p in build_portfolio(full_cx_config()) for s in p.steps}
    assert not (names & HARD_EXCLUDED_PASSES)
    assert not ({s.name for s in OPT.FINALIZER_STEPS} & HARD_EXCLUDED_PASSES)


def test_nonreproducible_passes_cannot_be_registered():
    # OptimisePhaseGadgets is exact but returns a different gate realization
    # per process in pinned pytket 2.11; a golden built from it cannot be
    # byte-identical run to run, so it is held out of every portfolio.
    assert "OptimisePhaseGadgets" in OPT.NONREPRODUCIBLE_PASSES
    with pytest.raises(OptimizerInvariantError):
        resolve_pass_constructor("OptimisePhaseGadgets")
    with pytest.raises(OptimizerInvariantError):
        OPT._build_pass(PassStep("OptimisePhaseGadgets"))
    names = {s.name for p in build_portfolio(full_cx_config()) for s in p.steps}
    assert not (names & OPT.NONREPRODUCIBLE_PASSES)
    assert not any("phase_gadget" in p.profile_id
                   for p in build_portfolio(full_cx_config()))


def test_sweep_is_reproducible_across_processes():
    """Two fresh interpreters must produce byte-identical reports -- winner,
    every attempt, every fingerprint.  An in-process repeat cannot see
    pointer-ordered nondeterminism inside a pass; separate processes can.
    select5_sealed is the fixture on which OptimisePhaseGadgets varied."""
    code = (
        "import json, sys; sys.path.insert(0, 'python/tests'); "
        "sys.path.insert(0, 'ocaml'); "
        "from bridge import parse_term; import compile.to_pytket as TP; "
        "from backends.optimize import optimize_compiled, full_cx_config; "
        "t = parse_term(json.load(open('python/tests/fixtures/select5_sealed.json'))); "
        "r = TP.compile(t, materialize=True); "
        "print(json.dumps(optimize_compiled(r, config=full_cx_config()).report.to_json(), sort_keys=True))"
    )
    root = os.path.join(os.path.dirname(__file__), "..", "..")
    env = dict(os.environ, PYTHONPATH=SRC)
    outs = []
    for _ in range(2):
        r = subprocess.run([PY, "-c", code], cwd=root, env=env,
                           capture_output=True, text=True, timeout=600)
        assert r.returncode == 0, r.stderr
        outs.append(r.stdout.strip().splitlines()[-1])
    assert outs[0] == outs[1]
    report = json.loads(outs[0])
    assert len(report["attempts"]) == 35 and report["target_satisfied"]


@pytest.mark.parametrize("policy", ["fallback_source",
                                    "raise_if_no_validated_target"])
def test_scoring_finalizer_failure_blocks_all_attempts(monkeypatch, policy):
    monkeypatch.setattr(
        OPT, "validate_structure",
        lambda s, c: (_ for _ in ()).throw(
            CandidateRejected("forced-target-failure")))
    src = _Stub(_redundant())
    cfg = full_cx_config(failure_policy=policy)
    if policy == "fallback_source":
        out = optimize_compiled(src, config=cfg)
        report = out.report
        assert out.circuit is src.circuit
        assert out.global_phase == float(src.circuit.phase)
    else:
        with pytest.raises(NoValidatedTargetError) as e:
            optimize_compiled(src, config=cfg)
        assert e.value.source is src
        report = e.value.report
    assert report.status == "no-valid-target-output"
    assert report.target_satisfied is False
    assert report.scoring_baseline.status == "rejected"
    assert report.winner.kind == "source_fallback" and report.winner.score is None
    assert len(report.attempts) == 35
    assert all(a.status == "skipped"
               and a.reason == "blocked-by-scoring-baseline"
               for a in report.attempts)


@pytest.mark.parametrize("policy", ["fallback_source",
                                    "raise_if_no_validated_target"])
def test_candidate_failures_behave_identically_under_both_policies(
        monkeypatch, policy):
    class Boom:
        def to_dict(self):
            return {}

        def apply(self, unit, safety_mode=None):
            raise RuntimeError("boom")
    monkeypatch.setattr(pytket.passes, "SynthesiseTket", lambda: Boom())
    out = optimize_compiled(_Stub(_redundant()),
                            config=full_cx_config(failure_policy=policy))
    assert out.report.target_satisfied
    by_id = {a.profile_id: a for a in out.report.attempts}
    assert by_id["synth_tket_rr"].status == "rejected"
    assert out.report.status == "improved"


@pytest.mark.parametrize("policy", ["fallback_source",
                                    "raise_if_no_validated_target"])
def test_forced_source_mutation_raises_invariant_error(monkeypatch, policy):
    src = _Stub(_redundant())
    original = OPT._Runner.run
    mutated = []

    def run(self, circuit, step, *, phase):
        if phase == "core" and not mutated:
            mutated.append(True)
            src.circuit.H(0)      # the forbidden act
        return original(self, circuit, step, phase=phase)
    monkeypatch.setattr(OPT._Runner, "run", run)
    with pytest.raises(OptimizerInvariantError):
        optimize_compiled(src, config=full_cx_config(failure_policy=policy))


# ===========================================================================
# Large-circuit verification gates
# ===========================================================================

def _forbid_unitary(monkeypatch):
    def boom(self):
        raise AssertionError("get_unitary must not run")
    monkeypatch.setattr(Circuit, "get_unitary", boom)


def test_admission_rule():
    cfg = full_cx_config()
    assert exact_oracle_admitted(10, cfg)
    assert not exact_oracle_admitted(11, cfg)
    assert OPT.exact_matrix_bytes(10) == 16 * 4 ** 10
    # one matrix fits 8 MiB at n=9 (4 MiB) but 8 matrices do not
    tight = full_cx_config(exact_matrix_budget_bytes=8 * 1024 * 1024)
    assert OPT.exact_matrix_bytes(9) <= tight.exact_matrix_budget_bytes
    assert not exact_oracle_admitted(9, tight)
    assert exact_oracle_admitted(7, tight)


def test_budget_is_checked_before_any_unitary_finalizer_or_pass(monkeypatch):
    _forbid_unitary(monkeypatch)

    def forbidden(self, *a, **k):
        raise AssertionError("a pass ran on an over-cap source")
    monkeypatch.setattr(OPT._Runner, "run", forbidden)
    for circuit, cfg in ((Circuit(11), full_cx_config()),
                         (Circuit(9), full_cx_config(
                             exact_matrix_budget_bytes=8 * 1024 * 1024))):
        src = _Stub(circuit)
        out = optimize_compiled(src, config=cfg)
        assert out.circuit is src.circuit
        assert out.report.exact_oracle_admitted is False
        assert out.report.status == "verification-unavailable"
        assert out.report.reason == "exact-oracle-budget"
        assert out.report.target_satisfied is False
        assert out.report.scoring_baseline is None
        assert out.report.winner.score is None
        assert len(out.report.attempts) == 35
        assert all(a.status == "skipped" and a.reason == "verification-unavailable"
                   and a.verdict is None and a.metrics is None
                   for a in out.report.attempts)
        assert TRUSTED_LABEL not in json.dumps(out.report.to_json())


def test_over_cap_strict_policy_raises_after_immutability_check(monkeypatch):
    _forbid_unitary(monkeypatch)
    seen = []
    original = OPT.assert_source_unchanged

    def recording(*a, **k):
        seen.append(True)
        return original(*a, **k)
    monkeypatch.setattr(OPT, "assert_source_unchanged", recording)
    src = _Stub(Circuit(11))
    with pytest.raises(NoValidatedTargetError) as e:
        optimize_compiled(src, config=full_cx_config(
            failure_policy="raise_if_no_validated_target"))
    assert seen == [True]
    assert e.value.source is src
    assert len(e.value.report.attempts) == 35
    assert e.value.report.reason == "exact-oracle-budget"


# ===========================================================================
# Import and discovery gates
# ===========================================================================

def _fresh(code):
    env = dict(os.environ, PYTHONPATH=SRC)
    return subprocess.run([PY, "-c", code], env=env, capture_output=True,
                          text=True, timeout=300)


def test_fresh_interpreter_import_orders():
    a = _fresh("import compile.to_pytket; import backends.optimize; print('A')")
    assert a.returncode == 0 and a.stdout.strip() == "A", a.stderr
    b = _fresh("import backends.optimize; import compile.to_pytket; print('B')")
    assert b.returncode == 0 and b.stdout.strip() == "B", b.stderr


def test_backends_package_does_not_import_the_optimizer():
    r = _fresh("import sys, backends; print('backends.optimize' in sys.modules)")
    assert r.returncode == 0 and r.stdout.strip() == "False", r.stderr
    r = _fresh("import sys, compile.to_pytket; "
               "print('backends.optimize' in sys.modules)")
    assert r.returncode == 0 and r.stdout.strip() == "False", r.stderr


def test_missing_optional_pass_is_recorded_unavailable(monkeypatch):
    monkeypatch.delattr(pytket.passes, "ThreeQubitSquash")
    assert resolve_pass_constructor("ThreeQubitSquash") is None
    profiles = build_portfolio(full_cx_config())
    assert len(profiles) == 35
    out = optimize_compiled(_compiled("ho_direct_s"), config=full_cx_config())
    by_id = {a.profile_id: a for a in out.report.attempts}
    assert by_id["threeq_noswap_rr"].status == "unavailable"
    assert by_id["threeq_noswap_rr"].reason == "pass-unavailable"
    assert by_id["debox__threeq_noswap_rr"].status == "unavailable"
    assert by_id["rr"].status == "accepted"
    assert out.report.target_satisfied
    # ordinary compilation is untouched
    assert TP.compile(_fixture("ho_direct_s"), materialize=True).circuit.n_gates == 2


# ===========================================================================
# Bridge gates
# ===========================================================================

import bridge  # noqa: E402

OPT_REQUEST = {"schema": "qpl-pytket-output-optimization-v1"}


def _term_json(name):
    with open(os.path.join(os.path.dirname(__file__), "fixtures",
                           name + ".json")) as f:
        return json.load(f)


def test_bridge_without_optimization_key_is_unchanged():
    term = _term_json("qswitch_hs_specialized")
    plain = bridge.handle_compile({"term": term, "materialize": True,
                                   "show_gates": True})
    assert plain["success"] and "optimization_report" not in plain
    assert plain["circuit_size"] == 8
    assert plain["circuit_text"].startswith("4 qubits, 8 gates")


@pytest.mark.parametrize("bad", [
    None, True, False, "qpl-pytket-output-optimization-v1", [OPT_REQUEST],
    {"schema": "qpl-pytket-output-optimization-v2"},
    {"schema": "qpl-pytket-output-optimization-v1", "portfolio": "x"},
    {},
])
def test_bridge_rejects_malformed_optimization_before_compiling(monkeypatch, bad):
    def forbidden(*a, **k):
        raise AssertionError("compile ran for a malformed request")
    monkeypatch.setattr(bridge, "compile", forbidden)
    resp = bridge.handle_compile({"term": _term_json("ho_direct_h"),
                                  "materialize": True, "optimization": bad})
    assert resp["success"] is False
    assert "optimization" in resp["error"]


@pytest.mark.parametrize("materialize", ["true", "false", 0, 1, None])
def test_bridge_requires_boolean_materialize_if_supplied(monkeypatch, materialize):
    def forbidden(*a, **k):
        raise AssertionError("compile ran for a malformed request")
    monkeypatch.setattr(bridge, "compile", forbidden)
    request = {"term": _term_json("ho_direct_h"), "optimization": OPT_REQUEST,
               "materialize": materialize}
    resp = bridge.handle_compile(request)
    assert resp["success"] is False
    assert "materialize" in resp["error"]


def test_bridge_optimizes_with_symbolic_wiring_by_default():
    req = {"term": _term_json("ho_direct_h"), "optimization": OPT_REQUEST,
           "show_gates": True}
    symbolic = bridge.handle_compile(req)
    explicit = bridge.handle_compile(dict(req, materialize=False))
    fixed = bridge.handle_compile(dict(req, materialize=True))
    assert symbolic["success"] and explicit["success"] and fixed["success"]
    assert symbolic["perm"] == explicit["perm"] != fixed["perm"]
    assert symbolic["circuit_size"] == explicit["circuit_size"] < fixed["circuit_size"]
    assert symbolic["output_frame"] == explicit["output_frame"]


def test_bridge_optimized_response_round_trips_and_reports():
    term = _term_json("qswitch_hs_specialized")
    plain = bridge.handle_compile({"term": term, "materialize": True})
    plain_text = bridge.handle_compile({"term": term, "materialize": True,
                                        "show_gates": True})
    resp = bridge.handle_compile({"term": term, "materialize": True,
                                  "optimization": OPT_REQUEST,
                                  "show_gates": True})
    assert resp["success"]
    assert json.loads(json.dumps(resp)) == resp
    report = resp["optimization_report"]
    assert report["optimizer_schema_version"] == OPT_REQUEST["schema"]
    assert report["status"] == "improved"
    assert report["config"] == full_cx_config().to_json()
    assert len(report["attempts"]) == 35
    # circuit_size describes the SELECTED circuit in the target basis; it is
    # compared against the scoring baseline in that same basis, never
    # against the source's raw box/native-gate count.
    assert resp["circuit_size"] == report["winner"]["score"][2]
    assert report["winner"]["score"] < report["scoring_baseline"]["metrics"]["score"]
    assert resp["circuit_size"] != plain["circuit_size"]
    assert resp["perm"] == plain["perm"]
    assert resp["input_frame"] == plain["input_frame"]
    assert resp["output_frame"] == plain["output_frame"]
    assert resp["input_ports"] == plain["input_ports"]
    assert resp["output_ports"] == plain["output_ports"]
    # Two-part text: the compiler's own (materialized) emission first, then
    # the optimizer's selected circuit inside a delimited block whose header
    # carries the oracle's verdict for THIS circuit on THIS machine.
    text = resp["circuit_text"]
    assert text.startswith(f"4 qubits, {plain['circuit_size']} gates")
    assert text.rstrip().endswith(bridge.OPTIMIZED_BLOCK_END)
    begin = [ln for ln in text.splitlines()
             if ln.startswith(bridge.OPTIMIZED_BLOCK_BEGIN)]
    assert len(begin) == 1
    winner = report["attempts"][report["winner"]["attempt_index"]]
    assert bridge.OPTIMIZED_VERIFIED_PHRASE in begin[0]
    assert f"atol {winner['verification']['atol']:g}" in begin[0]
    assert f"pytket {report['pytket_version']}" in begin[0]
    block = text.split(begin[0], 1)[1]
    assert block.lstrip().startswith(
        f"4 qubits, {resp['circuit_size']} gates")
    assert block.rstrip().endswith(
        f"perm: {list(range(4))}\n{bridge.OPTIMIZED_BLOCK_END}")
    # The compiler emission is printed from the SAME compilation the
    # optimizer consumed, so it is byte-identical to the plain response.
    assert text.split(bridge.OPTIMIZED_BLOCK_BEGIN, 1)[0].rstrip() == \
        plain_text["circuit_text"]
    # primitives only: UnitIDs, permutations, histograms
    sb = report["source_baseline"]
    assert sb["qubits"] == [["q", [i]] for i in range(4)]
    assert sb["implicit_permutation"] == [[["q", [i]], ["q", [i]]] for i in range(4)]
    assert all(isinstance(n, str) and isinstance(k, int)
               for n, k in sb["gate_histogram"])
    assert TRUSTED_LABEL not in json.dumps(report)


def test_bridge_no_improvement_is_a_success():
    resp = bridge.handle_compile({"term": _term_json("compose2_abstract_sealed"),
                                  "materialize": True,
                                  "optimization": OPT_REQUEST})
    assert resp["success"]
    assert resp["optimization_report"]["status"] == "scoring-baseline-selected"
    assert resp["optimization_report"]["winner"]["kind"] == "scoring_baseline"


def test_bridge_over_cap_fixture_falls_back_with_null_metrics():
    resp = bridge.handle_compile({"term": _term_json("qswitch_eta_sealed"),
                                  "materialize": True,
                                  "optimization": OPT_REQUEST})
    assert resp["success"]
    report = resp["optimization_report"]
    assert report["status"] == "verification-unavailable"
    assert report["target_satisfied"] is False
    assert report["scoring_baseline"] is None
    assert report["winner"]["score"] is None
    # The signed routing uses four Fredkins. Its pending permutation
    # consists of five transpositions and a four-cycle at fixed pins.
    assert resp["circuit_size"] == 4 + 5 + 3


def test_bridge_plain_circuit_text_has_no_optimized_block():
    """Without the opt-in the text is the compiler emission alone: no block
    delimiters, so reproduce.sh's block stripping is the identity on it."""
    term = _term_json("qswitch_hs_specialized")
    plain = bridge.handle_compile({"term": term, "materialize": True,
                                   "show_gates": True})
    assert bridge.OPTIMIZED_BLOCK_BEGIN not in plain["circuit_text"]
    assert bridge.OPTIMIZED_BLOCK_END not in plain["circuit_text"]
    assert plain["circuit_text"].rstrip().endswith(f"perm: {list(range(4))}")


def test_optimized_block_header_reports_the_recorded_verdict_not_a_constant():
    """The header is built from the report's verdict record.  A winner with
    no verdict (source fallback) must NOT be announced as verified."""
    from backends.optimize import Winner, Verdict
    import dataclasses

    class _Cfg:
        portfolio_id = "full_exact_cx_v2"

    class _Rep:
        def __init__(self, winner, attempts=(), baseline=None):
            self.winner, self.attempts = winner, attempts
            self.scoring_baseline, self.config = baseline, _Cfg()
            self.pytket_version = "x.y.z"

    class _Att:
        def __init__(self, v):
            self.verdict = v

    class _Opt:
        def __init__(self, rep):
            self.report = rep

    v = Verdict("exact_matrix", 1e-9, 2.5e-16, "independently-exact-verified")
    hdr = bridge._optimized_block_header(_Opt(_Rep(
        Winner("transformed", 3, "p", "f", (1, 1, 1, 1), ""),
        attempts=(_Att(None),) * 3 + (_Att(v),))))
    assert hdr.startswith(bridge.OPTIMIZED_BLOCK_BEGIN)
    assert bridge.OPTIMIZED_VERIFIED_PHRASE in hdr
    assert "2.500e-16" in hdr and "atol 1e-09" in hdr and "pytket x.y.z" in hdr
    # A winner without a verdict gets NO block header at all ...
    rep_fb = _Rep(Winner("source_fallback", None, None, None, None, ""))
    assert bridge._optimized_block_header(_Opt(rep_fb)) is None
    # ... but a deterministic note naming the fallback and the reason.
    rep_fb.status, rep_fb.reason = "verification-unavailable", "exact-oracle-budget"
    rep_fb.exact_oracle_admitted = False

    class _Circ:
        n_qubits = 11

    class _OptFb:
        report, circuit = rep_fb, _Circ()

    note = bridge._optimizer_fallback_note(_OptFb())
    assert note.startswith("  optimizer: source_fallback")
    assert "exact-oracle-budget" in note and "11 qubits" in note
    assert bridge.OPTIMIZED_BLOCK_BEGIN not in note
