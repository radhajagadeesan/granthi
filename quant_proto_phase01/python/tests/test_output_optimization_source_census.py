"""Sealed-Source integration census for the post-compilation optimizer.

For every sealed ``Source.emit`` fixture: compile ONCE with
``materialize=True``, optimize ONCE, and require exact (phase-inclusive)
operator preservation, exact framed semantics and leakage, identity implicit
permutation, unchanged interface, and untouched compiler evidence --
including the coherent-sharing certificates and audit registries.
"""

import json
import os
import sys

import numpy as np
import pytest
from pytket.circuit import Circuit, Op, OpType, QControlBox

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "ocaml"))

import compile.to_pytket as TP  # noqa: E402
import backends.optimize as OPT  # noqa: E402
from backends.optimize import (  # noqa: E402
    NoValidatedTargetError, OptimizationInputError, circuit_fingerprint,
    exact_oracle_admitted, full_cx_config, optimize_compiled,
)
from lang.terms import Id  # noqa: E402
from lang.types import Q  # noqa: E402
from source_fixture_manifest import SEALED_SOURCE_EMIT_FIXTURES  # noqa: E402
from test_lam_direct_boundary import _fixture, _framed_columns  # noqa: E402
from test_coherent_sharing_orientation_l import _orientation_l_cs_term  # noqa: E402

ATOL = 1e-9

# Slow: skipped by default; run with `pytest --run-optimization`.
pytestmark = pytest.mark.optimization
CONFIG = full_cx_config()
CS_FIXTURES = (
    "qswitch_hs_specialized", "qswitch_xz_specialized",
    "cs_switch2_specialized", "cs_switch2_direct",
    "qswitch_partial_fH", "qswitch_partial_direct",
    "cs_shared_comp_specialized", "cs_shared_comp_direct",
)
RETAINED = ("log", "input_frame", "output_frame", "input_ports",
            "output_ports", "selected_boundary", "factorization")


class _View:
    """The selected circuit under the SOURCE's authoritative frames."""

    def __init__(self, source, circuit):
        self.circuit = circuit
        self.input_frame = source.input_frame
        self.output_frame = source.output_frame
        self.perm = source.perm


def _registries():
    return tuple(tuple(id(x) for x in getattr(TP, name))
                 for name in ("_CS_PLANNED", "_CS_EXECUTED", "_CS_UNSUPPORTED",
                              "_USE_BLOCK_OBSERVED"))


def _exact(a, b):
    return np.allclose(a, b, rtol=0.0, atol=ATOL)


def _identity_map(c):
    return all(v == k for k, v in c.implicit_qubit_permutation().items())


def _optimize_once(compiled, monkeypatch, config=CONFIG):
    """Optimize with a spy proving the compiler is never re-entered."""
    calls = []
    original = TP.compile

    def counting(*a, **k):
        calls.append(1)
        return original(*a, **k)
    monkeypatch.setattr(TP, "compile", counting)
    out = optimize_compiled(compiled, config=config)
    assert calls == [], "optimizer re-entered compile()"
    return out


def _assert_evidence_untouched(compiled, out, retained, registries, fingerprint,
                               cut):
    assert out.source is compiled
    for name, obj in retained.items():
        assert getattr(compiled, name) is obj, name
    assert compiled.root_cut_id == cut
    assert _registries() == registries
    assert circuit_fingerprint(compiled.circuit) == fingerprint
    assert list(compiled.perm.new_to_old) == list(range(len(compiled.perm.new_to_old)))


def _assert_exact_preservation(compiled, out):
    src, sel = compiled.circuit, out.circuit
    assert sel.n_qubits == src.n_qubits
    assert list(sel.qubits) == list(src.qubits) and list(sel.bits) == list(src.bits)
    assert _identity_map(sel)
    assert out.global_phase == float(sel.phase)
    U, V = src.get_unitary(), sel.get_unitary()
    assert _exact(U, V), "full operator (phase included) changed"
    cols_src, leak_src = _framed_columns(compiled)
    cols_sel, leak_sel = _framed_columns(_View(compiled, sel))
    assert np.allclose(cols_src, cols_sel, rtol=0.0, atol=ATOL)
    assert leak_sel < ATOL and abs(leak_sel - leak_src) < ATOL


@pytest.mark.parametrize("name", SEALED_SOURCE_EMIT_FIXTURES)
def test_sealed_fixture_optimizes_exactly_or_falls_back(name, monkeypatch):
    compiled = TP.compile(_fixture(name), materialize=True)
    retained = {n: getattr(compiled, n) for n in RETAINED}
    registries = _registries()
    fingerprint = circuit_fingerprint(compiled.circuit)
    cut = compiled.root_cut_id
    admitted = exact_oracle_admitted(compiled.circuit.n_qubits, CONFIG)

    out = _optimize_once(compiled, monkeypatch)
    report = out.report
    assert report.optimizer_schema_version == "qpl-pytket-output-optimization-v1"
    assert len(report.attempts) == 35
    assert report.exact_oracle_admitted is admitted
    _assert_evidence_untouched(compiled, out, retained, registries,
                               fingerprint, cut)
    assert json.loads(json.dumps(report.to_json())) == report.to_json()

    if admitted:
        assert report.target_satisfied is True
        assert report.scoring_baseline.status == "accepted"
        assert all(a.status in ("accepted", "rejected") for a in report.attempts)
        baseline = report.scoring_baseline.metrics.score
        assert report.winner.score <= baseline
        assert report.status in ("improved", "scoring-baseline-selected")
        assert (report.status == "improved") == (report.winner.score < baseline)
        for a in report.accepted_attempts():
            assert a.verdict.verification_class == "independently-exact-verified"
            assert a.verdict.max_error < ATOL
            assert _identity_map(a.circuit)
        _assert_exact_preservation(compiled, out)
    else:
        assert name == "qswitch_eta_sealed" and compiled.circuit.n_qubits == 14
        assert out.circuit is compiled.circuit
        assert report.target_satisfied is False
        assert report.reason == "exact-oracle-budget"
        assert report.scoring_baseline is None
        assert all(a.status == "skipped" and a.reason == "verification-unavailable"
                   for a in report.attempts)


def test_over_cap_fixture_runs_no_oracle_finalizer_or_pass(monkeypatch):
    compiled = TP.compile(_fixture("qswitch_eta_sealed"), materialize=True)
    assert not exact_oracle_admitted(compiled.circuit.n_qubits, CONFIG)
    fingerprint = circuit_fingerprint(compiled.circuit)

    def no_unitary(self):
        raise AssertionError("get_unitary ran on an over-cap fixture")

    def no_pass(self, *a, **k):
        raise AssertionError("a pass ran on an over-cap fixture")
    monkeypatch.setattr(Circuit, "get_unitary", no_unitary)
    monkeypatch.setattr(OPT._Runner, "run", no_pass)
    monkeypatch.setattr(OPT, "run_common_target_finalizer",
                        lambda *a, **k: (_ for _ in ()).throw(
                            AssertionError("finalizer ran")))

    out = _optimize_once(compiled, monkeypatch)
    assert out.circuit is compiled.circuit
    assert out.report.target_satisfied is False
    assert circuit_fingerprint(compiled.circuit) == fingerprint
    assert "trusted-pytket-2.11-implementation" not in json.dumps(
        out.report.to_json())

    with pytest.raises(NoValidatedTargetError) as e:
        optimize_compiled(compiled, config=full_cx_config(
            failure_policy="raise_if_no_validated_target"))
    assert e.value.source is compiled
    assert e.value.report.reason == "exact-oracle-budget"
    assert len(e.value.report.attempts) == 35


@pytest.mark.parametrize("name", CS_FIXTURES)
def test_coherent_sharing_certificates_survive_the_sweep(name, monkeypatch):
    from test_lam_direct_boundary import _context_block
    compiled, _ = _context_block(_fixture(name), materialize=True)
    assert (len(TP._CS_PLANNED), len(TP._CS_EXECUTED), len(TP._CS_UNSUPPORTED)) \
        == (1, 1, 0)
    plan, cert = TP._CS_PLANNED[0], TP._CS_EXECUTED[0]
    out = _optimize_once(compiled, monkeypatch)
    assert len(out.report.attempts) == 35
    assert (len(TP._CS_PLANNED), len(TP._CS_EXECUTED), len(TP._CS_UNSUPPORTED)) \
        == (1, 1, 0)
    assert TP._CS_PLANNED[0] is plan and TP._CS_EXECUTED[0] is cert
    assert cert.plan is plan
    assert cert.validate() is True
    assert out.report.target_satisfied
    _assert_exact_preservation(compiled, out)


def test_orientation_l_closed_cs_term(monkeypatch):
    compiled = TP.compile(_orientation_l_cs_term(), materialize=True)
    assert len(TP._CS_EXECUTED) == 1
    cert = TP._CS_EXECUTED[0]
    assert cert.plan.orientation == "L"
    out = _optimize_once(compiled, monkeypatch)
    assert TP._CS_EXECUTED[0] is cert and cert.validate() is True
    assert out.report.target_satisfied
    assert _exact(out.circuit.get_unitary(), compiled.circuit.get_unitary())


def test_orientation_r_is_covered_by_the_sealed_cs_fixtures():
    from test_lam_direct_boundary import _context_block
    compiled, _ = _context_block(_fixture("qswitch_partial_fH"), materialize=True)
    assert TP._CS_EXECUTED[0].plan.orientation == "R"
    assert compiled.circuit.n_qubits == 6


def test_sparse_select5_and_nested_boxes_preserve_leakage(monkeypatch):
    # select5_sealed: 5 summands on a 3-bit tag (non-power-of-two, sparse)
    compiled = TP.compile(_fixture("select5_sealed"), materialize=True)
    ops = {cmd.op.type.name for cmd in compiled.circuit.get_commands()}
    assert "QControlBox" in ops
    out = _optimize_once(compiled, monkeypatch)
    _assert_exact_preservation(compiled, out)
    # The switch now lowers to native exchanges. Add a cancelling
    # nested pair so deboxing is still tested on its framed operator.
    from dataclasses import replace
    switch = TP.compile(_fixture("qswitch_abstract_sealed"), materialize=True)
    assert switch.circuit.n_gates_of_type(OpType.CSWAP) == 2
    circuit = switch.circuit.copy()
    box = QControlBox(QControlBox(Op.create(OpType.SWAP), 1), 1)
    for _ in range(2):
        circuit.add_qcontrolbox(box, [0, 1, 2, 3])
    nested = replace(switch, circuit=circuit)
    out2 = _optimize_once(nested, monkeypatch)
    trace = out2.report.scoring_baseline.finalizer
    assert trace.commands_after_debox > trace.commands_before_debox
    _assert_exact_preservation(nested, out2)


@pytest.mark.parametrize("name", SEALED_SOURCE_EMIT_FIXTURES)
def test_nonmaterialized_result_retains_assignment_and_logical_operator(name):
    from backends.wiring import logical_matrix
    compiled = TP.compile(_fixture(name), materialize=False)
    assert compiled.perm.new_to_old != list(range(compiled.perm.n))
    out = optimize_compiled(compiled, config=CONFIG)
    if out.target_satisfied:
        np.testing.assert_allclose(logical_matrix(out.circuit, out.physical_perm),
                                   logical_matrix(compiled.circuit, compiled.physical_perm),
                                   atol=CONFIG.exact_atol, rtol=0)
    else:
        assert out.circuit is compiled.circuit and out.perm == compiled.perm


def test_registry_lifecycle_with_no_optimizer_side_clearing(monkeypatch):
    def counts():
        return (len(TP._CS_PLANNED), len(TP._CS_EXECUTED), len(TP._CS_UNSUPPORTED))
    first = TP.compile(_fixture("qswitch_hs_specialized"), materialize=True)
    assert counts() == (1, 1, 0)
    _optimize_once(first, monkeypatch)
    assert counts() == (1, 1, 0)
    TP.compile(Id(Q()), materialize=True)
    assert counts() == (0, 0, 0)
    second = TP.compile(_fixture("qswitch_hs_specialized"), materialize=True)
    assert counts() == (1, 1, 0)
    cert = TP._CS_EXECUTED[0]
    _optimize_once(second, monkeypatch)
    _optimize_once(second, monkeypatch)
    assert counts() == (1, 1, 0) and TP._CS_EXECUTED[0] is cert


def test_census_summary_never_regresses(monkeypatch):
    improved, unchanged, regressed = [], [], []
    for name in SEALED_SOURCE_EMIT_FIXTURES:
        compiled = TP.compile(_fixture(name), materialize=True)
        if not exact_oracle_admitted(compiled.circuit.n_qubits, CONFIG):
            continue
        report = _optimize_once(compiled, monkeypatch).report
        base = report.scoring_baseline.metrics.score
        win = report.winner.score
        if win < base:
            improved.append(name)
        elif win == base:
            unchanged.append(name)
        else:
            regressed.append(name)
    assert regressed == []
    assert len(improved) + len(unchanged) == 20
    assert improved, "the portfolio improves no sealed fixture at all"
