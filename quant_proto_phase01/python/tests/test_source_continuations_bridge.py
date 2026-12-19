"""The continuation frontend through the real bridge: every fixture here is
emitted by the sealed OCaml Source API or the [let%source]/[let%handle]
surface (ocaml/test/continuations/continuation_programs.ml), serialized by
the production bridge, decoded by ocaml/bridge.py and compiled as-is.

Regenerate with  cd ocaml && dune exec test/continuations/dump_continuation_fixtures.exe

Every unitary expectation is built independently from gate matrices (numpy)
and compared EXACTLY (rtol=0, phase included) on the full carrier of the
closed lambda: for a closed first-order program of width w the carrier is
the 2w-wire layout [dom | cod], and exposing the lambda reads
    blockswap(w) @ (U_data (x) I)
with U_data the data map in the program's own input order and the pending
permutation applied exactly once. The decoded IR is pinned too (one node per
family, ordered providers, logical child types), and the refusal travels
through the normal compile error with its reason intact.
"""
import json
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "ocaml"))
from bridge import parse_term, handle_compile  # noqa: E402

from lang.types import Q, Arrow, Ten, Plus, Unit, width  # noqa: E402
from lang.terms import (  # noqa: E402
    Apply, Capture, H, HandleFamily, Id, Inverse, Lam, RepresentationScope, S, Seq, TenTerm,
)
from compile.to_pytket import compile, UnsupportedFrame  # noqa: E402
from compile.frames import canonical_frame  # noqa: E402
from typing_.check import assert_well_typed, type_of  # noqa: E402

FIX = os.path.join(os.path.dirname(__file__), "fixtures")
MODES = [False, True]
ATOL = 1e-12
q = Q()
qq = Ten(q, q)
QQ = Arrow(q, q)
TAG = Plus(Unit(), Unit())


def _fixture(name):
    with open(os.path.join(FIX, name + ".json"), encoding="utf-8") as f:
        return json.load(f)


def load(name):
    return parse_term(_fixture(name))


# --- independent oracles -----------------------------------------------------

H_M = np.array([[1, 1], [1, -1]], complex) / np.sqrt(2)
X_M = np.array([[0, 1], [1, 0]], complex)
Z_M = np.diag([1.0 + 0j, -1.0 + 0j])
S_M = np.diag([1.0 + 0j, 1j])
T_M = np.diag([1.0 + 0j, np.exp(1j * np.pi / 4)])
CX_M = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], complex)
CZ_M = np.diag([1, 1, 1, -1]).astype(complex)
CH_M = np.eye(4, dtype=complex)
CH_M[2:, 2:] = H_M
G = {"H": H_M, "X": X_M, "Z": Z_M, "S": S_M, "T": T_M, "CX": CX_M, "CZ": CZ_M,
     "CH": CH_M}


def perm_matrix(new_to_old):
    n = len(new_to_old)
    M = np.zeros((2 ** n, 2 ** n), complex)
    for idx in range(2 ** n):
        o = 0
        for j in range(n):
            if (idx >> (n - 1 - new_to_old[j])) & 1:
                o |= 1 << (n - 1 - j)
        M[o, idx] = 1.0
    return M


def embed(n, M, wires):
    k = len(wires)
    rest = [w for w in range(n) if w not in wires]
    order = list(wires) + rest
    big = np.kron(M, np.eye(2 ** (n - k), dtype=complex))
    P = np.zeros((2 ** n, 2 ** n), complex)
    for idx in range(2 ** n):
        o = 0
        for j in range(n):
            if (idx >> (n - 1 - j)) & 1:
                o |= 1 << (n - 1 - order[j])
        P[o, idx] = 1.0
    return P @ big @ P.conj().T


def data_map(n, gates, out=None):
    """Chronological gate list on n wires, output read in `out` order."""
    U = np.eye(2 ** n, dtype=complex)
    for name, wires in gates:
        U = embed(n, G[name], list(wires)) @ U
    if out is not None:
        U = perm_matrix(list(out)) @ U
    return U


def blockswap(w):
    return perm_matrix(list(range(w, 2 * w)) + list(range(w)))


def carrier(U):
    """A closed first-order lambda of width w on its [dom | cod] carrier."""
    w = U.shape[0].bit_length() - 1
    return blockswap(w) @ np.kron(U, np.eye(2 ** w, dtype=complex))


def full(r):
    """Every carrier basis column, the pending permutation applied once;
    pytket's matrix already carries circuit.phase."""
    return perm_matrix(list(r.perm.new_to_old)) @ r.circuit.get_unitary()


def ops(r):
    return [(c.op.get_name(), [qb.index[0] for qb in c.qubits])
            for c in r.circuit.get_commands()]


def gates(r):
    return [(g, w) for g, w in ops(r) if g != "SWAP"]


def data_block(r, w):
    """U_data read back from the carrier (second register |0>)."""
    K = blockswap(w).T @ full(r)
    idx = [i * 2 ** w for i in range(2 ** w)]
    return K[np.ix_(idx, idx)]


def assert_carrier(r, U, *, where):
    w = U.shape[0].bit_length() - 1
    assert r.circuit.n_qubits == 2 * w, where
    assert not [p for p in tuple(r.input_ports or ()) + tuple(r.output_ports or ())
                if p.name == "fn_layout"], where
    np.testing.assert_allclose(full(r), carrier(U), atol=ATOL, rtol=0.0,
                               err_msg=where)


def find(term, cls):
    out = []

    def walk(t):
        if isinstance(t, cls):
            out.append(t)
        for f in getattr(t, "__dataclass_fields__", {}) or ():
            v = getattr(t, f)
            if hasattr(v, "__dataclass_fields__") or type(v).__name__ == "Seq":
                walk(v)
            elif isinstance(v, tuple):
                for i in v:
                    if hasattr(i, "__dataclass_fields__") or type(i).__name__ == "Seq":
                        walk(i)
        if type(term).__name__ == "Seq" and t is term:
            walk(t.f); walk(t.g)
    if type(term).__name__ == "Seq":
        walk(term.f); walk(term.g)
    else:
        walk(term)
    return out


# ============================================================================
# 1. Capture
# ============================================================================

@pytest.mark.parametrize("materialize", MODES)
def test_closed_hzh_is_x_on_its_two_wire_carrier(materialize):
    """λx. let (p,k) = d(λh. H (h (H x))) in k (Z p): the operand's three
    gates in order on the one live line, no residual function layout, zero
    phase, and the full carrier oracle blockswap @ (X ⊗ I)."""
    t = load("cont_closed_hzh")
    assert type_of(t) == (Unit(), QQ)
    (cap,) = find(t, Capture)
    assert (cap.p, cap.q, cap.r) == (q, q, q) and isinstance(cap.term, Lam)
    r = compile(t, materialize=materialize)
    assert r.circuit.phase == 0.0 and r.global_phase == 0.0
    live = [(g, w) for g, w in gates(r)]
    assert [g for g, _ in live] == ["H", "Z", "H"]
    assert len({tuple(w) for _, w in live}) == 1
    assert_carrier(r, X_M, where="closed hzh")


@pytest.mark.parametrize("materialize", MODES)
def test_neutral_readout_agrees_with_the_direct_application(materialize):
    """λa. let (p,k) = d(a) in k (H p)  ==  λa. a (λy. H y): one H, the
    pairing [1, 0, 3, 2] before materialization, the same operator."""
    r_n = compile(load("cont_neutral_h"), materialize=materialize)
    r_d = compile(load("cont_direct_h"), materialize=materialize)
    assert r_n.circuit.n_qubits == r_d.circuit.n_qubits == 4
    assert [g for g, _ in gates(r_n)] == [g for g, _ in gates(r_d)] == ["H"]
    if not materialize:
        assert list(r_n.perm.new_to_old) == list(r_d.perm.new_to_old) == [1, 0, 3, 2]
    np.testing.assert_allclose(full(r_n), full(r_d), atol=ATOL, rtol=0.0)


@pytest.mark.parametrize("materialize", MODES)
def test_capture_through_op_value_and_compose(materialize):
    """Op.value (Op.compose d twist) lowers through the same operand path as
    the direct λa. let (p,k) = d a in (k, p): pure wiring, equal operators."""
    r_c = compile(load("cont_compose_capture_twist"), materialize=materialize)
    r_d = compile(load("cont_direct_capture_twist"), materialize=materialize)
    assert gates(r_c) == gates(r_d) == []
    assert r_c.circuit.n_qubits == r_d.circuit.n_qubits == 6
    np.testing.assert_allclose(full(r_c), full(r_d), atol=ATOL, rtol=0.0)


INVERSE_LAWS = [
    # (law fixture, identity fixture at the law's type, carrier half-width):
    # (P, Q, R) = (Q, Q⊗Q, D1), (D1, Q, Q), (D3, Q, D3), (D3⊗D3, Q, D5) --
    # unequal widths, a zero-width factor, padded declared datatypes
    ("cont_resume_of_capture_q_qq_d1", "cont_identity_x_q_qq_d1", 3),
    ("cont_resume_of_capture_d1_q_q", "cont_identity_x_d1_q_q", 2),
    ("cont_resume_of_capture_d3_q_d3", "cont_identity_x_d3_q_d3", 5),
    ("cont_resume_of_capture_d3d3_q_d5", "cont_identity_x_d3d3_q_d5", 8),
    ("cont_capture_of_resume_q_qq_d1", "cont_identity_y_q_qq_d1", 3),
    ("cont_capture_of_resume_d1_q_q", "cont_identity_y_d1_q_q", 2),
    ("cont_capture_of_resume_d3_q_d3", "cont_identity_y_d3_q_d3", 5),
]


def _check_pure_identity_carrier(name, ident, w, materialize):
    t = load(name)
    dom, cod = type_of(t)
    assert dom == Unit() and cod.dom == cod.cod and width(cod.dom) == w
    r = compile(t, materialize=materialize)
    assert gates(r) == [] and r.circuit.phase == 0.0
    assert r.circuit.n_qubits == 2 * w
    # a closed value's input frame is the one-code frame; the output frame
    # is the carrier with exactly the valid codes of the type on both halves
    # (3 of 4 for D3, 9 of 16 for D3 ⊗ D3, 5 of 8 for D5, 1 for D1): the
    # padding is excluded, nothing is densely renumbered
    valid = len(canonical_frame(cod.dom).codes)
    assert tuple(r.input_frame.codes) == (0,)
    assert len(r.output_frame.codes) == valid * valid
    if "d3" in name or "d5" in name:
        assert valid < 2 ** w
    r_id = compile(load(ident), materialize=materialize)
    assert type_of(load(ident)) == (dom, cod)
    assert gates(r_id) == [] and r_id.circuit.n_qubits == 2 * w
    if w <= 5:
        np.testing.assert_allclose(full(r), full(r_id), atol=ATOL, rtol=0.0)
    else:
        # sixteen wires: the dense carrier is 2^16 square; compare the
        # routing of the two empty circuits instead
        assert list(r.perm.new_to_old) == list(r_id.perm.new_to_old)
        assert ops(r) == ops(r_id)


@pytest.mark.parametrize("materialize", MODES)
@pytest.mark.parametrize("name, ident, w", INVERSE_LAWS)
def test_inverse_laws_against_the_sealed_identity_lambda(name, ident, w, materialize):
    """λa. let (p,k) = d(a) in λh. k (h p)  and  λpk. d(λh. let (p,k) = pk
    in k (h p)) are identities: no gate, zero phase, and the same carrier
    operator as the sealed identity lambda λv. v at the law's type (both
    OCaml-emitted); on a padded datatype the frames keep the valid codes.
    The second law as a CLOSED value exports its continuation with the
    eager lambda layout rule (the context port's spent line is the slot)."""
    _check_pure_identity_carrier(name, ident, w, materialize)


def test_declared_datatypes_keep_their_padded_codes_and_widths():
    """D1, D3, D5 occupy 0, 2, 3 wires; D3 ⊗ D3 occupies four wires with the
    nine product codes [0,1,2,4,5,6,8,9,10], never densely renumbered."""
    t = load("cont_resume_of_capture_d3d3_q_d5")
    d3d3 = t.dom.dom.dom
    d5 = t.dom.cod
    d1 = load("cont_resume_of_capture_d1_q_q").dom.dom.dom
    assert (width(d1), width(d3d3), width(d5)) == (0, 4, 3)
    assert list(canonical_frame(d1).codes) == [0]
    assert list(canonical_frame(d3d3).codes) == [0, 1, 2, 4, 5, 6, 8, 9, 10]
    assert list(canonical_frame(d5).codes) == [0, 1, 2, 3, 4]
    assert isinstance(d1, Unit)


# ============================================================================
# 2. The whole family
# ============================================================================

HIGHER_K = [("CX", (0, 1)), ("H", (0,)), ("S", (0,)), ("CX", (1, 2)), ("S", (2,))]
DEPENDENT_FORWARD = [("H", (0,)), ("CX", (0, 1)), ("S", (0,)), ("CX", (0, 2)),
                     ("H", (0,)), ("S", (2,))]
DEPENDENT_REVERSE = [("CX", (0, 2)), ("H", (0,)), ("S", (2,)), ("H", (0,)),
                     ("CX", (0, 1)), ("S", (0,))]
HIGHER_B = [("CX", (0, 2)), ("S", (0,)), ("CX", (0, 1)), ("T", (0,)), ("H", (0,))]
HST = [("H", (0,)), ("S", (0,)), ("T", (0,))]


def test_decoded_families_are_single_nodes_with_ordered_typed_children():
    k_ty = Arrow(q, qq)
    (f1,) = find(load("cont_higher_k"), HandleFamily)
    assert (f1.a_tys, f1.b_tys, f1.k_tys, f1.c_ty) == ((q,), (q,), (k_ty,), q)
    # the surface program takes its provider as a parameter: the decoded
    # node names it, the enclosing application binds the sealed lambda, and
    # the normalizer substitutes it before emission
    from compile.to_pytket import _normalize
    from lang.terms import Var
    assert isinstance(f1.providers[0], Var) and isinstance(f1.client, Lam)
    (f1n,) = find(_normalize(load("cont_higher_k")), HandleFamily)
    assert isinstance(f1n.providers[0], Lam) and isinstance(f1n.client, Lam)
    (f2,) = find(load("cont_e2_forward"), HandleFamily)
    assert (f2.a_tys, f2.b_tys, f2.k_tys, f2.c_ty) == ((q, q), (q, q), (q, q), q)
    assert len(f2.providers) == 2
    (f3,) = find(load("cont_three_nested"), HandleFamily)
    assert (f3.a_tys, f3.b_tys, f3.k_tys, f3.c_ty) == ((q,) * 3, (q,) * 3, (q,) * 3, q)
    assert len(f3.providers) == 3
    (fb,) = find(load("cont_indirect"), HandleFamily)
    assert fb.b_tys == (q, Arrow(QQ, q)) and fb.k_tys == (q, q)
    (fp,) = find(load("cont_instrument_arrows"), HandleFamily)
    assert (fp.a_tys, fp.b_tys, fp.k_tys, fp.c_ty) == ((q,), (QQ,), (QQ,), q)
    # the capture-derived e1 is a Capture, not a family
    assert find(load("cont_higher_k_capture_derived"), HandleFamily) == []
    assert len(find(load("cont_higher_k_capture_derived"), Capture)) == 1


@pytest.mark.parametrize("materialize", MODES)
@pytest.mark.parametrize("name", ["cont_higher_k", "cont_higher_k_capture_derived"])
def test_e1_direct_and_capture_derived_against_one_independent_matrix(
        name, materialize):
    """[x, a, t] ↦ (r, (s, aout)): the correlated higher-order K returned,
    split, then applied to t; the direct family and the paper's
    capture-derived expression against the same oracle."""
    r = compile(load(name), materialize=materialize)
    assert sorted(g for g, _ in gates(r)) == ["CX", "CX", "H", "S", "S"]
    assert_carrier(r, data_map(3, HIGHER_K, out=(0, 2, 1)), where=name)


@pytest.mark.parametrize("materialize", MODES)
@pytest.mark.parametrize("name, oracle", [("cont_e2_forward", DEPENDENT_FORWARD),
                                          ("cont_e2_reverse", DEPENDENT_REVERSE)])
def test_e2_dependent_calls_keep_extras_in_binding_order(name, oracle, materialize):
    """g (f x) and f (g x): the extras stay (K_f, K_g) whatever the call
    order; compact three-wire applied boundaries."""
    r = compile(load(name), materialize=materialize)
    assert_carrier(r, data_map(3, oracle), where=name)


@pytest.mark.parametrize("materialize", MODES)
def test_three_interfaces_nested_split_and_reordered_outputs(materialize):
    """let (answer, ((ku, kv), kw)) = split (handle f g h in h (g (f x))) in
    (answer, (kw, (kv, ku))): T S H on x, the extras read back in the body's
    order."""
    r = compile(load("cont_three_nested"), materialize=materialize)
    assert [g for g, _ in gates(r)] == ["H", "S", "T"]
    assert_carrier(r, data_map(4, HST, out=(0, 3, 2, 1)), where="three")


@pytest.mark.parametrize("materialize", MODES)
def test_right_nested_descriptor_matches_the_left_comb_programs(materialize):
    """Family.both p (both q r) with a client over (f, (g, h)): the same
    gates, the extras in the descriptor's own association (K1 ⊗ (K2 ⊗ K3))."""
    r = compile(load("cont_right_nested_three"), materialize=materialize)
    assert [g for g, _ in gates(r)] == ["H", "S", "T"]
    assert_carrier(r, data_map(4, HST), where="right nested")


@pytest.mark.parametrize("materialize", MODES)
def test_interface_passed_as_a_value_in_g_x_f(materialize):
    r = compile(load("cont_indirect"), materialize=materialize)
    assert_carrier(r, data_map(3, HIGHER_B), where="(g x) f")


@pytest.mark.parametrize("materialize", MODES)
def test_abstract_programs_are_pure_wiring_on_their_type_carrier(materialize):
    """The nonliteral provider bundle (one abstract tensor operand, projected
    by typed eliminations), the polymorphic client at arrow-valued B and K,
    and the shadowing group λf. handle f = f in f x (= the identity on the
    provider): no gate, zero phase, the complete type carrier."""
    for name in ("cont_nonliteral_bundle", "cont_instrument_arrows", "cont_shadow"):
        t = load(name)
        r = compile(t, materialize=materialize)
        assert gates(r) == [] and r.circuit.phase == 0.0, name
        assert r.circuit.n_qubits == width(type_of(t)[1]), name
        assert sorted(r.perm.new_to_old) == list(range(r.circuit.n_qubits)), name
    r = compile(load("cont_shadow"), materialize=materialize)
    np.testing.assert_allclose(full(r), blockswap(3), atol=ATOL, rtol=0.0)


# ============================================================================
# 3. Coherent provider and relative phase
# ============================================================================

COHERENT_K = [("CX", (1, 2)), ("H", (1,)), ("CZ", (0, 1)), ("CX", (2, 3)), ("S", (3,))]
COHERENT_K_PHASE = [("CX", (1, 2)), ("H", (1,)), ("Z", (0,)), ("CX", (2, 3)), ("S", (3,))]
OUT = (0, 1, 3, 2)


@pytest.mark.parametrize("materialize", MODES)
def test_coherent_branches_share_the_provider_and_export_one_extra(materialize):
    """[b, x, a, t]: case b {0: f x; 1: Z (f x)} with the correlated provider
    over a; one H, two CX, one S, the Z under its tag, output [b, answer,
    t_out, a_out]."""
    r = compile(load("cont_coherent_k"), materialize=materialize)
    names = [g for g, _ in gates(r)]
    assert names.count("H") == 1 and names.count("CX") == 2 and names.count("S") == 1
    assert_carrier(r, data_map(4, COHERENT_K, out=OUT), where="coherent K")


@pytest.mark.parametrize("materialize", MODES)
def test_coherent_relative_phase_survives_the_full_matrix(materialize):
    """One branch is z (x (z (x (f input)))) = -(f input): Z on the tag.
    The complete 16 x 16 data matrix and the witness |+000> ↦ |-+00>."""
    r = compile(load("cont_coherent_phase"), materialize=materialize)
    assert_carrier(r, data_map(4, COHERENT_K_PHASE, out=OUT), where="phase")
    U = data_block(r, 4)
    np.testing.assert_allclose(U, data_map(4, COHERENT_K_PHASE, out=OUT),
                               atol=ATOL, rtol=0.0)
    plus_b = np.zeros(16, complex)
    plus_b[[0, 8]] = 1 / np.sqrt(2)
    want = np.zeros(16, complex)
    want[[0, 4, 8, 12]] = [0.5, 0.5, -0.5, -0.5]
    np.testing.assert_allclose(U @ plus_b, want, atol=ATOL, rtol=0.0)


@pytest.mark.parametrize("materialize", MODES)
def test_coherent_prepared_argument_joins_after_its_binding(materialize):
    """case b ~zero:x ~one_:(x x) first (a CX), then the shared call on the
    prepared argument: the oracle prepends CX(b, x)."""
    r = compile(load("cont_coherent_prepared"), materialize=materialize)
    assert_carrier(r, data_map(4, [("CX", (0, 1))] + COHERENT_K, out=OUT),
                   where="prepared")


@pytest.mark.parametrize("materialize", MODES)
def test_coherent_h_in_one_arm_is_a_controlled_preparation(materialize):
    """case b {0: f x; 1: f (H x)}: controlled H on x under tag 1, then the
    one provider run and the one extra."""
    r = compile(load("cont_coherent_h_one_arm"), materialize=materialize)
    names = [g for g, _ in gates(r)]
    assert names.count("CH") == 1 and names.count("H") == 1
    oracle = [("CH", (0, 1)), ("CX", (1, 2)), ("H", (1,)), ("CX", (2, 3)), ("S", (3,))]
    assert_carrier(r, data_map(4, oracle, out=OUT), where="H one arm")


@pytest.mark.parametrize("materialize", MODES)
def test_two_interfaces_in_one_case_compile_through_the_bridge(materialize):
    """let%handle f = u and g = v in case tag {f (g input) | f (g input)} with
    abstract providers: both interfaces are joined under the case by the
    block planner; pure wiring on the complete type carrier."""
    t = load("cont_coherent_two_interfaces")
    r = compile(t, materialize=materialize)
    # no data gate: only the tag's anti-control flips and the tag-controlled
    # transport of the abstract providers' ports (QControlBox)
    assert {g_ for g_, _ in gates(r)} <= {"X", "QControlBox"}
    assert r.circuit.phase == 0.0
    assert r.circuit.n_qubits == width(type_of(t)[1])
    response = handle_compile({"type": "compile",
                               "term": _fixture("cont_coherent_two_interfaces")})
    assert response["success"] is True


TWO_IFACE_OUT = (0, 1, 2, 3)


@pytest.mark.parametrize("materialize", MODES)
def test_two_interfaces_both_arms_same_order_phase_sensitive(materialize):
    """[b, x, ku, kv]: u = λa. (H a, ku), v = λa. (Z a, kv); both arms
    f (g input): H Z on x in both sectors, the extras in provider order."""
    r = compile(load("cont_coherent_two_data"), materialize=materialize)
    assert_carrier(r, data_map(4, [("Z", (1,)), ("H", (1,))], out=TWO_IFACE_OUT),
                   where="two interfaces, same order")


@pytest.mark.parametrize("materialize", MODES)
def test_two_interfaces_opposite_orders_phase_sensitive(materialize):
    """case tag {0 → g (f input); 1 → f (g input)} with f = H, g = Z over
    [b, x, ku, kv]: diag(ZH, HZ) ⊗ I₄, one unconditional ordering cannot
    serve both arms; the tag stays coherent."""
    r = compile(load("cont_coherent_opposite"), materialize=materialize)
    U = np.zeros((16, 16), complex)
    U[:8, :8] = np.kron(Z_M @ H_M, np.eye(4))
    U[8:, 8:] = np.kron(H_M @ Z_M, np.eye(4))
    assert_carrier(r, U, where="two interfaces, opposite orders")


# ============================================================================
# 4. The public framed request
# ============================================================================

@pytest.mark.parametrize("name", ["cont_closed_hzh", "cont_e2_forward",
                                  "cont_coherent_k"])
def test_public_framed_compile_request_carries_frames_and_phase(name):
    response = handle_compile({"type": "compile", "term": _fixture(name)})
    assert response["success"] is True
    assert response["input_frame"]["n_qubits"] == response["output_frame"]["n_qubits"]
    assert response["global_phase"] == 0.0
    assert sorted(response["perm"]["new_to_old"]) == list(range(response["perm"]["n"]))


# ============================================================================
# 6. The common boundary contract (the cut-lowering repair), from OCaml
# ============================================================================

def _d3_fields(ty, base=0):
    """the (first wire, second wire) positions of every D3 factor of a
    [dom | cod] carrier type, in carrier order"""
    out = []
    if isinstance(ty, Arrow):
        out += _d3_fields(ty.dom, base)
        out += _d3_fields(ty.cod, base + width(ty.dom))
    elif isinstance(ty, Ten):
        out += _d3_fields(ty.left, base)
        out += _d3_fields(ty.right, base + width(ty.left))
    elif isinstance(ty, Plus) and width(ty) == 2 and canonical_frame(ty).dim == 3:
        out.append((base, base + 1))
    return out


@pytest.mark.parametrize("materialize", MODES)
def test_d3_family_boundary_balances_with_padded_spent_ports(materialize):
    """let%handle f = u in h (g f) with u : D3 ⊸ (q ⊗ q), g : (D3 ⊸ q) ⊸ q
    abstract: one H, pure wiring otherwise. The evidence comes from the same
    compilation as the operator (the lowering's root artifact): a closed
    arrow value has the I ingress, and its egress chart counts exactly the
    semantic states of the carrier type -- 576, every D3 factor keeping
    three codes on two wires (never the 2^n product) -- in the coordinates
    of the circuit returned, so the pending route is already applied."""
    from compile.frames import apply_wire_perm, semantic_dim
    from compile.to_pytket import compile_with_artifacts
    term = load("cont_d3_family")
    r, arts = compile_with_artifacts(term, materialize=materialize)
    assert [g for g, _ in gates(r)] == ["H"]
    assert r.circuit.phase == 0.0
    root = arts[0]
    assert root.term is term and root.selected_boundary is r.selected_boundary
    # the family's own issued cut: both faces count 144 states (two D3
    # ports keeping three codes on two wires each, beside four qubits)
    fam = [a for a in arts if isinstance(a.term, HandleFamily) and a.cut_id is not None]
    assert len(fam) == 1 and fam[0].selected_boundary.is_derived
    assert fam[0].selected_boundary.ingress.dim == fam[0].selected_boundary.egress.dim == 144
    sb = r.selected_boundary
    assert sb.is_derived and sb.origin == "cutgraph:export"
    ty = type_of(term)[1]
    assert sb.ingress.dim == 1
    assert sb.egress.dim == semantic_dim(ty) == 576
    assert tuple(sb.egress.codes) == tuple(r.output_frame.codes)
    # in carrier positions (the raw chart carried through the pending route),
    # no legal code puts 11 on a D3 field
    n = r.circuit.n_qubits
    frame = r.output_frame if materialize else apply_wire_perm(r.output_frame, list(r.perm.new_to_old))
    fields = _d3_fields(ty)
    assert len(fields) == 2          # u's domain and g's domain's domain
    for code in frame.codes:
        for a, b in fields:
            assert not (((code >> (n - 1 - a)) & 1) and ((code >> (n - 1 - b)) & 1))


@pytest.mark.parametrize("materialize", MODES)
def test_two_extras_consumed_after_the_case(materialize):
    """[tag, input, later1, later2] with f = H / X and g = Z / S, arms
    g (f input) and f (g input), extras applied to later1 and later2:
    diag(ZH, HZ) ⊗ X ⊗ S exactly."""
    r = compile(load("cont_two_extras"), materialize=materialize)
    U0 = np.zeros((16, 16), complex)
    U0[:8, :8] = np.kron(Z_M @ H_M, np.eye(4))
    U0[8:, 8:] = np.kron(H_M @ Z_M, np.eye(4))
    U = embed(4, S_M, [3]) @ embed(4, X_M, [2]) @ U0
    assert_carrier(r, U, where="two extras")


@pytest.mark.parametrize("materialize", MODES)
def test_escaping_extra_is_the_eager_lambda_beside_the_case(materialize):
    """let%handle f = u in case tag {(f x1, y1) | (f y1, x1)} with
    u = λz. (H z, λt. S t): the unapplied extra leaves as the [in | out]
    carrier of λt. S t -- the operator of the plain (case over H, λt. S t)."""
    r_c = compile(load("cont_escaping_extra"), materialize=materialize)
    r_p = compile(load("cont_escaping_reference"), materialize=materialize)
    assert r_c.circuit.n_qubits == r_p.circuit.n_qubits == 8
    np.testing.assert_allclose(full(r_c), full(r_p), atol=ATOL, rtol=0.0)
    assert [g for g, _ in gates(r_c) if g in ("S", "CS")] == ["S"]


@pytest.mark.parametrize("materialize", MODES)
def test_capture_inside_the_handler_routes_like_the_direct_call(materialize):
    """let%handle f = u in let (p, k) = d(λh. f (h x)) in k p  ==
    let%handle f = u in f x, with u abstract: the same wiring."""
    r_c = compile(load("cont_capture_in_handler"), materialize=materialize)
    r_p = compile(load("cont_direct_in_handler"), materialize=materialize)
    assert r_c.circuit.n_qubits == r_p.circuit.n_qubits
    assert gates(r_c) == gates(r_p) == []
    assert list(r_c.perm.new_to_old) == list(r_p.perm.new_to_old)


@pytest.mark.parametrize("materialize", MODES)
def test_extra_handed_to_an_abstract_head_after_the_case(materialize):
    """let (c, k) = split (let%handle f = u in case ...) in (c, r k) with
    r : (q ⊸ q) ⊸ q abstract: r's domain slot is paired with the extra's
    computation inside each alternative -- the operator of
    (case over H, r (λt. S t)), the extra's S on r's own question line."""
    r_c = compile(load("cont_escaping_to_head"), materialize=materialize)
    r_p = compile(load("cont_escaping_to_head_reference"), materialize=materialize)
    assert r_c.circuit.n_qubits == r_p.circuit.n_qubits == 10
    np.testing.assert_allclose(full(r_c), full(r_p), atol=ATOL, rtol=0.0)
    s_lines = {tuple(w)[-1] for g, w in gates(r_c) if g in ("S", "CS")}
    s_plain = {tuple(w)[-1] for g, w in gates(r_p) if g in ("S", "CS")}
    assert s_lines == s_plain


# ============================================================================
# 7. Composition review, from OCaml: the callable extra through a second
#    case and on the case's own answer; a capture over two providers
# ============================================================================

@pytest.mark.parametrize("materialize", MODES)
def test_extra_used_in_both_alternatives_of_a_second_case(materialize):
    """let (c, k) = split (let%handle f = u in case tag {...}) in
    (c, case tag2 {k w | k w}): the extra is handed into the second case's
    alternatives as a deferred value and applied there -- the operator of
    (case over H, case over S)."""
    r_c = compile(load("cont_extra_second_case"), materialize=materialize)
    r_p = compile(load("cont_extra_second_case_reference"), materialize=materialize)
    assert r_c.circuit.n_qubits == r_p.circuit.n_qubits == 10
    np.testing.assert_allclose(full(r_c), full(r_p), atol=ATOL, rtol=0.0)


@pytest.mark.parametrize("materialize", MODES)
def test_extra_applied_to_the_case_answer(materialize):
    """let ((tag, (answer, other)), k) = split (...) in (tag, (k answer, other))
    == case tag {(S (H x1), y1) | (S (H y1), x1)}: the consumer cut reads the
    case's own answer, so it is made inside each alternative."""
    r_c = compile(load("cont_extra_on_answer"), materialize=materialize)
    r_p = compile(load("cont_extra_on_answer_reference"), materialize=materialize)
    assert r_c.circuit.n_qubits == r_p.circuit.n_qubits == 6
    np.testing.assert_allclose(full(r_c), full(r_p), atol=ATOL, rtol=0.0)


@pytest.mark.parametrize("materialize", MODES)
def test_capture_over_two_dependent_providers(materialize):
    """let%handle f = u and g = v in let (p, k) = d(λh. g (f (h x))) in k p
    routes exactly like g (f x): H then S on the answer, both extras."""
    r_c = compile(load("cont_capture_two_providers"), materialize=materialize)
    r_p = compile(load("cont_direct_two_providers"), materialize=materialize)
    assert r_c.circuit.n_qubits == r_p.circuit.n_qubits
    assert gates(r_c) == gates(r_p)
    assert [g for g, _ in gates(r_c)] == ["H", "S"]
    assert list(r_c.perm.new_to_old) == list(r_p.perm.new_to_old)


# ============================================================================
# 8. Cut closure, from OCaml: the extra applied to the returned tag; two
#    extras into one computation
# ============================================================================

@pytest.mark.parametrize("materialize", MODES)
def test_extra_flips_the_returned_tag_after_selection(materialize):
    """let ((b_out, xy), k) = split (let%handle f = u in case b {...}) in
    (k b_out, xy) with u z = (H z, not_bool): selection on the original tag,
    then the deferred extra flips the returned tag once."""
    r_c = compile(load("cont_use_extra_on_tag"), materialize=materialize)
    r_p = compile(load("cont_tag_flip_reference"), materialize=materialize)
    assert r_c.circuit.n_qubits == r_p.circuit.n_qubits == 6
    np.testing.assert_allclose(full(r_c), full(r_p), atol=ATOL, rtol=0.0)
    assert [g for g, _ in gates(r_c)].count("X") == [g for g, _ in gates(r_p)].count("X")


@pytest.mark.parametrize("materialize", MODES)
def test_two_extras_feed_one_computation(materialize):
    """((b_out, answer), kg (kf w)) with kf = X, kg = S: one cut for both
    extras -- diag(ZH, HZ) on the answer and S X on w."""
    r_c = compile(load("cont_two_extras_one_cut"), materialize=materialize)
    r_p = compile(load("cont_two_extras_one_cut_reference"), materialize=materialize)
    assert r_c.circuit.n_qubits == r_p.circuit.n_qubits == 6
    np.testing.assert_allclose(full(r_c), full(r_p), atol=ATOL, rtol=0.0)


# ---------------------------------------------------------------------------
# 9. One scoped import of enclosing interfaces across a coherent case
#    (architect's regressions, 2026-12-08). Oracles: exact full carriers
#    built from the gates alone, phase and routing included, both modes.
# ---------------------------------------------------------------------------


def _cswap(width, tag, left, right):
    """swap(left, right) controlled by `tag`, on `width` wires (big-endian)."""
    M = np.zeros((1 << width, 1 << width), dtype=complex)
    tb, lb, rb = (1 << (width - 1 - tag), 1 << (width - 1 - left),
                  1 << (width - 1 - right))
    for col in range(1 << width):
        row = col
        if col & tb and bool(col & lb) != bool(col & rb):
            row ^= lb | rb
        M[row, col] = 1
    return M


@pytest.mark.parametrize("materialize", MODES)
def test_capture_inside_a_handler_applied_on_different_arm_inputs(materialize):
    """let%handle f = (λz. (H z, ku)) in let (p,k) = d(λh. f (h x)) in
    case b {(k p, y) | (k y, p)}: the continuation k owes the call of the
    enclosing f, whose provider reads ku; each arm discharges it on its own
    input. [b, x, y, ku] -> [b, H(selected), other, ku]."""
    t = load("cont_coherent_capture_in_handler_arms")
    assert_well_typed(t)
    r = compile(t, materialize=materialize)
    expected = carrier(data_map(4, [("H", (1,))]) @ _cswap(4, 0, 1, 2))
    assert r.circuit.n_qubits == 8
    np.testing.assert_allclose(full(r), expected, atol=ATOL, rtol=0.0)


@pytest.mark.parametrize("materialize", MODES)
def test_nested_family_returns_a_lambda_owing_the_enclosing_call(materialize):
    """let%handle f = (λz. (S z, ku)) in ... a nested family whose provider
    returns λt. f t under a coherent case; the extra is applied to w after
    the case, so the owed call of f travels through the join and runs
    there. [ku, b, x, y, w] -> [b, H(selected), other, S w, ku]."""
    t = load("cont_coherent_nested_family_owed_call")
    assert_well_typed(t)
    r = compile(t, materialize=materialize)
    data = (perm_matrix([1, 2, 3, 4, 0]) @ data_map(5, [("H", (2,)), ("S", (4,))])
            @ _cswap(5, 1, 2, 3))
    expected = carrier(data)
    assert r.circuit.n_qubits == 10
    np.testing.assert_allclose(full(r), expected, atol=ATOL, rtol=0.0)


# ============================================================================
# 10. Review of the reference lowering (architect, 2026-12-09): the typed
#     case occurrence and arm partition; issued frames through composition
#     and the coherent join. Oracles: exact data actions on the legal columns,
#     and the published chart read in the returned circuit's coordinates.
# ============================================================================

def _legal_action(r, expected, width, legal_words):
    """On the closed-lambda carrier [in | out] of `width` data wires, every
    legal input word maps to the expected data action's column, read at the
    result positions (the input positions are zero in each column)."""
    U = full(r)
    n = r.circuit.n_qubits
    assert n == 2 * width
    for k, word in enumerate(legal_words):
        col = U[:, word << width]
        target = np.zeros(1 << n, dtype=complex)
        for j, amp in enumerate(expected[:, k]):
            if abs(amp) > 0:
                target[legal_words[j]] = amp
        np.testing.assert_allclose(col, target, atol=ATOL, rtol=0.0,
                                   err_msg=f"legal word {word:0{width}b}")


@pytest.mark.parametrize("name", ["cont_review_two_cases_control", "cont_review_two_cases_capture"])
@pytest.mark.parametrize("materialize", MODES)
def test_two_cases_on_one_line_keep_their_decision_occurrences(name, materialize):
    """case b {x | S (H x)} then case b1 {H x1 | x1} on the returned tag: two
    decisions on one physical line. The data action is diag(H, S H); sharing
    the two H's across the decisions would give diag(H, H S)."""
    r = compile(load(name), materialize=materialize)
    expected = np.zeros((4, 4), dtype=complex)
    expected[:2, :2] = H_M
    expected[2:, 2:] = S_M @ H_M
    _legal_action(r, expected, 2, list(range(4)))


@pytest.mark.parametrize("materialize", MODES)
def test_grouped_case_maps_legal_sectors_to_their_typed_arm(materialize):
    """case tag : (Q ⊕ Q) ⊕ Q {left: H (neutral x) | right: S x}: the left arm
    owns the two flat words of its summand, the right arm the third; the
    illegal word 11 has no arm. [t0, t1, p, x] -> I ⊗ H on words 00, 01 and
    I ⊗ S on word 10, the scrutinee (tag and payload) through."""
    r = compile(load("cont_review_grouped_case"), materialize=materialize)
    blocks = [np.kron(np.eye(2), H_M), np.kron(np.eye(2), H_M), np.kron(np.eye(2), S_M)]
    expected = np.zeros((12, 12), dtype=complex)
    for i, b in enumerate(blocks):
        expected[4 * i:4 * i + 4, 4 * i:4 * i + 4] = b
    legal = [w for w in range(16) if (w >> 2) != 3]
    _legal_action(r, expected, 4, legal)


def _assert_legal_columns_match_chart(r, columns, label_of, materialize):
    """Every legal input column lands on the row the published chart gives
    its output label, in the returned circuit's coordinates."""
    U = r.circuit.get_unitary()
    codes = r.output_frame.codes
    assert tuple(r.selected_boundary.egress.codes) == tuple(codes)
    for k, col in enumerate(columns):
        row = int(np.argmax(np.abs(U[:, col])))
        assert abs(U[row, col]) > 1 - ATOL
        assert row == codes[label_of(k)], \
            f"legal column {col}: emitted row {row}, chart row {codes[label_of(k)]}"


@pytest.mark.parametrize("materialize", MODES)
def test_leaf_ingress_takes_the_producers_issued_chart(materialize):
    """λs. λx. twist_plus (dist_left (s, neutral x)) on ((Q ⊗ Q) ⊕ Q) ⊗ Q:
    the distributor keeps the shared layout and the twist's certified
    ingress is the canonical chart, so the leaf is entered through the
    alignment; every legal column lands where the published chart says."""
    r = compile(load("cont_review_dist_twist_capture"), materialize=materialize)
    assert r.circuit.n_qubits == 8
    columns = tuple(w << 4 for w in (*range(8), 8, 9, 12, 13))
    # the twist sends the left summand (labels 0..7) after the right (4)
    _assert_legal_columns_match_chart(r, columns, lambda k: k + 4 if k < 8 else k - 8, materialize)


@pytest.mark.parametrize("materialize", MODES)
def test_coherent_join_keeps_the_completed_arm_chart(materialize):
    """case b {dist_left (s, neutral x) | the same}: both arms issue the
    shared distributor chart; the join publishes it (gate-free apart from
    routing), and every legal column lands where the chart says."""
    r = compile(load("cont_review_join_frame"), materialize=materialize)
    assert r.circuit.n_qubits == 10
    assert all(c.op.type.name == "SWAP" for c in r.circuit.get_commands())
    words = [*range(8), 8, 9, 12, 13]
    columns = [((tag << 4) + w) << 5 for tag in range(2) for w in words]
    _assert_legal_columns_match_chart(r, columns, lambda k: k, materialize)


# ============================================================================
# 11. Review of 3d87cc9 (architect, 2026-12-09): the typed arm partition on
#     the scrutinee's issued legal words; the scrutinee's issued chart as the
#     through face; the issued chart at a continuation cut and at an
#     abstract port, with the cut receipt resolving the producer's chart.
# ============================================================================

@pytest.mark.parametrize("materialize", MODES)
def test_right_grouped_case_selects_arms_by_legal_word(materialize):
    """case tag : Q ⊕ (Q ⊕ Q) {left: H (neutral x) | right: S x}: the legal
    flat words 00, 01, 10 select left, right, right -- the right arm's two
    words are not a prefix, so exact-word controls select it. [t0, t1, p, x]
    -> I ⊗ H on 00, I ⊗ S on 01 and 10, the scrutinee through."""
    r = compile(load("cont_review_right_grouped"), materialize=materialize)
    blocks = [np.kron(np.eye(2), H_M), np.kron(np.eye(2), S_M), np.kron(np.eye(2), S_M)]
    expected = np.zeros((12, 12), dtype=complex)
    for i, b in enumerate(blocks):
        expected[4 * i:4 * i + 4, 4 * i:4 * i + 4] = b
    legal = [w for w in range(16) if (w >> 2) != 3]
    _legal_action(r, expected, 4, legal)


@pytest.mark.parametrize("materialize", MODES)
def test_case_returns_the_scrutinees_issued_chart(materialize):
    """case (dist_left v) {neutral y | y}: the scrutinee is the distributor's
    result in its shared chart; the case selects its arms by that chart's
    legal words and returns the same face with that chart. Every legal
    column lands where the published chart says."""
    r = compile(load("cont_review_scrutinee_frame"), materialize=materialize)
    assert r.circuit.n_qubits == 10
    assert all(c.op.type.name == "SWAP" for c in r.circuit.get_commands())
    words = [((w << 1) | y) for w in (*range(8), 8, 9, 12, 13) for y in (0, 1)]
    columns = [w << 5 for w in words]
    _assert_legal_columns_match_chart(r, columns, lambda k: k, materialize)


@pytest.mark.parametrize("materialize", MODES)
def test_distributed_argument_reaches_a_continuation_and_an_abstract_port(materialize):
    """λj px inp. let (p,k) = d(λh. j (h px)) in (p, k (dist_left inp)): the
    distributor's shared chart (right-sector codes 8, 9, 12, 13) enters the
    continuation's open face, which adopts it, and the abstract consumer j's
    fixed canonical port through the alignment. The final application's
    receipt records the producer's issued chart (not the canonical 8, 10,
    12, 14), and every legal producer word exits inside the published root
    chart."""
    from compile.to_pytket import compile_with_artifacts
    from compile.frames import canonical_frame
    term = load("cont_review_receipt_frame")
    r, arts = compile_with_artifacts(term, materialize=materialize)
    assert r.circuit.n_qubits == 12
    apps = [a for a in arts if isinstance(a.term, Apply) and a.cut_id is not None]
    assert apps
    final = apps[-1]
    ing = final.selected_boundary.ingress
    assert final.selected_boundary.is_derived
    assert tuple(ing.support_wires) == (4, 6, 7, 8, 9)
    shared = (*range(8), 8, 9, 12, 13)
    expected = {(res << 7) | (code << 2) for res in range(2) for code in shared}
    assert set(ing.codes) == expected
    a = Ten(Q(), Q())
    assert tuple(canonical_frame(Plus(Ten(a, Q()), Ten(Q(), Q()))).codes) == (*range(8), 8, 10, 12, 14)
    # legal column 36 (the producer's narrow branch, word 1001 on inp, px = 0)
    # exits at a row of the published chart (twelve wires: the basis column
    # is followed gate by gate, every gate of this wiring being a basis
    # permutation)
    row = _basis_row(r.circuit, 36)
    assert row in r.output_frame.codes


def _basis_row(circuit, column):
    """the basis row a basis column reaches through a circuit of basis
    permutations (routing boxes and swaps)"""
    n = circuit.n_qubits
    bits = [(column >> (n - 1 - w)) & 1 for w in range(n)]
    for cmd in circuit.get_commands():
        wires = [qb.index[0] for qb in cmd.qubits]
        k = len(wires)
        local = sum(bits[w] << (k - 1 - i) for i, w in enumerate(wires))
        col = cmd.op.get_unitary()[:, local]
        support = np.flatnonzero(np.abs(col) > 1e-12)
        assert len(support) == 1, f"not a basis permutation: {cmd}"
        for i, w in enumerate(wires):
            bits[w] = (int(support[0]) >> (k - 1 - i)) & 1
    return sum(b << (n - 1 - w) for w, b in enumerate(bits))


# ============================================================================
# 12. Review of 6222814 (architect, 2026-12-09): the face is required at a
#     compound connection (a leaf applied to a tensor of a distributed value
#     and an independent qubit keeps the component's chart), and the
#     certified Source arm with a shared context of two binders.
# ============================================================================

@pytest.mark.parametrize("materialize", MODES)
def test_compound_operand_presents_its_joint_face_to_a_leaf(materialize):
    """λs. λx. λz. (twist_plus ⊗ id) (dist_left (s, neutral x), z): tensor
    functoriality -- the distributed component enters the twist through its
    issued (shared) chart beside the independent z, so every legal column
    lands where the published chart says."""
    r = compile(load("cont_review_composite_frame"), materialize=materialize)
    assert r.circuit.n_qubits == 10
    words = [(w << 1) | z for w in (*range(8), 8, 9, 12, 13) for z in (0, 1)]
    columns = [w << 5 for w in words]
    # the twist sends the left summand (labels 0..15 with z) after the right (8)
    _assert_legal_columns_match_chart(r, columns, lambda k: k + 8 if k < 16 else k - 16, materialize)


@pytest.mark.parametrize("materialize", MODES)
def test_right_grouped_case_with_two_shared_bindings(materialize):
    """case tag : Q ⊕ (Q ⊕ Q) {(H (neutral x), y) | (S x, y)} with x and y
    shared: Source unpacks the two-binder context inside each arm before
    forwarding the payload; the certified arm encoding admits it. [t0, t1,
    p, x, y] -> I ⊗ H ⊗ I on 00, I ⊗ S ⊗ I on 01 and 10."""
    r = compile(load("cont_review_shared_case"), materialize=materialize)
    blocks = [np.kron(np.kron(np.eye(2), g), np.eye(2)) for g in (H_M, S_M, S_M)]
    expected = np.zeros((24, 24), dtype=complex)
    for i, b in enumerate(blocks):
        expected[8 * i:8 * i + 8, 8 * i:8 * i + 8] = b
    legal = [w for w in range(32) if (w >> 3) != 3]
    _legal_action(r, expected, 5, legal)


@pytest.mark.parametrize("materialize", MODES)
def test_cut_receipts_carry_their_own_faces(materialize):
    """A receipt's frames are the cut's own faces -- the D3 family's two
    faces count 144 states each and never the root's 1 / 576 -- and its
    charts are the issued ones."""
    from compile.to_pytket import compile_with_artifacts
    r, arts = compile_with_artifacts(load("cont_d3_family"), materialize=materialize)
    fam = [a for a in arts if isinstance(a.term, HandleFamily) and a.cut_id is not None]
    assert len(fam) == 1
    a = fam[0]
    assert a.input_frame is not r.input_frame and a.output_frame is not r.output_frame
    assert len(a.input_frame.codes) == len(a.output_frame.codes) == 144
    assert tuple(a.input_frame.codes) == tuple(a.selected_boundary.ingress.codes)
    assert tuple(a.output_frame.codes) == tuple(a.selected_boundary.egress.codes)
    assert tuple(a.ingress_wires) == tuple(a.selected_boundary.ingress.support_wires)


# ============================================================================
# 13. Review of bfe4cb9 and the architecture audit (architect, 2026-12-09):
#     a tensor projection follows the producer's actual wire selection and
#     its ordered rows; a cut forms the common register from the issued
#     spans; the one-label datatype case runs its sole arm unguarded.
# ============================================================================

@pytest.mark.parametrize("materialize", MODES)
def test_projection_follows_the_producers_wire_selection(materialize):
    """undist_right at Q, One, Q + One (ground-sum evidence) issues
    [tag, x, payload0, payload1]; the tensor split exposes x on wire 1 by the
    producer's wire selection, H acts on it through a neutral capture, and
    the sibling keeps its issued chart. The only source gate is H on raw
    wire 1; every legal input row lands on the published chart's row with
    H's amplitude and the sum label held fixed."""
    r = compile(load("cont_review_joint_projection"), materialize=materialize)
    assert r.circuit.n_qubits == 8
    cmds = r.circuit.get_commands()
    assert [c.op.type.name for c in cmds if c.op.type.name != "SWAP"] == ["H"]
    if not materialize:
        assert [(c.op.type.name, [q.index[0] for q in c.qubits]) for c in cmds] == [("H", [1])]
    # the input chart of (Q ⊗ One) ⊕ (Q ⊗ (Q ⊕ One)) over [tag, x, p0, p1]
    input_codes = (0, 4, 8, 9, 10, 12, 13, 14)
    labels = ((0, 0), (1, 0), (0, 1), (0, 2), (0, 3), (1, 1), (1, 2), (1, 3))
    # the result chart: x first, then the sibling's issued chart (0, 4, 5, 6)
    result_codes = (0, 4, 5, 6, 8, 12, 13, 14)
    U = r.circuit.get_unitary()
    nto = list(r.perm.new_to_old)
    routed = np.array([sum(((row >> (7 - old)) & 1) << (7 - new) for new, old in enumerate(nto))
                       for row in range(256)])
    chart = tuple(r.output_frame.codes)
    assert tuple(routed[list(chart)]) == tuple((spent << 4) | res for spent in input_codes for res in result_codes)
    for code, (x, label) in zip(input_codes, labels):
        expected = np.zeros(256, dtype=complex)
        for y in (0, 1):
            expected[result_codes[4 * y + label]] = H_M[y, x]
        actual = np.zeros(256, dtype=complex)
        actual[routed] = U[:, code << 4]
        np.testing.assert_allclose(actual, expected, atol=ATOL, rtol=0.0, err_msg=f"input code {code}")


@pytest.mark.parametrize("materialize", MODES)
def test_cut_forms_the_common_register_from_the_issued_spans(materialize):
    """dist_left at D3, One, Q on (tag, neutral x): the producer's face spans
    three wires, the distributor's certified ingress four (its shared
    layout); the cut extends the producer's face by the block's reserved
    line and aligns the whole. The circuit is wiring (one basis permutation
    box), and every legal input row lands on the row the published chart
    gives the distributor's image of its label."""
    from compile.frames import distributor_iso
    r = compile(load("cont_review_common_carrier"), materialize=materialize)
    assert r.circuit.n_qubits == 7
    for c in r.circuit.get_commands():
        assert c.op.type.name in ("ToffoliBox", "SWAP")
    d3 = Plus(Plus(Unit(), Unit()), Unit())
    iso = distributor_iso(d3, Unit(), Q(), "DistL")          # input label -> output label
    in_codes = canonical_frame(Ten(Plus(d3, Unit()), Q())).codes   # the public input chart, 3 wires
    out_codes = r.output_frame.codes
    for k, code in enumerate(in_codes):
        row = _basis_row(r.circuit, code << 4)
        # the output chart enumerates (input carrier = 0) x (result labels)
        assert row == out_codes[iso[k]], f"input label {k} (code {code}): row {row}, chart {out_codes[iso[k]]}"


@pytest.mark.parametrize("name", ["cont_review_one_label_capture", "cont_review_one_label_plain"])
@pytest.mark.parametrize("materialize", MODES)
def test_one_label_case_runs_its_sole_arm_unguarded(name, materialize):
    """One.cases {X x} on the one-label datatype, with and without a
    capture (the typed lowering and the ordinary emitter): a width-zero
    tag, one arm, an empty guard; [tag; x] -> [tag; X x]."""
    r = compile(load(name), materialize=materialize)
    assert r.circuit.n_qubits == 2
    assert [c.op.type.name for c in r.circuit.get_commands() if c.op.type.name != "SWAP"] == ["X"]
    _legal_action(r, X_M, 1, [0, 1])


# ============================================================================
# 14. Review of e0d2b16 (architect, 2026-12-10): the two Source guarantees
#     the backend preserves -- a common physical carrier at every cut, in
#     either direction and for a wider issued result; the scrutinee's path
#     through the bridge when the arm's own result is a sum.
# ============================================================================

def _routed_rows(new_to_old):
    n = len(new_to_old)
    raw = np.arange(1 << n)
    out = np.zeros_like(raw)
    for new, old in enumerate(new_to_old):
        out |= ((raw >> (n - 1 - old)) & 1) << (n - 1 - new)
    return out


def _check_source_action(r, input_width, input_words, result_labels):
    """Every legal input word (the other raw wires at |0>) maps to the row
    the published chart gives the result label, exactly, with the carrier's
    first result-sized slice reading a zero spent word."""
    n = r.circuit.n_qubits
    routed = _routed_rows(list(r.perm.new_to_old))
    U = np.empty_like(r.circuit.get_unitary())
    U[routed, :] = r.circuit.get_unitary()
    words = tuple(routed[list(r.output_frame.codes)])
    assert len(set(words)) == len(input_words) ** 2
    for w, label in zip(input_words, result_labels):
        col = w << (n - input_width)
        expected = np.zeros(1 << n, dtype=complex)
        expected[words[label]] = 1
        np.testing.assert_allclose(U[:, col], expected, atol=ATOL, rtol=0.0, err_msg=f"input word {w}")
    return U, words


@pytest.mark.parametrize("materialize", MODES)
def test_common_carrier_from_a_wider_producer(materialize):
    """dist_left at D3, Q ⊗ Q, Q on (tag, neutral x): the producer's face
    spans five wires, the distributor's certified ingress four; the cut
    forms the common register (the extra wire left at |0>) and the
    distribution label map preserves all 14 labels."""
    r = compile(load("cont_review_wide_producer"), materialize=materialize)
    for c in r.circuit.get_commands():
        assert c.op.type.name in ("ToffoliBox", "SWAP")
    _check_source_action(r, 5, (0, 1, 8, 9, 16, 17, 24, 25, 26, 27, 28, 29, 30, 31), tuple(range(14)))


@pytest.mark.parametrize("materialize", MODES)
def test_wider_issued_egress_reaches_the_export_face(materialize):
    """undist_right at Q, D5, D1 (ground-sum evidence), then split: the
    inverse's issued egress spans five wires for a four-wide result -- the
    qubit on wire 1, the sibling on wires 0, 2, 3, 4 with rows
    0, 1, 2, 3, 4, 8 -- the split follows that selection and the export
    carries the sibling onto the ABI's chart. In branch order the 12 input
    labels reach product labels 0, 1, 2, 3, 4, 6, 7, 8, 9, 10, 5, 11."""
    r = compile(load("cont_review_wide_egress"), materialize=materialize)
    for c in r.circuit.get_commands():
        assert c.op.type.name in ("ToffoliBox", "SWAP")
    _check_source_action(r, 5, (0, 1, 2, 3, 4, 8, 9, 10, 11, 12, 16, 24),
                         (0, 1, 2, 3, 4, 6, 7, 8, 9, 10, 5, 11))


@pytest.mark.parametrize("materialize", MODES)
def test_case_scrutinee_path_when_the_arm_returns_a_sum(materialize):
    """D1.cases whose sole arm returns the shared Q ⊕ Q value, beside a
    neutral capture on another qubit: the sealed encoder returns
    (scrutinee, result) with the width-zero D1 as the through face, not the
    arm's sum; the case is wiring, every legal word passes unchanged, and
    the program agrees with its capture-free control on every legal
    column."""
    r = compile(load("cont_review_sum_result_case_capture"), materialize=materialize)
    r0 = compile(load("cont_review_sum_result_case_control"), materialize=materialize)
    assert r.circuit.n_qubits == r0.circuit.n_qubits == 6
    cmds = r.circuit.get_commands()
    assert all(c.op.type.name == "SWAP" for c in cmds)
    if not materialize:
        assert not cmds
    U, _ = _check_source_action(r, 3, tuple(range(8)), tuple(range(8)))
    U0, _ = _check_source_action(r0, 3, tuple(range(8)), tuple(range(8)))
    legal = np.arange(8) << 3
    np.testing.assert_allclose(U[:, legal], U0[:, legal], atol=ATOL, rtol=0.0)


# ============================================================================
# 15. Review of 997349d (architect, 2026-12-10): the same matched cut
#     decides the binding of a deferred answer, the through path of a wider
#     scrutinee, the completion of both arms of a join, and what the receipt
#     publishes.
# ============================================================================

_INVERSE_WORDS = (0, 1, 2, 3, 4, 8, 9, 10, 11, 12, 16, 24)
_INVERSE_LABELS = ((0, 0), (1, 0), (2, 0), (3, 0), (4, 0),
                   (0, 1), (1, 1), (2, 1), (3, 1), (4, 1), (5, 0), (5, 1))


def _basis_image(r, raw_input, routed=None):
    """the basis state the circuit (phase included) sends a raw input word
    to, as {routed output word: amplitude}, computed gate by gate"""
    n = r.circuit.n_qubits
    state = {raw_input: np.exp(1j * np.pi * float(r.circuit.phase))}
    for cmd in r.circuit.get_commands():
        masks = [1 << (n - 1 - q.index[0]) for q in cmd.qubits]
        U = cmd.op.get_unitary()
        clear = ~sum(masks)
        new = {}
        for row, amp in state.items():
            addr = 0
            for m in masks:
                addr = (addr << 1) | int(bool(row & m))
            for out in np.flatnonzero(np.abs(U[:, addr]) > ATOL):
                bits = sum(m for i, m in enumerate(reversed(masks)) if int(out) & (1 << i))
                tgt = (row & clear) | bits
                new[tgt] = new.get(tgt, 0) + amp * U[out, addr]
        state = {k: v for k, v in new.items() if abs(v) > ATOL}
    if routed is None:
        routed = _routed_rows(list(r.perm.new_to_old))
    return {int(routed[k]): v for k, v in state.items()}


def _check_columns(r, operand_width, columns):
    """every legal operand word (the other raw wires at |0>) maps to the
    rows the published chart gives the expected result labels, with the
    expected amplitudes"""
    n = r.circuit.n_qubits
    routed = _routed_rows(list(r.perm.new_to_old))
    words = [int(routed[c]) for c in r.output_frame.codes]
    assert len(set(words)) == len(words)
    for operand, image in columns:
        actual = _basis_image(r, operand << (n - operand_width))
        expected = {words[label]: amp for label, amp in image}
        assert actual.keys() == expected.keys(), f"operand {operand}: {sorted(actual)} vs {sorted(expected)}"
        for w, amp in expected.items():
            np.testing.assert_allclose(actual[w], amp, atol=ATOL, rtol=0.0, err_msg=f"operand {operand}")
    return words


def _answer_columns():
    # ingress [j.dom (3) | j.cod (1) | px (1) | inp (5)], j.dom at 0; the
    # published chart is [j.dom, j.cod, px, inp | x, px, j.cod]
    for returned in range(2):
        for px in range(2):
            for word, (selector, x) in zip(_INVERSE_WORDS, _INVERSE_LABELS):
                operand = (returned << 6) | (px << 5) | word
                result = (x << 2) | (px << 1) | returned
                yield operand, ((selector * (2 * 2 * 12 * 8) + result, 1),)


@pytest.mark.parametrize("name", ["cont_review_open_answer_capture", "cont_review_open_answer_direct"])
@pytest.mark.parametrize("materialize", MODES)
def test_open_answer_is_bound_through_the_matched_cut(name, materialize):
    """j : (D5 + D1) -o Q abstract; the wider issued selector (four wires)
    supplies the captured continuation's open answer (three incidences,
    handed to the fixed port j.dom) -- or j directly in the control. The
    matched cut carries the selector onto j.dom's chart on the common
    four-wire register, binds the three selected lines and leaves the
    fourth at |0>; the selector's label is read at j.dom and (x, px, j.cod)
    is the result, on every initialized basis column, in both modes."""
    r = compile(load(name), materialize=materialize)
    assert r.circuit.n_qubits == 13
    assert [c.op.type.name for c in r.circuit.get_commands() if c.op.type.name != "SWAP"] == ["ToffoliBox"]
    words = _check_columns(r, 10, _answer_columns())
    n = r.circuit.n_qubits
    for operand, image in _answer_columns():
        for label, _amp in image:
            assert words[label] >> (n - 3) == label // (2 * 2 * 12 * 8)
            assert words[label] & 7 == label % 8


@pytest.mark.parametrize("materialize", MODES)
def test_open_answer_agrees_with_its_direct_control(materialize):
    """the captured and the direct program compile to the same circuit: the
    same routing, the same gates on the same wires with the same operators
    (13 qubits: compared gate by gate, not as a dense matrix)."""
    a = compile(load("cont_review_open_answer_capture"), materialize=materialize)
    b = compile(load("cont_review_open_answer_direct"), materialize=materialize)
    assert a.circuit.n_qubits == b.circuit.n_qubits
    assert list(a.perm.new_to_old) == list(b.perm.new_to_old)
    assert tuple(a.output_frame.codes) == tuple(b.output_frame.codes)
    ca, cb = a.circuit.get_commands(), b.circuit.get_commands()
    assert len(ca) == len(cb)
    for x, y in zip(ca, cb):
        assert [q.index[0] for q in x.qubits] == [q.index[0] for q in y.qubits]
        np.testing.assert_allclose(x.op.get_unitary(), y.op.get_unitary(), atol=ATOL, rtol=0.0)
    assert abs(float(a.circuit.phase) - float(b.circuit.phase)) < ATOL


@pytest.mark.parametrize("materialize", MODES)
def test_appcut_receipt_publishes_the_transported_face(materialize):
    """the direct control's final AppCut (j applied to the wider selector):
    its sole adapter is the transport onto j.dom's chart; every issued
    ingress word of the receipt is sent by the circuit's gates to a row of
    its published egress chart (the spent selector is published on its
    matched register with its post-transport chart, not its pre-cut one)."""
    from compile.to_pytket import compile_with_artifacts
    t = load("cont_review_open_answer_direct")
    r, arts = compile_with_artifacts(t, materialize=materialize)
    cuts = [a for a in arts if a.cut_id and a.cut_id[-1] == "appcut"]
    sb = cuts[-1].selected_boundary
    ingress, egress = sb.ingress.codes, set(sb.egress.codes)
    assert len(ingress) == len(set(ingress)) == len(egress) == 72
    n = r.circuit.n_qubits
    for col in ingress:
        state = col
        for cmd in r.circuit.get_commands():
            masks = [1 << (n - 1 - q.index[0]) for q in cmd.qubits]
            addr = 0
            for m in masks:
                addr = (addr << 1) | int(bool(state & m))
            U = cmd.op.get_unitary()
            (out,) = np.flatnonzero(np.abs(U[:, addr]) > ATOL)
            np.testing.assert_allclose(U[out, addr], 1, atol=ATOL, rtol=0.0)
            state &= ~sum(masks)
            for i, m in enumerate(reversed(masks)):
                if int(out) & (1 << i):
                    state |= m
        assert state in egress, f"ingress word {col} leaves the published egress chart ({state})"


@pytest.mark.parametrize("materialize", MODES)
def test_wider_scrutinee_passes_through_its_case(materialize):
    """undist_right's issued selector (four wires for a three-wide type)
    feeds Source.case, which returns it unchanged; the D5 arm is identity on
    x and the D1 arm applies H. The guard reads the issued legal words; the
    through face keeps its chart to the export; every legal column has the
    expected row and sign in both modes."""
    r = compile(load("cont_review_guarded_through"), materialize=materialize)
    h = 1 / np.sqrt(2)

    def columns():
        for word, (selector, x) in zip(_INVERSE_WORDS, _INVERSE_LABELS):
            if selector == 5:
                yield word, ((10, h), (11, -h if x else h))
            else:
                yield word, ((2 * selector + x, 1),)
    _check_columns(r, 5, columns())


@pytest.mark.parametrize("materialize", MODES)
def test_join_completes_both_arms_on_one_carrier(materialize):
    """case_bool on a captured boolean; the zero arm returns v : Q ⊗ (D5 +
    D1) on its canonical four wires, the one arm returns undist_right
    (dist_right v) on five issued wires. The join selects the common
    boundary (the first arm's face on the widest span), carries the second
    arm onto it under its word, and the completed action is the identity on
    all 24 labels with the boolean returned, in both modes."""
    r = compile(load("cont_review_join_arms"), materialize=materialize)

    def columns():
        for b in range(2):
            for x in range(2):
                for sel in range(6):
                    yield (b << 4) | (x << 3) | sel, ((12 * b + 6 * x + sel, 1),)
    _check_columns(r, 5, columns())


# ============================================================================
# 16. Review of 49eff07 (architect, 2026-12-10): a planner that reads an
#     open face records its demand; the demand is matched before any line
#     is bound, on ordered charts, equal spans included; a match belongs to
#     the cut occurrence whose connection drew it; receipts never change
#     compilation.
# ============================================================================

@pytest.mark.parametrize("materialize", MODES)
def test_delayed_selector_is_matched_to_the_cases_demand_before_binding(materialize):
    """case (h px) inside a captured operand plans its guards on the open
    answer (canonical (0, 2, 3, 4) on three wires); the continuation later
    supplies undist_right's issued selector, three wires with codes
    (0, 4, 5, 6). The case's demand is recorded on the open face and the
    supply is carried onto it before any placeholder is bound, so the guard
    reads the right words: the left arm returns x, the right arm H x, the
    selector reaches j.dom, on all 64 initialized basis columns."""
    r = compile(load("cont_review_delayed_selector"), materialize=materialize)
    n = r.circuit.n_qubits
    assert n >= 14
    routed = _routed_rows(list(r.perm.new_to_old))
    chart = {int(routed[c]) for c in r.output_frame.codes}
    labels = ((0, 0, 0), (4, 1, 0), (8, 0, 1), (9, 0, 2), (10, 0, 3), (12, 1, 1), (13, 1, 2), (14, 1, 3))
    canonical = (0, 2, 3, 4)
    h = 1 / np.sqrt(2)
    for returned in range(2):
        for x in range(2):
            for px in range(2):
                for word, y, label in labels:
                    operand = (returned << 6) | (x << 5) | (px << 4) | word
                    base = (canonical[label] << (n - 3)) | (y << 3) | (px << 2) | returned
                    if label == 0:
                        expected = {base | (x << 1): 1}
                    else:
                        expected = {base: h, base | 2: -h if x else h}
                    assert set(expected) <= chart
                    actual = _basis_image(r, operand << (n - 10))
                    assert actual.keys() == expected.keys(), f"inp={word} x={x} px={px} j.cod={returned}"
                    for w, amp in expected.items():
                        np.testing.assert_allclose(actual[w], amp, atol=ATOL, rtol=0.0)


_ALL_FIXTURES = sorted(
    f[:-5] for f in os.listdir(os.path.join(os.path.dirname(__file__), "fixtures"))
    if f.startswith("cont_") and f.endswith(".json"))


@pytest.mark.parametrize("name", _ALL_FIXTURES)
@pytest.mark.parametrize("materialize", MODES)
def test_receipts_never_change_compilation(name, materialize):
    """requesting cut receipts is observation: on every dumped program the
    circuit, routing and published chart are identical with and without
    them, and every receipt's charts have distinct codes (a match belongs
    to its owning cut occurrence; a later operation on the same wires is
    not assigned to an earlier cut)."""
    from compile.to_pytket import compile_with_artifacts
    t = load(name)
    try:
        a = compile(t, materialize=materialize)
    except UnsupportedFrame:
        pytest.skip("reference refusal")
    b, arts = compile_with_artifacts(t, materialize=materialize)
    assert a.circuit.n_qubits == b.circuit.n_qubits
    assert list(a.perm.new_to_old) == list(b.perm.new_to_old)
    assert tuple(a.output_frame.codes) == tuple(b.output_frame.codes)
    ca, cb = a.circuit.get_commands(), b.circuit.get_commands()
    assert len(ca) == len(cb)
    for x, y in zip(ca, cb):
        assert [q.index[0] for q in x.qubits] == [q.index[0] for q in y.qubits]
        np.testing.assert_allclose(x.op.get_unitary(), y.op.get_unitary(), atol=ATOL, rtol=0.0)
    for art in arts:
        sb = art.selected_boundary
        if sb is None:
            continue
        assert len(set(sb.ingress.codes)) == len(sb.ingress.codes)
        assert len(set(sb.egress.codes)) == len(sb.egress.codes)

@pytest.mark.parametrize("materialize", MODES)
def test_branch_local_family_settles_only_in_its_own_arm(materialize):
    # The identity provider splits v into its answer and extra. Both are
    # consumed in the arm that creates the family, so its sibling returns v.
    result = compile(load("cont_review_branch_local_family"), materialize=materialize)
    _check_source_action(result, 3, tuple(range(8)), tuple(range(8)))


@pytest.mark.parametrize(("fixture", "selector_codes"), [
    ("cont_review_open_join_equal", (0, 2, 3, 4)),
    ("cont_review_open_join_wide", tuple(range(6))),
])
@pytest.mark.parametrize("materialize", MODES)
def test_open_arm_join_demands_an_ordered_chart_before_binding(fixture, selector_codes, materialize):
    from itertools import product

    r = compile(load(fixture), materialize=materialize)
    n = r.circuit.n_qubits
    routed = _routed_rows(list(r.perm.new_to_old))
    chart = {int(routed[row]) for row in r.output_frame.codes}
    # Ingress [j.dom(4)=0, j.cod, b, px, v(4), e]. The two arms preserve
    # v, with different physical presentations in the open and issued arms.
    for jcod, tag, px, x, selector, extra in product(
            range(2), range(2), range(2), range(2), selector_codes, range(2)):
        v = (x << 3) | selector
        operand = (jcod << 7) | (tag << 6) | (px << 5) | (v << 1) | extra
        out = (px << 3) | (tag << 2) | (jcod << 1) | extra
        expected = (v << (n - 4)) | out
        assert expected in chart
        actual = _basis_image(r, operand << (n - 12), routed)
        assert actual.keys() == {expected}, f"tag={tag}, v={v}, expected {expected}, got {actual}"
        np.testing.assert_allclose(actual[expected], 1, atol=ATOL, rtol=0.0)


def _capture_receipt(artifacts):
    receipt, = (artifact for artifact in artifacts
                if artifact.cut_id and artifact.cut_id[-1] == "capture:result")
    return receipt.selected_boundary


@pytest.mark.parametrize("materialize", MODES)
def test_capture_receipt_keeps_a_guarded_joint_transport(materialize):
    from itertools import product
    from compile.to_pytket import compile_with_artifacts

    term = load("cont_review_guarded_receipt")
    r, artifacts = compile_with_artifacts(term, materialize=materialize)
    receipt = _capture_receipt(artifacts)
    n = r.circuit.n_qubits
    route = list(r.perm.new_to_old)
    routed = _routed_rows(route)
    chart = {int(routed[row]) for row in r.output_frame.codes}
    egress = {int(routed[row]) for row in receipt.egress.codes}
    out_mask = sum(1 << (n - 1 - i) for i, raw in enumerate(route)
                   if raw in receipt.egress.support_wires)

    # Ingress binder order is [j.dom(4), j.cod, b, v(4), px]. The capture
    # owns both live factors of v in the guarded conversion. Its receipt
    # includes the complete parent chart, not one branch's projection.
    ingress = []
    image = set()
    for jdom_x, jdom_selector, jcod, tag, x, selector, px in product(
            range(2), range(6), range(2), range(2), range(2), range(6), range(2)):
        jdom = (jdom_x << 3) | jdom_selector
        v = (x << 3) | selector
        operand = (jdom << 7) | (jcod << 6) | (tag << 5) | (v << 1) | px
        column = operand << (n - 11)
        ingress.append(column)
        actual = _basis_image(r, column, routed)
        assert len(actual) == 1, f"column {column}: got {actual}"
        (output, amplitude), = actual.items()
        np.testing.assert_allclose(amplitude, 1, atol=ATOL, rtol=0.0)
        image.add(output & out_mask)
        if jdom == 0:
            # The initialized program exposes the selected v at j.dom
            # and returns [b, j.cod, px] through the neutral application.
            expected = (v << (n - 4)) | (tag << 2) | (jcod << 1) | px
            assert expected in chart and output == expected

    assert receipt.ingress.codes == tuple(ingress)
    assert len(image) == len(ingress)
    assert egress == image


@pytest.mark.parametrize("materialize", MODES)
def test_capture_receipt_includes_the_handled_provider_answer(materialize):
    from compile.to_pytket import compile_with_artifacts

    r, artifacts = compile_with_artifacts(load("cont_capture_in_handler"), materialize=materialize)
    receipt = _capture_receipt(artifacts)
    n = r.circuit.n_qubits
    # The abstract provider's answer at ingress wire 1 and the captured x
    # at ingress wire 3 are independent, including in materialized mode.
    answer = 1 << (n - 2)
    x = 1 << (n - 4)
    assert {row & (answer | x) for row in receipt.ingress.codes} == {0, answer, x, answer | x}

# Casepar: through ports, signed results, and physical selector charts.

@pytest.mark.parametrize("materialize", MODES)
def test_casepar_bool_exports_the_selector_on_the_sink_question(materialize):
    name = "cont_casepar_bool_h"
    t = load(name)
    assert type_of(t) == (Unit(), Arrow(TAG, Arrow(Arrow(TAG, Unit()), QQ)))
    assert _fixture(name)["body"]["node"] == "CasePar"
    r = compile(t, materialize=materialize)
    # Negative endpoints [b, x] are allocated on raw 0,1. Positive
    # endpoints [sink.question, y] occupy routed 1,3.
    route = [3, 0, 2, 1]
    assert r.circuit.n_qubits == 4
    assert gates(r) == [("CH", [0, 1])]
    assert list(r.perm.new_to_old) == (list(range(4)) if materialize else route)
    assert sum(op == "SWAP" for op, _ in ops(r)) == (2 if materialize else 0)
    np.testing.assert_allclose(
        full(r), perm_matrix(route) @ embed(4, CH_M, [0, 1]), atol=ATOL, rtol=0.0)


@pytest.mark.parametrize("materialize", MODES)
def test_casepar_shared_context_in_an_arrow_result(materialize):
    """The branches share c and use it when the exported result gets x."""
    t = load("cont_casepar_shared")
    result = Arrow(Arrow(TAG, Unit()), Arrow(q, qq))
    assert type_of(t) == (Unit(), Arrow(TAG, Arrow(q, result)))
    r = compile(t, materialize=materialize)
    assert r.circuit.n_qubits == 6

    # Raw ingress [b, c, x, pads].
    # After routing the live codomain leaves are [sink.question, x, y1, y2].
    for b in range(2):
        for c in range(2):
            for x in range(2):
                column = (b << 5) | (c << 4) | (x << 3)
                y = x ^ c
                row = (b << 3) | (c << 1) | y
                actual = _basis_image(r, column)
                assert actual.keys() == {row}
                np.testing.assert_allclose(actual[row], 1j ** (b * y), atol=ATOL, rtol=0.0)


@pytest.mark.parametrize("materialize", MODES)
def test_casepar_uses_only_legal_words_of_a_padded_sum(materialize):
    """Q+D3 has legal words 000,001,010,100,110 in branch/payload order."""
    t = load("cont_casepar_padded")
    b_ty = t.dom
    assert canonical_frame(b_ty).codes == (0, 1, 2, 4, 6)
    assert type_of(t) == (Unit(), Arrow(b_ty, Arrow(Arrow(b_ty, Unit()), QQ)))
    r = compile(t, materialize=materialize)
    assert r.circuit.n_qubits == 8

    for word in (0, 1, 2, 4, 6):
        for x in range(2):
            # Raw [three selector wires, x, pads].
            column = (word << 5) | (x << 4)
            row = (word << 2) | x
            phase = 1j if word in (2, 4, 6) and x else 1
            actual = _basis_image(r, column)
            assert actual.keys() == {row}
            np.testing.assert_allclose(actual[row], phase, atol=ATOL, rtol=0.0)


@pytest.mark.parametrize("materialize", MODES)
def test_casepar_selects_before_the_concrete_sink_flips_the_tag(materialize):
    """The caller's sink runs X on the surviving selector, after it selects I/S."""
    t = load("cont_casepar_sink_flip")
    assert type_of(t) == (Unit(), Arrow(TAG, Arrow(Arrow(TAG, Unit()), QQ)))
    r = compile(t, materialize=materialize)
    assert r.circuit.n_qubits == 4

    for b in range(2):
        for x in range(2):
            column = (b << 3) | (x << 1)
            row = ((1 - b) << 2) | x
            actual = _basis_image(r, column)
            assert actual.keys() == {row}
            np.testing.assert_allclose(actual[row], 1j ** (b * x), atol=ATOL, rtol=0.0)


@pytest.mark.parametrize("materialize", MODES)
def test_casepar_exports_the_actual_wider_selector_on_its_typed_sink(materialize):
    """Undist supplies a four-wire selector for a three-wide type.

    The D1 arm is selected using the wide chart; the exported signed sink
    receives the same selector label, and may repack its physical wires.
    """
    t = load("cont_casepar_wider_selector")
    sink_ty = t.cod.dom
    assert sink_ty.cod == Unit()
    assert width(sink_ty.dom) == 3
    r = compile(t, materialize=materialize)

    def columns():
        for word, (selector, x) in zip(_INVERSE_WORDS, _INVERSE_LABELS):
            if selector == 5:
                yield word, ((10, H_M[0, x]), (11, H_M[1, x]))
            else:
                yield word, ((2 * selector + x, 1),)

    rows = _check_columns(r, 5, columns())
    # The three ordered sink-question wires precede the qubit result,
    # even though the selector was four wires wide inside the case.
    assert rows[:12] == list(range(12))

@pytest.mark.parametrize("materialize", MODES)
def test_casepar_exports_a_deep_arrow_on_its_signed_ports(materialize):
    t = load("cont_casepar_deep")
    result = Arrow(QQ, QQ)
    assert type_of(t) == (Unit(), Arrow(TAG, Arrow(Arrow(TAG, Unit()), result)))
    r = compile(t, materialize=materialize)
    assert r.circuit.n_qubits == 6

    # Negative [b, f.answer, x] start on raw 0,1,2. Positive
    # [sink.question, f.question, y] leave on routed 1,2,5.
    for b in range(2):
        for answer in range(2):
            for x in range(2):
                column = (b << 5) | (answer << 4) | (x << 3)
                expected = {
                    (b << 4) | (question << 3) | answer:
                        H_M[question, x] * 1j ** (b * answer)
                    for question in range(2)
                }
                actual = _basis_image(r, column)
                assert actual.keys() == expected.keys()
                np.testing.assert_allclose(
                    [actual[row] for row in expected], list(expected.values()),
                    atol=ATOL, rtol=0.0)


@pytest.mark.parametrize("materialize", MODES)
def test_casepar_exports_a_nested_sink_question_with_its_phase(materialize):
    t = load("cont_casepar_nested_sink")
    sink = Arrow(q, Unit())
    assert type_of(t) == (Unit(), Arrow(TAG, Arrow(Arrow(TAG, Unit()), Arrow(sink, sink))))
    r = compile(t, materialize=materialize)
    assert r.circuit.n_qubits == 4

    # Negative [b, x] start on raw 0,1. Positive [sink.question,
    # g.question] leave on routed 1,2. The S action reaches g's question.
    for b in range(2):
        for x in range(2):
            actual = _basis_image(r, (b << 3) | (x << 2))
            row = (b << 2) | (x << 1)
            assert actual.keys() == {row}
            np.testing.assert_allclose(actual[row], 1j ** (b * x), atol=ATOL, rtol=0.0)


@pytest.mark.parametrize("materialize", MODES)
def test_casepar_unit_arrow_exports_only_the_tag(materialize):
    t = load("cont_casepar_unit_result")
    result = Arrow(Unit(), Unit())
    assert type_of(t) == (Unit(), Arrow(TAG, Arrow(Arrow(TAG, Unit()), result)))
    r = compile(t, materialize=materialize)
    assert r.circuit.n_qubits == 2
    assert not gates(r)
    np.testing.assert_allclose(full(r), perm_matrix([1, 0]), atol=ATOL, rtol=0.0)


@pytest.mark.parametrize("materialize", MODES)
@pytest.mark.parametrize(("name", "tag_width"), [
    ("cont_datatype_switch_abstract", 1),
    ("cont_datatype_switch_padded", 2),
])
def test_datatype_switch_connects_shared_function_ports(name, tag_width, materialize):
    t = load(name)
    tag_ty = TAG if tag_width == 1 else Plus(TAG, Unit())
    data_ty = Ten(tag_ty, q)
    assert type_of(t) == (Unit(), Arrow(QQ, Arrow(QQ, Arrow(data_ty, data_ty))))
    r = compile(t, materialize=materialize)
    n = 4 + 2 * (tag_width + 1)
    assert r.circuit.n_qubits == n

    # Inputs on f.answer, g.answer, tag and x. Positive outputs are
    # f.question, g.question, the original tag, and the selected answer.
    for tag in range(tag_width + 1):
        for f_answer in (0, 1):
            for g_answer in (0, 1):
                for x in (0, 1):
                    col = ((f_answer << (n - 2)) | (g_answer << (n - 4))
                           | (tag << (n - 4 - tag_width)) | (x << (n - 5 - tag_width)))
                    if tag == 1:
                        f_question, g_question, result = x, f_answer, g_answer
                    else:
                        f_question, g_question, result = g_answer, x, f_answer
                    row = ((f_question << (n - 1)) | (g_question << (n - 3))
                           | (tag << 1) | result)
                    assert _basis_image(r, col) == pytest.approx({row: 1}, abs=ATOL, rel=0)


@pytest.mark.parametrize("materialize", MODES)
def test_datatype_switch_after_applying_one_function(materialize):
    r = compile(load("cont_datatype_switch_partial"), materialize=materialize)
    assert r.circuit.n_qubits == 6

    # [g.question, g.answer, tag, x, spare, spare]. H acts on the
    # answer in the first arm and on the question in the second.
    h_on_zero = np.eye(4, dtype=complex)
    h_on_zero[:2, :2] = H_M
    expected = (perm_matrix([3, 4, 5, 0, 2, 1])
                @ embed(6, h_on_zero, [2, 1]) @ embed(6, CH_M, [2, 3]))
    np.testing.assert_allclose(full(r), expected, atol=ATOL, rtol=0)


@pytest.mark.parametrize("materialize", MODES)
@pytest.mark.parametrize("interference", [False, True])
def test_datatype_switch_after_applying_both_functions(materialize, interference):
    switch = np.zeros((4, 4), dtype=complex)
    switch[:2, :2] = H_M @ S_M
    switch[2:, 2:] = S_M @ H_M
    if interference:
        mixer = np.kron((np.eye(2) + 1j * X_M) / np.sqrt(2), np.eye(2))
        switch = mixer.conj().T @ switch @ mixer
    suffix = "interference" if interference else "closed"
    r = compile(load(f"cont_datatype_switch_{suffix}"), materialize=materialize)
    assert_carrier(r, switch, where=f"datatype switch {suffix}")


@pytest.mark.parametrize("materialize", MODES)
def test_datatype_case_candidate_from_tensor_rewrite(materialize):
    from compile.frames import apply_wire_perm
    from compile.to_pytket import _compile_ordinary_leaf, _substitute, compile_with_artifacts

    term = load("ninth_datatype_tensor_switch")
    sealed = term.body.f
    split = sealed.f.body
    switch_lane = _substitute(split.body.snd, split.y, Id(term.dom.right))
    candidate = Lam(term.name, term.dom, term.cod,
                    Seq(sealed.arg, TenTerm(term.body.g.f, switch_lane)))
    with pytest.raises(UnsupportedFrame, match="ordinary leaf .* requires the typed cut graph"):
        _compile_ordinary_leaf(candidate)

    switch = np.zeros((4, 4), dtype=complex)
    switch[:2, :2] = X_M @ Z_M
    switch[2:, 2:] = Z_M @ X_M
    expected = np.kron(H_M, switch)
    boundaries = []
    for subject, rewrite in [(term, False), (term, True), (candidate, False)]:
        result = compile(subject, materialize=materialize, rewrite=rewrite)
        assert_carrier(result, expected, where="datatype switch and bystander")
        egress = apply_wire_perm(result.output_frame, result.perm.new_to_old)
        boundaries.append((tuple(result.input_frame.codes), tuple(egress.codes)))
    assert boundaries[0] == boundaries[1] == boundaries[2]

    result, artifacts = compile_with_artifacts(candidate, materialize=materialize)
    assert artifacts[0].cut_id == ("cutgraph", "root")
    assert_carrier(result, expected, where="datatype switch and bystander with cut receipts")


@pytest.mark.parametrize("materialize", MODES)
def test_datatype_case_in_either_tensor_lane_and_under_a_nested_tensor(materialize):
    data_ty = Ten(TAG, q)
    switch = Apply(load("cont_datatype_switch_closed"), Id(data_ty))
    h = H(0, q)
    block = np.zeros((4, 4), dtype=complex)
    block[:2, :2] = H_M @ S_M
    block[2:, 2:] = S_M @ H_M

    for term, expected in (
        (TenTerm(h, switch), np.kron(H_M, block)),
        (TenTerm(switch, h), np.kron(block, H_M)),
        (TenTerm(h, TenTerm(switch, h)), np.kron(H_M, np.kron(block, H_M))),
    ):
        result = compile(term, materialize=materialize)
        np.testing.assert_allclose(full(result), expected, atol=ATOL, rtol=0.0)


@pytest.mark.parametrize("materialize", MODES)
@pytest.mark.parametrize("rewrite", [False, True])
def test_closed_operations_use_the_actual_continuation_cut_faces(materialize, rewrite):
    forward = Apply(load("cont_closed_hzh"), Id(q))
    cases = (
        (forward, X_M),
        (Inverse(forward), X_M),
        (RepresentationScope(S(0, q), forward), S_M.conj().T @ X_M @ S_M),
        (RepresentationScope(forward, S(0, q)), X_M @ S_M @ X_M),
    )
    for term, expected in cases:
        result = compile(term, materialize=materialize, rewrite=rewrite)
        assert result.input_frame.logical == result.output_frame.logical == q
        np.testing.assert_allclose(full(result), expected, atol=ATOL, rtol=0)
