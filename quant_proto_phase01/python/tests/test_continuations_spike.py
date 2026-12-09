"""Continuation family, slice 1 (Python-side spike): Capture and HandleFamily
through RETAINED FRAGMENTS -- composition through a computation's internal
open ports, not whole-circuit append.

Every unitary expectation below is built independently from the gate
matrices (numpy), compared EXACTLY (rtol=0, phase included) on the data
wires, with the rest of the register required to stay |0>. Gate lists are
pinned too, so a dropped or duplicated provider/continuation gate cannot
pass as wiring.

Spec: docs/handoff bundle `granthi_continuations_implementation_2026-12-07`
(paper: d_{P,Q,R}, resume(p (x) k) = λh. k (h p), e_n), plus the user's
H-Z-H acceptance case: for a = λh. H (h (H x)),
    let (p,k) = d(a) in k (Z p)   must be   x -> H -> Z -> H  (= X x).
"""
import numpy as np
import pytest
from pytket import Circuit

from lang.types import Q, Arrow, Ten, Unit, Plus
from lang.terms import (Lam, Apply, Var, Seq, H, S, T, Z, X, CX, Pair, LetPair, Id,
                        GlobalPhase,
                        Capture, HandleFamily, CaseExpr)
from compile.to_pytket import compile, compile_with_artifacts, UnsupportedFrame
from compile.frames import ProvenanceError
from typing_.check import TypeCheckError

q = Q()
QQ = Arrow(q, q)
qq = Ten(q, q)
X_TY = Arrow(QQ, q)                 # (Q -o Q) -o Q
MODES = [False, True]
ATOL = 1e-12

H_M = np.array([[1, 1], [1, -1]], complex) / np.sqrt(2)
Z_M = np.diag([1.0 + 0j, -1.0 + 0j])
S_M = np.diag([1.0 + 0j, 1j])
X_M = np.array([[0, 1], [1, 0]], complex)
T_M = np.diag([1.0 + 0j, np.exp(1j * np.pi / 4)])
I2 = np.eye(2, dtype=complex)
SWAP = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], complex)
CX_M = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], complex)


# --- oracle helpers ---------------------------------------------------------

def ops_of(r):
    return [(c.op.get_name(), [qb.index[0] for qb in c.qubits])
            for c in r.circuit.get_commands()]


def op_on(r, in_wires, out_positions):
    """The compiled artifact's action from basis states on `in_wires`
    (physical wires at entry; every other wire |0>) to `out_positions`
    (logical positions after the pending permutation). Every other output
    position must be exactly |0>, otherwise the data leaked or a junk wire
    carries state -- that is asserted, not ignored."""
    n = r.circuit.n_qubits
    perm = list(r.perm.new_to_old)
    k_in, k_out = len(in_wires), len(out_positions)
    M = np.zeros((2 ** k_out, 2 ** k_in), complex)
    for b in range(2 ** k_in):
        c = Circuit(n)
        for j, w in enumerate(in_wires):
            if (b >> (k_in - 1 - j)) & 1:
                c.X(w)
        c.append(r.circuit)
        sv = c.get_statevector()
        for idx, amp in enumerate(sv):
            if abs(amp) < 1e-14:
                continue
            # bit of physical wire w in big-endian index idx
            bit = lambda w: (idx >> (n - 1 - w)) & 1
            pos_bits = [bit(perm[j]) for j in range(n)]
            for j in range(n):
                if j not in out_positions and pos_bits[j]:
                    raise AssertionError(
                        f"amplitude {amp} on a non-result position {j} "
                        f"(input {b:0{k_in}b})")
            o = 0
            for j in out_positions:
                o = (o << 1) | pos_bits[j]
            M[o, b] += amp
    return M


def assert_op(r, in_wires, out_positions, expected):
    got = op_on(r, in_wires, out_positions)
    np.testing.assert_allclose(got, expected, atol=ATOL, rtol=0.0)


def is_permutation_matrix(W):
    return (np.allclose(np.abs(W) * (1 - np.abs(W)), 0, atol=ATOL)
            and np.allclose(W, W.real, atol=ATOL)
            and np.allclose(np.abs(W).sum(axis=0), 1.0, atol=ATOL)
            and np.allclose(np.abs(W).sum(axis=1), 1.0, atol=ATOL))


# --- fixtures ---------------------------------------------------------------

def a_hxh():
    """a = λh. H (h (H x)) : ((Q -o Q) -o Q), x free."""
    return Lam("h", QQ, q, Seq(Apply(Var("h", QQ), Seq(Var("x", q), H(0, q))),
                                H(0, q)))


def gate_lam(g):
    return Lam("y", q, q, Seq(Var("y", q), g(0, q)))


# ===========================================================================
# A. Capture of a CONCRETE computation: the retained fragment
# ===========================================================================

@pytest.mark.parametrize("materialize", MODES)
def test_hzh_acceptance_case_is_exactly_X(materialize):
    """let (p,k) = d(λh. H(h(H x))) in k (Z p)  ==  X x.

    The two H gates belong to the captured computation; the consumer's Z
    must land BETWEEN them. An append-as-a-block implementation puts both
    H before or after Z and gives Z, not X."""
    t = LetPair("p", "k", q, QQ, Capture(q, q, q, a_hxh()),
                Apply(Var("k", QQ), Seq(Var("p", q), Z(0, q))))
    r = compile(t, env={"x": [0]}, materialize=materialize)
    gates = [(g, w) for g, w in ops_of(r) if g != "SWAP"]
    assert gates == [("H", [0]), ("Z", [0]), ("H", [0])]
    assert r.circuit.phase == 0.0
    assert_op(r, [0], [0], X_M)


def test_capture_emits_no_gate_of_its_own():
    """Gate count = gates of the captured body + gates of the consumer."""
    t = LetPair("p", "k", q, QQ, Capture(q, q, q, a_hxh()),
                Apply(Var("k", QQ), Seq(Var("p", q), Z(0, q))))
    r = compile(t, env={"x": [0]})
    assert r.circuit.n_gates == 3


@pytest.mark.parametrize("materialize", MODES)
def test_continuation_applied_to_another_wire_and_question_returned(materialize):
    """let (p,k) = d(a) in (k (Z y), p): the downstream H follows Z on y's
    line; the upstream H stays on x's line, which leaves as p."""
    t = LetPair("p", "k", q, QQ, Capture(q, q, q, a_hxh()),
                Pair(Apply(Var("k", QQ), Seq(Var("y", q), Z(0, q))),
                     Var("p", q)))
    r = compile(t, env={"x": [0], "y": [1]}, materialize=materialize)
    gates = [(g, w) for g, w in ops_of(r) if g != "SWAP"]
    assert gates == [("H", [0]), ("Z", [1]), ("H", [1])]
    # |x y> -> |HZ y> (x) |H x>
    assert_op(r, [0, 1], [0, 1], SWAP @ np.kron(H_M, H_M @ Z_M))


@pytest.mark.parametrize("materialize", MODES)
def test_continuation_returned_unapplied_is_a_real_bundle(materialize):
    """let (p,k) = d(a) in (Z p, k): nobody applies k, so its downstream H
    is forced onto k's own [Q | R] carrier at the root -- the layout an
    eager lambda value has: the argument enters on the Q wire and H(arg)
    leaves at the R position. No gate is lost."""
    t = LetPair("p", "k", q, QQ, Capture(q, q, q, a_hxh()),
                Pair(Seq(Var("p", q), Z(0, q)), Var("k", QQ)))
    r = compile(t, env={"x": [0]}, materialize=materialize)
    gates = [(g, w) for g, w in ops_of(r) if g != "SWAP"]
    assert sorted(gates) == sorted([("H", [0]), ("Z", [0]), ("H", [1])])
    assert gates.index(("H", [0])) < gates.index(("Z", [0]))
    # result positions: 0 = Z H x ; 1,2 = k's [Q | R]: R reads H(carrier in)
    assert_op(r, [0, 1], [0, 2], np.kron(Z_M @ H_M, H_M))


@pytest.mark.parametrize("materialize", MODES)
def test_unequal_widths_gates_on_both_sides_of_the_hole(materialize):
    """P = Q(x)Q, Q = Q, R = Q.
    a = λh. let (u,v) = x in S (h (CX (u,v)));  consumer:
    let (p,k) = d(a) in let (p1,p2) = p in (k (Z p1), p2).
    CX is upstream of the hole, S downstream; Z acts on ONE of the two
    question lines in between; the other question line leaves as p2."""
    a = Lam("h", Arrow(qq, q), q,
            LetPair("u", "v", q, q, Var("x", qq),
                    Seq(Apply(Var("h", Arrow(qq, q)),
                              Seq(Pair(Var("u", q), Var("v", q)),
                                  CX(0, 1, qq))),
                        S(0, q))))
    t = LetPair("p", "k", qq, QQ, Capture(qq, q, q, a),
                LetPair("p1", "p2", q, q, Var("p", qq),
                        Pair(Apply(Var("k", QQ), Seq(Var("p1", q), Z(0, q))),
                             Var("p2", q))))
    r = compile(t, env={"x": [0, 1]}, materialize=materialize)
    gates = [(g, w) for g, w in ops_of(r) if g != "SWAP"]
    assert gates == [("CX", [0, 1]), ("Z", [0]), ("S", [0])]
    assert_op(r, [0, 1], [0, 1], np.kron(S_M @ Z_M, I2) @ CX_M)


@pytest.mark.parametrize("gate,gate_m", [(Z, Z_M), (S, S_M), (H, H_M)])
@pytest.mark.parametrize("materialize", MODES)
def test_resumption_composite_at_instances(gate, gate_m, materialize):
    """resume(d a) h0 == a h0 for h0 = λy. g y: both give H g H on x.

    (λh. k (h p)) h0 is β-reduced by the normalizer to k (h0 p), so the
    equation is checked on the retained-fragment path exactly."""
    resumed = LetPair("p", "k", q, QQ, Capture(q, q, q, a_hxh()),
                      Apply(Lam("h", QQ, q,
                                Apply(Var("k", QQ),
                                      Apply(Var("h", QQ), Var("p", q)))),
                            gate_lam(gate)))
    direct = Apply(a_hxh(), gate_lam(gate))
    r1 = compile(resumed, env={"x": [0]}, materialize=materialize)
    r2 = compile(direct, env={"x": [0]}, materialize=materialize)
    want = H_M @ gate_m @ H_M
    assert_op(r1, [0], [0], want)
    assert_op(r2, [0], [0], want)
    assert [g for g, _ in ops_of(r1) if g != "SWAP"] == \
        [g for g, _ in ops_of(r2) if g != "SWAP"]


@pytest.mark.parametrize("materialize", MODES)
def test_capture_of_a_resumption_with_a_concrete_continuation(materialize):
    """d(resume(p (x) k)) for k = λq. S q:
    let (p',k') = d(λh. k (h p)) in k' (Z p')  ==  S Z p."""
    t = LetPair("p2", "k2", q, QQ,
                Capture(q, q, q,
                        Lam("h", QQ, q,
                            Apply(gate_lam(S), Apply(Var("h", QQ),
                                                     Var("p", q))))),
                Apply(Var("k2", QQ), Seq(Var("p2", q), Z(0, q))))
    r = compile(t, env={"p": [0]}, materialize=materialize)
    assert [(g, w) for g, w in ops_of(r) if g != "SWAP"] == \
        [("Z", [0]), ("S", [0])]
    assert_op(r, [0], [0], S_M @ Z_M)


# ===========================================================================
# B. Capture of a NEUTRAL computation: empty fragment, pure wiring
# ===========================================================================

@pytest.mark.parametrize("materialize", MODES)
def test_neutral_capture_is_pure_wiring_with_the_readout_pairing(materialize):
    """λa. let (p,k) = d(a) in k p : (((Q-oQ)-oQ)-oQ).

    No gate, zero phase, a permutation. In the Lam-value layout
    [a.P | a.Q | a.R | result] the handoff's readout pairing says the
    answer position a.Q reads the question input a.P and the result reads
    a.R (identity strategy): new_to_old[1] == 0 and new_to_old[3] == 2."""
    t = Lam("a", X_TY, q,
            LetPair("p", "k", q, QQ, Capture(q, q, q, Var("a", X_TY)),
                    Apply(Var("k", QQ), Var("p", q))))
    r = compile(t, materialize=materialize)
    assert r.circuit.n_qubits == 4
    assert [g for g, _ in ops_of(r) if g != "SWAP"] == []
    assert r.circuit.phase == 0.0
    n = r.circuit.n_qubits
    W = np.zeros((2 ** n, 2 ** n), complex)
    for c in range(2 ** n):
        circ = Circuit(n)
        for w in range(n):
            if (c >> (n - 1 - w)) & 1:
                circ.X(w)
        circ.append(r.circuit)
        W[:, c] = circ.get_statevector()
    assert is_permutation_matrix(W)
    if not materialize:
        perm = list(r.perm.new_to_old)
        assert perm[1] == 0 and perm[3] == 2, perm


def test_neutral_capture_has_no_fragment_and_no_extra_wire():
    """A variable has nothing to retain: the register is exactly the
    4-wire carrier of the Lam value (the root carrier guard admits it)."""
    t = Lam("a", X_TY, q,
            LetPair("p", "k", q, QQ, Capture(q, q, q, Var("a", X_TY)),
                    Apply(Var("k", QQ), Var("p", q))))
    r = compile(t)
    assert r.circuit.n_qubits == 4 and r.circuit.n_gates == 0


# ===========================================================================
# C. Refusals
# ===========================================================================

def test_capture_refuses_a_higher_order_result():
    a = Lam("h", QQ, QQ, Lam("w", q, q, Seq(Apply(Var("h", QQ), Var("w", q)),
                                           H(0, q))))
    with pytest.raises(TypeCheckError, match="higher-order"):
        compile(LetPair("p", "k", q, Arrow(q, QQ), Capture(q, q, QQ, a),
                        Pair(Var("p", q), Var("k", Arrow(q, QQ)))))


def test_capture_refuses_a_higher_order_question():
    a = Lam("h", Arrow(QQ, q), q, Apply(Var("h", Arrow(QQ, q)), gate_lam(H)))
    with pytest.raises(TypeCheckError, match="higher-order"):
        compile(LetPair("p", "k", QQ, QQ, Capture(QQ, q, q, a),
                        Apply(Var("k", QQ), Apply(Var("p", QQ), Var("x", q)))),
                env={"x": [0]})


def test_capture_refuses_a_wrongly_shaped_computation():
    with pytest.raises(TypeCheckError, match="Capture"):
        compile(Capture(q, q, q, gate_lam(H)))


@pytest.mark.parametrize("materialize", MODES)
def test_capture_through_a_nominal_eta_wrapper(materialize):
    g = Var("g", X_TY)
    wrapper = Lam("h", QQ, q, Apply(g, Var("h", QQ)))
    result = Ten(q, QQ)
    for body in (
        lambda captured: Lam("g", X_TY, result, captured),
        lambda captured: Lam(
            "g", X_TY, q,
            LetPair("p", "k", q, QQ, captured,
                    Apply(Var("k", QQ), Seq(Var("p", q), H(0, q))))),
    ):
        direct = compile(body(Capture(q, q, q, g)), materialize=materialize)
        wrapped = compile(body(Capture(q, q, q, wrapper)), materialize=materialize)
        assert wrapped.circuit.n_qubits == direct.circuit.n_qubits
        assert wrapped.perm == direct.perm
        assert wrapped.output_frame.codes == direct.output_frame.codes
        np.testing.assert_allclose(_full_with_perm(wrapped), _full_with_perm(direct),
                                   atol=ATOL, rtol=0.0)


@pytest.mark.parametrize("materialize", MODES)
def test_nested_elimination_of_a_continuation_result(materialize):
    """let (c,k) = (let (p,k') = d(a) in (Z p, k')) in k c: the let-shell is
    floated by the normalizer (commuting conversion), the pair eliminated,
    and the continuation applied -- H Z H on x, nothing retained."""
    inner = LetPair("p", "k", q, QQ, Capture(q, q, q, a_hxh()),
                    Pair(Seq(Var("p", q), Z(0, q)), Var("k", QQ)))
    outer = LetPair("c", "k", q, QQ, inner, Apply(Var("k", QQ), Var("c", q)))
    r = compile(outer, env={"x": [0]}, materialize=materialize)
    assert [(g, w) for g, w in ops_of(r) if g != "SWAP"] == \
        [("H", [0]), ("Z", [0]), ("H", [0])]
    assert_op(r, [0], [0], X_M)


# ===========================================================================
# D. HandleFamily (e_n)
# ===========================================================================

def provider(g_b, g_k):
    """u = λa. (g_b a, λz. g_k z) : Q -o (Q (x) (Q -o Q))."""
    return Lam("a", q, Ten(q, QQ),
               Pair(Seq(Var("a", q), g_b(0, q)), gate_lam(g_k)))


U_HS = provider(H, S)
CLIENT_FX = Lam("f", QQ, q, Apply(Var("f", QQ), Var("x", q)))


@pytest.mark.parametrize("materialize", MODES)
def test_e1_call_then_apply_the_extra(materialize):
    """let (c,k) = e_1(u, λf. f x) in k c  ==  S (H x), both gates once."""
    t = LetPair("c", "k", q, QQ,
                HandleFamily((q,), (q,), (QQ,), q, (U_HS,), CLIENT_FX),
                Apply(Var("k", QQ), Var("c", q)))
    r = compile(t, env={"x": [0]}, materialize=materialize)
    assert [(g, w) for g, w in ops_of(r) if g != "SWAP"] == \
        [("H", [0]), ("S", [0])]
    assert_op(r, [0], [0], S_M @ H_M)


@pytest.mark.parametrize("materialize", MODES)
def test_e1_result_returned_keeps_the_extra_as_a_real_bundle(materialize):
    """e_1(u, λf. f x) : Q (x) (Q -o Q). H on x; the extra's S is forced
    onto its carrier: input on the K-dom wire, S(input) at the K-cod
    position (position 2 of [C | K.dom | K.cod])."""
    t = HandleFamily((q,), (q,), (QQ,), q, (U_HS,), CLIENT_FX)
    r = compile(t, env={"x": [0]}, materialize=materialize)
    gates = [(g, w) for g, w in ops_of(r) if g != "SWAP"]
    assert [g for g, _ in gates] == ["H", "S"]
    assert gates[0][1] == [0]
    # An eager lambda value's argument enters on the LINE that exits at its
    # cod position (the dom position holds a junk wire); the entry wire of
    # that line is read off the pending permutation of the unmaterialized
    # compile (materializing only appends the swap network).
    k_in = compile(t, env={"x": [0]}).perm.new_to_old[2]
    assert_op(r, [0, k_in], [0, 2], np.kron(H_M, S_M))


@pytest.mark.parametrize("materialize", MODES)
def test_e1_direct_agrees_with_the_capture_derived_expression(materialize):
    """e_1(u (x) a) = let x' (x) k = d(a) in let b (x) y = u x' in k b (x) y
    (handoff section 2). Compared with the extra applied to the result in
    both forms, so the equation is tested on gates, not on wiring alone."""
    direct = LetPair("c", "k", q, QQ,
                     HandleFamily((q,), (q,), (QQ,), q, (U_HS,), CLIENT_FX),
                     Apply(Var("k", QQ), Var("c", q)))
    derived = LetPair("xx", "k", q, QQ, Capture(q, q, q, CLIENT_FX),
                      LetPair("b", "y", q, QQ, Apply(U_HS, Var("xx", q)),
                              Apply(Var("y", QQ),
                                    Apply(Var("k", QQ), Var("b", q)))))
    r1 = compile(direct, env={"x": [0]}, materialize=materialize)
    r2 = compile(derived, env={"x": [0]}, materialize=materialize)
    assert_op(r1, [0], [0], S_M @ H_M)
    assert_op(r2, [0], [0], S_M @ H_M)
    assert r1.circuit.phase == r2.circuit.phase == 0.0


U1 = provider(H, S)          # extra K1 = S
U2 = provider(Z, H)          # extra K2 = H
FTREE = Ten(QQ, QQ)
KTREE = Ten(QQ, QQ)


def client2(first, second):
    """λfs. let (f1,f2) = fs in <second> (<first> x)."""
    return Lam("fs", FTREE, q,
               LetPair("f1", "f2", QQ, QQ, Var("fs", FTREE),
                       Apply(Var(second, QQ),
                             Apply(Var(first, QQ), Var("x", q)))))


@pytest.mark.parametrize("materialize", MODES)
def test_e2_second_call_depends_on_the_first_result(materialize):
    """f2 (f1 x) with u1 = (H, S), u2 = (Z, H): C = Z H x; both extras
    forced onto their carriers (S then H, once each)."""
    t = HandleFamily((q, q), (q, q), (QQ, QQ), q, (U1, U2), client2("f1", "f2"))
    r = compile(t, env={"x": [0]}, materialize=materialize)
    gates = [(g, w) for g, w in ops_of(r) if g != "SWAP"]
    on_x = [g for g, w in gates if w == [0]]
    assert on_x == ["H", "Z"]
    assert sorted(g for g, w in gates if w != [0]) == ["H", "S"]
    # [C | K1.dom K1.cod | K2.dom K2.cod]: each extra's argument enters on
    # the line exiting at its cod position (see the e1 test above).
    pend = compile(t, env={"x": [0]}).perm.new_to_old
    assert_op(r, [0, pend[2], pend[4]], [0, 2, 4],
              np.kron(np.kron(Z_M @ H_M, S_M), H_M))


@pytest.mark.parametrize("materialize", MODES)
def test_e2_extras_are_applied_in_provider_order_after_the_split(materialize):
    """let (c,ks) = e_2 in let (k1,k2) = ks in k2 (k1 c)  ==  H S Z H x."""
    t = LetPair("c", "ks", q, KTREE,
                HandleFamily((q, q), (q, q), (QQ, QQ), q, (U1, U2),
                             client2("f1", "f2")),
                LetPair("k1", "k2", QQ, QQ, Var("ks", KTREE),
                        Apply(Var("k2", QQ), Apply(Var("k1", QQ), Var("c", q)))))
    r = compile(t, env={"x": [0]}, materialize=materialize)
    assert [(g, w) for g, w in ops_of(r) if g != "SWAP"] == \
        [("H", [0]), ("Z", [0]), ("S", [0]), ("H", [0])]
    assert_op(r, [0], [0], H_M @ S_M @ Z_M @ H_M)


def test_e2_reversing_the_call_order_does_not_swap_the_extras():
    """f1 (f2 x) vs f2 (f1 x): C changes (H Z vs Z H) but K1 stays the
    S-extra at positions [1,2] and K2 the H-extra at [3,4]."""
    def extras_by_position(r):
        perm = list(r.perm.new_to_old)
        gates = dict((w[0], g) for g, w in ops_of(r) if w != [0])
        return gates[perm[2]], gates[perm[4]]    # K1.cod, K2.cod
    r_fwd = compile(HandleFamily((q, q), (q, q), (QQ, QQ), q, (U1, U2),
                                 client2("f1", "f2")), env={"x": [0]})
    r_rev = compile(HandleFamily((q, q), (q, q), (QQ, QQ), q, (U1, U2),
                                 client2("f2", "f1")), env={"x": [0]})
    assert extras_by_position(r_fwd) == ("S", "H")
    assert extras_by_position(r_rev) == ("S", "H")
    pf, pr = r_fwd.perm.new_to_old, r_rev.perm.new_to_old
    assert_op(r_fwd, [0, pf[2], pf[4]], [0, 2, 4],
              np.kron(np.kron(Z_M @ H_M, S_M), H_M))
    assert_op(r_rev, [0, pr[2], pr[4]], [0, 2, 4],
              np.kron(np.kron(H_M @ Z_M, S_M), H_M))


@pytest.mark.parametrize("materialize", MODES)
def test_interface_passed_as_a_value_to_an_abstract_function(materialize):
    """λf. (g x) f with g abstract: f is never called by the client, so the
    provider is materialized as f's own [A | B] carrier (H once, on the
    carrier's A line) and its extra is exported (S once). Pure wiring
    otherwise."""
    g_ty = Arrow(q, Arrow(QQ, q))
    cl = Lam("f", QQ, q, Apply(Apply(Var("g", g_ty), Var("x", q)), Var("f", QQ)))
    t = HandleFamily((q,), (q,), (QQ,), q, (U_HS,), cl)
    r = compile(t, env={"g": [0, 1, 2, 3], "x": [4]}, materialize=materialize)
    assert sorted(g for g, _ in ops_of(r) if g != "SWAP") == ["H", "S"]
    assert r.circuit.phase == 0.0


@pytest.mark.parametrize("materialize", MODES)
def test_family_client_keeps_its_neutral_application_prefix(materialize):
    # The client is g (H x) at (Q ⊸ Q) ⊸ Q. Wires 0..2 belong to
    # the provider [A,B,K], 3..6 to g [Q,A,B,C], and 7 to x.
    g = Var("g", Arrow(q, X_TY))
    x = Seq(Var("x", q), H(0, q))
    client = Apply(g, x)
    eta = Lam("f", QQ, q, Apply(client, Var("f", QQ)))
    provider = Var("u", Arrow(q, qq))
    env = {"u": [0, 1, 2], "g": [3, 4, 5, 6], "x": [7]}
    expected = _reference([(H_M, (7,))], out=(6, 2, 0, 1, 4, 5, 3, 7), n=8)
    for value in (client, eta):
        term = HandleFamily((q,), (q,), (q,), q, (provider,), value)
        result = compile(term, env=env, materialize=materialize)
        assert [(gate, wires) for gate, wires in ops_of(result)
                if gate != "SWAP"] == [("H", [7])]
        np.testing.assert_allclose(_full_with_perm(result), expected,
                                   atol=ATOL, rtol=0.0)


@pytest.mark.parametrize("materialize", MODES)
def test_abstract_provider_concrete_client_is_pure_wiring(materialize):
    t = HandleFamily((q,), (q,), (q,), q, (Var("u", Arrow(q, qq)),), CLIENT_FX)
    r = compile(t, env={"u": [0, 1, 2], "x": [3]}, materialize=materialize)
    assert [g for g, _ in ops_of(r) if g != "SWAP"] == []


@pytest.mark.parametrize("materialize", MODES)
def test_concrete_provider_abstract_client_runs_the_provider_once(materialize):
    t = HandleFamily((q,), (q,), (QQ,), q, (U_HS,), Var("cl", X_TY))
    r = compile(t, env={"cl": [0, 1, 2]}, materialize=materialize)
    assert sorted(g for g, _ in ops_of(r) if g != "SWAP") == ["H", "S"]


@pytest.mark.parametrize("materialize", MODES)
def test_all_abstract_family_is_pure_wiring(materialize):
    t = HandleFamily((q,), (q,), (q,), q, (Var("u", Arrow(q, qq)),),
                     Var("cl", X_TY))
    r = compile(t, env={"u": [0, 1, 2], "cl": [3, 4, 5]}, materialize=materialize)
    assert [g for g, _ in ops_of(r) if g != "SWAP"] == []
    assert r.circuit.phase == 0.0


def test_coherent_client_calling_the_interface_on_a_case_result():
    """λf. f (case s of inl l => l | inr r => H r) with A = Q (+) Q: the
    interface is called once on the coherent result; the extra is
    higher-order and exported."""
    sq = Plus(q, q)
    u = Lam("a", sq, Ten(sq, QQ), Pair(Var("a", sq), gate_lam(S)))
    cl = Lam("f", Arrow(sq, sq), sq,
             Apply(Var("f", Arrow(sq, sq)),
                   CaseExpr(Var("s", sq), "l", "r", q, q, Var("l", q),
                            Seq(Var("r", q), H(0, q)))))
    t = LetPair("c", "k", sq, QQ,
                HandleFamily((sq,), (sq,), (QQ,), sq, (u,), cl),
                Pair(Var("c", sq), Var("k", QQ)))
    r = compile(t, env={"s": [0, 1]})
    names = sorted(g for g, _ in ops_of(r) if g != "SWAP")
    assert "S" in names                      # the extra, once, forced
    assert names.count("S") == 1


def test_coherent_client_calling_the_interface_inside_a_branch_is_refused():
    """An interface call INSIDE a coherent branch makes the branch depend on
    a function-typed free variable, which the existing Case typing refuses
    before HandleFamily runs. Pinned: refused, not miscompiled."""
    sq = Plus(q, q)
    cl = Lam("f", QQ, q,
             CaseExpr(Var("s", sq), "l", "r", q, q,
                      Apply(Var("f", QQ), Var("l", q)),
                      Apply(Var("f", QQ), Seq(Var("r", q), H(0, q)))))
    with pytest.raises(TypeCheckError):
        compile(HandleFamily((q,), (q,), (QQ,), q, (U_HS,), cl),
                env={"s": [0, 1]})


def test_family_typing_refusals():
    with pytest.raises(TypeCheckError, match="higher-order"):
        compile(HandleFamily((QQ,), (q,), (q,), q,
                             (Lam("a", QQ, Ten(q, q),
                                  Pair(Apply(Var("a", QQ), Var("x", q)),
                                       Var("y", q))),),
                             Lam("f", Arrow(QQ, q), q,
                                 Apply(Var("f", Arrow(QQ, q)), gate_lam(H)))),
                env={"x": [0], "y": [1]})
    with pytest.raises(TypeCheckError, match="ground client result"):
        compile(HandleFamily((q,), (q,), (q,), QQ,
                             (Lam("a", q, qq, Pair(Var("a", q), Var("y", q))),),
                             Lam("f", QQ, QQ, Lam("w", q, q,
                                                   Apply(Var("f", QQ),
                                                         Var("w", q))))),
                env={"y": [1]})
    with pytest.raises(TypeCheckError, match="provider 0 has type"):
        compile(HandleFamily((q,), (q,), (q,), q, (gate_lam(H),), CLIENT_FX),
                env={"x": [0]})
    with pytest.raises(TypeCheckError, match="client has type"):
        compile(HandleFamily((q,), (q,), (QQ,), q, (U_HS,), gate_lam(H)),
                env={"x": [0]})


def test_higher_order_extra_not_written_as_a_pair_component_is_refused():
    """A provider whose higher-order extra is not the second component of a
    syntactic pair cannot be retained in this slice: refused by name."""
    u = Lam("a", q, Ten(q, QQ),
            LetPair("b", "k", q, QQ, Pair(Seq(Var("a", q), H(0, q)),
                                          gate_lam(S)),
                    Pair(Var("b", q), Var("k", QQ))))
    # the normalizer substitutes the pair, so wrap the extra in a Seq to keep
    # the body from being a syntactic Pair(., Lam)
    u2 = Lam("a", q, Ten(q, QQ),
             Seq(Pair(Seq(Var("a", q), H(0, q)), gate_lam(S)),
                 __import__("lang.terms", fromlist=["Id"]).Id(Ten(q, QQ))))
    with pytest.raises(UnsupportedFrame, match="result pair"):
        compile(HandleFamily((q,), (q,), (QQ,), q, (u2,), CLIENT_FX),
                env={"x": [0]})
    del u


# ===========================================================================
# E. Application and capture + continuation connect the same ports
# ===========================================================================

@pytest.mark.parametrize("materialize", MODES)
def test_neutral_capture_and_direct_application_agree_on_H(materialize):
    """λa. let (p,k) = d(a) in k (H p)   ==   λa. a (λy. H y)   (inverse law).

    Before the ordinary application's exit published its recorded operand
    order, from |0000> the first put the Hadamard amplitude on |0100> and
    the second on |1000>: two valid permutations that disagreed about which
    port receives the answer. Both now deliver it at a.Q."""
    cap = Lam("a", X_TY, q,
              LetPair("p", "k", q, QQ, Capture(q, q, q, Var("a", X_TY)),
                      Apply(Var("k", QQ), Seq(Var("p", q), H(0, q)))))
    app = Lam("a", X_TY, q, Apply(Var("a", X_TY), gate_lam(H)))
    r1 = compile(cap, materialize=materialize)
    r2 = compile(app, materialize=materialize)
    n = 4
    assert r1.circuit.n_qubits == r2.circuit.n_qubits == n

    def full(r):
        W = np.zeros((2 ** n, 2 ** n), complex)
        for c in range(2 ** n):
            circ = Circuit(n)
            for w in range(n):
                if (c >> (n - 1 - w)) & 1:
                    circ.X(w)
            circ.append(r.circuit)
            sv = circ.get_statevector()
            perm = list(r.perm.new_to_old)
            out = np.zeros_like(sv)
            for idx, amp in enumerate(sv):
                o = 0
                for j in range(n):
                    o |= ((idx >> (n - 1 - perm[j])) & 1) << (n - 1 - j)
                out[o] += amp
            W[:, c] = out
        return W

    np.testing.assert_allclose(full(r1), full(r2), atol=ATOL, rtol=0.0)


# ===========================================================================
# G. The closed unary slice: Capture -> LetPair -> Apply with issued faces
# ===========================================================================

def _block_swap(w):
    n = 2 * w
    M = np.zeros((2 ** n, 2 ** n), complex)
    for idx in range(2 ** n):
        o = ((idx & ((1 << w) - 1)) << w) | (idx >> w)
        M[o, idx] = 1.0
    return M


def _lambda_operator(U):
    """Independent pin of the closed-function carrier chart for λx:T. U x
    (the acceptance pack's `lambda_operator`): blockswap @ (U (x) I)."""
    w = U.shape[0].bit_length() - 1
    return _block_swap(w) @ np.kron(U, np.eye(U.shape[0], dtype=complex))


def _full_operator_once(r):
    """The full register operator with the pending permutation applied once
    (new position j reads old position perm[j]); phase included."""
    n = r.circuit.n_qubits
    U = r.circuit.get_unitary()
    perm = list(r.perm.new_to_old)
    M = np.zeros((2 ** n, 2 ** n), complex)
    for idx in range(2 ** n):
        o = 0
        for j in range(n):
            if (idx >> (n - 1 - perm[j])) & 1:
                o |= 1 << (n - 1 - j)
        M[o, idx] = 1.0
    return M @ U


def _closed_hzh():
    """λx. let (p,k) = d(λh. H(h(H x))) in k (Z p)  :  Q -o Q."""
    return Lam("x", q, q,
               LetPair("p", "k", q, QQ, Capture(q, q, q, a_hxh()),
                       Apply(Var("k", QQ), Seq(Var("p", q), Z(0, q)))))


@pytest.mark.parametrize("materialize", MODES)
def test_closed_hzh_slice_two_wires_issued_faces_and_carrier_oracle(materialize):
    from compile.to_pytket import compile_with_artifacts
    from compile.frames import faces_to_indices
    r, arts = compile_with_artifacts(_closed_hzh(), materialize=materialize)
    # exactly the two public wires of the Q -o Q carrier, no fn_layout residual
    assert r.circuit.n_qubits == 2
    assert not [pt for pt in list(r.input_ports or []) + list(r.output_ports or [])
                if pt.name == "fn_layout"]
    # the three original gates, in order, on the live line (x at wire 0)
    gates = [(g, w) for g, w in ops_of(r) if g != "SWAP"]
    assert gates == [("H", [0]), ("Z", [0]), ("H", [0])]
    assert r.circuit.phase == 0.0
    # p resolves through the typed result record against the FINAL artifact:
    # the record references the issued face by (occurrence, side, factor),
    # and the artifact's face and chart are transported together when the
    # pending routing is materialized -- the same factor resolves to the live
    # line's coordinate in both views (0 deferred, 1 after the swap network).
    cap = [a for a in arts if isinstance(a.term, Capture)]
    assert len(cap) == 1
    cr = cap[0].continuation_result
    assert cr is not None and cr.logical == Ten(q, QQ)
    assert cr.placed_type == q and cr.retained_type == QQ
    sb = cap[0].selected_boundary
    assert sb.origin == "capture:result" and sb.is_derived
    live_egress = 1 if materialize else 0
    assert cr.resolve_placed(cap[0], "test: ") == (live_egress,)
    face = cap[0].letpair_egress_face
    assert tuple(face.factor_ids) == (cr.placed_factor_id,)
    assert face.check_against(sb.egress, cap[0].cut_id, "test: ")
    assert faces_to_indices(sb.egress, face, "test") == (0,)
    # k is a handle: no wire allocated before its application
    assert all(w < 0 for w in cr.handle_key)
    # the application publishes its ACTUAL result face
    app = [a for a in arts if isinstance(a.term, Apply)
           and a.selected_boundary is not None
           and getattr(a.selected_boundary, "origin", "") == "appcut:retained"]
    assert len(app) == 1
    face = app[0].letpair_egress_face
    assert face is not None and face.logical == q
    aidx = faces_to_indices(app[0].selected_boundary.egress, face, "test")
    assert [w for i in aidx for w in
            app[0].selected_boundary.egress.route.placements[i]] == [live_egress]
    assert app[0].selected_boundary.is_derived
    # the full two-wire operator, routing applied once, phase included,
    # equals the existing closed-function carrier oracle for λx. X x
    np.testing.assert_allclose(_full_operator_once(r), _lambda_operator(X_M),
                               atol=ATOL, rtol=0.0)
    if not materialize:
        assert list(r.perm.new_to_old) == [1, 0]


# ===========================================================================
# H. Coherent cases on the same cuts (Source.case lowering shape)
# ===========================================================================

TAG = Plus(Unit(), Unit())
EXTRA2 = Arrow(q, qq)                 # K = Q -o (Q (x) Q)
CTX_FX = Ten(QQ, q)                   # the shared (f, x) context
ARM_IN = Ten(CTX_FX, Unit())
CASE_IN = Ten(CTX_FX, TAG)
CLIENT_RES = Ten(TAG, q)              # C = tag (x) answer, ground


def _seq(*ts):
    acc = ts[0]
    for t_ in ts[1:]:
        acc = Seq(acc, t_)
    return acc


def _coherent_branch(pre, post):
    """One tag's view of the shared context: project (f, x), call f on
    pre(x), then this branch's post-call gates."""
    from lang.terms import Id as _Id
    answer = _seq(Apply(Var("bf", QQ), _seq(Var("bx", q), *(g(0, q) for g in pre))),
                  *(g(0, q) for g in post))
    return LetPair("bctx", "barm", CTX_FX, Unit(), _Id(ARM_IN),
                   LetPair("bf", "bx", QQ, q, Var("bctx", CTX_FX),
                           Pair(Var("barm", Unit()), answer)))


def _coherent_program(zero=((), ()), one=((), (Z,)), prepared=False,
                      assoc="left"):
    """Inputs [b, x, a, t]; result ((tag, answer), (s, aout)).

    provider u = λz. let (z1,a1) = CX(z,a) in (H z1, λw. let (a2,w1) = CX(a1,w)
                                                      in (S w1, a2))
    client   = λf. case b of 0 → post0 (f (pre0 x)) | 1 → post1 (f (pre1 x))
    (Source.case lowering: shared (f,x) context, DistR, PlusMap, UndistL);
    with `prepared`, the case is preceded by let (b1,x1) = CX(b,x).
    Then let (c,k) = e_1 in let (s,aout) = k t in (c, (s, aout)).

    `assoc` is the Seq association of the case pipeline: "left" is
    ((ci; DistR); PlusMap); UndistL, "right" is the shape Source.case emits,
    ci; (DistR; (PlusMap; UndistL)) -- the eta-applied pipeline value."""
    from lang.terms import DistR, PlusMap, UndistL, Id as _Id
    stages = [DistR(CTX_FX, Unit(), Unit()),
              PlusMap(ARM_IN, ARM_IN, _coherent_branch(*zero),
                      _coherent_branch(*one)),
              UndistL(Unit(), Unit(), q)]
    if assoc == "left":
        case_action = _seq(Var("ci", CASE_IN), *stages)
    else:
        case_action = Seq(Var("ci", CASE_IN),
                          Seq(stages[0], Seq(stages[1], stages[2])))
    case_on = lambda bvar, xvar: Apply(Lam("ci", CASE_IN, CLIENT_RES, case_action),
                                       Pair(Pair(Var("f", QQ), xvar), bvar))
    if prepared:
        body = LetPair("b1", "x1", TAG, q,
                       _seq(Pair(Var("b", TAG), Var("x", q)), CX(0, 1, Ten(TAG, q))),
                       case_on(Var("b1", TAG), Var("x1", q)))
    else:
        body = case_on(Var("b", TAG), Var("x", q))
    client = Lam("f", QQ, CLIENT_RES, body)
    extra = Lam("w", q, qq,
                LetPair("a2", "w1", q, q,
                        _seq(Pair(Var("a1", q), Var("w", q)), CX(0, 1, qq)),
                        Pair(_seq(Var("w1", q), S(0, q)), Var("a2", q))))
    provider = Lam("z", q, Ten(q, EXTRA2),
                   LetPair("z1", "a1", q, q,
                           _seq(Pair(Var("z", q), Var("a", q)), CX(0, 1, qq)),
                           Pair(_seq(Var("z1", q), H(0, q)), extra)))
    hf = HandleFamily((q,), (q,), (EXTRA2,), CLIENT_RES, (provider,), client)
    consume = LetPair("c", "k", CLIENT_RES, EXTRA2, hf,
                      LetPair("s", "aout", q, q, Apply(Var("k", EXTRA2), Var("t", q)),
                              Pair(Var("c", CLIENT_RES),
                                   Pair(Var("s", q), Var("aout", q)))))
    data_in = Ten(TAG, Ten(q, qq))
    unpack = LetPair("b", "xat", TAG, Ten(q, qq), Var("input", data_in),
                     LetPair("x", "at", q, qq, Var("xat", Ten(q, qq)),
                             LetPair("a", "t", q, q, Var("at", qq), consume)))
    return Apply(Lam("input", data_in, Ten(CLIENT_RES, qq), unpack), _Id(data_in))


def _full_with_perm(r):
    n = r.circuit.n_qubits
    U = r.circuit.get_unitary()
    perm = list(r.perm.new_to_old)
    M = np.zeros((2 ** n, 2 ** n), complex)
    for idx in range(2 ** n):
        o = 0
        for j in range(n):
            if (idx >> (n - 1 - perm[j])) & 1:
                o |= 1 << (n - 1 - j)
        M[o, idx] = 1.0
    return M @ U


def _embed(n, G, wires):
    k = len(wires)
    rest = [w for w in range(n) if w not in wires]
    order = list(wires) + rest
    big = np.kron(G, np.eye(2 ** (n - k), dtype=complex))
    P = np.zeros((2 ** n, 2 ** n), complex)
    for idx in range(2 ** n):
        o = 0
        for j in range(n):
            if (idx >> (n - 1 - j)) & 1:
                o |= 1 << (n - 1 - order[j])
        P[o, idx] = 1.0
    return P @ big @ P.conj().T


CZ_M = np.diag([1, 1, 1, -1]).astype(complex)
CH_M = np.eye(4, dtype=complex); CH_M[2:, 2:] = H_M


def _reference(gates, out=(0, 1, 3, 2), n=4):
    """Independent matrix on [b, x, a, t] from a chronological gate list,
    output read in `out` order."""
    U = np.eye(2 ** n, dtype=complex)
    for G, wires in gates:
        U = _embed(n, G, list(wires)) @ U
    M = np.zeros((2 ** n, 2 ** n), complex)
    for idx in range(2 ** n):
        o = 0
        for j in range(n):
            if (idx >> (n - 1 - out[j])) & 1:
                o |= 1 << (n - 1 - j)
        M[o, idx] = 1.0
    return M @ U


COH_ORDINARY = [(CX_M, (1, 2)), (H_M, (1,)), (CZ_M, (0, 1)), (CX_M, (2, 3)), (S_M, (3,))]
COH_PHASE = [(CX_M, (1, 2)), (H_M, (1,)), (Z_M, (0,)), (CX_M, (2, 3)), (S_M, (3,))]


@pytest.mark.parametrize("materialize", MODES)
def test_coherent_branches_share_the_interface_and_export_one_extra(materialize):
    """Both branches call f on the shared x: the common call runs once at the
    case, the branch-dependent Z acts on the answer under its tag, the one
    higher-order extra leaves the case and is applied to the live t."""
    r = compile(_coherent_program(), materialize=materialize)
    assert r.circuit.n_qubits == 4
    names = [g for g, _ in ops_of(r) if g != "SWAP"]
    assert names.count("H") == 1 and names.count("CX") == 2 and names.count("S") == 1
    np.testing.assert_allclose(_full_with_perm(r), _reference(COH_ORDINARY),
                               atol=ATOL, rtol=0.0)


@pytest.mark.parametrize("materialize", MODES)
def test_coherent_branch_relative_phase_survives(materialize):
    """One branch is Z X Z X (f x) = -(f x): under its tag that is Z on the
    tag. |+>_b |000> -> |->_tag |+>_r |00>, full matrix, phase included."""
    r = compile(_coherent_program(one=((), (X, Z, X, Z))), materialize=materialize)
    W = _full_with_perm(r)
    np.testing.assert_allclose(W, _reference(COH_PHASE), atol=ATOL, rtol=0.0)
    plus_b = np.zeros(16, complex)
    plus_b[[0, 8]] = 1 / np.sqrt(2)
    want = np.zeros(16, complex)
    want[[0, 4, 8, 12]] = [0.5, 0.5, -0.5, -0.5]
    np.testing.assert_allclose(W @ plus_b, want, atol=ATOL, rtol=0.0)


@pytest.mark.parametrize("materialize", MODES)
def test_coherent_prepared_argument_joins_after_its_binding(materialize):
    """let (b1,x1) = CX(b,x) in case b1 {0: f x1; 1: Z (f x1)}: the common
    call is joined where x1 is bound (after the CX), not at client entry."""
    r = compile(_coherent_program(prepared=True), materialize=materialize)
    assert r.circuit.n_qubits == 4
    np.testing.assert_allclose(_full_with_perm(r),
                               _reference([(CX_M, (0, 1))] + COH_ORDINARY),
                               atol=ATOL, rtol=0.0)


@pytest.mark.parametrize("materialize", MODES)
def test_coherent_branch_dependent_preparation_runs_under_the_tag(materialize):
    """case b {0: f x; 1: Z (f (H x))}: a controlled H on x prepares the
    argument under tag 1, then the common provider runs once, then the
    controlled Z acts on the answer."""
    r = compile(_coherent_program(zero=((), ()), one=((H,), (Z,))),
                materialize=materialize)
    assert r.circuit.n_qubits == 4
    np.testing.assert_allclose(_full_with_perm(r),
                               _reference([(CH_M, (0, 1))] + COH_ORDINARY),
                               atol=ATOL, rtol=0.0)


@pytest.mark.parametrize("materialize", MODES)
def test_coherent_case_calling_two_interfaces_runs_each_once_per_sector(materialize):
    """Two handled interfaces in one shared case context, both arms f (g x)
    with u = λz. (H z, y), v = λz. (S z, w): each alternative is prepared in
    its own order and joined by the block planner; every sector runs g then
    f once, the extras leave in provider order, and the whole operator on
    [b, x, y, w] is H S on x."""
    from lang.terms import DistR, PlusMap, UndistL, Id as _Id
    ctx = Ten(Ten(QQ, QQ), q)
    arm = Ten(ctx, Unit())
    def br():
        return LetPair("bctx", "barm", ctx, Unit(), _Id(arm),
                       LetPair("bfg", "bx", Ten(QQ, QQ), q, Var("bctx", ctx),
                               LetPair("bf", "bg", QQ, QQ, Var("bfg", Ten(QQ, QQ)),
                                       Pair(Var("barm", Unit()),
                                            Apply(Var("bf", QQ),
                                                  Apply(Var("bg", QQ), Var("bx", q)))))))
    case_action = Seq(Var("ci", Ten(ctx, TAG)),
                      Seq(DistR(ctx, Unit(), Unit()),
                          Seq(PlusMap(arm, arm, br(), br()), UndistL(Unit(), Unit(), q))))
    client = Lam("fs", Ten(QQ, QQ), CLIENT_RES,
                 LetPair("f", "g", QQ, QQ, Var("fs", Ten(QQ, QQ)),
                         Apply(Lam("ci", Ten(ctx, TAG), CLIENT_RES, case_action),
                               Pair(Pair(Pair(Var("f", QQ), Var("g", QQ)), Var("x", q)),
                                    Var("b", TAG)))))
    u = Lam("z", q, qq, Pair(Seq(Var("z", q), H(0, q)), Var("y", q)))
    v = Lam("z", q, qq, Pair(Seq(Var("z", q), S(0, q)), Var("w", q)))
    hf = HandleFamily((q, q), (q, q), (q, q), CLIENT_RES, (u, v), client)
    r = compile(hf, env={"b": [0], "x": [1], "y": [2], "w": [3]}, materialize=materialize)
    assert r.circuit.n_qubits == 4 and r.circuit.phase == 0.0
    np.testing.assert_allclose(_full_with_perm(r),
                               _reference([(S_M, (1,)), (H_M, (1,))], out=(0, 1, 2, 3)),
                               atol=ATOL, rtol=0.0)


# ===========================================================================
# I. Cut contract: open boundaries and typed wiring a closed matrix can hide
# ===========================================================================

K2 = Arrow(q, qq)                     # the higher-order extra Q -o (Q (x) Q)


def _higher_k_consumer():
    """let (r,k) = e_1(u, λf. S (f x)) in let (s,aout) = k t in (r,(s,aout))
    with u = λz. let (b1,a1) = CX(z,a) in (H b1, λw. let (a2,w1) = CX(a1,w)
    in (S w1, a2)); free x, a, t."""
    extra = Lam("w", q, qq,
                LetPair("a2", "w1", q, q,
                        _seq(Pair(Var("a1", q), Var("w", q)), CX(0, 1, qq)),
                        Pair(_seq(Var("w1", q), S(0, q)), Var("a2", q))))
    u = Lam("z", q, Ten(q, K2),
            LetPair("b1", "a1", q, q,
                    _seq(Pair(Var("z", q), Var("a", q)), CX(0, 1, qq)),
                    Pair(_seq(Var("b1", q), H(0, q)), extra)))
    client = Lam("f", QQ, q, _seq(Apply(Var("f", QQ), Var("x", q)), S(0, q)))
    hf = HandleFamily((q,), (q,), (K2,), q, (u,), client)
    return LetPair("r", "k", q, K2, hf,
                   LetPair("s", "aout", q, q, Apply(Var("k", K2), Var("t", q)),
                           Pair(Var("r", q), Pair(Var("s", q), Var("aout", q)))))


HIGHER_K_GATES = [(CX_M, (0, 1)), (H_M, (0,)), (S_M, (0,)), (CX_M, (1, 2)), (S_M, (2,))]


@pytest.mark.parametrize("materialize", MODES)
def test_open_elimination_publishes_the_later_argument(materialize):
    """Compiled with live x, a, t: the enclosing LetPair's cut must present
    all three input wires (eight codes), with t a typed factor of its own,
    not a fn_layout residual copied around the producer's ingress."""
    r, arts = compile_with_artifacts(_higher_k_consumer(),
                                     env={"x": [0], "a": [1], "t": [2]},
                                     materialize=materialize)
    assert r.circuit.n_qubits == 3
    assert set(r.input_frame.codes) == set(range(8))
    assert set(r.selected_boundary.ingress.codes) == set(range(8))
    assert r.input_ports == ()
    lp = [a for a in arts if isinstance(a.term, LetPair) and a.term.x == "r"][0]
    assert lp.selected_boundary.is_derived
    parts = lp.selected_boundary.ingress.route.parts
    places = lp.selected_boundary.ingress.route.placements
    by_name = {f.name: (f.logical, tuple(pl)) for f, pl in zip(parts, places)}
    assert by_name["t"] == (q, (2,))
    assert set(w for pl in places for w in pl) == {0, 1, 2}
    np.testing.assert_allclose(_full_with_perm(r),
                               _reference(HIGHER_K_GATES, out=(0, 2, 1), n=3),
                               atol=ATOL, rtol=0.0)


@pytest.mark.parametrize("materialize", MODES)
def test_retained_application_lists_captured_context_and_argument(materialize):
    """k t: the retained extra's cut names the live argument t and its
    captured a1 as ingress factors, and the (Q (x) Q) result as one typed
    egress factor with an issued face."""
    _r, arts = compile_with_artifacts(_higher_k_consumer(),
                                      env={"x": [0], "a": [1], "t": [2]},
                                      materialize=materialize)
    kt = [a for a in arts if isinstance(a.term, Apply) and isinstance(a.term.f, Var)
          and a.term.f.name == "k"][0]
    sb = kt.selected_boundary
    assert sb.origin == "appcut:retained" and sb.is_derived
    ing = {f.name: tuple(pl) for f, pl in zip(sb.ingress.route.parts, sb.ingress.route.placements)}
    assert ing["a1"] == (1,) and set(ing) == {"Q=frame", "a1"}
    (res,) = sb.egress.route.parts
    assert res.role == "residual" and res.logical == qq
    assert set(kt.result_faces) == {res.factor_id}


def _g_x_f():
    """(g x) f with g's result a retained higher-order B = (Q -o Q) -o Q."""
    b_ty = Arrow(QQ, q)
    u = Lam("z", q, Ten(q, q), Pair(_seq(Var("z", q), H(0, q)), Var("y", q)))
    g = Lam("z", q, Ten(b_ty, q),
            Pair(Lam("h", QQ, q, _seq(Apply(Var("h", QQ), Var("z", q)), T(0, q))),
                 Var("w", q)))
    client = Lam("fs", Ten(QQ, Arrow(q, b_ty)), q,
                 LetPair("f", "gg", QQ, Arrow(q, b_ty), Var("fs", Ten(QQ, Arrow(q, b_ty))),
                         Apply(Apply(Var("gg", Arrow(q, b_ty)), Var("x", q)), Var("f", QQ))))
    return HandleFamily((q, q), (q, b_ty), (q, q), q, (u, g), client)


@pytest.mark.parametrize("materialize", MODES)
def test_inner_call_issues_a_typed_retained_result(materialize):
    """g x issues a derived cut whose result is a RETAINED record typed by
    the arrow; the outer application consumes it through that record, and
    no occurrence falls back to an origin label."""
    r, arts = compile_with_artifacts(_g_x_f(), env={"x": [0], "y": [1], "w": [2]},
                                     materialize=materialize)
    b_ty = Arrow(QQ, q)
    inner = [a for a in arts if isinstance(a.term, Apply) and isinstance(a.term.f, Var)
             and a.term.f.name == "gg"]
    assert len(inner) == 1
    cr = inner[0].continuation_result
    assert cr is not None and cr.logical == b_ty
    assert type(cr.tree).__name__ == "RetainedResult" and cr.tree.type == b_ty
    assert inner[0].selected_boundary.is_derived
    assert not any(isinstance(a.selected_boundary, str)
                   and a.selected_boundary.startswith("appcut:handled") for a in arts)
    assert [g for g, _ in ops_of(r) if g != "SWAP"] == ["H", "T"]


def _family_through_tensor_binding():
    """λd. let (u,g) = d in e_1(u, g): a fully abstract family whose operands
    are bound from ONE input through tensor binding; B = Q (x) (Q -o Q)."""
    b = Ten(q, QQ)
    provider = Arrow(q, Ten(b, Unit()))
    client = Arrow(Arrow(q, b), q)
    dom = Ten(provider, client)
    hf = HandleFamily((q,), (b,), (Unit(),), q, (Var("u", provider),), Var("g", client))
    return Lam("d", dom, Ten(q, Unit()),
               LetPair("u", "g", provider, client, Var("d", dom), hf))


@pytest.mark.parametrize("materialize", MODES)
def test_abstract_family_pairs_nested_arrow_ports_through_tensor_binding(materialize):
    """The signed plan: positive slots [U.A, U.B.right.dom, F.B.left,
    F.B.right.cod, out.C] read the paired negative sites [F.A, F.B.right.dom,
    U.B.left, U.B.right.cod, client.cod] of the same ten-wire carrier; no
    gates."""
    r = compile(_family_through_tensor_binding(), materialize=materialize)
    assert r.circuit.n_qubits == 10 and r.circuit.phase == 0.0
    old = list(range(10))
    for c in r.circuit.get_commands():
        assert materialize and c.op.type.name == "SWAP"
        a, b = [w.index[0] for w in c.qubits]
        old[a], old[b] = old[b], old[a]
    old = [old[i] for i in r.perm.new_to_old]
    assert [old[i] for i in (0, 2, 5, 7, 9)] == [4, 6, 1, 3, 8]


def _coherent_with_live_sibling():
    """case b { 0: (f x, y) ; 1: (Z (f x), y) } with the shared context
    ((f, x), y): y is carried through both alternatives untouched."""
    from lang.terms import DistR, PlusMap, UndistL, Id as _Id
    fx = Ten(QQ, q)
    ctx = Ten(fx, q)
    arm = Ten(ctx, Unit())
    out = Ten(TAG, qq)

    def branch(flip):
        ans = Apply(Var("bf", QQ), Var("bx", q))
        if flip:
            ans = Seq(ans, Z(0, q))
        return LetPair("bctx", "barm", ctx, Unit(), _Id(arm),
                       LetPair("bfx", "by", fx, q, Var("bctx", ctx),
                               LetPair("bf", "bx", QQ, q, Var("bfx", fx),
                                       Pair(Var("barm", Unit()), Pair(ans, Var("by", q))))))
    case_in = Ten(ctx, TAG)
    pipe = _seq(Var("ci", case_in), DistR(ctx, Unit(), Unit()),
                PlusMap(arm, arm, branch(False), branch(True)), UndistL(Unit(), Unit(), qq))
    shared = Pair(Pair(Pair(Var("f", QQ), Var("x", q)), Var("y", q)), Var("b", TAG))
    client = Lam("f", QQ, out, Apply(Lam("ci", case_in, out, pipe), shared))
    provider = Lam("z", q, qq, Pair(_seq(Var("z", q), H(0, q)), Var("a", q)))
    return HandleFamily((q,), (q,), (q,), out, (provider,), client)


@pytest.mark.parametrize("materialize", MODES)
def test_coherent_shared_call_carries_the_live_sibling(materialize):
    r, arts = compile_with_artifacts(_coherent_with_live_sibling(),
                                     env={"b": [0], "x": [1], "y": [2], "a": [3]},
                                     materialize=materialize)
    assert r.circuit.n_qubits == 4
    np.testing.assert_allclose(_full_with_perm(r),
                               _reference([(H_M, (1,)), (CZ_M, (0, 1))], out=(0, 1, 2, 3)),
                               atol=ATOL, rtol=0.0)
    joins = [a for a in arts if not isinstance(a.selected_boundary, (str, type(None)))
             and a.selected_boundary.origin == "seq:coherent-shared-call"]
    assert len(joins) == 1
    sb = joins[0].selected_boundary
    assert sb.is_derived and joins[0].letpair_egress_face is not None
    ing = {f.name: tuple(pl) for f, pl in zip(sb.ingress.route.parts, sb.ingress.route.placements)}
    assert ing["b"] == (0,) and ing["y"] == (2,)          # carried context, typed
    assert set(w for pl in ing.values() for w in pl) == {0, 1, 2}


def _two_zero_width_extras():
    extra = Arrow(Unit(), Unit())

    def provider(name, arg, phase):
        k = Lam(arg, Unit(), Unit(), Seq(Var(arg, Unit()), GlobalPhase(phase, Unit())))
        return Lam(name, q, Ten(q, extra), Pair(Var(name, q), k))
    body = Apply(Var("g", QQ), Apply(Var("f", QQ), Var("x", q)))
    client = Lam("fs", Ten(QQ, QQ), q,
                 LetPair("f", "g", QQ, QQ, Var("fs", Ten(QQ, QQ)), body))
    hf = HandleFamily((q, q), (q, q), (extra, extra), q,
                      (provider("a", "u1", 0.19), provider("b", "u2", 0.31)), client)
    uses = Pair(Apply(Var("k1", extra), Id(Unit())), Apply(Var("k2", extra), Id(Unit())))
    return LetPair("r", "ks", q, Ten(extra, extra), hf,
                   LetPair("k1", "k2", extra, extra, Var("ks", Ten(extra, extra)),
                           Pair(Var("r", q), uses)))


@pytest.mark.parametrize("materialize", MODES)
def test_zero_width_retained_extras_keep_distinct_identities(materialize):
    r, arts = compile_with_artifacts(_two_zero_width_extras(), env={"x": [0]},
                                     materialize=materialize)
    assert r.circuit.n_qubits == 1
    np.testing.assert_allclose(_full_with_perm(r), np.exp(0.5j) * np.eye(2),
                               atol=ATOL, rtol=0.0)
    (fam,) = [a for a in arts if isinstance(a.term, HandleFamily)]
    ks = fam.continuation_result.tree.right
    assert ks.left.value_id != ks.right.value_id
    assert ks.left.handle_key != ks.right.handle_key


def _asymmetric_e2():
    """Unequal widths: u1 : Q -o ((Q (x) Q) (x) Q), u2 : (Q (x) Q) -o (Q (x)
    (Q (x) Q)); the client feeds u1's two-wire answer to u2. Wires
    [x, m, n, p]."""
    u1 = Lam("z", q, Ten(qq, q),
             LetPair("z1", "m1", q, q, _seq(Pair(Var("z", q), Var("m", q)), CX(0, 1, qq)),
                     Pair(Pair(_seq(Var("z1", q), H(0, q)), Var("m1", q)),
                          _seq(Var("n", q), S(0, q)))))
    u2 = Lam("w", qq, Ten(q, qq),
             LetPair("w1", "w2", q, q, Var("w", qq),
                     Pair(_seq(Var("w1", q), T(0, q)), Pair(Var("w2", q), Var("p", q)))))
    f1_ty, f2_ty = Arrow(q, qq), Arrow(qq, q)
    client = Lam("fs", Ten(f1_ty, f2_ty), q,
                 LetPair("f1", "f2", f1_ty, f2_ty, Var("fs", Ten(f1_ty, f2_ty)),
                         Apply(Var("f2", f2_ty), Apply(Var("f1", f1_ty), Var("x", q)))))
    return HandleFamily((q, qq), (qq, q), (q, qq), q, (u1, u2), client)


ASYM_E2_GATES = [(CX_M, (0, 1)), (H_M, (0,)), (S_M, (2,)), (T_M, (0,))]


@pytest.mark.parametrize("materialize", MODES)
def test_asymmetric_e2_issues_its_signed_plan(materialize):
    """The compiler-issued plan at unequal widths: each handled call's
    negative side is its argument's recorded ingress and its positive side
    the typed answer on the wires it actually occupies; the family's egress
    is C, K1, K2 in provider order with their faces."""
    r, arts = compile_with_artifacts(_asymmetric_e2(),
                                     env={"x": [0], "m": [1], "n": [2], "p": [3]},
                                     materialize=materialize)
    assert r.circuit.n_qubits == 4
    np.testing.assert_allclose(_full_with_perm(r),
                               _reference(ASYM_E2_GATES, out=(0, 2, 1, 3)),
                               atol=ATOL, rtol=0.0)
    calls = {a.term.f.name: a for a in arts if isinstance(a.term, Apply)
             and isinstance(a.term.f, Var) and a.term.f.name in ("f1", "f2")}
    assert set(calls) == {"f1", "f2"}
    # Egress placements are transported through the appended swap network
    # when materialized: pre-swap line w ends at the position reading it.
    pre = [0, 2, 1, 3]                       # the routing-only layout
    assert list(compile(_asymmetric_e2(), env={"x": [0], "m": [1], "n": [2], "p": [3]})
                .perm.new_to_old) == pre
    tr = (lambda pl: tuple(pre.index(w) for w in pl)) if materialize else tuple
    for name, ans_ty, ans_pl in (("f1", qq, (0, 1)), ("f2", q, (0,))):
        sb = calls[name].selected_boundary
        assert sb.origin == "appcut:retained" and sb.is_derived
        (res,) = sb.egress.route.parts
        assert (res.role, res.logical, tuple(sb.egress.route.placements[0])) == \
            ("residual", ans_ty, tr(ans_pl))
        assert set(calls[name].result_faces) == {res.factor_id}
        (arg,) = sb.ingress.route.parts
        assert arg.role == "operand" and tuple(sb.ingress.route.placements[0]) == (0,)
    (fam,) = [a for a in arts if isinstance(a.term, HandleFamily)]
    sb = fam.selected_boundary
    plan = [(f.name, f.role, f.logical, tuple(pl))
            for f, pl in zip(sb.egress.route.parts, sb.egress.route.placements)]
    assert plan == [("C", "residual", q, tr((0,))), ("K0", "residual", q, tr((2,))),
                    ("K1", "residual", qq, tr((1, 3)))]
    (gam,) = sb.ingress.route.parts        # the negative side is never moved
    assert gam.role == "operand" and tuple(sb.ingress.route.placements[0]) == (1, 2, 3, 0)



# ===========================================================================
# J. Right-nested interface trees (explicit `Family.both p (both q r)`)
# ===========================================================================

F3_LEFT = Ten(Ten(QQ, QQ), QQ)
F3_RIGHT = Ten(QQ, Ten(QQ, QQ))


def _three_concrete(shape):
    """h (g (f x)) over three concrete providers (H, S, T on x; extras y_i
    returned as placed data); the client's interface tuple is the left comb
    ((f,g),h) or the right-nested (f,(g,h)). Inputs [x, y1, y2, y3]."""
    provs = tuple(Lam(f"a{i}", q, qq, Pair(Seq(Var(f"a{i}", q), g(0, q)),
                                            Var(f"y{i}", q)))
                  for i, g in enumerate((H, S, T), start=1))
    body = Apply(Var("h", QQ), Apply(Var("g", QQ), Apply(Var("f", QQ), Var("x", q))))
    if shape == "left":
        client = Lam("fs", F3_LEFT, q,
                     LetPair("fg", "h", Ten(QQ, QQ), QQ, Var("fs", F3_LEFT),
                             LetPair("f", "g", QQ, QQ, Var("fg", Ten(QQ, QQ)), body)))
    else:
        client = Lam("fs", F3_RIGHT, q,
                     LetPair("f", "gh", QQ, Ten(QQ, QQ), Var("fs", F3_RIGHT),
                             LetPair("g", "h", QQ, QQ, Var("gh", Ten(QQ, QQ)), body)))
    return HandleFamily((q, q, q), (q, q, q), (q, q, q), q, provs, client)


def _three_abstract(shape):
    """Three abstract providers u_i : Q -o (Q (x) Q) and an abstract client
    over the left comb or the right-nested interface tree: pure wiring on
    sixteen wires."""
    u_ty = Arrow(q, qq)
    cl_ty = Arrow(F3_LEFT if shape == "left" else F3_RIGHT, q)
    provs = tuple(Var(f"u{i}", u_ty) for i in range(3))
    return HandleFamily((q, q, q), (q, q, q), (q, q, q), q, provs, Var("cl", cl_ty))


ABSTRACT3_ENV = {"u0": [0, 1, 2], "u1": [3, 4, 5], "u2": [6, 7, 8],
                 "cl": list(range(9, 16))}


def test_right_nested_client_domain_is_accepted_leafwise():
    """The checker accepts the client's own tensor association when its
    outer tensor leaves, in order, are the declared interfaces."""
    from typing_.check import type_of
    for shape in ("left", "right"):
        assert type_of(_three_concrete(shape))[1] == Ten(q, Ten(Ten(q, q), q))
        assert type_of(_three_abstract(shape))[1] == Ten(q, Ten(Ten(q, q), q))
    # a permuted or wrongly shaped client is still refused
    bad = Lam("fs", Ten(QQ, Ten(QQ, Arrow(q, qq))), q,
              LetPair("f", "gh", QQ, Ten(QQ, Arrow(q, qq)), Var("fs", Ten(QQ, Ten(QQ, Arrow(q, qq)))),
                      LetPair("g", "h", QQ, Arrow(q, qq), Var("gh", Ten(QQ, Arrow(q, qq))),
                              Apply(Var("g", QQ), Apply(Var("f", QQ), Var("x", q))))))
    with pytest.raises(TypeCheckError, match="client has type"):
        type_of(HandleFamily((q, q, q), (q, q, q), (q, q, q), q,
                             _three_concrete("left").providers, bad))


@pytest.mark.parametrize("materialize", MODES)
def test_right_nested_concrete_client_matches_the_left_comb(materialize):
    """(f,(g,h)) and ((f,g),h) clients over the same providers: identical
    gate commands, wire count and pending routing; the matrix is T S H on x
    with the extras y_i passing through, in both modes."""
    r_left = compile(_three_concrete("left"),
                     env={"x": [0], "y1": [1], "y2": [2], "y3": [3]},
                     materialize=materialize)
    r_right = compile(_three_concrete("right"),
                      env={"x": [0], "y1": [1], "y2": [2], "y3": [3]},
                      materialize=materialize)
    assert r_left.circuit.n_qubits == r_right.circuit.n_qubits == 4
    assert ops_of(r_right) == ops_of(r_left)
    assert list(r_right.perm.new_to_old) == list(r_left.perm.new_to_old)
    assert [g for g, _ in ops_of(r_right) if g != "SWAP"] == ["H", "S", "T"]
    np.testing.assert_allclose(_full_with_perm(r_right),
                               _reference([(H_M, (0,)), (S_M, (0,)), (T_M, (0,))],
                                          out=(0, 1, 2, 3)),
                               atol=ATOL, rtol=0.0)


@pytest.mark.parametrize("materialize", MODES)
def test_right_nested_abstract_client_matches_the_left_comb(materialize):
    """Abstract providers and an abstract client over either association:
    the same sixteen-wire pure wiring, the same commands (SWAPs only when
    materialized), the same pending routing and ambient permutation."""
    r_left = compile(_three_abstract("left"), env=ABSTRACT3_ENV,
                     materialize=materialize)
    r_right = compile(_three_abstract("right"), env=ABSTRACT3_ENV,
                      materialize=materialize)
    assert r_left.circuit.n_qubits == r_right.circuit.n_qubits == 16
    assert r_left.circuit.phase == r_right.circuit.phase == 0.0
    assert ops_of(r_right) == ops_of(r_left)
    assert all(g == "SWAP" for g, _ in ops_of(r_right))
    assert (not materialize) == (ops_of(r_right) == [])
    assert list(r_right.perm.new_to_old) == list(r_left.perm.new_to_old)
    assert sorted(r_right.perm.new_to_old) == list(range(16))


# ===========================================================================
# K. The normalizer reaches its normal form in one pass, whatever the root
# ===========================================================================

def _capture_derived_e1_under_root(closed_lam):
    """The paper's capture-derived e_1 with the correlated provider:
    let (p,k) = d(λf. S (f x)) in let (b,extra) = u p in let (s,aout) =
    extra t in (k b, (s, aout)), the provider call u p reducing to a
    let-body. Under a closed lambda root or applied to Id."""
    from lang.terms import Id as _Id
    qqq_ = Ten(q, qq)
    k_lam = Lam("w", q, qq,
                LetPair("a2", "w1", q, q,
                        Seq(Pair(Var("a1", q), Var("w", q)), CX(0, 1, qq)),
                        Pair(Seq(Var("w1", q), S(0, q)), Var("a2", q))))
    u = Lam("ua", q, Ten(q, K2),
            LetPair("b1", "a1", q, q,
                    Seq(Pair(Var("ua", q), Var("a", q)), CX(0, 1, qq)),
                    Pair(Seq(Var("b1", q), H(0, q)), k_lam)))
    client = Lam("f", QQ, q, Seq(Apply(Var("f", QQ), Var("x", q)), S(0, q)))
    handled = LetPair("p", "k", q, QQ, Capture(q, q, q, client),
                      LetPair("b", "extra", q, K2, Apply(u, Var("p", q)),
                              LetPair("s", "aout", q, q,
                                      Apply(Var("extra", K2), Var("t", q)),
                                      Pair(Apply(Var("k", QQ), Var("b", q)),
                                           Pair(Var("s", q), Var("aout", q))))))
    body = LetPair("x", "at", q, qq, Var("in", qqq_),
                   LetPair("a", "t", q, q, Var("at", qq), handled))
    lam = Lam("in", qqq_, qqq_, body)
    return lam if closed_lam else Apply(lam, _Id(qqq_))


def test_let_floating_reaches_its_fixpoint_in_one_pass():
    """A provider call that normalizes to a let-body is a let-shell: the
    enclosing elimination floats over it in the same pass, so the normal
    form is root-independent and a second pass is the identity."""
    from compile.to_pytket import _normalize
    lam_root = _normalize(_capture_derived_e1_under_root(True))
    assert _normalize(lam_root) == lam_root
    # no elimination is left over a let-shell, and the extra is applied as
    # the lambda it is (no `Apply(Var extra, t)` survives)
    def walk(t):
        yield t
        for fld in getattr(t, "__dataclass_fields__", {}) or ():
            v = getattr(t, fld)
            if hasattr(v, "__dataclass_fields__") or type(v).__name__ == "Seq":
                yield from walk(v)
        if type(t).__name__ == "Seq":
            yield from walk(t.f); yield from walk(t.g)
    nodes = list(walk(lam_root))
    assert not [n for n in nodes if isinstance(n, LetPair) and isinstance(n.pair, LetPair)]
    assert not [n for n in nodes if isinstance(n, Apply) and isinstance(n.f, Var)
                and n.f.name == "extra"]
    data_root = _normalize(_capture_derived_e1_under_root(False))
    assert _normalize(data_root) == data_root
    assert not [n for n in walk(data_root) if isinstance(n, LetPair)
                and isinstance(n.pair, LetPair)]


@pytest.mark.parametrize("materialize", MODES)
def test_capture_derived_e1_compiles_under_a_closed_lambda_root(materialize):
    """The same program compiled as a closed lambda and as a data circuit:
    the lambda carrier reads blockswap @ (U (x) I) for the data circuit's
    U, with the HIGHER_K gates [CX(0,1); H(0); S(0); CX(1,2); S(2)] and
    output order (0, 2, 1)."""
    r_lam = compile(_capture_derived_e1_under_root(True), materialize=materialize)
    r_dat = compile(_capture_derived_e1_under_root(False), materialize=materialize)
    assert r_lam.circuit.n_qubits == 6 and r_dat.circuit.n_qubits == 3
    U = _reference([(CX_M, (0, 1)), (H_M, (0,)), (S_M, (0,)), (CX_M, (1, 2)),
                    (S_M, (2,))], out=(0, 2, 1), n=3)
    np.testing.assert_allclose(_full_with_perm(r_dat), U, atol=ATOL, rtol=0.0)
    np.testing.assert_allclose(_full_with_perm(r_lam), _lambda_operator(U),
                               atol=ATOL, rtol=0.0)


# ===========================================================================
# L. Closed export of a retained continuation that hands its answer to a
#    context function: the eager lambda value's layout
# ===========================================================================

def _second_law_closed(P, Qt, R, post=()):
    """λpk. d(λh. let (p,k) = pk in k (post (h p))) : (P ⊗ (Q ⊸ R)) ⊸ same."""
    k_ty = Arrow(Qt, R)
    y = Ten(P, k_ty)
    ans = Apply(Var("h", Arrow(P, Qt)), Var("p", P))
    for g in post:
        ans = Seq(ans, g(0, Qt))
    body = Capture(P, Qt, R, Lam("h", Arrow(P, Qt), R,
                                 LetPair("p", "k", P, k_ty, Var("pk", y),
                                         Apply(Var("k", k_ty), ans))))
    return Lam("pk", y, y, body), y


def _plain_value_closed(P, Qt, R, post=()):
    """λpk. let (p,k) = pk in (p, λa. k (post a)): the eager lambda value."""
    k_ty = Arrow(Qt, R)
    y = Ten(P, k_ty)
    arg = Var("a", Qt)
    for g in post:
        arg = Seq(arg, g(0, Qt))
    return Lam("pk", y, y,
               LetPair("p", "k", P, k_ty, Var("pk", y),
                       Pair(Var("p", P), Lam("a", Qt, R, Apply(Var("k", k_ty), arg)))))


@pytest.mark.parametrize("materialize", MODES)
@pytest.mark.parametrize("P, Qt, R", [(q, q, q), (q, qq, Unit()), (Unit(), q, q)])
def test_closed_second_inverse_law_routes_like_the_identity_lambda(P, Qt, R, materialize):
    """capture(resume(pk)) as a closed value: the exported continuation's
    input slot takes k's spent argument line (the eager rule), so the whole
    value routes exactly like λpk. pk -- six wires, no padding, both modes."""
    law, y = _second_law_closed(P, Qt, R)
    r_law = compile(law, materialize=materialize)
    r_id = compile(Lam("pk", y, y, Var("pk", y)), materialize=materialize)
    assert ops_of(r_law) == ops_of(r_id)
    assert list(r_law.perm.new_to_old) == list(r_id.perm.new_to_old)
    np.testing.assert_allclose(_full_with_perm(r_law), _full_with_perm(r_id),
                               atol=ATOL, rtol=0.0)


@pytest.mark.parametrize("materialize", MODES)
def test_closed_export_with_a_gate_before_the_context_call_composes_like_the_eager_value(
        materialize):
    """λpk. d(λh. let (p,k) = pk in k (S (h p))) beside the eager
    λpk. let (p,k) = pk in (p, λa. k (S a)): one S, the identity law's
    routing, and the S on the wire the exported function's input slot
    carries (the continuation's argument enters on the context port's own
    wire, so the slot shows S a -- the identity law's reading of the slot).
    The ordinary emitter draws the eager value's argument on a fresh wire
    instead; the convention-free oracle is the closed composition: applying
    each returned function to λy. H y gives λp. λz. (p, H (S z)) on the
    result positions."""
    law, y = _second_law_closed(q, q, q, post=(S,))
    plain = _plain_value_closed(q, q, q, post=(S,))
    r_law = compile(law, materialize=materialize)
    r_pl = compile(plain, materialize=materialize)
    assert [g for g, _ in ops_of(r_law) if g != "SWAP"] == ["S"]
    assert list(r_law.perm.new_to_old) == list(r_pl.perm.new_to_old)
    if not materialize:
        assert list(r_law.perm.new_to_old) == [3, 4, 5, 0, 1, 2]
        s_wire = [w for g, w in ops_of(r_law) if g == "S"][0][0]
        assert s_wire == r_law.perm.new_to_old[4]

    def closed(prog):
        return Lam("p", q, Arrow(q, Ten(q, q)), Lam("z", q, Ten(q, q),
                   LetPair("p2", "f", q, Arrow(q, q),
                           Apply(prog, Pair(Var("p", q), Lam("y", q, q, Seq(Var("y", q), H(0, q))))),
                           Pair(Var("p2", q), Apply(Var("f", Arrow(q, q)), Var("z", q))))))
    expected = Lam("p", q, Arrow(q, Ten(q, q)), Lam("z", q, Ten(q, q),
                   Pair(Var("p", q), Seq(Seq(Var("z", q), S(0, q)), H(0, q)))))
    r_e = compile(expected, materialize=materialize)
    for prog in (law, plain):
        r_c = compile(closed(prog), materialize=materialize)
        assert r_c.circuit.n_qubits == r_e.circuit.n_qubits == 4
        A, E = _full_with_perm(r_c), _full_with_perm(r_e)
        # the two input positions are spent and may leave in either order
        if not np.allclose(A, E, atol=ATOL, rtol=0.0):
            swap01 = np.kron(np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]]), np.eye(4))
            np.testing.assert_allclose(A, swap01 @ E, atol=ATOL, rtol=0.0)
